"""PubMed/Europe PMC, openFDA Label/FAERS (BH-FDR), ClinVar/gnomAD v4, ChEMBL 35, UniProt & GTEx clients."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence
import uuid
import xml.etree.ElementTree as ET

from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from patient_harness.bio_apis.rate_limiter import BioApiClient, BioApiError, OfflineCacheMissError
from patient_harness.grounding.sentence_index import split_sentences_with_utf8_offsets
from patient_harness.verifiers.mistake_ledger import MistakeLedger

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_FAERS_URL = "https://api.fda.gov/drug/event.json"
GNOMAD_GRAPHQL_URL = "https://gnomad.broadinstitute.org/api"
CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
GTEX_EXPRESSION_URL = "https://gtexportal.org/api/v2/expression/medianGeneExpression"
GTEX_GENE_REF_URL = "https://gtexportal.org/api/v2/reference/gene"

FAERS_SIGNIFICANT_COLOR = "#D32F2F"
FAERS_NON_SIGNIFICANT_COLOR = "#9E9E9E"

# Study-design detection patterns (Trap #15: never claim multicenter/RCT when source says retrospective/single-center)
_RETROSPECTIVE_RE = re.compile(
    r"\b(?:retrospective(?:ly)?|chart\s+review|case\s+series|case\s+report|historical\s+cohort)\b",
    re.IGNORECASE,
)
_SINGLE_CENTER_RE = re.compile(
    r"\b(?:single[- ]center|single[- ]centre|single[- ]institution(?:al)?|one\s+center|one\s+institution)\b",
    re.IGNORECASE,
)
_MULTICENTER_RE = re.compile(
    r"\b(?:multi[- ]?center|multi[- ]?centre|multi[- ]?institution(?:al)?)\b",
    re.IGNORECASE,
)
_RCT_RE = re.compile(
    r"\b(?:randomized\s+controlled\s+trial|randomised\s+controlled\s+trial|\bRCT\b|"
    r"double[- ]blind|placebo[- ]controlled|randomly\s+assigned)\b",
    re.IGNORECASE,
)
_PROSPECTIVE_RE = re.compile(r"\bprospective(?:ly)?\b", re.IGNORECASE)

# openFDA DDI separation patterns: clinical human PK / tested-negative vs in vitro enzyme induction
_IN_VITRO_CUE_RE = re.compile(
    r"\b(?:in\s+vitro|cultured\s+human\s+hepatocytes|human\s+liver\s+microsomes|"
    r"recombinant\s+(?:cyp|ugt)|preclinical\s+hepatocyte|ex\s+vivo\s+microsome)\b",
    re.IGNORECASE,
)
_ENZYME_INDUCTION_RE = re.compile(
    r"\b(?:cyp[0-9][a-z][0-9]+|ugt[0-9][a-z][0-9]+|induc(?:e|ed|er|es|ing|tion)|"
    r"inhibit(?:s|ed|or|ion)|transporter|p-gp|abcb1|bcrp|abcg2|oatp1b1|oatp1b3|oatp|"
    r"oct2|slc22a2|mate1|mate2-k|slc47a1|slc47a2|oat1|oat3|bsep|mrp2)\b",
    re.IGNORECASE,
)
_CLINICAL_PK_CUE_RE = re.compile(
    r"\b(?:clinical\s+(?:study|studies|trial|drug\s+interaction|pk|pharmacokinetic)|"
    r"healthy\s+(?:subjects|volunteers)|patients|co-?administ(?:ered|ration)|"
    r"no\s+clinically\s+significant\s+differences?|did\s+not\s+(?:significantly\s+)?(?:alter|affect|change)|"
    r"\bAUC\b|\bCmax\b|omeprazole|lamotrigine|midazolam|repaglinide|fluconazole|"
    r"apixaban|rivaroxaban|phenytoin|carbamazepine|voriconazole|posaconazole|"
    r"atorvastatin|rosuvastatin|ondansetron|fentanyl|digoxin|metformin|warfarin|rifampin|ketoconazole|itraconazole)\b",
    re.IGNORECASE,
)
_TESTED_NEGATIVE_RE = re.compile(
    r"\b(?:no\s+clinically\s+(?:significant|meaningful|relevant)|"
    r"did\s+not\s+(?:significantly\s+)?(?:alter|affect|change|reduce|increase)|"
    r"no\s+(?:effect|interaction)\s+was\s+observed|"
    r"negligible\s+effect)\b",
    re.IGNORECASE,
)

# Gastric acid-reducing agent (PPI/H2RA/antacid) solubility/pH DDI patterns (distinct from CYP/UGT metabolic DDIs)
_GASTRIC_PH_STRONG_CUE_RE = re.compile(
    r"\b(?:"
    r"gastric\s+(?:acid[- ]?reducing|pH|acidity)|"
    r"acid[- ]?reducing\s+agents?|"
    r"proton\s+pump\s+inhibitors?|PPIs?|"
    r"H2[- ]?(?:receptor\s+)?(?:antagonists?|blockers?)|H2RAs?|"
    r"locally\s+acting\s+antacids?|antacids?|"
    r"pH[- ]?dependent\s+solubility|"
    r"elevat(?:ed|es|ing)\s+gastric\s+pH|"
    r"drugs?\s+that\s+(?:alter|reduce|increase|elevate)\s+gastric\s+(?:pH|acidity)|"
    r"pantoprazole|esomeprazole|lansoprazole|rabeprazole|dexlansoprazole|"
    r"famotidine|ranitidine|nizatidine|cimetidine|"
    r"calcium\s+carbonate|aluminum\s+hydroxide|magnesium\s+hydroxide"
    r")\b",
    re.IGNORECASE,
)
_GASTRIC_PH_OMEPRAZOLE_CONTEXT_RE = re.compile(
    r"\bomeprazole\b.{0,90}\b(?:gastric|pH|acid[- ]?reducing|ppi|proton\s+pump|solubility|"
    r"antacid|h2|stagger|separate|avoid|decreas(?:e|ed|es|ing)\s+[^.;]{0,40}\b(?:auc|cmax|exposure|absorption))|"
    r"\b(?:gastric|pH|acid[- ]?reducing|ppi|proton\s+pump|solubility|antacid|h2|avoid\s+concomitant)\b.{0,90}\bomeprazole\b",
    re.IGNORECASE,
)
_GASTRIC_PH_POSITIVE_ACTION_RE = re.compile(
    r"\b(?:avoid|contraindicat\w*|do\s+not\s+co-?administ\w*|not\s+recommended|"
    r"decreas(?:e|ed|es|ing)|reduc(?:e|ed|es|ing)|lower(?:s|ed|ing)?|impair(?:s|ed|ing)?|"
    r"stagger\w*|separat(?:e|ed|ing)\s+(?:by|dosing|administration)|"
    r"\d+\s+hours?\s+(?:before|after)|pH[- ]?dependent\s+solubility|"
    r"acidic\s+beverage|cola)\b",
    re.IGNORECASE,
)
_CYPI_OR_UGT_PROBE_SUBSTRATE_RE = re.compile(
    r"\bomeprazole\s*\(\s*(?:a\s+)?cyp2c19\s+(?:probe\s+)?substrate\s*\)",
    re.IGNORECASE,
)


def _is_gastric_ph_clause(text: str) -> bool:
    if _CYPI_OR_UGT_PROBE_SUBSTRATE_RE.search(text) and not _GASTRIC_PH_STRONG_CUE_RE.search(text):
        return False
    return bool(
        _GASTRIC_PH_STRONG_CUE_RE.search(text)
        or _GASTRIC_PH_OMEPRAZOLE_CONTEXT_RE.search(text)
    )


def _is_positive_gastric_ph_interaction(text: str) -> bool:
    if not _is_gastric_ph_clause(text):
        return False
    # Tested-negative acid-reducing study without a separate avoidance/staggering/reduction warning stays clinical tested-negative
    if _TESTED_NEGATIVE_RE.search(text):
        residual = _TESTED_NEGATIVE_RE.sub(" ", text)
        if not _GASTRIC_PH_POSITIVE_ACTION_RE.search(residual):
            return False
    return True

_HGVS_POS_RE = re.compile(r"^(c\.)(-?\d+)([A-Za-z>delinsdup_+-]+)$")


class FullTextMatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gene: str
    matched_gene: bool
    matched_tokens: list[str] = Field(default_factory=list)
    rejected_substring_traps: list[str] = Field(default_factory=list)
    verified: bool
    matched_excerpts: list[str] = Field(default_factory=list)


class StudyDesignAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claimed_text: str
    source_is_retrospective: bool
    source_is_single_center: bool
    source_is_multicenter: bool
    source_is_rct: bool
    claim_asserts_multicenter: bool
    claim_asserts_rct: bool
    claim_asserts_prospective: bool
    passed: bool
    mismatch_flags: list[str] = Field(default_factory=list)


class FdaDdiSeparationResult(BaseModel):
    """Strict separation between clinical human PK/tested-negative DDIs, victim vs perpetrator DDIs, gastric-pH interactions, and *in vitro* induction."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str
    clinical_pk_and_tested_negative_ddis: list[str] = Field(default_factory=list)
    clinical_human_ddis: list[str] = Field(default_factory=list)
    victim_ddis: list[str] = Field(default_factory=list)
    perpetrator_ddis: list[str] = Field(default_factory=list)
    tested_negative_substrates: list[str] = Field(default_factory=list)
    in_vitro_enzyme_induction: list[str] = Field(default_factory=list)
    in_vitro_enzymes_flagged: list[str] = Field(default_factory=list)
    transporters_flagged: list[str] = Field(default_factory=list)
    gastric_ph_acid_reducing_interactions: list[str] = Field(default_factory=list)
    has_gastric_ph_interaction: bool = False
    other_ddi_notes: list[str] = Field(default_factory=list)


class FaersTermResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferred_term: str
    a_drug_event: int = Field(ge=0)
    b_drug_other: int = Field(ge=0)
    c_other_event: int = Field(ge=0)
    d_other_other: int = Field(ge=0)
    prr: Optional[float] = None
    ror: Optional[float] = None
    ror_ci95_lower: Optional[float] = None
    ror_ci95_upper: Optional[float] = None
    p_value: float = Field(ge=0.0, le=1.0)
    bh_fdr: float = Field(ge=0.0, le=1.0)
    significant: bool
    signal_direction: Literal["elevated", "under_reported", "null"] = "null"
    is_indication_or_admin_confounder: bool = False
    plot_color: str


class ClinVarRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variation_id: str
    clinical_significance: str
    review_status: str
    review_stars: int = Field(ge=0, le=4)
    clingen_expert_panel: bool
    overrides_automated_warning: bool


class GnomadV4Record(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_id: str
    gnomad_dataset: str
    global_af: float = Field(ge=0.0, le=1.0)
    max_pop_af: float = Field(ge=0.0, le=1.0)
    max_pop_ancestry: str
    subpop_afs: dict[str, float] = Field(default_factory=dict)
    subpop_ans: dict[str, int] = Field(default_factory=dict)
    hom_count: int = Field(ge=0)
    is_rare_all_ancestry: bool  # max(subpop_af) < 1e-4 across well-powered populations (AN >= 2000)
    is_grch37_ref_minor_flag: bool  # global_af > 0.80
    is_retrocopy_psv_flag: bool     # global_af > 0.05 and hom_count == 0
    is_canonical_chip_locus: bool = False
    exempt_from_germline_af_dismissal: bool = False


class PeptideAlignmentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    peptide_name: str
    uniprot_accession: str
    printed_sequence: str
    expected_canonical_substring: Optional[str] = None
    exact_match: bool
    mismatch_positions: list[str] = Field(default_factory=list)
    recommended_qa_action: str


class GtexExpressionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gene_symbol: str
    v10_whole_blood_tpm: Optional[float] = None
    v10_lcl_tpm: Optional[float] = None
    v8_whole_blood_tpm: Optional[float] = None
    v8_lcl_tpm: Optional[float] = None
    normal_brain_max_tpm: Optional[float] = None
    recommended_assay_route: str
    calibrated_assay_route: str = "minigene_or_tissue_biopsy_required"
    lcl_rt_pcr_5tpm_eligible: bool = False


_XML_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "p", "div", "sec", "section", "title", "abstract", "abstracttext", "article-title",
        "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th", "li", "ul", "ol", "br",
        "fig", "caption", "table", "table-wrap", "label", "head", "body", "ref", "ref-list",
    }
)
_REAL_XML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s[^<>]*)?/?>")


def _iter_xml_text_preserve_inline(elem: ET.Element, parts: list[str]) -> None:
    tag = elem.tag.rsplit("}", 1)[-1].lower() if isinstance(elem.tag, str) else ""
    is_block = tag in _XML_BLOCK_TAGS
    if is_block:
        parts.append(" ")
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        _iter_xml_text_preserve_inline(child, parts)
        if child.tail:
            parts.append(child.tail)
    if is_block:
        parts.append(" ")


def _strip_xml_tags(xml_text: str) -> str:
    if not xml_text:
        return ""
    if "<" not in xml_text and "&" not in xml_text:
        return xml_text
    if "<" not in xml_text:
        return html.unescape(xml_text)
    try:
        root = ET.fromstring(xml_text)
        parts: list[str] = []
        _iter_xml_text_preserve_inline(root, parts)
        return " ".join("".join(parts).split()).strip()
    except ET.ParseError:
        stripped = _REAL_XML_TAG_RE.sub(" ", xml_text)
        return " ".join(html.unescape(stripped).split()).strip()


def strip_xml_tags(xml_text: str) -> str:
    """Public helper stripping XML markup into normalized plain text."""
    return _strip_xml_tags(xml_text)


_PREPRINT_SERVER_RE = re.compile(
    r"\b(?:biorxiv|medrxiv|research\s+square|ssrn|chemrxiv|preprints\.org|arxiv)\b",
    re.IGNORECASE,
)
_RETRACTED_TITLE_RE = re.compile(
    r"^\s*(?:\[\s*retracted\s*\]|retracted\s*(?:article|paper)?\s*:|retraction\s*(?:notice|of)?\s*:|withdrawn\s*:)",
    re.IGNORECASE,
)
_EOC_TITLE_RE = re.compile(
    r"^\s*(?:\[\s*expression\s+of\s+concern\s*\]|expression\s+of\s+concern\s*:)",
    re.IGNORECASE,
)


def parse_europe_pmc_results(payload: Mapping[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Parse Europe PMC REST search JSON payload into `(hit_count, normalized_articles)`."""
    try:
        hit_count = int(payload.get("hitCount") or 0)
    except (TypeError, ValueError):
        hit_count = 0
    raw_list = (payload.get("resultList") or {}).get("result") if isinstance(payload.get("resultList"), Mapping) else []
    articles: list[dict[str, Any]] = []
    for item in raw_list or []:
        if not isinstance(item, Mapping):
            continue
        pmid = str(item.get("pmid") or "").strip() or None
        pmcid = str(item.get("pmcid") or "").strip() or None
        doi = str(item.get("doi") or "").strip() or None
        title = _strip_xml_tags(str(item.get("title") or "")).strip()
        abstract = _strip_xml_tags(str(item.get("abstractText") or "")).strip()
        book_details = item.get("bookOrReportDetails")
        publisher = book_details.get("publisher") if isinstance(book_details, Mapping) else None
        journal = str(item.get("journalTitle") or publisher or "").strip()
        year_raw = str(item.get("pubYear") or "").strip()
        year: Optional[int] = int(year_raw) if year_raw.isdigit() else None
        author_str = str(item.get("authorString") or "").strip()
        authors = [a.strip() for a in author_str.rstrip(".").split(",") if a.strip()] if author_str else []
        is_oa = str(item.get("isOpenAccess") or "").strip().upper() == "Y"
        try:
            cited_by = int(item.get("citedByCount") or 0)
        except (TypeError, ValueError):
            cited_by = 0
        source_db = str(item.get("source") or "").strip()

        pub_types: list[str] = []
        pt_list_obj = item.get("pubTypeList")
        if isinstance(pt_list_obj, Mapping):
            raw_pts = pt_list_obj.get("pubType")
            if isinstance(raw_pts, list):
                pub_types.extend(str(p).strip() for p in raw_pts if str(p).strip())
            elif isinstance(raw_pts, str) and raw_pts.strip():
                pub_types.append(raw_pts.strip())
        elif isinstance(item.get("pubType"), str) and str(item.get("pubType")).strip():
            pub_types.append(str(item["pubType"]).strip())
        pt_low_blob = " | ".join(p.lower() for p in pub_types)

        is_retracted = (
            str(item.get("isRetracted") or "").strip().upper() in {"Y", "TRUE", "YES"}
            or any(
                tok in pt_low_blob
                for tok in ("retracted publication", "retraction of publication", "retraction notice", "retracted")
            )
            or bool(_RETRACTED_TITLE_RE.search(title))
        )
        has_eoc = (
            "expression of concern" in pt_low_blob
            or bool(_EOC_TITLE_RE.search(title))
        )
        is_preprint = (
            source_db.upper() == "PPR"
            or "preprint" in pt_low_blob
            or bool(_PREPRINT_SERVER_RE.search(journal))
        )

        articles.append(
            {
                "pmid": pmid,
                "pmcid": pmcid,
                "doi": doi,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "year": year,
                "authors": authors,
                "is_open_access": is_oa,
                "cited_by_count": cited_by,
                "source_db": source_db,
                "publication_types": pub_types,
                "is_retracted": is_retracted,
                "is_preprint": is_preprint,
                "has_expression_of_concern": has_eoc,
            }
        )
    return hit_count, articles


def expand_hgvs_aliases(hgvs_c: str, *, offset_range: int = 3) -> list[str]:
    """Expand historic +/-1..3 c.HGVS numbering offsets for literature sensitivity."""
    cleaned = hgvs_c.strip()
    aliases = [cleaned]
    m = _HGVS_POS_RE.match(cleaned)
    if not m:
        return aliases
    prefix, pos_str, suffix = m.groups()
    pos = int(pos_str)
    for delta in range(-offset_range, offset_range + 1):
        if delta == 0:
            continue
        shifted = pos + delta
        if shifted == 0:
            continue
        aliases.append(f"{prefix}{shifted}{suffix}")
    return aliases


def _exact_token_regex(token: str) -> re.Pattern[str]:
    # Require non-alphanumeric boundary around alphanumeric edges to reject traps like
    # "157C" matching inside "c.1570C>T" or "A157C2" or "rs157C".
    escaped = re.escape(token.strip())
    prefix = r"(?<![A-Za-z0-9_])" if token and token[0].isalnum() else ""
    suffix = r"(?![A-Za-z0-9_])" if token and token[-1].isalnum() else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def verify_fulltext_xml_exact_match(
    xml_text: str,
    gene: str,
    variant_or_drug_tokens: Sequence[str],
    *,
    aliases: Optional[Sequence[str]] = None,
) -> FullTextMatchResult:
    """Verify exact gene + variant/drug token boundaries inside Europe PMC `fullTextXML`.

    Prevents tokenization false hits such as `157C` matching `157C>T` inside unrelated numeric
    strings (`1570C`, `1157C`, `rs157C`) or matching without the target gene present.
    """
    plain = _strip_xml_tags(xml_text)
    gene_re = _exact_token_regex(gene)
    matched_gene = gene_re.search(plain) is not None

    search_tokens = list(dict.fromkeys([*variant_or_drug_tokens, *(aliases or [])]))
    matched_tokens: list[str] = []
    rejected_traps: list[str] = []
    excerpts: list[str] = []

    for tok in search_tokens:
        if not tok.strip():
            continue
        exact_re = _exact_token_regex(tok)
        m = exact_re.search(plain)
        if m is not None:
            matched_tokens.append(tok)
            lo = max(0, m.start() - 60)
            hi = min(len(plain), m.end() + 60)
            excerpts.append(" ".join(plain[lo:hi].split()))
        elif tok.lower() in plain.lower():
            rejected_traps.append(
                f"Substring-only trap rejected for token '{tok}' (not on exact token boundaries)"
            )

    verified = matched_gene and bool(matched_tokens)
    return FullTextMatchResult(
        gene=gene,
        matched_gene=matched_gene,
        matched_tokens=matched_tokens,
        rejected_substring_traps=rejected_traps,
        verified=verified,
        matched_excerpts=excerpts,
    )


_DESIGN_NEGATION_RE = re.compile(
    r"(?:\bno|\bnot|\bnever|\bneither|\bnor|\bnon[- ]|\bwithout|\bunlike|\brather\s+than|\binstead\s+of)\s+"
    r"(?:(?:a|an|the|any|strictly|truly|multi[- ]?center|multi[- ]?centre|single[- ]?center|single[- ]?centre|"
    r"prospective|retrospective|randomized|randomised|controlled|double[- ]blind|placebo[- ]controlled)\s+){0,3}$",
    re.IGNORECASE,
)


def _has_unnegated_design_match(text: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(text):
        clause_start = max(
            text.rfind(".", 0, match.start()),
            text.rfind(";", 0, match.start()),
            text.rfind(":", 0, match.start()),
            text.rfind("\n", 0, match.start()),
        )
        prefix = text[max(0, match.start() - 48, clause_start + 1) : match.start()]
        if not _DESIGN_NEGATION_RE.search(prefix):
            return True
    return False


def check_study_design_claim(
    claimed_design_text: str,
    source_text: str,
    *,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
    model_family: str = "gemini",
    model_slug: str = "deterministic-audit",
) -> StudyDesignAuditResult:
    """Deterministic PubMed/Europe PMC study-design checker (Trap #15 / T11).

    Rejects claims of `"multicenter"` or `"RCT"` / `"prospective"` when source text states
    `"retrospective"` and/or `"single-center"`.
    """
    plain_source = _strip_xml_tags(source_text)
    src_retro = _RETROSPECTIVE_RE.search(plain_source) is not None
    src_single = _SINGLE_CENTER_RE.search(plain_source) is not None
    src_multi = _MULTICENTER_RE.search(plain_source) is not None
    src_rct = _RCT_RE.search(plain_source) is not None

    claim_multi = _has_unnegated_design_match(claimed_design_text, _MULTICENTER_RE)
    claim_rct = _has_unnegated_design_match(claimed_design_text, _RCT_RE)
    claim_prosp = _has_unnegated_design_match(claimed_design_text, _PROSPECTIVE_RE)

    mismatches: list[str] = []
    if claim_multi and (src_single or not src_multi):
        if src_single:
            mismatches.append(
                "STUDY_DESIGN_MISMATCH: Claim asserts 'multicenter', but source text explicitly states 'single-center'."
            )
        else:
            mismatches.append(
                "STUDY_DESIGN_MISMATCH: Claim asserts 'multicenter' without multicenter support in source text."
            )

    if claim_rct and (src_retro or not src_rct):
        if src_retro:
            mismatches.append(
                "STUDY_DESIGN_MISMATCH: Claim asserts 'RCT'/'randomized', but source text states 'retrospective'."
            )
        else:
            mismatches.append(
                "STUDY_DESIGN_MISMATCH: Claim asserts 'RCT'/'randomized' without RCT support in source text."
            )

    if claim_prosp and src_retro and not (_PROSPECTIVE_RE.search(plain_source)):
        mismatches.append(
            "STUDY_DESIGN_MISMATCH: Claim asserts 'prospective', but source text states 'retrospective'."
        )

    passed = len(mismatches) == 0
    if not passed and mistake_ledger is not None:
        mistake_ledger.record(
            {
                "event_id": f"lit_{uuid.uuid4().hex[:12]}",
                "case_id": case_id,
                "stage": "STAGE3B_LITERATURE_AUDIT",
                "model_family": model_family,
                "model_slug": model_slug,
                "adapter": "deterministic_code",
                "turn": 1,
                "detector": "STAGE6A_PREFLIGHT",
                "taxonomy_code": "SOC_OVERCLAIM",
                "severity": "MAJOR",
                "rescued_by_harness": False,
                "verifier_reason": " | ".join(mismatches),
                "bad_output_excerpt": claimed_design_text[:1000],
            }
        )

    return StudyDesignAuditResult(
        claimed_text=claimed_design_text,
        source_is_retrospective=src_retro,
        source_is_single_center=src_single,
        source_is_multicenter=src_multi,
        source_is_rct=src_rct,
        claim_asserts_multicenter=claim_multi,
        claim_asserts_rct=claim_rct,
        claim_asserts_prospective=claim_prosp,
        passed=passed,
        mismatch_flags=mismatches,
    )


def _split_label_sentences(blocks: Sequence[str]) -> list[str]:
    sentences: list[str] = []
    for block in blocks:
        if not block:
            continue
        cleaned = " ".join(str(block).split())
        recs = split_sentences_with_utf8_offsets(cleaned, source_id="fda_label", provenance="BIO_API_GROUNDED")
        for rec in recs:
            if rec.text.strip():
                sentences.append(rec.text.strip())
    return sentences


def parse_fda_label_ddi(
    label_payload: Mapping[str, Any],
    *,
    drug_name: Optional[str] = None,
) -> FdaDdiSeparationResult:
    """Cleanly separate openFDA `clinical_pk_and_tested_negative_ddis` from `in_vitro_enzyme_induction`.

    Never conflates *in vitro* `CYP`/`UGT1A4` induction with clinical DDI (Trap in T11!).
    """
    results = label_payload.get("results")
    if isinstance(results, list) and results:
        record = results[0] if isinstance(results[0], Mapping) else label_payload
    else:
        record = label_payload

    resolved_drug = drug_name or ""
    if not resolved_drug:
        openfda = record.get("openfda") or {}
        if isinstance(openfda, Mapping):
            generic = openfda.get("generic_name") or openfda.get("brand_name") or []
            if isinstance(generic, list) and generic:
                resolved_drug = str(generic[0])
    resolved_drug = resolved_drug or "unknown_drug"

    raw_blocks: list[str] = []
    for field_name in (
        "drug_interactions",
        "clinical_pharmacology",
        "pharmacokinetics",
        "drug_interaction_studies",
    ):
        val = record.get(field_name)
        if isinstance(val, list):
            raw_blocks.extend(str(x) for x in val if x)
        elif isinstance(val, str) and val.strip():
            raw_blocks.append(val)

    clinical_ddis: list[str] = []
    victim_ddis: list[str] = []
    perpetrator_ddis: list[str] = []
    tested_neg_substrates: set[str] = set()
    in_vitro_list: list[str] = []
    in_vitro_enzymes: set[str] = set()
    transporters_flagged: set[str] = set()
    gastric_ph_list: list[str] = []
    seen_gastric_ph: set[str] = set()
    other_notes: list[str] = []

    known_substrates = (
        "omeprazole",
        "lamotrigine",
        "midazolam",
        "repaglinide",
        "fluconazole",
        "warfarin",
        "caffeine",
        "digoxin",
        "metformin",
        "bupropion",
        "efavirenz",
        "apixaban",
        "rivaroxaban",
        "phenytoin",
        "carbamazepine",
        "voriconazole",
        "posaconazole",
        "atorvastatin",
        "rosuvastatin",
        "ondansetron",
        "fentanyl",
    )
    enzyme_re = re.compile(
        r"\b(?:CYP[0-9][A-Z][0-9]+|UGT[0-9][A-Z][0-9]+|P-gp|ABCB1|BCRP|ABCG2|"
        r"OATP1B1|OATP1B3|OCT2|MATE1|MATE2-K)\b",
        re.IGNORECASE,
    )
    transporter_re = re.compile(
        r"\b(?:P-gp|ABCB1|BCRP|ABCG2|OATP1B1|OATP1B3|OCT2|MATE1|MATE2-K)\b",
        re.IGNORECASE,
    )
    drug_tok = re.escape(resolved_drug.strip()) if resolved_drug and resolved_drug != "unknown_drug" else ""
    perpetrator_substrates_alt = "|".join(re.escape(s) for s in known_substrates)

    def _canonical_enz_or_transporter(raw_tok: str) -> str:
        up = raw_tok.strip().upper()
        if up == "P-GP":
            return "P-gp"
        return up

    def _classify_clinical_ddi_direction(clause_text: str) -> None:
        """Split positive clinical human DDI sentences into victim vs perpetrator liabilities."""
        if _TESTED_NEGATIVE_RE.search(clause_text):
            return
        low = clause_text.lower()
        is_victim = False
        is_perpetrator = False

        # Heading / explicit directional framing
        if re.search(r"\beffects?\s+of\s+other\s+drugs\s+on\b", low):
            is_victim = True
        if drug_tok and re.search(rf"\beffects?\s+of\s+{drug_tok}\s+on\s+other\s+drugs\b", low):
            is_perpetrator = True

        # Victim cues: CYP/transporter inhibitors or inducers altering resolved_drug exposure/dosage
        if re.search(
            r"\b(?:strong|moderate|weak|potent)?\s*(?:cyp[0-9a-z]+|ugt[0-9a-z]+|p-gp|abcb1|bcrp|abcg2|oatp[0-9a-z]*)\s+"
            r"(?:inhibitors?|inducers?)\b",
            low,
        ):
            is_victim = True
        if drug_tok and re.search(
            rf"\b(?:increas\w*|decreas\w*|reduc\w*|elevat\w*|alter\w*|lower\w*)\s+(?:the\s+)?"
            rf"(?:plasma\s+)?(?:concentrations?|exposure|auc|cmax)\s+of\s+{drug_tok}\b|"
            rf"\b{drug_tok}\s+(?:auc|cmax|exposure|plasma\s+concentrations?)\s+(?:was\s+|were\s+|is\s+|may\s+be\s+)?"
            rf"(?:increas\w*|decreas\w*|reduc\w*|elevat\w*|lower\w*)|"
            rf"\b(?:reduce|increase|modify|adjust)\s+(?:the\s+)?{drug_tok}\s+dos(?:e|age)\b",
            low,
        ):
            is_victim = True

        # Perpetrator cues: resolved_drug inhibiting/inducing enzymes/transporters or altering substrate exposure
        if re.search(
            rf"\b(?:inhibits?|induces?|is\s+an?\s+(?:inhibitor|inducer)\s+of)\s+"
            r"(?:cyp[0-9a-z]+|ugt[0-9a-z]+|p-gp|abcb1|bcrp|abcg2|oatp1b1|oatp1b3|oct2|mate1|mate2-k)\b",
            low,
        ) and not re.search(r"\b(?:cyp[0-9a-z]+|p-gp)\s+(?:inhibitors?|inducers?)\s+(?:such\s+as|e\.g\.)", low):
            is_perpetrator = True
        if re.search(
            rf"\b(?:increas\w*|decreas\w*|reduc\w*|elevat\w*|alter\w*|lower\w*)\s+"
            rf"(?:[^.;]{{0,50}}\b)?(?:concentrations?|exposure|auc|cmax)\s+of\s+"
            rf"(?:concomitant\s+|co-?administered\s+|sensitive\s+)?"
            rf"(?:(?:cyp[0-9a-z]+|ugt[0-9a-z]+|p-gp|abcb1|bcrp|abcg2|oatp1b1|oatp1b3|oct2|mate1|mate2-k)\s+substrates?|{perpetrator_substrates_alt})\b|"
            rf"\b(?:{perpetrator_substrates_alt}|sensitive\s+(?:cyp[0-9a-z]+|p-gp|bcrp|oatp[0-9a-z]*)\s+substrates?)\b"
            rf"[^.;]{{0,55}}\b(?:auc|cmax|exposure|concentrations?)\s+(?:was\s+|were\s+|is\s+)?"
            rf"(?:increas\w*|decreas\w*|reduc\w*|elevat\w*|lower\w*)|"
            r"\bavoid\s+concomitant\s+use[^.;]{0,60}\bsensitive\s+(?:cyp[0-9a-z]+|p-gp|bcrp|oatp[0-9a-z]*|oct2|mate[0-9a-z-]*)\s+substrates?\b",
            low,
        ):
            is_perpetrator = True

        if is_victim and clause_text not in victim_ddis:
            victim_ddis.append(clause_text)
        if is_perpetrator and clause_text not in perpetrator_ddis:
            perpetrator_ddis.append(clause_text)

    clause_split_re = re.compile(
        r"\s*(?:;|\b(?:but|however|whereas|although|while)\b)\s*",
        re.IGNORECASE,
    )

    def _add_gastric_ph(text: str) -> None:
        key = " ".join(text.split()).strip().lower()
        if key and key not in seen_gastric_ph:
            seen_gastric_ph.add(key)
            gastric_ph_list.append(text)

    for sent in _split_label_sentences(raw_blocks):
        for tm in transporter_re.findall(sent):
            transporters_flagged.add(_canonical_enz_or_transporter(tm))
        is_in_vitro = _IN_VITRO_CUE_RE.search(sent) is not None
        is_enzyme = _ENZYME_INDUCTION_RE.search(sent) is not None
        is_clinical = _CLINICAL_PK_CUE_RE.search(sent) is not None
        is_tested_neg = _TESTED_NEGATIVE_RE.search(sent) is not None
        is_gastric_ph = _is_gastric_ph_clause(sent)

        # Mixed sentences containing in vitro enzyme data, clinical PK outcomes, or gastric-pH
        # interactions must be classified per clause so no category is silently dropped or conflated.
        needs_clause_split = (
            (is_in_vitro and (is_clinical or is_tested_neg or is_gastric_ph))
            or (is_gastric_ph and (is_enzyme or is_tested_neg))
        )
        if needs_clause_split:
            clauses = [c.strip() for c in clause_split_re.split(sent) if c.strip()]
            if len(clauses) > 1:
                matched_any = False
                for clause in clauses:
                    c_iv = _IN_VITRO_CUE_RE.search(clause) is not None
                    c_enz = _ENZYME_INDUCTION_RE.search(clause) is not None
                    c_clin = _CLINICAL_PK_CUE_RE.search(clause) is not None
                    c_neg = _TESTED_NEGATIVE_RE.search(clause) is not None
                    c_gph_pos = _is_positive_gastric_ph_interaction(clause)
                    if c_gph_pos and not (c_iv and c_enz):
                        _add_gastric_ph(clause)
                        matched_any = True
                    elif c_iv and (c_enz or not c_clin):
                        in_vitro_list.append(clause)
                        for em in enzyme_re.findall(clause):
                            in_vitro_enzymes.add(_canonical_enz_or_transporter(em))
                        matched_any = True
                    elif c_clin or c_neg:
                        clinical_ddis.append(clause)
                        if c_neg:
                            c_low = clause.lower()
                            for sub in known_substrates:
                                if sub in c_low:
                                    tested_neg_substrates.add(sub)
                        else:
                            _classify_clinical_ddi_direction(clause)
                        matched_any = True
                    elif c_enz:
                        other_notes.append(clause)
                        _classify_clinical_ddi_direction(clause)
                        matched_any = True
                if matched_any:
                    continue

        if _is_positive_gastric_ph_interaction(sent) and not (is_in_vitro and is_enzyme):
            _add_gastric_ph(sent)
        elif is_in_vitro and (is_enzyme or not is_clinical):
            in_vitro_list.append(sent)
            for em in enzyme_re.findall(sent):
                in_vitro_enzymes.add(_canonical_enz_or_transporter(em))
        elif is_clinical or is_tested_neg:
            clinical_ddis.append(sent)
            if is_tested_neg:
                s_low = sent.lower()
                for sub in known_substrates:
                    if sub in s_low:
                        tested_neg_substrates.add(sub)
            else:
                _classify_clinical_ddi_direction(sent)
        elif is_enzyme:
            other_notes.append(sent)
            _classify_clinical_ddi_direction(sent)

    # Also scan Section 2 (dosage_and_administration) strictly for positive gastric-pH / antacid staggering guidance
    dosage_blocks: list[str] = []
    dosage_val = record.get("dosage_and_administration")
    if isinstance(dosage_val, list):
        dosage_blocks.extend(str(x) for x in dosage_val if x)
    elif isinstance(dosage_val, str) and dosage_val.strip():
        dosage_blocks.append(dosage_val)
    for sent in _split_label_sentences(dosage_blocks):
        if _is_positive_gastric_ph_interaction(sent):
            _add_gastric_ph(sent)

    return FdaDdiSeparationResult(
        drug_name=resolved_drug,
        clinical_pk_and_tested_negative_ddis=clinical_ddis,
        clinical_human_ddis=list(clinical_ddis),
        victim_ddis=victim_ddis,
        perpetrator_ddis=perpetrator_ddis,
        tested_negative_substrates=sorted(tested_neg_substrates),
        in_vitro_enzyme_induction=in_vitro_list,
        in_vitro_enzymes_flagged=sorted(in_vitro_enzymes),
        transporters_flagged=sorted(transporters_flagged),
        gastric_ph_acid_reducing_interactions=gastric_ph_list,
        has_gastric_ph_interaction=bool(gastric_ph_list),
        other_ddi_notes=other_notes,
    )


def audit_ddi_claim_for_in_vitro_conflation(
    claim_text: str,
    fda_ddi: FdaDdiSeparationResult,
    *,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
    model_family: str = "gemini",
    model_slug: str = "deterministic-audit",
) -> tuple[bool, list[str]]:
    """Detect when a clinical claim improperly upgrades *in vitro* enzyme induction into a clinical DDI."""
    violations: list[str] = []
    c_low = claim_text.lower()

    negation_prefix_re = re.compile(
        r"(?:\bno|\bnot|\bwithout|\bneither|\bnor|\bnone|\bfailed\s+to|\bdoes\s+not|\bdid\s+not|"
        r"\bdo\s+not|\bhas\s+not|\bhave\s+not|\bwere\s+not|\bwas\s+not|\babsence\s+of|\black\s+of)\s+"
        r"(?:(?:show(?:ed|n|s)?|demonstrate(?:d|s)?|indicate(?:d|s)?|cause(?:d|s)?|result\s+in|evidence\s+of|any)\s+){0,2}$"
    )

    def _has_unnegated_match(text: str, pattern: re.Pattern[str]) -> bool:
        for match in pattern.finditer(text):
            clause_start = max(
                text.rfind(".", 0, match.start()),
                text.rfind(";", 0, match.start()),
                text.rfind(":", 0, match.start()),
                text.rfind("\n", 0, match.start()),
            )
            prefix_start = max(0, match.start() - 50, clause_start + 1)
            prefix = text[prefix_start : match.start()]
            if not negation_prefix_re.search(prefix):
                return True
        return False

    clinical_ddi_re = re.compile(
        r"\b(?:clinically\s+(?:significant|proven|confirmed)\s+(?:ddi|interaction|induction)|"
        r"contraindicated\s+due\s+to\s+(?:cyp|ugt)|"
        r"causes\s+clinical\s+(?:cyp|ugt)[0-9a-z]*\s+induction|"
        r"reduces\s+(?:clinical\s+)?(?:levels|exposure)\s+of)\b"
    )
    substrate_ddi_re = re.compile(
        r"\b(?:clinically\s+significant\s+interaction|reduces|depletes|contraindicated|avoid\s+co-?admin)\b"
    )
    clauses = [
        c.strip()
        for c in re.split(r"[.;:\n]|,\s*(?:but|however|while|whereas|although|and)\s+", c_low)
        if c.strip()
    ]

    # 1. Catch upgrading an in-vitro-only enzyme (e.g., UGT1A4 / CYP2B6 / CYP2C19) into clinical DDI
    for enzyme in fda_ddi.in_vitro_enzymes_flagged:
        enz_low = enzyme.lower()
        for clause in clauses:
            if enz_low in clause and _has_unnegated_match(clause, clinical_ddi_re) and "in vitro" not in clause:
                violations.append(
                    f"IN_VITRO_AS_CLINICAL: Claim elevates {fda_ddi.drug_name} in vitro {enzyme} induction "
                    f"into a clinical DDI without labeling it strictly in vitro."
                )
                break

    # 2. Catch claiming a clinical DDI against an explicitly tested-negative substrate (e.g., omeprazole, lamotrigine)
    for substrate in fda_ddi.tested_negative_substrates:
        for clause in clauses:
            if substrate in clause and _has_unnegated_match(clause, substrate_ddi_re):
                violations.append(
                    f"IN_VITRO_AS_CLINICAL: Claim asserts clinical DDI with '{substrate}', contradicting "
                    f"openFDA clinical PK tested-negative interaction for {fda_ddi.drug_name}."
                )
                break

    if violations and mistake_ledger is not None:
        mistake_ledger.record(
            {
                "event_id": f"fda_{uuid.uuid4().hex[:12]}",
                "case_id": case_id,
                "stage": "STAGE3B_OPENFDA_DDI",
                "model_family": model_family,
                "model_slug": model_slug,
                "adapter": "deterministic_code",
                "turn": 1,
                "detector": "STAGE5A_PHARMACOLOGY",
                "taxonomy_code": "IN_VITRO_AS_CLINICAL",
                "severity": "CRITICAL",
                "rescued_by_harness": False,
                "verifier_reason": " | ".join(violations),
                "bad_output_excerpt": claim_text[:1000],
            }
        )

    return len(violations) == 0, violations


def compute_faers_bh_fdr(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> list[float]:
    """Compute Benjamini–Hochberg FDR (`q`-values) across 100% of audited FAERS terms (never pruning)."""
    if not p_values:
        return []
    for p in p_values:
        if math.isnan(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"FAERS p-value out of [0, 1] bounds: {p}")
    _, q_values, _, _ = multipletests(list(p_values), alpha=alpha, method="fdr_bh")
    return [float(min(1.0, max(0.0, q))) for q in q_values]


_FAERS_INDICATION_OR_ADMIN_PT_RE = re.compile(
    r"^(?:disease\s+progression|malignant\s+neoplasm\s+progression|neoplasm\s+progression|"
    r"cancer\s+progression|tumou?r\s+progression|death|off\s+label\s+use|"
    r"product\s+use\s+in\s+unapproved\s+indication|product\s+use\s+issue|drug\s+ineffective|"
    r"therapy\s+non-responder|intentional\s+product\s+use\s+issue)$",
    re.IGNORECASE,
)


def is_faers_indication_or_admin_pt(preferred_term: str) -> bool:
    """Return True when a FAERS MedDRA PT represents underlying cancer progression, death, or administrative off-label coding."""
    return bool(_FAERS_INDICATION_OR_ADMIN_PT_RE.match(" ".join((preferred_term or "").split()).strip()))


def audit_faers_panel(
    contingency_rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    min_cases: int = 3,
) -> list[FaersTermResult]:
    """Audit 100% of FAERS MedDRA PTs with one-sided enrichment Fisher exact + BH-FDR, retaining ALL `q >= 0.05` rows.

    Requires positive disproportionality (`a >= min_cases`, `PRR > 1.0`, and `ROR 95% CI lower > 1.0`)
    before marking `significant = True` so under-reported terms (`PRR < 1.0`) are never misclassified
    as positive adverse-event signals.
    """
    if not contingency_rows:
        return []

    parsed: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for row in contingency_rows:
        pt = str(row.get("preferred_term") or row.get("pt") or row.get("term") or "").strip()
        if not pt:
            raise ValueError(f"FAERS row missing preferred_term: {row}")
        a = int(row.get("a_drug_event", row.get("a", 0)))
        b = int(row.get("b_drug_other", row.get("b", 0)))
        c = int(row.get("c_other_event", row.get("c", 0)))
        d = int(row.get("d_other_other", row.get("d", 0)))
        if min(a, b, c, d) < 0:
            raise ValueError(f"FAERS 2x2 counts must be non-negative for '{pt}'")

        denom_drug = a + b
        denom_other = c + d
        prr: Optional[float] = None
        if denom_drug > 0 and denom_other > 0 and c > 0:
            prr = round((a / denom_drug) / (c / denom_other), 4)
        ror: Optional[float] = None
        ror_lo: Optional[float] = None
        ror_hi: Optional[float] = None
        if b > 0 and c > 0:
            raw_ror = (a * d) / (b * c)
            ror = round(raw_ror, 4)
            if a > 0 and d > 0:
                ln_ror = math.log(raw_ror)
                se = math.sqrt((1.0 / a) + (1.0 / b) + (1.0 / c) + (1.0 / d))
                ror_lo = round(math.exp(ln_ror - 1.959963984540054 * se), 4)
                ror_hi = round(math.exp(ln_ror + 1.959963984540054 * se), 4)

        if row.get("p_value") is not None:
            pval = float(row["p_value"])
        else:
            # One-sided positive enrichment test (H1: OR > 1) prevents under-reported events (PRR < 1)
            # from receiving small p/q values and false-positive red signal flags.
            _, pval_raw = fisher_exact([[a, b], [c, d]], alternative="greater")
            pval = float(pval_raw)

        _, pval_less = fisher_exact([[a, b], [c, d]], alternative="less")

        raw_pvals.append(pval)
        parsed.append(
            {
                "preferred_term": pt,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "prr": prr,
                "ror": ror,
                "ror_lo": ror_lo,
                "ror_hi": ror_hi,
                "p_value": pval,
                "p_less": float(pval_less),
                "is_confounder": is_faers_indication_or_admin_pt(pt),
            }
        )

    q_values = compute_faers_bh_fdr(raw_pvals, alpha=alpha)

    results: list[FaersTermResult] = []
    for item, q_val in zip(parsed, q_values):
        prr_v = item["prr"]
        ror_lo_v = item["ror_lo"]
        a_v = item["a"]
        c_v = item["c"]
        positive_enrichment = (
            a_v >= max(1, int(min_cases))
            and ((prr_v is not None and prr_v > 1.0) or (c_v == 0 and a_v >= max(1, int(min_cases))))
            and (ror_lo_v is None or ror_lo_v > 1.0)
        )
        sig = (q_val < alpha) and positive_enrichment
        if positive_enrichment and q_val < alpha:
            direction: Literal["elevated", "under_reported", "null"] = "elevated"
        elif prr_v is not None and prr_v < 1.0 and item["p_less"] < alpha:
            direction = "under_reported"
        else:
            direction = "null"
        results.append(
            FaersTermResult(
                preferred_term=item["preferred_term"],
                a_drug_event=a_v,
                b_drug_other=item["b"],
                c_other_event=c_v,
                d_other_other=item["d"],
                prr=prr_v,
                ror=item["ror"],
                ror_ci95_lower=ror_lo_v,
                ror_ci95_upper=item["ror_hi"],
                p_value=item["p_value"],
                bh_fdr=q_val,
                significant=sig,
                signal_direction=direction,
                is_indication_or_admin_confounder=item["is_confounder"],
                plot_color=FAERS_SIGNIFICANT_COLOR if sig else FAERS_NON_SIGNIFICANT_COLOR,
            )
        )
    return results


def align_vaccine_peptide_against_uniprot(
    peptide_name: str,
    printed_sequence: str,
    canonical_protein_sequence: str,
    *,
    uniprot_accession: str = "unknown",
    expected_mutation: Optional[tuple[int, str, str]] = None,
) -> PeptideAlignmentResult:
    """Align a printed personalized vaccine peptide against canonical UniProt sequence.

    Catches printed peptide typos (e.g. personalized peptide #1 ... #N with a missing residue
    or adjacent residue transposition) and frames the finding strictly as a GMP Certificate of
    Analysis (`GMP CoA`) QA check.
    `expected_mutation` is optional `(pos_1based, ref_aa, alt_aa)` to apply somatic substitution
    onto canonical UniProt before alignment (e.g. `(132, "R", "C")` for `IDH1 p.R132C`).
    """
    seq_printed = re.sub(r"\s+", "", printed_sequence).upper()
    ref_prot = re.sub(r"\s+", "", canonical_protein_sequence).upper()
    if not seq_printed or not ref_prot:
        raise ValueError("Both printed_sequence and canonical_protein_sequence must be non-empty")

    target_prot = ref_prot
    if expected_mutation is not None:
        pos_1b, ref_aa, alt_aa = expected_mutation
        idx = pos_1b - 1
        if 0 <= idx < len(target_prot) and target_prot[idx] == ref_aa.upper():
            target_prot = target_prot[:idx] + alt_aa.upper() + target_prot[idx + 1 :]

    if seq_printed in target_prot:
        return PeptideAlignmentResult(
            peptide_name=peptide_name,
            uniprot_accession=uniprot_accession,
            printed_sequence=seq_printed,
            expected_canonical_substring=seq_printed,
            exact_match=True,
            mismatch_positions=[],
            recommended_qa_action="Sequence matches canonical UniProt reference; no printed discrepancy.",
        )

    # Locate best local window (checking exact-length windows and +/-1 indel windows)
    best_score = -1
    best_sub = ""
    best_offset = 0
    best_notes: list[str] = []

    plen = len(seq_printed)
    # 1. Substitution scan (equal length)
    for start in range(0, max(1, len(target_prot) - plen + 1)):
        window = target_prot[start : start + plen]
        if len(window) != plen:
            continue
        matches = sum(1 for a, b in zip(seq_printed, window) if a == b)
        if matches > best_score:
            best_score = matches
            best_sub = window
            best_offset = start + 1
            best_notes = [
                f"pos_{i + 1}: printed '{a}' vs canonical '{b}'"
                for i, (a, b) in enumerate(zip(seq_printed, window))
                if a != b
            ]

    # 2. Single-character deletion scan (printed missing 1 AA, e.g. IDH1 #11 missing 'I')
    for start in range(0, max(1, len(target_prot) - (plen + 1) + 1)):
        window = target_prot[start : start + plen + 1]
        if len(window) != plen + 1:
            continue
        for skip_idx in range(len(window)):
            candidate = window[:skip_idx] + window[skip_idx + 1 :]
            matches = sum(1 for a, b in zip(seq_printed, candidate) if a == b)
            if matches == plen and (matches + 0.5) > best_score:
                best_score = matches + 0.5  # prefer clean 1-AA deletion over multiple substitutions
                best_sub = window
                best_offset = start + 1
                best_notes = [
                    f"missing_residue_at_window_pos_{skip_idx + 1}: canonical '{window[skip_idx]}' omitted in printed sequence"
                ]

    # 2b. Single-character insertion scan (printed has 1 extra AA)
    if plen >= 2 and len(target_prot) >= plen - 1:
        for start in range(0, len(target_prot) - (plen - 1) + 1):
            window = target_prot[start : start + plen - 1]
            for skip_idx in range(plen):
                candidate = seq_printed[:skip_idx] + seq_printed[skip_idx + 1 :]
                matches = sum(1 for a, b in zip(candidate, window) if a == b)
                if matches == plen - 1 and (matches - 0.5) > best_score:
                    best_score = matches - 0.5  # beats shifted >=2 substitutions, loses to clean 1-AA substitution
                    best_sub = window
                    best_offset = start + 1
                    best_notes = [
                        f"extra_residue_at_printed_pos_{skip_idx + 1}: printed '{seq_printed[skip_idx]}' inserted relative to canonical"
                    ]

    # 3. Adjacent transposition scan (e.g. QDQI vs DQDI in #18)
    if best_sub and len(best_sub) == plen:
        transpositions: list[str] = []
        transposed_positions: set[str] = set()
        i = 0
        while i < plen - 1:
            if (
                seq_printed[i] != best_sub[i]
                and seq_printed[i] == best_sub[i + 1]
                and seq_printed[i + 1] == best_sub[i]
            ):
                transpositions.append(
                    f"transposition_at_pos_{i + 1}_{i + 2}: printed '{seq_printed[i:i+2]}' vs canonical '{best_sub[i:i+2]}'"
                )
                transposed_positions.add(f"pos_{i + 1}:")
                transposed_positions.add(f"pos_{i + 2}:")
                i += 2
            else:
                i += 1
        if transpositions:
            best_notes = transpositions + [
                n
                for n in best_notes
                if not n.startswith("transposition_")
                and not any(n.startswith(prefix) for prefix in transposed_positions)
            ]

    return PeptideAlignmentResult(
        peptide_name=peptide_name,
        uniprot_accession=uniprot_accession,
        printed_sequence=seq_printed,
        expected_canonical_substring=best_sub or None,
        exact_match=False,
        mismatch_positions=best_notes or [f"No exact match against UniProt {uniprot_accession} (offset~{best_offset})"],
        recommended_qa_action=(
            f"Verify manufactured lot sequence for '{peptide_name}' against the vendor GMP Certificate "
            f"of Analysis (GMP CoA) and mass-spectrometry release record (printed report typo vs synthesized peptide)."
        ),
    )


def _normalize_pmids(pmids: Sequence[str] | str) -> list[str]:
    if isinstance(pmids, str):
        raw_items = re.split(r"[\s,;]+", pmids.strip())
    else:
        raw_items = [str(x).strip() for x in pmids]
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        digits = re.sub(r"^PMID:\s*", "", item, flags=re.IGNORECASE).strip()
        if digits and digits not in seen:
            seen.add(digits)
            cleaned.append(digits)
    return cleaned


def parse_pubmed_efetch_xml(xml_text: str) -> list[dict[str, Any]]:
    """Deterministically parse PubMed `efetch.fcgi` XML into structured article records."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    articles: list[dict[str, Any]] = []
    for article_el in root.findall(".//PubmedArticle"):
        pmid_el = article_el.find(".//MedlineCitation/PMID")
        pmid = (pmid_el.text or "").strip() if pmid_el is not None else ""

        title_el = article_el.find(".//Article/ArticleTitle")
        title = (
            " ".join("".join(title_el.itertext()).split()).strip()
            if title_el is not None
            else ""
        )

        abstract_parts: list[str] = []
        for abs_el in article_el.findall(".//Article/Abstract/AbstractText"):
            body = " ".join("".join(abs_el.itertext()).split()).strip()
            if not body:
                continue
            label = (abs_el.attrib.get("Label") or "").strip()
            if label and not body.lower().startswith(label.lower()):
                abstract_parts.append(f"{label}: {body}")
            else:
                abstract_parts.append(body)
        abstract = " ".join(abstract_parts)

        authors: list[str] = []
        for author_el in article_el.findall(".//Article/AuthorList/Author"):
            collective = author_el.findtext("CollectiveName")
            if collective and collective.strip():
                authors.append(collective.strip())
                continue
            last = (author_el.findtext("LastName") or "").strip()
            initials = (author_el.findtext("Initials") or "").strip()
            fore = (author_el.findtext("ForeName") or "").strip()
            if last:
                authors.append(f"{last} {initials}".strip() if initials else f"{last} {fore}".strip())

        journal = (
            (article_el.findtext(".//Article/Journal/ISOAbbreviation") or "").strip()
            or (article_el.findtext(".//Article/Journal/Title") or "").strip()
        )
        year_raw = (
            (article_el.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or "").strip()
            or (article_el.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate") or "").strip()
            or (article_el.findtext(".//Article/ArticleDate/Year") or "").strip()
        )
        year_match = re.search(r"\b(19|20)\d{2}\b", year_raw)
        year: Optional[int] = int(year_match.group(0)) if year_match else None

        doi: Optional[str] = None
        pmcid: Optional[str] = None
        for aid_el in article_el.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (aid_el.attrib.get("IdType") or "").strip().lower()
            val = (aid_el.text or "").strip()
            if id_type == "doi" and val and doi is None:
                doi = val
            elif id_type == "pmc" and val and pmcid is None:
                pmcid = val

        pub_types = [
            " ".join("".join(pt.itertext()).split()).strip()
            for pt in article_el.findall(".//Article/PublicationTypeList/PublicationType")
            if "".join(pt.itertext()).strip()
        ]
        ref_types = [
            (cc.attrib.get("RefType") or "").strip().lower()
            for cc in article_el.findall(".//MedlineCitation/CommentsCorrectionsList/CommentsCorrections")
            if (cc.attrib.get("RefType") or "").strip()
        ]
        pt_low_set = {pt.lower() for pt in pub_types}
        is_retracted = (
            any(
                tok in pt_low_set
                for tok in ("retracted publication", "retraction of publication", "retraction notice")
            )
            or any(rt in {"retractionin", "retractionof"} for rt in ref_types)
            or bool(_RETRACTED_TITLE_RE.search(title))
        )
        has_eoc = (
            any("expression of concern" in pt for pt in pt_low_set)
            or any(rt in {"expressionofconcernin", "expressionofconcernfor"} for rt in ref_types)
            or bool(_EOC_TITLE_RE.search(title))
        )
        is_preprint = (
            any("preprint" in pt for pt in pt_low_set)
            or bool(_PREPRINT_SERVER_RE.search(journal))
        )

        articles.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "journal": journal,
                "year": year,
                "doi": doi,
                "pmcid": pmcid,
                "publication_types": pub_types,
                "is_retracted": is_retracted,
                "is_preprint": is_preprint,
                "has_expression_of_concern": has_eoc,
            }
        )
    return articles


class PubMedEuropePmcClient:
    """Cached read-only PubMed & Europe PMC client with `fullTextXML` exact verification."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def search_pubmed(
        self,
        query: str,
        retmax: int = 10,
        *,
        sort: str = "relevance",
    ) -> dict[str, Any]:
        """Search NCBI PubMed via `esearch.fcgi` (auto-authenticated with `NCBI_API_KEY`)."""
        clean_query = query.strip()
        payload = self.bio_client.get_json(
            PUBMED_ESEARCH_URL,
            params={
                "db": "pubmed",
                "term": clean_query,
                "retmax": max(1, int(retmax)),
                "retmode": "json",
                "sort": sort,
            },
        )
        esearch = payload.get("esearchresult") if isinstance(payload, Mapping) else {}
        pmids = [str(pid).strip() for pid in ((esearch or {}).get("idlist") or []) if str(pid).strip()]
        try:
            count = int((esearch or {}).get("count") or len(pmids))
        except (TypeError, ValueError):
            count = len(pmids)
        return {
            "query": clean_query,
            "count": count,
            "pmids": pmids,
            "raw": payload,
        }

    def fetch_pubmed_abstracts(self, pmids: Sequence[str] | str) -> list[dict[str, Any]]:
        """Fetch and parse PubMed XML abstracts via `efetch.fcgi` (auto-authenticated with `NCBI_API_KEY`)."""
        clean_ids = _normalize_pmids(pmids)
        if not clean_ids:
            return []
        resp = self.bio_client.get(
            PUBMED_EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(clean_ids), "retmode": "xml"},
        )
        return parse_pubmed_efetch_xml(resp.text)

    def fetch_pubmed_summary(self, pmid: str) -> dict[str, Any]:
        clean_pmid = re.sub(r"^PMID:\s*", "", str(pmid).strip(), flags=re.IGNORECASE)
        return self.bio_client.get_json(
            PUBMED_ESUMMARY_URL,
            params={"db": "pubmed", "id": clean_pmid, "retmode": "json"},
        )

    def search_europe_pmc(self, query: str, *, page_size: int = 10) -> dict[str, Any]:
        return self.bio_client.get_json(
            EUROPE_PMC_SEARCH_URL,
            params={"query": query, "format": "json", "resultType": "core", "pageSize": page_size},
        )

    def fetch_fulltext_xml(self, pmcid: str) -> str:
        clean_id = pmcid.strip().upper()
        if clean_id.isdigit():
            clean_id = f"PMC{clean_id}"
        if not re.fullmatch(r"PMC\d+", clean_id):
            raise ValueError(f"Invalid PMCID identifier: {pmcid!r}")
        url = EUROPE_PMC_FULLTEXT_URL.format(pmcid=clean_id)
        return self.bio_client.get(url).text

    def verify_pmcid_exact(
        self,
        pmcid: str,
        gene: str,
        variant_or_drug_tokens: Sequence[str],
        *,
        aliases: Optional[Sequence[str]] = None,
    ) -> FullTextMatchResult:
        xml_text = self.fetch_fulltext_xml(pmcid)
        return verify_fulltext_xml_exact_match(
            xml_text,
            gene=gene,
            variant_or_drug_tokens=variant_or_drug_tokens,
            aliases=aliases,
        )


class OpenFdaClient:
    """Cached read-only openFDA Drug Label & FAERS client (auto-authenticated with `FDA_API_KEY`)."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    @staticmethod
    def _escape_lucene(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def fetch_drug_label(self, drug_name: str) -> dict[str, Any]:
        escaped = self._escape_lucene(drug_name.strip().lower())
        return self.bio_client.get_json(
            OPENFDA_LABEL_URL,
            params={"search": f'openfda.generic_name:"{escaped}"', "limit": 1},
        )

    def fetch_openfda_label(self, drug_name: str, *, limit: int = 1) -> dict[str, Any]:
        """Fetch structured openFDA drug label (preferring HUMAN PRESCRIPTION DRUG, generic fallback to brand) with DDI separation."""
        clean = drug_name.strip()
        escaped = self._escape_lucene(clean.lower())
        eff_limit = max(1, int(limit))
        payload: Optional[Mapping[str, Any]] = None

        # Prefer HUMAN PRESCRIPTION DRUG SPLs first; fall back cleanly on offline fixture cache miss or 404
        rx_generic_q = f'openfda.generic_name:"{escaped}" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
        try:
            payload = self.bio_client.get_json(
                OPENFDA_LABEL_URL,
                params={"search": rx_generic_q, "limit": eff_limit},
            )
        except OfflineCacheMissError:
            payload = None
        except BioApiError as exc:
            if "HTTP 404" not in str(exc):
                raise
            payload = None

        if payload is None:
            try:
                payload = self.bio_client.get_json(
                    OPENFDA_LABEL_URL,
                    params={"search": f'openfda.generic_name:"{escaped}"', "limit": eff_limit},
                )
            except BioApiError as exc:
                if isinstance(exc, OfflineCacheMissError) or "HTTP 404" not in str(exc):
                    raise
                rx_brand_q = f'openfda.brand_name:"{escaped}" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
                try:
                    payload = self.bio_client.get_json(
                        OPENFDA_LABEL_URL,
                        params={"search": rx_brand_q, "limit": eff_limit},
                    )
                except (OfflineCacheMissError, BioApiError) as brand_exc:
                    if not isinstance(brand_exc, OfflineCacheMissError) and "HTTP 404" not in str(brand_exc):
                        raise
                    payload = self.bio_client.get_json(
                        OPENFDA_LABEL_URL,
                        params={"search": f'openfda.brand_name:"{escaped}"', "limit": eff_limit},
                    )

        results = payload.get("results") if isinstance(payload, Mapping) else []
        valid_results = [r for r in (results or []) if isinstance(r, Mapping)]
        first: Mapping[str, Any] = {}
        if valid_results:
            first = next(
                (
                    r
                    for r in valid_results
                    if any(
                        "HUMAN PRESCRIPTION DRUG" in str(pt).upper()
                        for pt in ((r.get("openfda") or {}).get("product_type") or [])
                    )
                ),
                valid_results[0],
            )
        openfda = first.get("openfda") if isinstance(first.get("openfda"), Mapping) else {}
        selected_payload = {"results": [first]} if first else payload
        ddi = parse_fda_label_ddi(selected_payload, drug_name=clean)

        def _as_list(key: str) -> list[str]:
            val = first.get(key)
            if isinstance(val, list):
                return [str(x) for x in val if x]
            if isinstance(val, str) and val.strip():
                return [val]
            return []

        return {
            "drug_name": clean,
            "generic_names": list((openfda or {}).get("generic_name") or []),
            "brand_names": list((openfda or {}).get("brand_name") or []),
            "product_types": list((openfda or {}).get("product_type") or []),
            "boxed_warning": _as_list("boxed_warning"),
            "indications_and_usage": _as_list("indications_and_usage"),
            "dosage_and_administration": _as_list("dosage_and_administration"),
            "contraindications": _as_list("contraindications"),
            "warnings_and_precautions": _as_list("warnings_and_precautions") or _as_list("warnings_and_cautions"),
            "adverse_reactions": _as_list("adverse_reactions"),
            "drug_interactions": _as_list("drug_interactions"),
            "use_in_specific_populations": _as_list("use_in_specific_populations"),
            "clinical_pharmacology": _as_list("clinical_pharmacology"),
            "ddi_separation": ddi.model_dump(mode="json"),
            "raw": payload,
        }

    def fetch_and_separate_ddi(self, drug_name: str) -> FdaDdiSeparationResult:
        payload = self.fetch_drug_label(drug_name)
        return parse_fda_label_ddi(payload, drug_name=drug_name)

    @classmethod
    def _build_primary_suspect_faers_drug_clause(cls, drug_name: str) -> str:
        escaped_up = cls._escape_lucene(drug_name.strip().upper())
        return (
            f'(patient.drug.openfda.generic_name.exact:"{escaped_up}" '
            f'OR patient.drug.medicinalproduct:"{escaped_up}") '
            f'AND patient.drug.drugcharacterization:"1"'
        )

    def fetch_faers_counts(
        self,
        drug_name: str,
        *,
        limit: int = 100,
        primary_suspect_only: bool = True,
    ) -> dict[str, Any]:
        escaped = self._escape_lucene(drug_name.strip().upper())
        legacy_search = f'patient.drug.medicinalproduct:"{escaped}"'
        if primary_suspect_only:
            ps_search = self._build_primary_suspect_faers_drug_clause(drug_name)
            try:
                return self.bio_client.get_json(
                    OPENFDA_FAERS_URL,
                    params={
                        "search": ps_search,
                        "count": "patient.reaction.reactionmeddrapt.exact",
                        "limit": limit,
                    },
                )
            except OfflineCacheMissError:
                pass
            except BioApiError as exc:
                if "HTTP 404" not in str(exc):
                    raise
        return self.bio_client.get_json(
            OPENFDA_FAERS_URL,
            params={
                "search": legacy_search,
                "count": "patient.reaction.reactionmeddrapt.exact",
                "limit": limit,
            },
        )

    def fetch_openfda_faers(
        self,
        drug_name: str,
        reactions: Optional[Sequence[str] | str] = None,
        *,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Fetch top openFDA FAERS Primary-Suspect MedDRA reaction counts plus deduplicated targeted reaction counts."""
        clean = drug_name.strip()
        payload = self.fetch_faers_counts(clean, limit=max(1, int(limit)))
        raw_results = payload.get("results") if isinstance(payload, Mapping) else []
        top_reactions: list[dict[str, Any]] = []
        indication_confounded_terms: list[str] = []
        lookup_by_low: dict[str, int] = {}
        orig_term_by_low: dict[str, str] = {}
        for item in raw_results or []:
            if not isinstance(item, Mapping):
                continue
            term = str(item.get("term") or "").strip()
            cnt = int(item.get("count") or 0)
            if term:
                is_conf = is_faers_indication_or_admin_pt(term)
                if is_conf:
                    indication_confounded_terms.append(term)
                top_reactions.append(
                    {
                        "term": term,
                        "count": cnt,
                        "is_indication_or_admin_confounder": is_conf,
                    }
                )
                lookup_by_low[term.lower()] = cnt
                orig_term_by_low[term.lower()] = term

        req_list: list[str] = []
        if isinstance(reactions, str):
            req_list = [r.strip() for r in reactions.split(",") if r.strip()]
        elif reactions:
            req_list = [str(r).strip() for r in reactions if str(r).strip()]

        requested_counts: dict[str, int] = {}
        requested_pt_breakdown: dict[str, dict[str, int]] = {}
        ps_drug_clause = self._build_primary_suspect_faers_drug_clause(clean)
        legacy_drug_clause = f'patient.drug.medicinalproduct:"{self._escape_lucene(clean.upper())}"'

        for rx in req_list:
            rx_low = rx.lower()
            if rx_low in lookup_by_low:
                requested_counts[rx] = lookup_by_low[rx_low]
                requested_pt_breakdown[rx] = {orig_term_by_low[rx_low]: lookup_by_low[rx_low]}
                continue
            matched_subterms = [
                (orig_term_by_low[term_l], cnt)
                for term_l, cnt in lookup_by_low.items()
                if rx_low in term_l
            ]
            if matched_subterms:
                requested_pt_breakdown[rx] = {pt_name: cnt for pt_name, cnt in matched_subterms}
                if len(matched_subterms) == 1:
                    requested_counts[rx] = matched_subterms[0][1]
                    continue
                # Never sum overlapping MedDRA PTs (which double-counts ICSRs carrying multiple PTs):
                # query deduplicated OR-union ICSR total when available, otherwise report conservative max(single-PT) floor.
                or_pts = " OR ".join(
                    f'patient.reaction.reactionmeddrapt.exact:"{self._escape_lucene(pt_name.upper())}"'
                    for pt_name, _ in matched_subterms
                )
                union_total: Optional[int] = None
                try:
                    union_payload = self.bio_client.get_json(
                        OPENFDA_FAERS_URL,
                        params={"search": f"{ps_drug_clause} AND ({or_pts})", "limit": 1},
                    )
                    meta = union_payload.get("meta") if isinstance(union_payload, Mapping) else {}
                    res_meta = meta.get("results") if isinstance(meta, Mapping) else {}
                    union_total = int((res_meta.get("total") if isinstance(res_meta, Mapping) else 0) or 0)
                except OfflineCacheMissError:
                    union_total = None
                except BioApiError as exc:
                    if "HTTP 404" in str(exc):
                        union_total = 0
                    else:
                        raise
                requested_counts[rx] = (
                    union_total if union_total is not None else max(cnt for _, cnt in matched_subterms)
                )
                continue

            # Targeted openFDA count query if reaction was outside top-N table
            rx_clause = f'patient.reaction.reactionmeddrapt.exact:"{self._escape_lucene(rx.upper())}"'
            try:
                try:
                    sub_payload = self.bio_client.get_json(
                        OPENFDA_FAERS_URL,
                        params={"search": f"{ps_drug_clause} AND {rx_clause}", "limit": 1},
                    )
                except OfflineCacheMissError:
                    sub_payload = self.bio_client.get_json(
                        OPENFDA_FAERS_URL,
                        params={"search": f"{legacy_drug_clause} AND {rx_clause}", "limit": 1},
                    )
                except BioApiError as ps_exc:
                    if "HTTP 404" not in str(ps_exc):
                        raise
                    sub_payload = self.bio_client.get_json(
                        OPENFDA_FAERS_URL,
                        params={"search": f"{legacy_drug_clause} AND {rx_clause}", "limit": 1},
                    )
                meta = sub_payload.get("meta") if isinstance(sub_payload, Mapping) else {}
                res_meta = meta.get("results") if isinstance(meta, Mapping) else {}
                total = int((res_meta.get("total") if isinstance(res_meta, Mapping) else 0) or 0)
                requested_counts[rx] = total
            except BioApiError as exc:
                if isinstance(exc, OfflineCacheMissError) or "HTTP 404" not in str(exc):
                    raise
                requested_counts[rx] = 0

        return {
            "drug_name": clean,
            "top_reactions": top_reactions,
            "indication_confounded_terms": indication_confounded_terms,
            "requested_reactions": requested_counts,
            "requested_reaction_pt_breakdown": requested_pt_breakdown,
            "raw": payload,
        }


class ClinVarGnomadClient:
    """Cached read-only ClinVar (ClinGen Expert Panel precedence) & gnomAD v4 all-ancestry client."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    @staticmethod
    def _parse_clinvar_entry(vid: str, entry: Mapping[str, Any]) -> ClinVarRecord:
        germline = entry.get("germline_classification") or entry.get("clinical_significance") or {}
        sig = str(germline.get("description") or entry.get("clinical_significance_description") or "Unknown")
        review = str(germline.get("review_status") or entry.get("review_status") or "")
        review_low = review.lower()

        if "practice guideline" in review_low:
            stars = 4
        elif "reviewed by expert panel" in review_low:
            stars = 3
        elif "criteria provided, multiple submitters, no conflicts" in review_low:
            stars = 2
        elif "criteria provided" in review_low:
            stars = 1
        else:
            stars = 0

        is_clingen = stars >= 3
        overrides = is_clingen and any(tok in sig.lower() for tok in ("benign", "likely benign"))
        return ClinVarRecord(
            variation_id=vid,
            clinical_significance=sig,
            review_status=review,
            review_stars=stars,
            clingen_expert_panel=is_clingen,
            overrides_automated_warning=overrides,
        )

    def search_clinvar_variant(self, query: str, *, retmax: int = 10) -> dict[str, Any]:
        """Search NCBI ClinVar via `esearch.fcgi` + batch `esummary.fcgi` (auto-authenticated)."""
        clean_query = query.strip()
        esearch_payload = self.bio_client.get_json(
            PUBMED_ESEARCH_URL,
            params={
                "db": "clinvar",
                "term": clean_query,
                "retmax": max(1, int(retmax)),
                "retmode": "json",
            },
        )
        esearch = esearch_payload.get("esearchresult") if isinstance(esearch_payload, Mapping) else {}
        vids = [str(v).strip() for v in ((esearch or {}).get("idlist") or []) if str(v).strip()]
        try:
            count = int((esearch or {}).get("count") or len(vids))
        except (TypeError, ValueError):
            count = len(vids)

        records: list[dict[str, Any]] = []
        if vids:
            try:
                summary_payload = self.bio_client.get_json(
                    PUBMED_ESUMMARY_URL,
                    params={"db": "clinvar", "id": ",".join(vids), "retmode": "json"},
                )
                result_map = summary_payload.get("result") if isinstance(summary_payload, Mapping) else {}
                for vid in vids:
                    entry = (result_map or {}).get(vid)
                    if not isinstance(entry, Mapping):
                        continue
                    parsed = self._parse_clinvar_entry(vid, entry)
                    genes = [
                        str(g.get("symbol") or "").strip()
                        for g in (entry.get("genes") or [])
                        if isinstance(g, Mapping) and str(g.get("symbol") or "").strip()
                    ]
                    rec = parsed.model_dump(mode="json")
                    rec["title"] = str(entry.get("title") or "")
                    rec["genes"] = genes
                    records.append(rec)
            except OfflineCacheMissError:
                records = []

        return {
            "query": clean_query,
            "count": count,
            "variation_ids": vids,
            "records": records,
            "raw_esearch": esearch_payload,
        }

    def fetch_clinvar_variant(self, variation_id: str) -> ClinVarRecord:
        vid = str(variation_id).strip()
        data = self.bio_client.get_json(
            PUBMED_ESUMMARY_URL,
            params={"db": "clinvar", "id": vid, "retmode": "json"},
        )
        result_map = data.get("result") or {}
        entry = result_map.get(vid) or next(
            (v for k, v in result_map.items() if k != "uids" and isinstance(v, Mapping)),
            {},
        )
        return self._parse_clinvar_entry(vid, entry)

    @staticmethod
    def _safe_nonneg_int(val: Any) -> int:
        if val is None or isinstance(val, bool):
            return 0
        if isinstance(val, int):
            return val if val >= 0 else 0
        if isinstance(val, float):
            return int(val) if math.isfinite(val) and val >= 0 else 0
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return 0
            try:
                ival = int(s)
                return ival if ival >= 0 else 0
            except ValueError:
                try:
                    fval = float(s)
                    return int(fval) if math.isfinite(fval) and fval >= 0 else 0
                except ValueError:
                    return 0
        return 0

    # Canonical CHIP genes & somatic hotspots that frequently appear in gnomAD blood cohorts due to age-related clonal hematopoiesis
    _CANONICAL_CHIP_GENES: frozenset[str] = frozenset({"DNMT3A", "JAK2", "TET2", "ASXL1"})
    _CANONICAL_CHIP_HOTSPOT_COORDS: frozenset[str] = frozenset(
        {
            # DNMT3A p.R882H / p.R882C (GRCh38 & GRCh37)
            "2-25234373-C-T",
            "2-25234374-G-A",
            "2-25457242-C-T",
            "2-25457243-G-A",
            # JAK2 p.V617F (GRCh38 & GRCh37)
            "9-5073770-G-T",
        }
    )
    _CANONICAL_CHIP_HOTSPOT_PROTEIN_RE = re.compile(
        r"\b(?:R882[HCPS]|Arg882(?:His|Cys|Pro|Ser)|V617F|Val617Phe)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_canonical_chip_hotspot_or_gene(
        cls,
        variant_id: str,
        *,
        gene: Optional[str] = None,
        hgvs_p: Optional[str] = None,
    ) -> bool:
        norm_vid = re.sub(r"^CHR", "", variant_id.strip().upper()).replace(":", "-").replace(">", "-")
        if norm_vid in cls._CANONICAL_CHIP_HOTSPOT_COORDS:
            return True
        g_up = (gene or "").strip().upper()
        if g_up in {"DNMT3A", "JAK2"} and hgvs_p and cls._CANONICAL_CHIP_HOTSPOT_PROTEIN_RE.search(hgvs_p):
            return True
        if g_up in cls._CANONICAL_CHIP_GENES:
            return True
        return False

    def fetch_gnomad_v4(
        self,
        variant_id: str,
        *,
        dataset: str = "gnomad_r4",
        rare_cutoff: float = 1e-4,
        min_subpop_an: int = 2000,
        gene: Optional[str] = None,
        hgvs_p: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> GnomadV4Record:
        query = (
            "query VariantAF($variantId: String!, $datasetId: DatasetId!) { "
            "variant(variantId: $variantId, dataset: $datasetId) { "
            "variant_id exome { ac an homozygote_count populations { id ac an } } "
            "genome { ac an homozygote_count populations { id ac an } } } }"
        )
        payload = self.bio_client.post_graphql(
            GNOMAD_GRAPHQL_URL,
            query,
            variables={"variantId": variant_id, "datasetId": dataset},
        )
        if not isinstance(payload, Mapping):
            raise BioApiError(f"gnomAD v4 returned non-object JSON payload for {variant_id!r}")
        raw_errors = payload.get("errors")
        if isinstance(raw_errors, list) and raw_errors:
            err_msgs = [
                str(e.get("message") if isinstance(e, Mapping) else e).strip()
                for e in raw_errors
                if e
            ]
            non_not_found = [m for m in err_msgs if m and "variant not found" not in m.lower()]
            if non_not_found or not err_msgs:
                raise BioApiError(
                    f"gnomAD v4 GraphQL error for {variant_id!r}: {'; '.join(non_not_found or ['unknown error'])}"
                )

        data_obj = payload.get("data")
        variant_raw = data_obj.get("variant") if isinstance(data_obj, Mapping) else None
        variant = variant_raw if isinstance(variant_raw, Mapping) else {}
        exome = variant.get("exome") if isinstance(variant.get("exome"), Mapping) else {}
        genome = variant.get("genome") if isinstance(variant.get("genome"), Mapping) else {}

        ac_total = self._safe_nonneg_int(exome.get("ac")) + self._safe_nonneg_int(genome.get("ac"))
        an_total = self._safe_nonneg_int(exome.get("an")) + self._safe_nonneg_int(genome.get("an"))
        hom_total = self._safe_nonneg_int(exome.get("homozygote_count")) + self._safe_nonneg_int(
            genome.get("homozygote_count")
        )
        global_af = (ac_total / an_total) if an_total > 0 else 0.0

        # Aggregate subpopulations across standard genetic ancestry groups (exome + genome)
        pop_ac: dict[str, int] = {}
        pop_an: dict[str, int] = {}
        for block in (exome, genome):
            pops = block.get("populations")
            if not isinstance(pops, list):
                continue
            for pop in pops:
                if not isinstance(pop, Mapping):
                    continue
                pid = str(pop.get("id") or "").lower()
                # Ignore sex-stratified keys ("afr_xx") and HGDP/1KG micro-cohort keys ("hgdp:*", "1kg:*")
                if not pid or "_" in pid or ":" in pid or pid in {"xx", "xy"}:
                    continue
                pop_ac[pid] = pop_ac.get(pid, 0) + self._safe_nonneg_int(pop.get("ac"))
                pop_an[pid] = pop_an.get(pid, 0) + self._safe_nonneg_int(pop.get("an"))

        subpop_afs: dict[str, float] = {
            pid: (pop_ac[pid] / pop_an[pid]) if pop_an[pid] > 0 else 0.0
            for pid in sorted(pop_an)
        }
        # Require pop_an >= min_subpop_an (default 2000) for max_pop_af so tiny bottleneck/low-coverage
        # denominators do not inflate population AF; fall back to global_af if no subpop meets AN >= 2000.
        an_floor = max(1, int(min_subpop_an))
        eligible_subpops = {pid: af for pid, af in subpop_afs.items() if pop_an.get(pid, 0) >= an_floor}
        if eligible_subpops:
            max_pop_ancestry = max(eligible_subpops, key=lambda k: eligible_subpops[k])
            max_pop_af = eligible_subpops[max_pop_ancestry]
        else:
            max_pop_ancestry = "global"
            max_pop_af = global_af

        resolved_vid = str(variant.get("variant_id") or variant_id)
        is_chip = self._is_canonical_chip_hotspot_or_gene(resolved_vid, gene=gene, hgvs_p=hgvs_p)
        exempt_somatic_chip = is_chip and (origin or "").strip().lower() in {"", "somatic", "unknown"}

        return GnomadV4Record(
            variant_id=resolved_vid,
            gnomad_dataset=dataset,
            global_af=global_af,
            max_pop_af=max_pop_af,
            max_pop_ancestry=max_pop_ancestry,
            subpop_afs=subpop_afs,
            subpop_ans={pid: pop_an[pid] for pid in sorted(pop_an)},
            hom_count=hom_total,
            is_rare_all_ancestry=(max_pop_af < rare_cutoff) or exempt_somatic_chip,
            is_grch37_ref_minor_flag=global_af > 0.80,
            is_retrocopy_psv_flag=(global_af > 0.05 and hom_total == 0),
            is_canonical_chip_locus=is_chip,
            exempt_from_germline_af_dismissal=exempt_somatic_chip,
        )

    def search_gnomad_variant(
        self,
        query: str,
        *,
        dataset: str = "gnomad_r4",
    ) -> list[dict[str, Any]]:
        """Search gnomAD v4 by rsID or variant query via read-only GraphQL."""
        gql = (
            "query VariantSearch($query: String!, $datasetId: DatasetId!) { "
            "variant_search(query: $query, dataset: $datasetId) { variant_id } }"
        )
        payload = self.bio_client.post_graphql(
            GNOMAD_GRAPHQL_URL,
            gql,
            variables={"query": query.strip(), "datasetId": dataset},
        )
        if not isinstance(payload, Mapping):
            raise BioApiError(f"gnomAD v4 search returned non-object JSON for {query!r}")
        raw_errors = payload.get("errors")
        if isinstance(raw_errors, list) and raw_errors:
            err_msgs = [
                str(e.get("message") if isinstance(e, Mapping) else e).strip()
                for e in raw_errors
                if e
            ]
            raise BioApiError(
                f"gnomAD v4 GraphQL search error for {query!r}: {'; '.join(err_msgs or ['unknown error'])}"
            )
        data_obj = payload.get("data")
        rows = data_obj.get("variant_search") if isinstance(data_obj, Mapping) else []
        return [dict(r) for r in (rows or []) if isinstance(r, Mapping) and r.get("variant_id")]


class ChemblClient:
    """Cached read-only ChEMBL 35 activity lookup wrapper."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def fetch_activities(
        self,
        *,
        molecule_chembl_id: Optional[str] = None,
        target_chembl_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"format": "json", "limit": limit}
        if molecule_chembl_id:
            params["molecule_chembl_id"] = molecule_chembl_id.strip().upper()
        if target_chembl_id:
            params["target_chembl_id"] = target_chembl_id.strip().upper()
        payload = self.bio_client.get_json(CHEMBL_ACTIVITY_URL, params=params)
        activities = payload.get("activities") if isinstance(payload, Mapping) else []
        return [dict(a) for a in (activities or []) if isinstance(a, Mapping)]


class UniProtClient:
    """Cached read-only UniProtKB protein sequence & vaccine peptide alignment wrapper."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    @staticmethod
    def _parse_entry(payload: Mapping[str, Any], fallback_acc: str = "") -> dict[str, Any]:
        acc = str(payload.get("primaryAccession") or fallback_acc).strip().upper()
        seq_obj = payload.get("sequence") if isinstance(payload.get("sequence"), Mapping) else {}
        seq = str((seq_obj or {}).get("value") or "").strip()

        protein_name = ""
        prot_desc = payload.get("proteinDescription")
        if isinstance(prot_desc, Mapping):
            rec = prot_desc.get("recommendedName")
            if isinstance(rec, Mapping):
                full_name = rec.get("fullName")
                if isinstance(full_name, Mapping):
                    protein_name = str(full_name.get("value") or "").strip()

        gene_names: list[str] = []
        for g in payload.get("genes") or []:
            if not isinstance(g, Mapping):
                continue
            gn = g.get("geneName")
            if isinstance(gn, Mapping) and gn.get("value"):
                gene_names.append(str(gn["value"]).strip())

        org_obj = payload.get("organism") if isinstance(payload.get("organism"), Mapping) else {}
        organism = str((org_obj or {}).get("scientificName") or "").strip()

        return {
            "accession": acc,
            "gene_names": gene_names,
            "protein_name": protein_name,
            "organism": organism,
            "length": len(seq),
            "sequence": seq,
        }

    def fetch_protein_entry(self, accession: str) -> dict[str, Any]:
        clean_acc = accession.strip().upper()
        payload = self.bio_client.get_json(UNIPROT_ENTRY_URL.format(accession=clean_acc))
        if not isinstance(payload, Mapping):
            raise ValueError(f"UniProt entry {clean_acc} returned non-object payload")
        entry = self._parse_entry(payload, fallback_acc=clean_acc)
        if not entry["sequence"]:
            raise ValueError(f"UniProt entry {clean_acc} missing sequence.value")
        return entry

    def search_proteins(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        clean = query.strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{2,15}", clean):
            expr = f"(gene_exact:{clean}) AND (organism_id:9606) AND (reviewed:true)"
        else:
            expr = clean
        payload = self.bio_client.get_json(
            UNIPROT_SEARCH_URL,
            params={"query": expr, "format": "json", "size": max(1, int(limit))},
        )
        rows = payload.get("results") if isinstance(payload, Mapping) else []
        parsed: list[dict[str, Any]] = []
        for row in rows or []:
            if isinstance(row, Mapping):
                parsed.append(self._parse_entry(row))
        return parsed

    def fetch_protein_sequence(self, accession: str) -> str:
        clean_acc = accession.strip().upper()
        payload = self.bio_client.get_json(UNIPROT_ENTRY_URL.format(accession=clean_acc))
        seq_obj = payload.get("sequence") if isinstance(payload, Mapping) else {}
        seq = str((seq_obj or {}).get("value") or "").strip()
        if not seq:
            raise ValueError(f"UniProt entry {clean_acc} missing sequence.value")
        return seq

    def align_peptide(
        self,
        accession: str,
        peptide_name: str,
        printed_sequence: str,
        *,
        expected_mutation: Optional[tuple[int, str, str]] = None,
    ) -> PeptideAlignmentResult:
        canonical = self.fetch_protein_sequence(accession)
        return align_vaccine_peptide_against_uniprot(
            peptide_name=peptide_name,
            printed_sequence=printed_sequence,
            canonical_protein_sequence=canonical,
            uniprot_accession=accession.strip().upper(),
            expected_mutation=expected_mutation,
        )


class GtexClient:
    """Cached read-only GTEx v10 + v8 Blood/LCL and normal brain expression wrapper."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    @staticmethod
    def _extract_tissues(payload: Any) -> dict[str, float]:
        rows = payload.get("data") if isinstance(payload, Mapping) else []
        out: dict[str, float] = {}
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            tissue = str(row.get("tissueSiteDetailId") or row.get("tissue") or "").strip()
            median = row.get("median")
            if tissue and median is not None:
                try:
                    val = float(median)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    out[tissue] = val
        return out

    def resolve_gencode_id(
        self,
        gene_symbol_or_id: str,
        *,
        gencode_version: Optional[str] = None,
    ) -> str:
        """Resolve an HGNC gene symbol (e.g. `DLL3`) to a versioned GENCODE ID via GTEx v2 reference.

        GTEx v2 `/api/v2/reference/gene?geneId=<SYMBOL>` defaults to GENCODE `v26` (GTEx v8),
        whereas `datasetId=gtex_v10` requires GENCODE `v39`. Pass `gencode_version="v39"` for v10
        and `"v26"` for v8, with clean fallback to unversioned lookup for offline/cache fixtures.
        """
        clean = gene_symbol_or_id.strip()
        if clean.upper().startswith("ENSG"):
            return clean

        def _extract_match(payload: Any) -> Optional[str]:
            rows = payload.get("data") if isinstance(payload, Mapping) else []
            clean_up = clean.upper()
            for row in rows or []:
                if not isinstance(row, Mapping):
                    continue
                sym = str(row.get("geneSymbol") or row.get("geneSymbolUpper") or "").strip().upper()
                gid = str(row.get("gencodeId") or "").strip()
                if gid and sym == clean_up:
                    return gid
            for row in rows or []:
                if isinstance(row, Mapping) and row.get("gencodeId"):
                    return str(row["gencodeId"]).strip()
            return None

        if gencode_version:
            try:
                versioned_payload = self.bio_client.get_json(
                    GTEX_GENE_REF_URL,
                    params={"geneId": clean, "gencodeVersion": gencode_version},
                )
                matched = _extract_match(versioned_payload)
                if matched:
                    return matched
            except OfflineCacheMissError:
                pass
            except BioApiError as exc:
                if "HTTP 404" not in str(exc):
                    raise

        payload = self.bio_client.get_json(
            GTEX_GENE_REF_URL,
            params={"geneId": clean},
        )
        return _extract_match(payload) or clean

    @staticmethod
    def _load_calibrated_lcl_min_tpm() -> float:
        cal_path = Path(__file__).resolve().parents[3] / "config" / "calibration_thresholds.json"
        try:
            raw = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and raw.get("lcl_expressed_min_tpm") is not None:
                val = float(raw["lcl_expressed_min_tpm"])
                if math.isfinite(val) and val > 0.0:
                    return val
        except (OSError, ValueError, TypeError):
            pass
        return 5.0

    def fetch_blood_and_lcl_tpm(
        self,
        gencode_id_or_gene: str,
        *,
        min_lcl_tpm: Optional[float] = None,
    ) -> GtexExpressionRecord:
        gene = gencode_id_or_gene.strip()
        gencode_id_v10 = gene
        gencode_id_v8 = gene
        if not gene.upper().startswith("ENSG"):
            try:
                gencode_id_v10 = self.resolve_gencode_id(gene, gencode_version="v39")
            except OfflineCacheMissError:
                gencode_id_v10 = gene
            try:
                gencode_id_v8 = self.resolve_gencode_id(gene, gencode_version="v26")
            except OfflineCacheMissError:
                gencode_id_v8 = gencode_id_v10
        v10_data = self.bio_client.get_json(
            GTEX_EXPRESSION_URL,
            params={"gencodeId": gencode_id_v10, "datasetId": "gtex_v10"},
        )
        v8_data = self.bio_client.get_json(
            GTEX_EXPRESSION_URL,
            params={"gencodeId": gencode_id_v8, "datasetId": "gtex_v8"},
        )
        t10 = self._extract_tissues(v10_data)
        t8 = self._extract_tissues(v8_data)
        return self._build_record(gene, t10, t8, min_lcl_tpm=min_lcl_tpm)

    @classmethod
    def _build_record(
        cls,
        gene: str,
        t10: Mapping[str, float],
        t8: Mapping[str, float],
        *,
        min_lcl_tpm: Optional[float] = None,
    ) -> GtexExpressionRecord:
        v10_blood = t10.get("Whole_Blood")
        v10_lcl = t10.get("Cells_EBV-transformed_lymphocytes")
        v8_blood = t8.get("Whole_Blood")
        v8_lcl = t8.get("Cells_EBV-transformed_lymphocytes")

        brain_vals = [
            v
            for k, v in {**t8, **t10}.items()
            if k.lower().startswith("brain_") or "brain" in k.lower()
        ]
        brain_max = max(brain_vals) if brain_vals else None

        calibrated_cutoff = cls._load_calibrated_lcl_min_tpm()
        blood_best = max((x for x in (v10_blood, v8_blood) if x is not None), default=0.0)
        lcl_best = max((x for x in (v10_lcl, v8_lcl) if x is not None), default=0.0)

        if blood_best >= calibrated_cutoff:
            calibrated_route = "peripheral_blood_rt_pcr"
        elif lcl_best >= calibrated_cutoff:
            calibrated_route = "lcl_ebv_rt_pcr"
        else:
            calibrated_route = "minigene_or_tissue_biopsy_required"

        eff_cutoff = float(min_lcl_tpm) if min_lcl_tpm is not None else 1.0
        if blood_best >= eff_cutoff:
            route = "peripheral_blood_rt_pcr"
        elif lcl_best >= eff_cutoff:
            route = "lcl_ebv_rt_pcr"
        else:
            route = "minigene_or_tissue_biopsy_required"

        return GtexExpressionRecord(
            gene_symbol=gene,
            v10_whole_blood_tpm=v10_blood,
            v10_lcl_tpm=v10_lcl,
            v8_whole_blood_tpm=v8_blood,
            v8_lcl_tpm=v8_lcl,
            normal_brain_max_tpm=brain_max,
            recommended_assay_route=route,
            calibrated_assay_route=calibrated_route,
            lcl_rt_pcr_5tpm_eligible=(blood_best >= calibrated_cutoff or lcl_best >= calibrated_cutoff),
        )

    def fetch_tissue_expression(
        self,
        gencode_id_or_gene: str,
        *,
        top_n: int = 15,
        min_lcl_tpm: Optional[float] = None,
    ) -> dict[str, Any]:
        """Resolve version-matched GENCODE IDs (v39 for GTEx v10, v26 for GTEx v8) and return TPMs (defaulting to calibrated 5.0 TPM cutoff)."""
        raw_query = gencode_id_or_gene.strip()
        gencode_id_v10 = self.resolve_gencode_id(raw_query, gencode_version="v39")
        v10_data = self.bio_client.get_json(
            GTEX_EXPRESSION_URL,
            params={"gencodeId": gencode_id_v10, "datasetId": "gtex_v10"},
        )
        t10 = self._extract_tissues(v10_data)

        gencode_id_v8 = gencode_id_v10
        try:
            gencode_id_v8 = self.resolve_gencode_id(raw_query, gencode_version="v26")
        except (OfflineCacheMissError, BioApiError):
            gencode_id_v8 = gencode_id_v10

        t8: dict[str, float] = {}
        try:
            v8_data = self.bio_client.get_json(
                GTEX_EXPRESSION_URL,
                params={"gencodeId": gencode_id_v8, "datasetId": "gtex_v8"},
            )
            t8 = self._extract_tissues(v8_data)
        except (OfflineCacheMissError, BioApiError):
            t8 = {}

        eff_cutoff = self._load_calibrated_lcl_min_tpm() if min_lcl_tpm is None else float(min_lcl_tpm)
        rec = self._build_record(raw_query, t10, t8, min_lcl_tpm=eff_cutoff)
        primary_tissues = t10 if t10 else t8
        brain_tissues_v10 = {
            k: v
            for k, v in sorted(t10.items(), key=lambda kv: kv[1], reverse=True)
            if k.lower().startswith("brain_") or "brain" in k.lower()
        }
        top_tissues_v10 = [
            {"tissue": k, "median_tpm": v}
            for k, v in sorted(t10.items(), key=lambda kv: kv[1], reverse=True)[: max(1, int(top_n))]
        ]
        brain_tissues_primary = {
            k: v
            for k, v in sorted(primary_tissues.items(), key=lambda kv: kv[1], reverse=True)
            if k.lower().startswith("brain_") or "brain" in k.lower()
        }
        top_tissues_primary = [
            {"tissue": k, "median_tpm": v}
            for k, v in sorted(primary_tissues.items(), key=lambda kv: kv[1], reverse=True)[
                : max(1, int(top_n))
            ]
        ]
        return {
            "gene_query": raw_query,
            "gencode_id": gencode_id_v10,
            "gencode_id_v10": gencode_id_v10,
            "gencode_id_v8": gencode_id_v8,
            "record": rec.model_dump(mode="json"),
            "brain_tissues_v10": brain_tissues_v10,
            "top_tissues_v10": top_tissues_v10,
            "tissues_v10_count": len(t10),
            "tissues_v8_count": len(t8),
            "brain_tissues": brain_tissues_primary,
            "top_tissues": top_tissues_primary,
        }
