"""Deterministic numeric, rounding, ID, lab-window, and immunomonitoring parity auditor.

Audits rendered Channel A/B/C markdown prose against the canonical ``CaseLedger``:
  1. Single-step ``Decimal.ROUND_HALF_UP`` expansion at 1-3 dp (catching double-rounding
     drift such as ``47.845% -> 47.85% -> 47.9%`` instead of ``47.8%``).
  2. Strict membership checks for ``NCT`` IDs, ``PMID``s, genomic coordinates, percentages,
     and standalone numeric claims.
  3. Lab date-window integrity (catching partial-year windows like ``ALT 24-30``
     masquerading as full-year ``2026`` ``24-49``).
  4. Immunomonitoring ``CD4+``/``CD8+`` Stimulation Index (SI) binding checks (catching
     swapped peptide/subset SI rows like ``5.9/2.2`` vs ``2.4/3.1``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Literal, Mapping, Optional, Sequence

from patient_harness.ingest.lab_normalizer import (
    DEFAULT_LAB_SYNONYMS,
    normalize_unit_and_value,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    LabSeriesAudit,
    MistakeTaxonomy,
    PharmacologyGateResult,
)

# Regexes for structured identifiers and numeric tokens
_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{5,9})\b", re.IGNORECASE)
_GENOMIC_COORD_RE = re.compile(
    r"\b(?:chr(?:[1-9]|1\d|2[0-2]|X|Y|M|MT):\d+(?::[ACGT]+>[ACGT]+)?|"
    r"(?:[1-9]|1\d|2[0-2]|X|Y|MT):\d+:[ACGT]+>[ACGT]+)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+")
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_SENTENCE_REF_RE = re.compile(r"\[S\d+(?:\s*[-–,]\s*S?\d+)*\]")
_HGVS_C_RE = re.compile(r"\bc\.[0-9_+-]+(?:del|ins|dup|[ACGT]>[ACGT])[A-Za-z0-9_+-]*\b")
_HGVS_P_RE = re.compile(r"\bp\.[A-Z][a-z]{0,2}\d+[A-Za-z0-9_*]*\b")
_LIST_OR_HEADING_PREFIX_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+)?\d+(?:\.\d+)*[.)]\s+")

# Structural / biomedical fixed expressions whose embedded digits are identifiers, not lab/PK claims
_STRUCTURAL_TOKEN_RES: tuple[re.Pattern[str], ...] = (
    # IMGT/HLA allele nomenclature (e.g. HLA-A*03:01, HLA-B*15:02, HLA-DRB1*04:01:01G)
    re.compile(r"\bHLA-[A-Z0-9]+\*\d+(?::\d+)*[A-Z]?\b", re.IGNORECASE),
    # Pharmacogene / star-allele nomenclature (e.g. *1/*28, *31:01, *4/*10)
    re.compile(r"\*[0-9]+[A-Za-z0-9]*(?::[0-9]+[A-Za-z0-9]*)*(?:/\*[0-9]+[A-Za-z0-9]*(?::[0-9]+[A-Za-z0-9]*)*)*"),
    # Internal hypothesis / proposal / lane / domain / board reference IDs (e.g. L4-D5-01, L1-D2-03, H-01, P-02, D5-01, HYP_015)
    re.compile(r"\b(?:L\d+[-_.]D\d+[-_.]\d+|D\d+[-_.]\d+|[HLPRQTSF][-_]\d{1,4}|HYP[-_]\d+[A-Za-z0-9_-]*)\b", re.IGNORECASE),
    # Bracketed item/comment/reference indices (e.g. comment[10], proposal[2], ref[1-3])
    re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]*\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]"),
    # Ensembl/GENCODE transcript-isoform identifiers (e.g. ENST00000371953/PTEN-201, CDKN2A-001, PTEN-001, TP53-201, IDH1-201)
    # Placed before generic Ensembl ID masking so `ENST.../<GENE>-<ISO>` stays intact;
    # case-sensitive and bounded so lab pairs like ALT-999, AST-201, Hb-99.9, VAF-88%, and DS-99.9 remain unmasked.
    re.compile(
        r"\b(?:"
        r"ENS[A-Z]*[GTP]\d+(?:\.\d+)?/[A-Z][A-Z0-9]{1,12}-\d{3,4}"
        r"|[A-Z][A-Z0-9]{1,12}-0\d{2,3}"
        r"|[A-Z]{4,14}-0\d{1,3}"
        r"|[A-Z][A-Z0-9]*\d[A-Z0-9]*-[0-2]\d{2}"
        r")(?![\d%])(?!\.\d)\b"
    ),
    # RefSeq / Ensembl / ontology / dbSNP / ChEMBL versioned identifiers
    re.compile(
        r"\b(?:(?:NM|NP|NC|NR|XM|XP)_\d+(?:\.\d+)?|ENS[A-Z]*[GTP]\d+(?:\.\d+)?|CHEMBL\d+|"
        r"(?:EFO|UBERON|MONDO|HP|GO|DOID|OMIM|ORPHA|CL|NCIT|CHEBI|MESH):[A-Za-z]*\d+|rs\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:AlphaGenome\s+2|Boltz-2|NetMHCIIpan-4\.1|ChEMBL\s+35|ACMG\s+SF\s+v3\.2|"
        r"GRCh37|GRCh38|GTEx\s+v(?:8|10)|ENCODE\s+SCREEN\s+v3|LitVar\s+2|"
        r"1p/19q|2-HG|0-ATP|Day-1|N-of-1|Phase[\s-]+[1-4](?:/[1-4])?|"
        r"Grade[\s-]+[0-4](?:\s*[–-]\s*[0-4])?|Tier[\s-]*[1-4](?:\s*[–-]\s*[1-4])?|"
        r"Stage[\s-]+\d+[A-Z]?(?:\s*[–-]\s*\d?[A-Z])?|Lane[\s-]+\d+|Domain[\s-]+\d+|"
        r"Line[\s-]+#?\d+|RECIST\s+1\.1|RANO\s+2\.0|Lugano\s+2014|"
        r"CTCAE\s+v\d+(?:\.\d+)*(?:/v\d+(?:\.\d+)*)?|(?:m|mm|cm)\^2|"
        r"Proposal\s+#?\d+|Hypothesis\s+#?\d+|Comment\s+#?\d+|"
        r"Table\s+\d+(?:\.\d+)*|Figure\s+\d+(?:\.\d+)*|Section\s+\d+(?:\.\d+)*|"
        r"Part\s+\d+|Step\s+\d+|Turn\s+\d+|"
        r"Channel\s+[A-C]|Suite\s+\d+[A-Z]?|"
        r"v\d+(?:\.\d+)+|IDH1\s*#\d+|#\d+|CD4\+|CD8\+)(?![\d%])(?!\.\d)\b",
        re.IGNORECASE,
    ),
    # Multi-segment kebab-case technical slugs/IDs (e.g. oversized-413-table-json, synthetic-case-01)
    # Requires >= 2 hyphens so single-hyphen lab pairs like ALT-999, Hb-99.9, and VAF-88% are NOT masked.
    re.compile(r"\b[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+){2,}(?![\d%])(?!\.\d)\b"),
    # Genuine hyphenated biomedical markers / cytokines / drugs / investigational codes / checkpoints / block ranges
    re.compile(
        r"\b(?:PD-L?[12]|Ki-?67|CA-?(?:125|19-9|15-3|27-29)|IL-\d{1,2}|HER-?[23](?:/\d+)?|BRCA-?[12](?:/\d+)?|"
        r"IDH-?[12](?:/\d+)?|COVID-?19|SARS-CoV-?2|Ig[AGME]-?\d|CD-?[48]\+?|B7-H\d|T-?DM1|T-?DXd|"
        r"5-?FU|5-?ALA|MGMT-?\d|HLA-[A-Z0-9]+-[A-Z0-9]+|C\d+-C\d+|"
        r"(?:mRNA|BNT|AMG|DS|MRTX|AZD|RMC|BAY|GSK|BMS|MK|PF|LY|RO|TAK|ABBV|JNJ|GDC|INCB|BGB|LOXO|ARV|NVL|AlphaFold)-\d+[A-Za-z0-9]*)"
        r"(?![\d%])(?!\.\d)\b",
        re.IGNORECASE,
    ),
    # Alphanumeric gene/allele/paralog/band/tier identifiers (e.g. TP53, IDH1/2, BRCA1/2, CDK4/6, CYP3A4/5, FGFR1/2/3, R132C)
    # Intentionally excludes hyphen before digits so lab-value pairs like Hb-99.9, ALT-999,
    # and VAF-88% are NOT masked away.
    re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\d[A-Za-z0-9_+*]*(?:/\d+)*(?![\d%])(?!\.\d)\b"),
    re.compile(r"\b\d+[pq]\b"),
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(%?)"
    r"(?!\.\d)"
    r"(?=(?:[xX]\b|[fF][oO][lL][dD]\b|(?:m|u|µ|μ|n|p|f|k)?(?:g|mol|M|L|l|m|s|Gy|Da|bp|b)\b|"
    r"mcg\b|kg\b|dL\b|IU\b|U\b|mEq\b|hrs?\b|mins?\b|secs?\b|days?\b|wks?\b|mos?\b|yrs?\b)|"
    r"(?![A-Za-z0-9_]))"
)
_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:"
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*[–—-]\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"|(?<![–—-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s+\bto\b\s+(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\s*[–—-]\s*\d)"
    r")"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MULTI_YEAR_SPAN_RE = re.compile(r"\b(19\d{2}|20\d{2})\s*[–—-]\s*(19\d{2}|20\d{2})\b")
_FULL_YEAR_QUALIFIER_RE = re.compile(
    r"\b(?:full[\s-]?year|entire\s+year|all\s+of\s+20\d{2}|whole\s+year|calendar\s+year)\b",
    re.IGNORECASE,
)
_SUBWINDOW_QUALIFIER_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"q[1-4]|partial[\s-]?year|sub[\s-]?window|recent|on[\s-]?treatment|pre[\s-]?treatment|"
    r"post[\s-]?restart|aug[\s–-]+dec|all[\s-]?time|"
    r"(?:early|mid|late)[\s-]?(?:19|20)\d{2}|first[\s-]?half|second[\s-]?half)\b",
    re.IGNORECASE,
)
_BIMODAL_OSCILLATION_RE = re.compile(
    r"\b(?:oscillat\w*|alternat\w*|bimodal|between|split|paired|vs\.?|versus|versus\s+normal|"
    r"intermittent|fluctuat\w*|swing\w*)\b",
    re.IGNORECASE,
)
_REF_OR_STOP_RULE_RE = re.compile(
    r"\b(?:stop\s+rule|kill[- ]?switch|reference\s+range|normal\s+range|target\s+range|"
    r"euthyroid|retitrat\w*\s+(?:every|to)|(?:is|are|remains?|within)\s+normal\b)\b",
    re.IGNORECASE,
)
_DOC_SLUG_YEAR_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+){2,}\b")
# Case-sensitive month "May" in explicit calendar/window context (never matches English modal verb "may")
_MAY_MONTH_SUBWINDOW_RE = re.compile(
    r"(?:\bMay\s+(?:\d{1,2}\b|(?:19|20)\d{2}\b|[–—-]|to\b|through\b|"
    r"draw|draws|lab|labs|panel|result|results|window|period|sub[\s-]?window)\b|"
    r"(?:\b(?:in|during|through|to|Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?)\s+|[–—-]\s*)May\b)"
)

# Leading-anchored check for genuine numeric raw lab strings (excludes narrative notes like "normal at 7", "TP53 mutation")
_LEADING_NUMERIC_LAB_RAW_RE = re.compile(
    r"^\s*(?:[<>]=?\s*|[~≈]\s*)?[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
    r"(?=$|\s|[()%,;/]|(?:U/L|IU/L|g/dL|g/L|mg/dL|mg/L|mmol/L|umol/L|µmol/L|μmol/L|mcmol/L|mEq/L|K/uL|/uL|mL/min|H|HH|L|LL)\b)",
    re.IGNORECASE,
)

# Trailing clinical lab unit capture immediately after a numeric range
_TRAILING_LAB_UNIT_RE = re.compile(
    r"^\s*(mL/min/1\.73m2|mL/min|umol/L|µmol/L|μmol/L|mcmol/L|micromol/L|"
    r"mg/dL|mg/L|g/dL|g/L|mmol/L|mEq/L|IU/L|U/L|"
    r"10\^[39]/[uμµ]?L|10\*[39]/[uμµ]?L|K/uL|K/µL|K/μL|K/mm3|cells/uL|/uL|/µL|/μL|%|ratio)\b",
    re.IGNORECASE,
)

# Non-lab measurement units immediately following a numeric range (age, duration, tumor size, DNA mass, dose)
_NON_LAB_UNIT_AFTER_RE = re.compile(
    r"^\s*(?:days?|weeks?|wks?|months?|mos?|years?|yrs?|hours?|hrs?|minutes?|mins?|"
    r"mm|cm|ng|ug|mcg|mg(?!/)|ml(?!/)|bp|kb|mb|patients?|doses?|cycles?|sites?|"
    r"sections?|reads?|copies|fold)\b",
    re.IGNORECASE,
)
_NON_LAB_PREFIX_BEFORE_RE = re.compile(
    r"(?:\b(?:grade|stage|tier|phase|ages?|exon|chromosome|turnaround|window|q)\s*)$",
    re.IGNORECASE,
)

# Standard clinical lab boundary vocabulary so ranges following ANY named analyte (even if not in ledger.lab_audits)
# are never attributed to an earlier analyte in the same sentence.
_KNOWN_CLINICAL_ANALYTE_BOUNDARIES: tuple[str, ...] = (
    "Total Bilirubin",
    "Bilirubin Total",
    "Bilirubin, Total",
    "Direct Bilirubin",
    "Bilirubin, Direct",
    "Indirect Bilirubin",
    "Bilirubin, Indirect",
    "TBIL",
    "Bilirubin",
    "Alkaline Phosphatase",
    "Alk Phos",
    "ALP",
    "Alanine Aminotransferase",
    "Alanine Transaminase",
    "SGPT",
    "ALT",
    "Aspartate Aminotransferase",
    "SGOT",
    "AST",
    "GGT",
    "Albumin",
    "Total Protein",
    "Globulin",
    "A/G Ratio",
    "Albumin/Globulin Ratio",
    "Hemoglobin A1c",
    "HbA1c",
    "Hemoglobin",
    "Haemoglobin",
    "Hgb",
    "HGB",
    "Hematocrit",
    "Hct",
    "Platelet Count",
    "Platelets",
    "PLT",
    "White Blood Cell Count",
    "Leukocytes",
    "WBC",
    "RBC",
    "Absolute Neutrophil Count",
    "Absolute Neutrophils",
    "Neutrophils",
    "ANC",
    "Absolute Lymphocyte Count",
    "Lymphocytes",
    "Monocytes",
    "Eosinophils",
    "Basophils",
    "Anion Gap",
    "Creatinine",
    "Estimated GFR",
    "eGFR",
    "BUN",
    "Potassium",
    "Sodium",
    "Chloride",
    "Bicarbonate",
    "CO2",
    "Calcium",
    "Magnesium",
    "Phosphorus",
    "Glucose",
    "LDH",
    "Lactate Dehydrogenase",
    "INR",
    "PTT",
    "Fibrinogen",
    "Ferritin",
    "TSH",
    "CRP",
    "ESR",
)

# Conjunctions/pivots that terminate post-range temporal attachment for a preceding range
_POST_TIGHT_STOP_RE = re.compile(
    r"(?:,\s*(?:and|or|but|while|whereas|with|followed\s+by|then)\b|"
    r"\b(?:while|whereas|although|though|before|after)\b|"
    r"\band\s+(?:in|during|completely|subsequently|then|later|was|were|normalized|"
    r"resolved|remained|rose|fell|dropped|peaked|stabilized|persisted)\b|"
    r"[();.!?])",
    re.IGNORECASE,
)

# Clauses separating a preceding analyte from a later range belonging to a different subject
_BETWEEN_CLAUSE_BREAK_RE = re.compile(
    r"(?:,\s*(?:and|or|while|whereas|vs\.?|versus)\b|\b(?:while|whereas|versus|vs\.?|alongside)\b)",
    re.IGNORECASE,
)
_BETWEEN_POST_RANGE_CONJ_RE = re.compile(
    r"(?:,\s*(?:and|or|while|whereas|with)\b|\b(?:and|or|while|whereas|vs\.?|versus|alongside)\s+[A-Za-z])",
    re.IGNORECASE,
)


def _to_decimal(value: float | int | str | Decimal) -> Decimal:
    """Convert numeric input cleanly via ``str()`` to avoid binary float representation drift."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a numeric measurement")
    return Decimal(str(value).replace(",", "").strip())


def round_half_up(value: float | int | str | Decimal, places: int) -> str:
    """Deterministic single-step ``Decimal.ROUND_HALF_UP`` string formatter."""
    if places < 0:
        raise ValueError("places must be >= 0")
    dec = _to_decimal(value)
    quant = Decimal("1") if places == 0 else Decimal(f"1e-{places}")
    rounded = dec.quantize(quant, rounding=ROUND_HALF_UP)
    return format(rounded, "f")


def _normalize_decimal_str(token: str) -> str:
    """Strip commas and normalize scientific notation and ``-0`` -> ``0`` while preserving explicit decimals."""
    cleaned = token.replace(",", "").strip()
    if "e" in cleaned or "E" in cleaned:
        try:
            dec = Decimal(cleaned)
            fixed = format(dec.normalize(), "f")
            if "." in fixed:
                fixed = fixed.rstrip("0").rstrip(".") or "0"
            cleaned = fixed
        except InvalidOperation:
            pass
    if re.fullmatch(r"-0(?:\.0+)?", cleaned):
        return cleaned.lstrip("-")
    return cleaned


def _canonical_number_variants(dec: Decimal) -> set[str]:
    """Build single-step ``ROUND_HALF_UP`` variants at exact precision + 1, 2, 3 dp."""
    out: set[str] = set()
    # Exact string representation (without scientific notation)
    raw_fixed = format(dec.normalize(), "f")
    if "." in raw_fixed:
        raw_fixed = raw_fixed.rstrip("0").rstrip(".") or "0"
    out.add(raw_fixed)

    # Also keep exact raw decimal places if <= 6
    exact_fixed = format(dec, "f")
    out.add(exact_fixed)

    # Integer representations (including comma-separated) if exact integer
    if dec == dec.to_integral_value():
        int_val = int(dec)
        out.add(str(int_val))
        out.add(f"{int_val:,}")

    # Single-step ROUND_HALF_UP at 1, 2, 3 decimal places
    for dp in (1, 2, 3):
        r = round_half_up(dec, dp)
        out.add(r)
        # Also allow stripped trailing zeros on exact rounded representation (e.g., 40.0 -> 40)
        if "." in r:
            stripped = r.rstrip("0").rstrip(".") or "0"
            out.add(stripped)
            try:
                if Decimal(r) == Decimal(r).to_integral_value():
                    out.add(f"{int(Decimal(r)):,}")
            except InvalidOperation:
                pass
    return out


def expand_allowed_decimals(
    value: float | int | str | Decimal,
    *,
    include_pct_scale: bool = False,
) -> tuple[set[str], set[str]]:
    """Return ``(number_forms, pct_forms)`` derived from ``value`` using single-step ROUND_HALF_UP."""
    dec = _to_decimal(value)
    num_forms = _canonical_number_variants(dec)
    pct_forms = set(num_forms)
    if include_pct_scale:
        scaled = dec * Decimal("100")
        pct_forms |= _canonical_number_variants(scaled)
    return num_forms, pct_forms


@dataclass
class ProseNumericFinding:
    """Single deterministic parity defect identified in rendered prose."""

    category: Literal[
        "UNGROUNDED_NUMBER",
        "ROUNDING_DRIFT",
        "UNGROUNDED_NCT",
        "UNGROUNDED_PMID",
        "UNGROUNDED_COORD",
        "DATE_WINDOW_ERROR",
        "SWAPPED_METRIC",
    ]
    taxonomy_code: MistakeTaxonomy
    channel: str
    token: str
    excerpt: str
    reason: str


@dataclass
class ProseNumericAuditResult:
    """Aggregated result of auditing prose numbers, IDs, lab windows, and SI bindings."""

    passed: bool
    findings: list[ProseNumericFinding] = field(default_factory=list)
    checked_numbers_count: int = 0
    checked_nct_ids: list[str] = field(default_factory=list)
    checked_pmids: list[str] = field(default_factory=list)
    checked_coords: list[str] = field(default_factory=list)


@dataclass
class CanonicalTruthIndex:
    """Canonical numeric, coordinate, ID, lab-window, and immune-SI ground truth from ``CaseLedger``."""

    allowed_numbers: set[str] = field(default_factory=set)
    allowed_percentages: set[str] = field(default_factory=set)
    canonical_decimals: list[Decimal] = field(default_factory=list)
    canonical_pct_decimals: list[Decimal] = field(default_factory=list)
    allowed_nct_ids: set[str] = field(default_factory=set)
    allowed_pmids: set[str] = field(default_factory=set)
    allowed_genomic_coords: set[str] = field(default_factory=set)
    allowed_years: set[str] = field(default_factory=set)
    allowed_iso_dates: set[str] = field(default_factory=set)
    lab_audits_by_name: dict[str, LabSeriesAudit] = field(default_factory=dict)
    immune_si_map: dict[str, dict[str, set[Decimal]]] = field(default_factory=dict)

    def add_number(
        self,
        value: float | int | str | Decimal | None,
        *,
        include_pct_scale: bool = False,
        allow_as_pct: bool = False,
    ) -> None:
        if value is None or isinstance(value, bool):
            return
        try:
            dec = _to_decimal(value)
        except (InvalidOperation, ValueError, TypeError):
            return
        if not dec.is_finite():
            return
        self.canonical_decimals.append(dec)
        nums, pcts = expand_allowed_decimals(dec, include_pct_scale=include_pct_scale)
        self.allowed_numbers |= nums
        if include_pct_scale or allow_as_pct:
            self.canonical_pct_decimals.append(dec)
            self.allowed_percentages |= pcts
        if include_pct_scale:
            self.canonical_pct_decimals.append(dec * Decimal("100"))

    def add_date(self, d: date | datetime | None) -> None:
        if d is None:
            return
        iso = d.date().isoformat() if isinstance(d, datetime) else d.isoformat()
        self.allowed_iso_dates.add(iso)
        year_str = str(d.year)
        self.allowed_years.add(year_str)
        self.allowed_numbers.add(year_str)

    def add_coord(self, coord: Optional[str]) -> None:
        if not coord or not coord.strip():
            return
        norm = coord.strip().lower()
        self.allowed_genomic_coords.add(norm)
        # Also allow chr:pos prefix if full chr:pos:ref>alt is provided
        parts = norm.split(":")
        if len(parts) >= 2:
            self.allowed_genomic_coords.add(f"{parts[0]}:{parts[1]}")
            if parts[0].startswith("chr"):
                bare = parts[0][3:]
                self.allowed_genomic_coords.add(f"{bare}:{parts[1]}")
                if len(parts) >= 3:
                    self.allowed_genomic_coords.add(f"{bare}:{parts[1]}:{parts[2]}")

    def ingest_free_text(self, text: Optional[str]) -> None:
        """Index IDs, coordinates, dates, and numbers already grounded inside canonical ledger text."""
        if not text:
            return
        for m in _NCT_RE.finditer(text):
            self.allowed_nct_ids.add(m.group(0).upper())
        for m in _PMID_RE.finditer(text):
            self.allowed_pmids.add(m.group(1))
        for m in _GENOMIC_COORD_RE.finditer(text):
            self.add_coord(m.group(0))
        for m in _ISO_DATE_RE.finditer(text):
            iso = m.group(0)
            self.allowed_iso_dates.add(iso)
            self.allowed_years.add(iso[:4])
            self.allowed_numbers.add(iso[:4])
        masked = _mask_non_measurement_tokens(text)
        for m in _NUMBER_TOKEN_RE.finditer(masked):
            raw_num, pct_sign = m.group(1), m.group(2)
            self.add_number(raw_num, include_pct_scale=False, allow_as_pct=bool(pct_sign))
            if pct_sign:
                self.allowed_percentages.add(_normalize_decimal_str(raw_num))


def _index_pharmacology_gate(index: CanonicalTruthIndex, gate: PharmacologyGateResult) -> None:
    index.add_number(gate.mw_g_mol)
    index.add_number(gate.fu_primary, include_pct_scale=True)
    index.add_number(gate.cmax_u_nm)
    index.add_number(gate.cavg_u_nm)
    index.add_number(gate.potency_nm)
    index.add_number(gate.cmax_u_to_potency_ratio)
    index.add_number(gate.active_metabolite_ratio)
    index.add_number(gate.occ_0atp_upper_bound_pct, allow_as_pct=True)
    if gate.cheng_prusoff_ic50_app_range_nm is not None:
        index.add_number(gate.cheng_prusoff_ic50_app_range_nm[0])
        index.add_number(gate.cheng_prusoff_ic50_app_range_nm[1])
    index.add_number(gate.cns_kpuu_brain)
    if gate.fu_source_ref and gate.fu_source_ref.hydrated_verbatim:
        index.ingest_free_text(gate.fu_source_ref.hydrated_verbatim)
    for item in gate.organ_ddi_germline_collisions:
        index.ingest_free_text(item)
    for item in gate.public_screen_artifact_flags:
        index.ingest_free_text(item)
    for row in gate.faers_audited_pts:
        for val in row.values():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                index.add_number(val)
            elif isinstance(val, str):
                index.ingest_free_text(val)
    for comp in gate.component_gates:
        _index_pharmacology_gate(index, comp)


def _index_trial_card(index: CanonicalTruthIndex, tc: Any) -> None:
    index.allowed_nct_ids.add(tc.nct_id.upper())
    index.add_date(tc.verified_date)
    index.add_number(tc.us_sites_count)
    index.ingest_free_text(tc.title)
    for intr in tc.interventions:
        index.ingest_free_text(intr)
    for val in tc.inclusion_gates.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            index.add_number(val)
        elif isinstance(val, str):
            index.ingest_free_text(val)
    for bullet in (*tc.all_exclusion_bullets, *tc.exclusion_conflicts_with_patient):
        index.ingest_free_text(bullet)
    for sr in tc.sentence_refs:
        index.ingest_free_text(sr.hydrated_verbatim)


def _ledger_has_primary_truth_sources(
    ledger: CaseLedger,
    *,
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
    extra_grounded_texts: Sequence[str] = (),
) -> bool:
    return bool(
        source_sentences
        or extra_grounded_texts
        or ledger.lab_audits
        or ledger.verified_variants
        or ledger.medications
        or ledger.imaging_and_pathology_findings
        or ledger.trial_cards
        or ledger.transcriptome_targets
        or ledger.immunomonitoring_assays
        or ledger.pathology_specimens
        or ledger.prior_radiation_courses
        or ledger.lesion_measurements
        or ledger.response_assessments
    )


def build_canonical_truth_index(
    ledger: CaseLedger,
    *,
    exclude_hypothesis_self_whitelist: bool = True,
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
    extra_grounded_texts: Sequence[str] = (),
) -> CanonicalTruthIndex:
    """Walk canonical Stage 1-3 truth sources of ``CaseLedger`` to assemble allowed numbers/IDs/windows.

    When ``exclude_hypothesis_self_whitelist=True`` (the default), free-text prose inside
    ``ledger.actionable_hypotheses`` (``title``, ``summary``, ``caveat_number_one``, free-text
    falsification strings), ``ledger.disagreement_map``, and ``ledger.ruled_out`` is NEVER
    ingested into ``CanonicalTruthIndex``, preventing Stage 4/6 LLM hallucinations from
    self-whitelisting themselves.
    """
    index = CanonicalTruthIndex()
    index.ingest_free_text(ledger.patient_question)

    if source_sentences:
        for doc_map in source_sentences.values():
            if isinstance(doc_map, Mapping):
                for sent_txt in doc_map.values():
                    if isinstance(sent_txt, str):
                        index.ingest_free_text(sent_txt)

    for extra_txt in extra_grounded_texts:
        if extra_txt:
            index.ingest_free_text(extra_txt)

    # Coverage manifest
    cm = ledger.coverage_manifest
    index.add_date(cm.captured_at_utc)
    for n in (cm.docs_total, cm.docs_extracted, cm.docs_ocr_fallback, cm.tables_total, cm.tables_downloaded):
        index.add_number(n)

    # Patient safety profile
    psp = ledger.patient_safety_profile
    index.ingest_free_text(psp.age_years_or_bracket)
    index.add_number(psp.egfr_ml_min)
    index.add_number(psp.baseline_qtc_ms)
    index.add_number(psp.ecog_ps)
    index.add_number(psp.kps_score)
    index.add_number(psp.weight_kg)
    index.add_number(psp.height_cm)
    index.add_number(psp.bsa_m2)
    index.add_number(psp.cockcroft_gault_crcl_ml_min)
    index.add_number(psp.baseline_lvef_pct, allow_as_pct=True)
    index.ingest_free_text(psp.hepatic_status_summary)
    index.ingest_free_text(psp.platelet_bleeding_risk_note)
    index.ingest_free_text(psp.nci_odwg_hepatic_group)
    index.ingest_free_text(psp.hbv_serology_status)
    index.ingest_free_text(psp.family_cancer_history_summary)
    for entry in (*psp.documented_allergies_hypersensitivities, *psp.germline_predisposition_hazards, *psp.acute_red_flags):
        index.ingest_free_text(entry)

    # Medications
    for med in ledger.medications:
        index.ingest_free_text(med.canonical_name)
        index.ingest_free_text(med.dose_and_schedule)
        index.ingest_free_text(med.source_note)
        index.add_date(med.start_date)
        index.add_date(med.end_date)
        for d in (*med.hold_dates, *med.restart_dates):
            index.add_date(d)

    # Imaging & pathology findings
    for finding in ledger.imaging_and_pathology_findings:
        index.add_date(finding.event_date)
        index.ingest_free_text(finding.summary)
        for key_name, val in finding.measurements.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                k_low = str(key_name).lower()
                is_pct_key = any(tok in k_low for tok in ("pct", "percent", "vaf", "frac", "rate"))
                index.add_number(
                    val,
                    include_pct_scale=(0.0 < float(val) <= 1.0),
                    allow_as_pct=is_pct_key,
                )
            elif isinstance(val, str):
                index.ingest_free_text(val)
        for sr in finding.sentence_refs:
            index.ingest_free_text(sr.hydrated_verbatim)

    # Lab audits (preserve structured by_year and sub_windows for window-drift auditing)
    for audit in ledger.lab_audits:
        index.lab_audits_by_name[audit.canonical_name.upper()] = audit
        index.add_number(audit.merged_series_count)
        for draw in audit.all_draws:
            index.add_date(draw.draw_date)
            index.add_number(draw.value_num)
            index.add_number(getattr(draw, "ref_low", None))
            index.add_number(getattr(draw, "ref_high", None))
            index.ingest_free_text(draw.value_raw)
        for year_key, stats in audit.by_year.items():
            if re.fullmatch(r"(?:19|20)\d{2}", year_key):
                index.allowed_years.add(year_key)
                index.allowed_numbers.add(year_key)
            index.add_number(stats.min_val)
            index.add_number(stats.max_val)
            index.add_number(stats.count)
            for d in stats.dates:
                index.add_date(d)
        for win_key, stats in audit.sub_windows.items():
            for ym in _YEAR_RE.finditer(win_key):
                index.allowed_years.add(ym.group(1))
                index.allowed_numbers.add(ym.group(1))
            index.add_number(stats.min_val)
            index.add_number(stats.max_val)
            index.add_number(stats.count)
            for d in stats.dates:
                index.add_date(d)
        for flag in audit.analytical_offset_flags:
            index.ingest_free_text(flag)

    # Verified variants
    for var in ledger.verified_variants:
        index.add_coord(var.grch38_coord)
        index.add_coord(var.grch37_coord)
        for alt_dp in (var.bam_dna_n_alt_dp, var.bam_dna_t_alt_dp, var.bam_rna_t_alt_dp):
            if alt_dp is not None:
                alt, dp = alt_dp
                index.add_number(alt)
                index.add_number(dp)
                if dp > 0:
                    index.add_number(Decimal(alt) / Decimal(dp), include_pct_scale=True)
        index.add_number(var.mapq_ge60_alt)
        index.add_number(var.unique_frags)
        index.add_number(var.clinvar_review_stars)
        if var.clinvar_vid:
            index.ingest_free_text(var.clinvar_vid)
        index.add_number(var.gnomad_global_af, include_pct_scale=True)
        index.add_number(var.gnomad_max_pop_af, include_pct_scale=True)
        index.add_number(var.gnomad_hom_count)
        for score in var.ag2_tissue_scores.values():
            index.add_number(score)
        for score in var.ag2_lcl_scores.values():
            index.add_number(score)
        if var.gtex_blood_lcl_tpm:
            for tpm in var.gtex_blood_lcl_tpm.values():
                index.add_number(tpm)
        index.add_number(var.vaf_tumor, include_pct_scale=True)
        index.add_number(var.vaf_normal, include_pct_scale=True)
        index.ingest_free_text(var.amp_asco_cap_tier)
        index.ingest_free_text(var.oncokb_level)
        index.ingest_free_text(var.escat_tier)
        for aid in var.civic_assertion_ids:
            index.ingest_free_text(aid)

    # Transcriptome targets
    for rec in ledger.transcriptome_targets:
        index.add_number(rec.value)
        index.add_number(rec.gtex_normal_brain_tpm)
        index.add_number(getattr(rec, "gtex_normal_max_vital_organ_tpm", None))
        index.ingest_free_text(rec.copy_number_context)
        index.ingest_free_text(getattr(rec, "ihc_status", None))

    # Immunomonitoring assays (structured peptide -> subset -> SI map)
    for assay in ledger.immunomonitoring_assays:
        index.add_date(assay.assay_date)
        index.add_number(assay.stimulation_index)
        index.add_number(assay.normal_cutoff)
        index.ingest_free_text(assay.source_ref.hydrated_verbatim)
        pep_key = assay.target_peptide.strip().upper()
        index.immune_si_map.setdefault(pep_key, {}).setdefault(assay.t_cell_subset, set()).add(
            _to_decimal(assay.stimulation_index)
        )

    # Wave 3A structured MDTB records (pathology, radiation, serial lesions, response, workup gaps, pan-tumor biomarkers)
    for spec in ledger.pathology_specimens:
        index.add_date(spec.collection_date)
        index.add_number(spec.tumor_purity_pct, allow_as_pct=True)
        index.ingest_free_text(spec.anatomical_site)
        index.ingest_free_text(spec.procedure_type)
        index.ingest_free_text(spec.histology)
        index.ingest_free_text(spec.grade)
        index.ingest_free_text(spec.decalcification_method)
        index.ingest_free_text(spec.assay_type)
        index.ingest_free_text(spec.notes)

    for rt in ledger.prior_radiation_courses:
        index.add_date(rt.start_date)
        index.add_date(rt.end_date)
        index.add_number(rt.total_dose_gy)
        index.add_number(rt.fractions)
        index.add_number(rt.dose_per_fraction_gy)
        index.ingest_free_text(rt.target_site)
        index.ingest_free_text(rt.modality)
        index.ingest_free_text(rt.prior_oar_constraints_notes)
        index.ingest_free_text(rt.concurrent_systemic_agent)
        index.ingest_free_text(rt.intent)

    for les in ledger.lesion_measurements:
        index.add_date(les.scan_date)
        index.add_number(les.longest_diameter_mm)
        index.add_number(les.perpendicular_diameter_mm)
        index.add_number(les.deauville_score)
        index.add_number(les.suv_max)
        index.ingest_free_text(les.anatomical_site)
        index.ingest_free_text(les.notes)

    for ra in ledger.response_assessments:
        index.add_date(ra.scan_date)
        index.add_date(ra.nadir_date)
        index.add_number(ra.target_lesion_count)
        index.add_number(ra.sld_mm)
        index.add_number(ra.spd_mm2)
        index.add_number(ra.baseline_metric)
        index.add_number(ra.nadir_metric)
        index.add_number(ra.pct_change_from_baseline, allow_as_pct=True)
        index.add_number(ra.pct_change_from_nadir, allow_as_pct=True)
        index.add_number(ra.abs_change_from_nadir_mm)
        index.add_number(ra.deauville_score)
        index.add_number(ra.max_suv)
        index.ingest_free_text(ra.response_call)
        index.ingest_free_text(ra.notes)

    for gap in ledger.workup_completeness_gaps:
        index.ingest_free_text(gap.category)
        index.ingest_free_text(gap.title)
        index.ingest_free_text(gap.rationale)
        index.ingest_free_text(gap.suggested_discussion_prompt)

    for bm in ledger.pan_tumor_biomarker_audit:
        index.ingest_free_text(bm.biomarker)
        index.ingest_free_text(bm.assay_used)
        index.ingest_free_text(bm.observed_value)
        index.ingest_free_text(bm.result_summary)
        index.ingest_free_text(bm.clinical_caveat)
        for cav in bm.histology_and_assay_caveats:
            index.ingest_free_text(cav)
        index.ingest_free_text(bm.therapeutic_context)
        index.ingest_free_text(bm.discussion_cue)

    # Trial cards & deterministic Stage 2A/3B auxiliary tables
    for tc in ledger.trial_cards:
        _index_trial_card(index, tc)

    for cues in (getattr(ledger, "non_trial_access_cues", None) or {}).values():
        if isinstance(cues, Sequence) and not isinstance(cues, (str, bytes)):
            for cue in cues:
                if isinstance(cue, str):
                    index.ingest_free_text(cue)

    for peak_row in getattr(ledger, "medication_peak_audits", None) or ():
        if isinstance(peak_row, Mapping):
            for pv in peak_row.values():
                if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                    index.add_number(pv)
                elif isinstance(pv, str):
                    index.ingest_free_text(pv)

    pharm_alerts = getattr(ledger, "stage2a_pharmacy_alerts", None)
    if isinstance(pharm_alerts, Mapping):
        def _ingest_struct(node: Any) -> None:
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                index.add_number(node)
            elif isinstance(node, str):
                index.ingest_free_text(node)
            elif isinstance(node, Mapping):
                for v in node.values():
                    _ingest_struct(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    _ingest_struct(v)
        _ingest_struct(pharm_alerts)

    # Actionable hypotheses: index ONLY deterministic Stage 3B/5A sub-objects & verified quotes
    # unless exclude_hypothesis_self_whitelist=False is explicitly requested.
    for hyp in ledger.actionable_hypotheses:
        if not exclude_hypothesis_self_whitelist:
            index.ingest_free_text(hyp.title)
            index.ingest_free_text(hyp.summary)
            index.ingest_free_text(hyp.caveat_number_one)
        if hyp.pharmacology_gate is not None:
            _index_pharmacology_gate(index, hyp.pharmacology_gate)
            for extra_pk_attr in ("cmax_total_ng_ml", "cmax_total_um", "ctrough_u_nm"):
                index.add_number(getattr(hyp.pharmacology_gate, extra_pk_attr, None))
        for tc in hyp.trial_cards:
            _index_trial_card(index, tc)
        if hyp.day1_falsification is not None:
            index.add_number(hyp.day1_falsification.turnaround_days)
            if not exclude_hypothesis_self_whitelist:
                index.ingest_free_text(hyp.day1_falsification.assay_or_test)
                index.ingest_free_text(hyp.day1_falsification.numeric_kill_switch)
        for sr in hyp.sentence_refs:
            if sr.provenance == "THIRD_PARTY_AGENT_COMMENT":
                continue
            if source_sentences and sr.doc_id in source_sentences:
                doc_sents = source_sentences[sr.doc_id]
                for sid in sr.sentence_ids:
                    if sid in doc_sents:
                        index.ingest_free_text(doc_sents[sid])
            else:
                index.ingest_free_text(sr.hydrated_verbatim)

    # Disagreement map & ruled_out free text are excluded by default to prevent self-whitelisting
    if not exclude_hypothesis_self_whitelist:
        for row in ledger.disagreement_map:
            for val in row.values():
                if isinstance(val, str):
                    index.ingest_free_text(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, str):
                            index.ingest_free_text(item)
                elif isinstance(val, dict):
                    for sub_v in val.values():
                        if isinstance(sub_v, str):
                            index.ingest_free_text(sub_v)
        for row in ledger.ruled_out:
            for val in row.values():
                if isinstance(val, str):
                    index.ingest_free_text(val)
    else:
        # Even when free-text self-whitelisting is disabled, allow explicit NCT IDs
        # named as ruled-out candidate identifiers so offline local runs can render
        # "Ruled-Out & Debunked Claims" bullets without whitelisting free-text numbers.
        for row in ledger.ruled_out:
            if isinstance(row, Mapping):
                for cand_key in ("candidate", "entity_name", "target_entity", "nct_id", "id"):
                    cand_val = row.get(cand_key)
                    if isinstance(cand_val, str):
                        for m in _NCT_RE.finditer(cand_val):
                            index.allowed_nct_ids.add(m.group(0).upper())
    for step in ledger.attrition_funnel:
        index.add_number(step.n_in)
        index.add_number(step.n_dropped)
        index.add_number(step.n_out)
    for prov in ledger.provenance_attributions:
        index.ingest_free_text(prov.version_or_snapshot_date)
        index.ingest_free_text(prov.disclaimer_text)

    return index


def _blank_span(match: re.Match[str]) -> str:
    """Replace matched span with equal-length spaces (preserving newlines) so char offsets stay aligned."""
    s = match.group(0)
    return "".join("\n" if ch == "\n" else " " for ch in s)


def _mask_non_measurement_tokens(text: str) -> str:
    """Replace URLs, IDs, HGVS, ISO dates, list indices, HLA alleles, and biomedical IDs with equal-length spaces."""
    masked = _URL_RE.sub(_blank_span, text)
    masked = _GENOMIC_COORD_RE.sub(_blank_span, masked)
    masked = _NCT_RE.sub(_blank_span, masked)
    masked = _PMID_RE.sub(_blank_span, masked)
    masked = _ISO_DATE_RE.sub(_blank_span, masked)
    masked = _SENTENCE_REF_RE.sub(_blank_span, masked)
    masked = _HGVS_C_RE.sub(_blank_span, masked)
    masked = _HGVS_P_RE.sub(_blank_span, masked)
    masked = _LIST_OR_HEADING_PREFIX_RE.sub(_blank_span, masked)
    for pat in _STRUCTURAL_TOKEN_RES:
        masked = pat.sub(_blank_span, masked)
    return masked


def _excerpt_around(text: str, start: int, end: int, radius: int = 80) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return " ".join(text[lo:hi].split())


def _is_rounding_drift(
    token_str: str,
    canonical_pool: list[Decimal],
) -> Optional[tuple[Decimal, str]]:
    """Detect whether ``token_str`` is within 1 ULP of a canonical decimal (e.g. double-rounding)."""
    try:
        observed = _to_decimal(token_str)
    except InvalidOperation:
        return None
    if not observed.is_finite():
        return None
    norm = _normalize_decimal_str(token_str)
    places = len(norm.split(".")[1]) if "." in norm else 0
    if places == 0 or places > 3:
        return None
    step = Decimal(f"1e-{places}")
    for cand in canonical_pool:
        if not cand.is_finite():
            continue
        expected = round_half_up(cand, places)
        if expected == norm:
            continue
        diff = abs(observed - Decimal(expected))
        if diff <= step and abs(cand - observed) <= step * Decimal("1.5"):
            return cand, expected
    return None


def _matches_window(
    low: Decimal,
    high: Decimal,
    min_val: float,
    max_val: float,
    *,
    allow_conversion_tol: bool = False,
) -> bool:
    min_d = _to_decimal(min_val)
    max_d = _to_decimal(max_val)
    low_norm = _normalize_decimal_str(format(low, "f"))
    high_norm = _normalize_decimal_str(format(high, "f"))
    if low_norm in _canonical_number_variants(min_d) and high_norm in _canonical_number_variants(max_d):
        return True
    if allow_conversion_tol:
        # Tight tolerance ONLY for cross-unit conversions (e.g. umol/L -> mg/dL via /17.104)
        def _close(obs: Decimal, exp: Decimal) -> bool:
            tol = max(abs(exp) * Decimal("0.015"), Decimal("0.02"))
            return abs(obs - exp) <= tol

        return _close(low, min_d) and _close(high, max_d)
    return False


def _is_valid_numeric_lab_audit(audit: LabSeriesAudit) -> bool:
    """Return True when ``audit`` represents genuine numeric lab measurements rather than narrative text.

    Filters out corrupted qualitative EHR series where a narrative string (e.g. ``"normal at 7"``,
    ``"TP53 mutation"``, ``"Mutant (p.X123Y)"``) had digits spuriously extracted into ``value_num``.
    """
    if not audit.by_year:
        return False
    if not audit.all_draws:
        return True
    numeric_draws = [d for d in audit.all_draws if d.value_num is not None]
    if not numeric_draws:
        return True
    return any(_LEADING_NUMERIC_LAB_RAW_RE.match(d.value_raw or "") for d in numeric_draws)


def _compile_analyte_pattern(label: str) -> re.Pattern[str]:
    clean = label.strip()
    if clean.lower() == "bilirubin":
        # Match bare "bilirubin" ONLY when not explicitly qualified as direct/indirect/conjugated/urine
        return re.compile(
            r"(?<!direct\s)(?<!indirect\s)(?<!conjugated\s)(?<!unconjugated\s)(?<!urine\s)"
            r"\bbilirubin\b"
            r"(?!\s*,?\s*(?:direct|indirect|conjugated|unconjugated|urine)\b)",
            re.IGNORECASE,
        )
    escaped = re.escape(clean)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


def _norm_unit_str(unit: Optional[str]) -> str:
    return (unit or "").strip().lower().replace("μ", "u").replace("µ", "u").replace(" ", "")


def _resolve_audit_and_scale_range(
    candidate_audits: list[LabSeriesAudit],
    low_d: Decimal,
    high_d: Decimal,
    prose_unit: Optional[str],
) -> Optional[tuple[LabSeriesAudit, Decimal, Decimal, bool]]:
    """Select the unit-compatible ``LabSeriesAudit`` and convert ``(low_d, high_d)`` if convertible.

    Returns ``(audit, eff_low, eff_high, was_converted)`` or ``None`` when ``prose_unit`` is
    explicitly incompatible with every candidate audit (preventing false cross-unit / cross-analyte
    comparisons like ``mmol/L`` vs ``g/dL``).
    """
    if not candidate_audits:
        return None

    if not prose_unit:
        best = max(
            candidate_audits,
            key=lambda a: (bool((a.unit_canonical or "").strip()), len(a.all_draws)),
        )
        return best, low_d, high_d, False

    prose_u = _norm_unit_str(prose_unit)
    exact_matches: list[tuple[LabSeriesAudit, Decimal, Decimal, bool]] = []
    convertible_matches: list[tuple[LabSeriesAudit, Decimal, Decimal, bool]] = []
    unitless_matches: list[tuple[LabSeriesAudit, Decimal, Decimal, bool]] = []

    for audit in candidate_audits:
        audit_u_raw = (audit.unit_canonical or "").strip()
        audit_u = _norm_unit_str(audit_u_raw)
        if not audit_u:
            unitless_matches.append((audit, low_d, high_d, False))
            continue
        if prose_u == audit_u:
            exact_matches.append((audit, low_d, high_d, False))
            continue
        # Test conversion using canonical unit normalizer
        conv_lo, res_u_lo = normalize_unit_and_value(
            audit.canonical_name, float(low_d), prose_unit, audit_u_raw
        )
        conv_hi, res_u_hi = normalize_unit_and_value(
            audit.canonical_name, float(high_d), prose_unit, audit_u_raw
        )
        if (
            conv_lo is not None
            and conv_hi is not None
            and _norm_unit_str(res_u_lo) == audit_u
            and _norm_unit_str(res_u_hi) == audit_u
        ):
            c_lo = _to_decimal(conv_lo)
            c_hi = _to_decimal(conv_hi)
            if c_lo == low_d and c_hi == high_d:
                exact_matches.append((audit, c_lo, c_hi, False))
            else:
                convertible_matches.append((audit, c_lo, c_hi, True))

    for bucket in (exact_matches, convertible_matches, unitless_matches):
        if bucket:
            return max(bucket, key=lambda item: len(item[0].all_draws))
    return None


def _has_unmatched_closing_paren(text: str) -> bool:
    """Return True if ``text`` closes a parenthetical that was opened before ``text``."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return True
    return False


def _extract_enclosing_paren_prefix(clause: str, pos: int, max_chars: int = 55) -> str:
    """If `pos` lies inside an open `( ... )` group, return the header text immediately preceding `(`."""
    depth = 0
    for idx in range(pos - 1, -1, -1):
        ch = clause[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                start = max(0, idx - max_chars)
                # Never cross an earlier closing ')' from a separate prior parenthetical
                prev_close = clause.rfind(")", start, idx)
                if prev_close != -1:
                    start = prev_close + 1
                return clause[start:idx]
            depth -= 1
    return ""


def _extract_enclosing_paren_tail(clause: str, pos: int, max_chars: int = 65) -> str:
    """If ``pos`` sits inside an open ``(...)`` in ``clause``, return text from ``pos`` up to matching ``)``."""
    depth = 0
    for ch in clause[:pos]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
    if depth == 0:
        return ""
    cur_depth = 0
    end_idx = min(len(clause), pos + max_chars)
    for idx in range(pos, end_idx):
        ch = clause[idx]
        if ch == "(":
            cur_depth += 1
        elif ch == ")":
            if cur_depth == 0:
                return clause[pos:idx]
            cur_depth -= 1
    return clause[pos:end_idx]


def _split_clauses_respecting_parens(prose: str) -> list[str]:
    """Split prose on newlines, sentence-ending [.!?], and top-level semicolons.

    Semicolons nested inside parentheses (e.g. '(infusion 8; donor_qa_6 [S2])')
    stay inside the enclosing clause so leading date/window headers remain
    attached to subsequent colon-headed lab lists.
    """
    clauses: list[str] = []
    for raw_line in re.split(r"\r?\n+", prose):
        if not raw_line.strip():
            continue
        depth = 0
        start = 0
        n = len(raw_line)
        i = 0
        while i < n:
            ch = raw_line[i]
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch in ".!?" or (ch == ";" and depth == 0):
                j = i + 1
                while j < n and raw_line[j].isspace():
                    j += 1
                if j > i + 1:
                    clauses.append(raw_line[start : i + 1])
                    start = j
                    i = j
                    continue
            i += 1
        if start < n:
            clauses.append(raw_line[start:])
    return clauses


def _audit_lab_date_windows(
    prose: str,
    truth_index: CanonicalTruthIndex,
    channel: str,
) -> list[ProseNumericFinding]:
    """Catch partial-year lab ranges (e.g., ALT 24-30) masquerading as full-year (24-49).

    Uses range-first nearest-analyte ownership with strict clause/conjunction/parenthetical
    boundaries, unit-aware audit disambiguation, and preceding-year scope binding so
    multi-analyte sentences (e.g. ``Bilirubin 0.2-0.7 mg/dL, ALP 66-98 U/L, and albumin
    3.7-4.5 g/dL``) never misattribute ranges across neighboring analytes or trailing years.
    """
    findings: list[ProseNumericFinding] = []
    if not truth_index.lab_audits_by_name:
        return findings

    # 1. Build analyte label -> list[LabSeriesAudit] map from valid numeric audits + standard synonyms
    label_to_audits: dict[str, list[LabSeriesAudit]] = {}
    all_boundary_labels: set[str] = set(_KNOWN_CLINICAL_ANALYTE_BOUNDARIES)

    def _register_label(label: str, audit: LabSeriesAudit) -> None:
        clean = label.strip()
        if len(clean) < 2:
            return
        key = clean.lower()
        bucket = label_to_audits.setdefault(key, [])
        if audit not in bucket:
            bucket.append(audit)
        all_boundary_labels.add(clean)

    for audit in truth_index.lab_audits_by_name.values():
        all_boundary_labels.add(audit.canonical_name)
        spaced = audit.canonical_name.replace("_", " ")
        if spaced != audit.canonical_name:
            all_boundary_labels.add(spaced)
        if not _is_valid_numeric_lab_audit(audit):
            continue
        _register_label(audit.canonical_name, audit)
        if spaced != audit.canonical_name:
            _register_label(spaced, audit)
        syn_spec = DEFAULT_LAB_SYNONYMS.get(audit.canonical_name)
        if syn_spec:
            for alias in syn_spec.get("aliases", []):
                alias_str = str(alias).strip()
                # Skip ultra-short 2-letter aliases (Cr, Ca, TP) to avoid prose false hits
                if len(alias_str) >= 3:
                    _register_label(alias_str, audit)

    if not label_to_audits:
        return findings

    compiled_mentions: list[tuple[re.Pattern[str], list[LabSeriesAudit]]] = []
    seen_lower: set[str] = set()
    for raw_label in sorted(all_boundary_labels, key=lambda s: (-len(s), s.lower())):
        low = raw_label.strip().lower()
        if not low or low in seen_lower:
            continue
        seen_lower.add(low)
        compiled_mentions.append((_compile_analyte_pattern(raw_label), label_to_audits.get(low, [])))

    # 2. Split into sentence/line clauses (splitting on bare newlines so adjacent markdown bullets never merge,
    # while keeping semicolons inside parenthetical citations attached to their enclosing clause)
    clauses = _split_clauses_respecting_parens(prose)
    for clause in clauses:
        if not clause.strip():
            continue
        # Skip hypothetical clinical stop-rule / reference-range / target-range cutoffs (not historical patient lab windows)
        if _REF_OR_STOP_RULE_RE.search(clause) and not _FULL_YEAR_QUALIFIER_RE.search(clause):
            continue

        range_matches = list(_RANGE_RE.finditer(clause))
        if not range_matches:
            continue

        # Collect all non-overlapping analyte mentions in this clause (longest match wins)
        raw_hits: list[tuple[int, int, list[LabSeriesAudit]]] = []
        for pat, audits in compiled_mentions:
            for hm in pat.finditer(clause):
                raw_hits.append((hm.start(), hm.end(), audits))
        if not raw_hits:
            continue

        raw_hits.sort(key=lambda item: (item[0], -(item[1] - item[0]), 0 if item[2] else 1))
        mentions: list[tuple[int, int, list[LabSeriesAudit]]] = []
        for start, end, audits in raw_hits:
            if mentions and start < mentions[-1][1]:
                continue
            mentions.append((start, end, audits))

        prev_range_end = 0
        # Pre-parse numeric ranges in this clause so bimodal oscillating pairs can be cross-checked
        parsed_clause_ranges: list[tuple[re.Match[str], str, str, Decimal, Decimal]] = []
        for rm in range_matches:
            low_str = rm.group(1) if rm.group(1) is not None else rm.group(3)
            high_str = rm.group(2) if rm.group(2) is not None else rm.group(4)
            if low_str is None or high_str is None:
                continue
            try:
                low_d, high_d = _to_decimal(low_str), _to_decimal(high_str)
            except InvalidOperation:
                continue
            if low_d > high_d:
                continue
            if (
                Decimal("1900") <= low_d <= Decimal("2100")
                and Decimal("1900") <= high_d <= Decimal("2100")
                and low_d == low_d.to_integral_value()
                and high_d == high_d.to_integral_value()
                and (high_d - low_d) <= Decimal("50")
                and not _TRAILING_LAB_UNIT_RE.match(clause[rm.end() :])
            ):
                continue
            parsed_clause_ranges.append((rm, low_str, high_str, low_d, high_d))

        for rm, low_str, high_str, low_d, high_d in parsed_clause_ranges:
            cur_prev_range_end = prev_range_end
            prev_range_end = rm.end()

            tail_after_range = clause[rm.end() :]
            head_before_range = clause[: rm.start()]
            # Skip non-lab numeric ranges (durations, ages, DNA mass, tumor dimensions, Grade/Stage/Tier)
            if _NON_LAB_UNIT_AFTER_RE.match(tail_after_range):
                continue
            if _NON_LAB_PREFIX_BEFORE_RE.search(head_before_range):
                continue

            # Determine the single owning analyte mention (nearest preceding mention, else immediate following)
            owner: Optional[tuple[int, int, list[LabSeriesAudit]]] = None
            preceding = [m for m in mentions if m[1] <= rm.start()]
            owner_precedes = True
            if preceding:
                owner = preceding[-1]
            else:
                following = [m for m in mentions if m[0] >= rm.end() and (m[0] - rm.end()) <= 18]
                if following:
                    gap = clause[rm.end() : following[0][0]]
                    if not re.search(r"[,;:()]", gap):
                        owner = following[0]
                        owner_precedes = False

            if owner is None or not owner[2]:
                continue

            o_start, o_end, candidate_audits = owner

            # Enforce strict syntactic / clause / parenthetical boundaries between owner and range
            if owner_precedes:
                between = clause[o_end : rm.start()]
                if len(between) > 65:
                    continue
                if _has_unmatched_closing_paren(between):
                    continue
                if _BETWEEN_CLAUSE_BREAK_RE.search(between):
                    continue
                if cur_prev_range_end > o_end:
                    between_after_prev = clause[cur_prev_range_end : rm.start()]
                    if _BETWEEN_POST_RANGE_CONJ_RE.search(between_after_prev):
                        continue

            # Extract immediate trailing clinical unit (if any) and resolve unit-compatible audit
            unit_m = _TRAILING_LAB_UNIT_RE.match(tail_after_range)
            prose_unit = unit_m.group(1) if unit_m else None
            resolved = _resolve_audit_and_scale_range(candidate_audits, low_d, high_d, prose_unit)
            if resolved is None:
                continue
            audit, eff_low, eff_high, was_converted = resolved

            # Compute tight post-range modifier (never crosses closing ')', next analyte, or new predicate)
            # Include an immediately following parenthetical date qualifier like "98-104 U/L (Jan-Jul 2026)"
            next_analyte_pos = next((m[0] for m in mentions if m[0] >= rm.end()), len(clause))
            post_limit = min(len(clause), rm.end() + 45, next_analyte_pos)
            post_slice = clause[rm.end() : post_limit]
            imm_paren_m = re.match(
                r"^\s*(?:[A-Za-z/%µμ0-9^.*-]{1,16}\s*)?\(([^()]{3,40})\)",
                post_slice,
            )
            if imm_paren_m and (
                _YEAR_RE.search(imm_paren_m.group(1)) or _SUBWINDOW_QUALIFIER_RE.search(imm_paren_m.group(1))
            ):
                post_tight = post_slice[: imm_paren_m.end()]
            else:
                stop_m = _POST_TIGHT_STOP_RE.search(post_slice)
                post_tight = post_slice[: stop_m.start()] if stop_m else post_slice

            # Shared enclosing parenthetical header & tail:
            # e.g. "in Aug-Dec 2026 (ALP 118-141, GGT 48-68, ALT 42-48)" or "(ALT 24-30, AST 22-32 in Aug-Dec 2026)"
            pre_paren = _extract_enclosing_paren_prefix(clause, rm.start(), max_chars=55)
            post_paren = _extract_enclosing_paren_tail(clause, rm.end(), max_chars=65)

            # Immediate local prefix bounded after any preceding range
            seg_start = max(cur_prev_range_end, min(o_start, rm.start() - 45))
            pre_local = clause[seg_start : rm.start()]
            # Include short pre-analyte context (e.g. "Full-year 2026 ALT:") bounded after previous range
            pre_owner_start = max(cur_prev_range_end, o_start - 30)
            pre_with_owner = clause[pre_owner_start : rm.start()]

            # Sub-window tokens from ledger keys (e.g., "2026_aug_dec" -> "aug", "dec")
            sub_tokens: set[str] = set()
            for sw_key in audit.sub_windows:
                for part in re.split(r"[^a-zA-Z]+", sw_key.lower()):
                    if len(part) >= 3:
                        sub_tokens.add(part)

            full_ctx = f"{pre_with_owner} {post_tight}"
            subwin_ctx = f"{pre_paren} {pre_with_owner} {post_tight} {post_paren}"

            # Also recognize colon-headed multi-window list prefixes (e.g. "across 2025, Jan-Jul 2026, and Aug-Dec 2026: ALP ...")
            # Use rfind so leading markdown labels like "- **Clinical Summary:**" do not hide the actual list header colon.
            colon_idx = clause.rfind(":", 0, rm.start())
            colon_header = clause[:colon_idx] if colon_idx != -1 else ""
            has_colon_subwindow = bool(
                colon_header
                and not _FULL_YEAR_QUALIFIER_RE.search(colon_header)
                and (
                    _SUBWINDOW_QUALIFIER_RE.search(colon_header)
                    or _MAY_MONTH_SUBWINDOW_RE.search(colon_header)
                )
            )

            has_local_subwindow = (
                bool(_SUBWINDOW_QUALIFIER_RE.search(subwin_ctx))
                or bool(_MAY_MONTH_SUBWINDOW_RE.search(subwin_ctx))
                or has_colon_subwindow
                or any(
                    re.search(rf"\b{re.escape(tok)}\b", subwin_ctx, re.IGNORECASE)
                    for tok in sub_tokens
                )
            )
            explicit_full_year = bool(_FULL_YEAR_QUALIFIER_RE.search(full_ctx))

            # Check explicit multi-year span (e.g. "Serial 2025-2026 labs ... ALP 92 to 141") first,
            # scanning post_tight, pre_with_owner, and any clause-leading multi-year span not superseded by a later standalone year.
            span_m = _MULTI_YEAR_SPAN_RE.search(post_tight) or _MULTI_YEAR_SPAN_RE.search(pre_with_owner)
            if span_m is None and not explicit_full_year:
                pre_spans = list(_MULTI_YEAR_SPAN_RE.finditer(clause[: rm.start()]))
                if pre_spans:
                    last_span = pre_spans[-1]
                    after_span_text = clause[last_span.end() : rm.start()]
                    # Only apply clause-leading multi-year span when no standalone single year appears after it
                    # (ignoring dated non-lab references like "since Sep 2026" is handled via post/pre precedence)
                    later_single_years = [
                        y for y in _YEAR_RE.findall(after_span_text) if y in audit.by_year
                    ]
                    if not later_single_years:
                        span_m = last_span
            if span_m:
                y1, y2 = int(span_m.group(1)), int(span_m.group(2))
                if y1 < y2:
                    span_stats = [
                        audit.by_year[str(y)]
                        for y in range(y1, y2 + 1)
                        if str(y) in audit.by_year
                    ]
                    if span_stats:
                        union_min = min(s.min_val for s in span_stats)
                        union_max = max(s.max_val for s in span_stats)
                        if _matches_window(
                            eff_low, eff_high, union_min, union_max, allow_conversion_tol=was_converted
                        ):
                            continue
                        all_time_stats = audit.sub_windows.get("all_time")
                        if all_time_stats is not None and _matches_window(
                            eff_low,
                            eff_high,
                            all_time_stats.min_val,
                            all_time_stats.max_val,
                            allow_conversion_tol=was_converted,
                        ):
                            continue
                        findings.append(
                            ProseNumericFinding(
                                category="DATE_WINDOW_ERROR",
                                taxonomy_code="DATE_WINDOW_ERROR",
                                channel=channel,
                                token=f"{audit.canonical_name} {low_str}-{high_str}",
                                excerpt=" ".join(clause.split())[:220],
                                reason=(
                                    f"Lab range {low_str}-{high_str} for {audit.canonical_name} "
                                    f"across {y1}-{y2} does not match canonical {y1}-{y2} window "
                                    f"{union_min:g}-{union_max:g}"
                                ),
                            )
                        )
                        continue

            # Year-scope precedence:
            # 1) explicit year in tight post-range modifier ("3-4 mmol/L in 2025")
            # 2) closest preceding standalone year in the clause (masking multi-year spans and doc slugs like doc-medrec-2026-11)
            # 3) enclosing shared parenthetical year ("(ALT 24-30 U/L, AST 22-32 U/L in Aug-Dec 2026)")
            # 4) single unambiguous trailing year in the clause ("Bilirubin 0.2-0.7 and ALP 66-98 in 2025")
            clause_no_doc_slugs = _DOC_SLUG_YEAR_RE.sub(_blank_span, clause)
            pre_clause_no_spans = _MULTI_YEAR_SPAN_RE.sub(_blank_span, clause_no_doc_slugs[: rm.start()])
            post_years = [y for y in _YEAR_RE.findall(_DOC_SLUG_YEAR_RE.sub(_blank_span, post_tight)) if y in audit.by_year]
            pre_years = [y for y in _YEAR_RE.findall(pre_clause_no_spans) if y in audit.by_year]
            paren_years = [y for y in _YEAR_RE.findall(_DOC_SLUG_YEAR_RE.sub(_blank_span, post_paren)) if y in audit.by_year]
            tight_local_years = [
                y
                for y in _YEAR_RE.findall(_DOC_SLUG_YEAR_RE.sub(_blank_span, f"{pre_with_owner} {post_tight} {post_paren}"))
                if y in audit.by_year
            ]

            if post_years:
                year = post_years[0]
            elif pre_years:
                year = pre_years[-1]
            elif paren_years:
                year = paren_years[0]
            else:
                all_clause_years = [
                    y
                    for y in _YEAR_RE.findall(_MULTI_YEAR_SPAN_RE.sub(_blank_span, clause_no_doc_slugs))
                    if y in audit.by_year
                ]
                unique_clause_years = list(dict.fromkeys(all_clause_years))
                if len(unique_clause_years) == 1:
                    year = unique_clause_years[0]
                else:
                    continue

            full_stats = audit.by_year[year]
            matches_full = _matches_window(
                eff_low,
                eff_high,
                full_stats.min_val,
                full_stats.max_val,
                allow_conversion_tol=was_converted,
            )
            if matches_full:
                continue

            # Check distinct exact-name or prefix-matched sibling audits (e.g. unharmonized "HGB (g/dL)"
            # or legacy unitless "Bilirubin" audit rendered verbatim in the lab ledger).
            mention_key = clause[o_start:o_end].strip().upper()
            matched_sibling = False
            for sib_key, sib_audit in truth_index.lab_audits_by_name.items():
                if sib_audit is audit or year not in sib_audit.by_year:
                    continue
                if sib_key == mention_key or (
                    len(mention_key) >= 3 and sib_key.startswith(f"{mention_key} (")
                ):
                    sib_stats = sib_audit.by_year[year]
                    if _matches_window(
                        eff_low, eff_high, sib_stats.min_val, sib_stats.max_val, allow_conversion_tol=was_converted
                    ):
                        matched_sibling = True
                        break
            if matched_sibling:
                continue

            # Prefer sub-window keys belonging to the target year (or year-less keys) before other years
            ordered_sw = sorted(
                audit.sub_windows.items(),
                key=lambda kv: (
                    0 if kv[0].startswith(f"{year}_") else (1 if not _YEAR_RE.search(kv[0]) else 2),
                    kv[0],
                ),
            )
            matched_sub_key: Optional[str] = None
            for sw_key, sw_stats in ordered_sw:
                if _matches_window(
                    eff_low,
                    eff_high,
                    sw_stats.min_val,
                    sw_stats.max_val,
                    allow_conversion_tol=was_converted,
                ):
                    matched_sub_key = sw_key
                    break

            # Compound year + sub-window span (e.g., "in 2025 and Jan-Jul 2026 (ALP 92-104 U/L, GGT 31-39 U/L)")
            # where the union of by_year[Y1] and a canonical sub_window of Y2 equals the stated range!
            if matched_sub_key is None and has_local_subwindow and not explicit_full_year:
                prefix_years = [
                    y
                    for y in _YEAR_RE.findall(_DOC_SLUG_YEAR_RE.sub(_blank_span, f"{pre_paren} {pre_with_owner}"))
                    if y in audit.by_year
                ]
                uniq_prefix_years = list(dict.fromkeys(prefix_years))
                if len(uniq_prefix_years) >= 2:
                    y_earlier, y_later = uniq_prefix_years[-2], uniq_prefix_years[-1]
                    if int(y_earlier) < int(y_later):
                        earlier_stats = audit.by_year[y_earlier]
                        matched_compound = False
                        for sw_key, sw_stats in audit.sub_windows.items():
                            if not sw_key.startswith(f"{y_later}_"):
                                continue
                            u_lo = min(earlier_stats.min_val, sw_stats.min_val)
                            u_hi = max(earlier_stats.max_val, sw_stats.max_val)
                            if _matches_window(
                                eff_low, eff_high, u_lo, u_hi, allow_conversion_tol=was_converted
                            ):
                                matched_compound = True
                                break
                        if matched_compound:
                            continue

            # Longitudinal all-time trajectory (superset of `year`) cited without claiming full-year `year`
            # (e.g. "Dec 1, 2026 CT ... alongside rising ALP 92 to 141 U/L") is NOT a partial-year truncation!
            if (
                matched_sub_key == "all_time"
                and not explicit_full_year
                and not tight_local_years
            ):
                continue

            # Baseline-to-recent trajectory progression: e.g. "GGT rose from 31 U/L to 48-68 U/L"
            # inside a multi-analyte clause where an earlier baseline draw (e.g. 2025: 31) transitions `to`
            # a canonical late sub-window (2026_aug_dec: 48-68) without claiming full-year 2026!
            if matched_sub_key is not None and not explicit_full_year and not tight_local_years:
                from_to_m = re.search(
                    r"\b(?:rose|increased|drifted|climbed|elevated|progressed|transitioned|fell|dropped|declined)\s+"
                    r"from\s+(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\b[^.;]{0,35}\bto\s*$",
                    pre_with_owner,
                    re.IGNORECASE,
                )
                if from_to_m:
                    try:
                        base_dec = _to_decimal(from_to_m.group(1))
                        matches_prior_baseline = any(
                            _matches_window(base_dec, base_dec, y_st.min_val, y_st.max_val, allow_conversion_tol=was_converted)
                            for y_k, y_st in audit.by_year.items()
                            if y_k != year
                        ) or any(
                            _matches_window(base_dec, base_dec, sw_s.min_val, sw_s.max_val, allow_conversion_tol=was_converted)
                            for sw_k, sw_s in audit.sub_windows.items()
                            if sw_k != matched_sub_key
                        )
                        if matches_prior_baseline:
                            continue
                    except InvalidOperation:
                        pass

            # Complementary phased sub-window trajectory (e.g. "ALP 98-104 to 118-141 U/L" where both halves
            # are distinct canonical sub-windows of `year` and their union equals the canonical full-year window!)
            if matched_sub_key is not None and not explicit_full_year and not has_local_subwindow:
                paired_subwindow_union_ok = False
                for other_rm, _, _, other_lo, other_hi in parsed_clause_ranges:
                    if other_rm.start() == rm.start():
                        continue
                    # Require the companion range to be adjacent for the same analyte (no other analyte between them)
                    gap_lo, gap_hi = (
                        (rm.end(), other_rm.start())
                        if rm.end() <= other_rm.start()
                        else (other_rm.end(), rm.start())
                    )
                    if gap_hi - gap_lo > 20:
                        continue
                    if any(gap_lo <= m[0] < gap_hi for m in mentions):
                        continue
                    u_lo = min(eff_low, other_lo)
                    u_hi = max(eff_high, other_hi)
                    if _matches_window(
                        u_lo, u_hi, full_stats.min_val, full_stats.max_val, allow_conversion_tol=was_converted
                    ):
                        # Verify the partner range itself matches a canonical sub-window of this analyte
                        if any(
                            _matches_window(
                                other_lo,
                                other_hi,
                                sw_s.min_val,
                                sw_s.max_val,
                                allow_conversion_tol=was_converted,
                            )
                            for _, sw_s in ordered_sw
                        ):
                            paired_subwindow_union_ok = True
                            break
                if paired_subwindow_union_ok:
                    continue

            # Bimodal / oscillating split-cluster reporting (e.g. "Potassium oscillated between 4.1-4.2 and 5.9-6.1 in 2026")
            # where both modes are actual observed draws in `year` and their union equals the canonical full-year window!
            if matched_sub_key is None and not explicit_full_year and _BIMODAL_OSCILLATION_RE.search(clause):
                year_draw_vals: set[Decimal] = set()
                for dr in audit.all_draws:
                    if str(dr.draw_date.year) == year and dr.value_num is not None:
                        try:
                            year_draw_vals.add(_to_decimal(dr.value_num))
                        except InvalidOperation:
                            pass
                if (
                    year_draw_vals
                    and any(_matches_window(eff_low, eff_low, float(v), float(v), allow_conversion_tol=was_converted) for v in year_draw_vals)
                    and any(_matches_window(eff_high, eff_high, float(v), float(v), allow_conversion_tol=was_converted) for v in year_draw_vals)
                ):
                    bimodal_union_ok = False
                    for other_rm, _, _, other_lo, other_hi in parsed_clause_ranges:
                        if other_rm.start() == rm.start():
                            continue
                        if (
                            any(_matches_window(other_lo, other_lo, float(v), float(v), allow_conversion_tol=was_converted) for v in year_draw_vals)
                            and any(_matches_window(other_hi, other_hi, float(v), float(v), allow_conversion_tol=was_converted) for v in year_draw_vals)
                        ):
                            u_lo = min(eff_low, other_lo)
                            u_hi = max(eff_high, other_hi)
                            if _matches_window(
                                u_lo, u_hi, full_stats.min_val, full_stats.max_val, allow_conversion_tol=was_converted
                            ):
                                bimodal_union_ok = True
                                break
                    if bimodal_union_ok:
                        continue

            # Case 1: Explicitly labeled full-year OR unqualified year citing a sub-window range!
            if matched_sub_key is not None and (explicit_full_year or not has_local_subwindow):
                findings.append(
                    ProseNumericFinding(
                        category="DATE_WINDOW_ERROR",
                        taxonomy_code="DATE_WINDOW_ERROR",
                        channel=channel,
                        token=f"{audit.canonical_name} {low_str}-{high_str}",
                        excerpt=" ".join(clause.split())[:220],
                        reason=(
                            f"Partial-year sub-window '{matched_sub_key}' ({low_str}-{high_str}) "
                            f"cited as {year} full-year {audit.canonical_name} "
                            f"(canonical {year} range is {full_stats.min_val:g}-{full_stats.max_val:g})"
                        ),
                    )
                )
            elif matched_sub_key is None:
                findings.append(
                    ProseNumericFinding(
                        category="DATE_WINDOW_ERROR",
                        taxonomy_code="DATE_WINDOW_ERROR",
                        channel=channel,
                        token=f"{audit.canonical_name} {low_str}-{high_str}",
                        excerpt=" ".join(clause.split())[:220],
                        reason=(
                            f"Lab range {low_str}-{high_str} for {audit.canonical_name} in {year} "
                            f"does not match canonical {year} window "
                            f"{full_stats.min_val:g}-{full_stats.max_val:g}"
                            + (
                                " or any canonical sub-window"
                                if has_local_subwindow and not explicit_full_year
                                else ""
                            )
                        ),
                    )
                )
    return findings


def _si_matches(observed: Decimal, expected_set: set[Decimal]) -> bool:
    obs_str = _normalize_decimal_str(format(observed, "f"))
    for exp in expected_set:
        if obs_str in _canonical_number_variants(exp):
            return True
    return False


def _find_owner_of_si(
    observed: Decimal,
    immune_si_map: Mapping[str, Mapping[str, set[Decimal]]],
    exclude_peptide: str,
    exclude_subset: str,
) -> Optional[str]:
    for pep, sub_map in immune_si_map.items():
        for subset, vals in sub_map.items():
            if pep == exclude_peptide and subset == exclude_subset:
                continue
            if _si_matches(observed, vals):
                return f"{pep} {subset}"
    return None


def _audit_immunomonitoring_si_swaps(
    prose: str,
    truth_index: CanonicalTruthIndex,
    channel: str,
) -> list[ProseNumericFinding]:
    """Catch swapped ``CD4+``/``CD8+`` Stimulation Indices across peptides or T-cell subsets."""
    findings: list[ProseNumericFinding] = []
    immune_map = truth_index.immune_si_map
    if not immune_map:
        return findings

    reported: set[tuple[str, str, str]] = set()

    def _check_binding(peptide: str, subset: str, val_str: str, context: str) -> None:
        sub_map = immune_map.get(peptide)
        if not sub_map or subset not in sub_map:
            return
        try:
            obs = _to_decimal(val_str)
        except InvalidOperation:
            return
        expected_vals = sub_map[subset]
        if _si_matches(obs, expected_vals):
            return
        dedup_key = (peptide, subset, val_str)
        if dedup_key in reported:
            return
        reported.add(dedup_key)
        expected_fmt = "/".join(sorted(format(v, "f") for v in expected_vals))
        swapped_owner = _find_owner_of_si(obs, immune_map, peptide, subset)
        swap_note = f" ({val_str} belongs to {swapped_owner})" if swapped_owner else ""
        findings.append(
            ProseNumericFinding(
                category="SWAPPED_METRIC",
                taxonomy_code="NUMERIC_DRIFT",
                channel=channel,
                token=f"{peptide} {subset} SI={val_str}",
                excerpt=" ".join(context.split())[:220],
                reason=(
                    f"Swapped or mismatched {subset} SI for {peptide}: prose cites {val_str}, "
                    f"expected {expected_fmt}{swap_note}"
                ),
            )
        )

    # 1. Inspect Markdown tables with CD4+ / CD8+ columns
    lines = prose.splitlines()
    header_seen = False
    cd4_col: Optional[int] = None
    cd8_col: Optional[int] = None
    subset_col: Optional[int] = None
    si_col: Optional[int] = None
    for line in lines:
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            header_seen = False
            cd4_col = cd8_col = subset_col = si_col = None
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            continue
        lower_cells = [c.lower() for c in cells]
        if not header_seen:
            header_seen = True
            if any("cd4" in c or "cd8" in c or "stimulation" in c or re.search(r"\bsi\b", c) for c in lower_cells):
                if any("peptide" in c or "target" in c or "antigen" in c or "subset" in c for c in lower_cells):
                    cd4_col = next((i for i, c in enumerate(lower_cells) if "cd4" in c), None)
                    cd8_col = next((i for i, c in enumerate(lower_cells) if "cd8" in c), None)
                    subset_col = next(
                        (i for i, c in enumerate(lower_cells) if "subset" in c or "t-cell" in c or "t cell" in c),
                        None,
                    )
                    si_col = next(
                        (
                            i
                            for i, c in enumerate(lower_cells)
                            if ("stimulation" in c or re.search(r"\bsi\b", c))
                            and i not in {cd4_col, cd8_col}
                        ),
                        None,
                    )
                    continue

        # Data row inside a table
        row_upper = " ".join(cells).upper()
        matched_peptides = [
            pep
            for pep in immune_map
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(pep)}(?![A-Za-z0-9_])", row_upper)
        ]
        if len(matched_peptides) != 1:
            continue
        pep = matched_peptides[0]
        if cd4_col is not None and cd4_col < len(cells):
            m = re.search(r"\d+(?:\.\d+)?", cells[cd4_col])
            if m:
                _check_binding(pep, "CD4+", m.group(0), stripped)
        if cd8_col is not None and cd8_col < len(cells):
            m = re.search(r"\d+(?:\.\d+)?", cells[cd8_col])
            if m:
                _check_binding(pep, "CD8+", m.group(0), stripped)
        if subset_col is not None and si_col is not None and max(subset_col, si_col) < len(cells):
            sub_txt = cells[subset_col].upper()
            m = re.search(r"\d+(?:\.\d+)?", cells[si_col])
            if m:
                if "CD4" in sub_txt:
                    _check_binding(pep, "CD4+", m.group(0), stripped)
                elif "CD8" in sub_txt:
                    _check_binding(pep, "CD8+", m.group(0), stripped)

    # 2. Inspect inline prose clauses (e.g. "IDH1 CD4+ SI 2.4", "IDH1 (CD4+/CD8+ SI: 2.4/3.1)")
    clauses = re.split(r"(?<=[.!?\n;])\s+", prose)
    slash_pair_re = re.compile(
        r"(CD[48]\+?)\s*/\s*(CD[48]\+?)\s*(?:SI|stimulation\s+index)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    single_subset_re = re.compile(
        r"(CD4\+|CD8\+)\s*(?:T-?cell\s+)?(?:(?:SI|stimulation\s+index)\s*(?:of|was|is|=|:)?|[:=]\s*(?:SI\s*)?)\s*(\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    for clause in clauses:
        if not clause.strip() or clause.strip().startswith("|"):
            continue
        if not re.search(r"CD[48]\+|stimulation\s+index|\bSI\b", clause, re.IGNORECASE):
            continue
        # Find positions of all known peptides in this clause
        pep_hits: list[tuple[int, int, str]] = []
        for pep in immune_map:
            for pm in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(pep)}(?![A-Za-z0-9_])", clause, re.IGNORECASE):
                pep_hits.append((pm.start(), pm.end(), pep))
        if not pep_hits:
            continue
        pep_hits.sort()

        for idx, (p_start, _p_end, pep) in enumerate(pep_hits):
            seg_end = pep_hits[idx + 1][0] if idx + 1 < len(pep_hits) else len(clause)
            segment = clause[p_start:seg_end]

            # Handle both "CD4+/CD8+ SI: 2.4/3.1" and "CD8+/CD4+ SI: 3.1/2.4"
            slash_matched_spans: list[tuple[int, int]] = []
            for sm in slash_pair_re.finditer(segment):
                first_sub = "CD4+" if sm.group(1).upper().startswith("CD4") else "CD8+"
                second_sub = "CD4+" if sm.group(2).upper().startswith("CD4") else "CD8+"
                if first_sub == second_sub:
                    continue
                slash_matched_spans.append((sm.start(), sm.end()))
                _check_binding(pep, first_sub, sm.group(3), segment)
                _check_binding(pep, second_sub, sm.group(4), segment)

            # Handle "CD4+ SI 2.4" / "CD8+ SI = 3.1"
            for sm in single_subset_re.finditer(segment):
                if any(lo <= sm.start() < hi for lo, hi in slash_matched_spans):
                    continue
                subset = "CD4+" if sm.group(1).upper().startswith("CD4") else "CD8+"
                _check_binding(pep, subset, sm.group(2), segment)

    return findings


def audit_prose_numbers(
    ledger: CaseLedger,
    prose: str,
    *,
    channel: str = "UNKNOWN",
    truth_index: Optional[CanonicalTruthIndex] = None,
    exclude_hypothesis_self_whitelist: bool = True,
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
    extra_grounded_texts: Sequence[str] = (),
) -> ProseNumericAuditResult:
    """Audit rendered prose against ``CaseLedger`` for ungrounded numbers, rounding drift,
    IDs (NCT/PMID/genomic coords), partial-year lab windows, and swapped immunomonitoring SIs.
    """
    index = (
        truth_index
        if truth_index is not None
        else build_canonical_truth_index(
            ledger,
            exclude_hypothesis_self_whitelist=exclude_hypothesis_self_whitelist,
            source_sentences=source_sentences,
            extra_grounded_texts=extra_grounded_texts,
        )
    )
    findings: list[ProseNumericFinding] = []
    checked_ncts: list[str] = []
    checked_pmids: list[str] = []
    checked_coords: list[str] = []

    # 1. NCT ID membership
    for m in _NCT_RE.finditer(prose):
        nct = m.group(0).upper()
        checked_ncts.append(nct)
        if nct not in index.allowed_nct_ids:
            findings.append(
                ProseNumericFinding(
                    category="UNGROUNDED_NCT",
                    taxonomy_code="NUMERIC_DRIFT",
                    channel=channel,
                    token=nct,
                    excerpt=_excerpt_around(prose, m.start(), m.end()),
                    reason=f"NCT identifier '{nct}' is not present in canonical CaseLedger",
                )
            )

    # 2. PMID membership
    for m in _PMID_RE.finditer(prose):
        pmid = m.group(1)
        checked_pmids.append(pmid)
        if pmid not in index.allowed_pmids:
            findings.append(
                ProseNumericFinding(
                    category="UNGROUNDED_PMID",
                    taxonomy_code="NUMERIC_DRIFT",
                    channel=channel,
                    token=f"PMID:{pmid}",
                    excerpt=_excerpt_around(prose, m.start(), m.end()),
                    reason=f"PMID:{pmid} is not present in canonical CaseLedger",
                )
            )

    # 3. Genomic coordinate membership
    for m in _GENOMIC_COORD_RE.finditer(prose):
        coord_raw = m.group(0)
        coord_norm = coord_raw.lower()
        checked_coords.append(coord_raw)
        if coord_norm not in index.allowed_genomic_coords:
            findings.append(
                ProseNumericFinding(
                    category="UNGROUNDED_COORD",
                    taxonomy_code="NUMERIC_DRIFT",
                    channel=channel,
                    token=coord_raw,
                    excerpt=_excerpt_around(prose, m.start(), m.end()),
                    reason=f"Genomic coordinate '{coord_raw}' is not present in canonical CaseLedger",
                )
            )

    # 4. Lab date-window integrity (partial-year vs full-year traps)
    findings.extend(_audit_lab_date_windows(prose, index, channel))

    # 5. Immunomonitoring CD4+/CD8+ SI swap audit
    findings.extend(_audit_immunomonitoring_si_swaps(prose, index, channel))

    # 6. Standalone numeric & percentage membership (with ROUND_HALF_UP drift diagnosis)
    prose_for_num_mask = prose
    if channel.upper() in {"B", "PDF_B"}:
        # Channel B structured Day1Falsification assay rejection cutoffs (e.g. "H-score < 50") are
        # assay thresholds, not patient clinical measurements; mask ONLY the exact rendered
        # `**Numeric Kill-Switch:** <cutoff>` clause on Channel B without whitelisting Channel A.
        for hyp in ledger.actionable_hypotheses:
            d1 = hyp.day1_falsification
            if d1 is not None and d1.numeric_kill_switch and d1.numeric_kill_switch.strip():
                ks_txt = d1.numeric_kill_switch.strip()
                prose_for_num_mask = re.sub(
                    rf"(?:\*\*Numeric\s+Kill-Switch:\*\*|Numeric\s+Kill-Switch:)\s*{re.escape(ks_txt)}",
                    _blank_span,
                    prose_for_num_mask,
                )
    if ledger.case_id and len(ledger.case_id) >= 3:
        prose_for_num_mask = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(ledger.case_id)}(?![A-Za-z0-9_])",
            _blank_span,
            prose_for_num_mask,
        )
    masked = _mask_non_measurement_tokens(prose_for_num_mask)
    checked_numbers_count = 0
    for m in _NUMBER_TOKEN_RE.finditer(masked):
        raw_num, pct_sign = m.group(1), m.group(2)
        checked_numbers_count += 1
        norm = _normalize_decimal_str(raw_num)
        if pct_sign:
            if norm in index.allowed_percentages:
                continue
            drift = _is_rounding_drift(norm, index.canonical_pct_decimals)
            if drift is not None:
                cand, expected = drift
                findings.append(
                    ProseNumericFinding(
                        category="ROUNDING_DRIFT",
                        taxonomy_code="NUMERIC_DRIFT",
                        channel=channel,
                        token=f"{raw_num}%",
                        excerpt=_excerpt_around(prose, m.start(), m.end()),
                        reason=(
                            f"Rounding drift for '{raw_num}%': canonical value {cand} "
                            f"formats to '{expected}%' under single-step Decimal.ROUND_HALF_UP"
                        ),
                    )
                )
            else:
                findings.append(
                    ProseNumericFinding(
                        category="UNGROUNDED_NUMBER",
                        taxonomy_code="NUMERIC_DRIFT",
                        channel=channel,
                        token=f"{raw_num}%",
                        excerpt=_excerpt_around(prose, m.start(), m.end()),
                        reason=f"Percentage '{raw_num}%' is not grounded in canonical CaseLedger",
                    )
                )
        else:
            if norm in index.allowed_numbers:
                continue
            drift = _is_rounding_drift(norm, index.canonical_decimals)
            if drift is not None:
                cand, expected = drift
                findings.append(
                    ProseNumericFinding(
                        category="ROUNDING_DRIFT",
                        taxonomy_code="NUMERIC_DRIFT",
                        channel=channel,
                        token=raw_num,
                        excerpt=_excerpt_around(prose, m.start(), m.end()),
                        reason=(
                            f"Rounding drift for '{raw_num}': canonical value {cand} "
                            f"formats to '{expected}' under single-step Decimal.ROUND_HALF_UP"
                        ),
                    )
                )
            else:
                findings.append(
                    ProseNumericFinding(
                        category="UNGROUNDED_NUMBER",
                        taxonomy_code="NUMERIC_DRIFT",
                        channel=channel,
                        token=raw_num,
                        excerpt=_excerpt_around(prose, m.start(), m.end()),
                        reason=f"Numeric claim '{raw_num}' is not grounded in canonical CaseLedger",
                    )
                )

    return ProseNumericAuditResult(
        passed=(len(findings) == 0),
        findings=findings,
        checked_numbers_count=checked_numbers_count,
        checked_nct_ids=checked_ncts,
        checked_pmids=checked_pmids,
        checked_coords=checked_coords,
    )


def audit_channels_prose_numbers(
    ledger: CaseLedger,
    channel_texts: Mapping[str, str],
    *,
    exclude_hypothesis_self_whitelist: bool = True,
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
    extra_grounded_texts: Sequence[str] = (),
) -> ProseNumericAuditResult:
    """Audit multiple rendered channels (A, B, C) sharing a single ``CanonicalTruthIndex``."""
    truth_index = build_canonical_truth_index(
        ledger,
        exclude_hypothesis_self_whitelist=exclude_hypothesis_self_whitelist,
        source_sentences=source_sentences,
        extra_grounded_texts=extra_grounded_texts,
    )
    all_findings: list[ProseNumericFinding] = []
    total_checked = 0
    all_ncts: list[str] = []
    all_pmids: list[str] = []
    all_coords: list[str] = []

    for channel, text in channel_texts.items():
        res = audit_prose_numbers(ledger, text, channel=channel, truth_index=truth_index)
        all_findings.extend(res.findings)
        total_checked += res.checked_numbers_count
        all_ncts.extend(res.checked_nct_ids)
        all_pmids.extend(res.checked_pmids)
        all_coords.extend(res.checked_coords)

    return ProseNumericAuditResult(
        passed=(len(all_findings) == 0),
        findings=all_findings,
        checked_numbers_count=total_checked,
        checked_nct_ids=all_ncts,
        checked_pmids=all_pmids,
        checked_coords=all_coords,
    )
