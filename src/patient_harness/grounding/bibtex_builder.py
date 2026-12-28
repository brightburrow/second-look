"""Programmatic `refs.bib` builder from live CrossRef/PubMed metadata with title & co-author verification."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.bio_apis.rate_limiter import BioApiClient

CROSSREF_WORK_URL = "https://api.crossref.org/works/{doi}"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\s*")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BIB_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.DOTALL)
_BIB_FIELD_RE = re.compile(r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\"|(\d+))", re.DOTALL)


class BibEntry(BaseModel):
    """Canonical bibliographic entry compiled strictly from authoritative API metadata."""

    model_config = ConfigDict(extra="forbid")

    cite_key: str = Field(min_length=1)
    entry_type: str = "article"
    title: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    year: int = Field(ge=1800, le=2100)
    journal: str = ""
    doi: Optional[str] = None
    pmid: Optional[str] = None
    volume: Optional[str] = None
    number: Optional[str] = None
    pages: Optional[str] = None
    url: Optional[str] = None


class BibVerificationResult(BaseModel):
    """Outcome of strict `norm_title(bib) == norm_title(api)` and exact co-author list verification."""

    model_config = ConfigDict(extra="forbid")

    cite_key: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    title_match: bool
    authors_exact_match: bool
    year_match: bool
    passed: bool
    errors: list[str] = Field(default_factory=list)


def normalize_title(title: str) -> str:
    """Normalize a paper title for strict `norm_title(bib) == norm_title(api)` comparison."""
    text = unicodedata.normalize("NFKD", title or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _HTML_TAG_RE.sub(" ", text)
    text = _LATEX_CMD_RE.sub(" ", text)
    text = text.replace("{", "").replace("}", "")
    text = text.lower()
    text = _NON_ALNUM_RE.sub(" ", text)
    return " ".join(text.split())


def normalize_author_key(author: str) -> tuple[str, str]:
    """Normalize an author name to `(surname, first_initial)` handling `Last, First`, `First Last`, `Last FI`."""
    raw = unicodedata.normalize("NFKD", author or "")
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = raw.replace("{", "").replace("}", "").strip()
    if not raw:
        return ("", "")

    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        surname = _NON_ALNUM_RE.sub("", parts[0].lower())
        given_tokens = [t for t in re.split(r"[\s.-]+", parts[1]) if t]
        first_initial = _NON_ALNUM_RE.sub("", given_tokens[0].lower())[:1] if given_tokens else ""
        return (surname, first_initial)

    tokens = [t for t in re.split(r"\s+", raw) if t]
    if len(tokens) == 1:
        return (_NON_ALNUM_RE.sub("", tokens[0].lower()), "")

    # PubMed style: "Mellinghoff IK" (surname followed by 1-3 uppercase initials without periods)
    last_tok_clean = tokens[-1].replace(".", "")
    if len(tokens) >= 2 and last_tok_clean.isupper() and 1 <= len(last_tok_clean) <= 3:
        surname = _NON_ALNUM_RE.sub("", "".join(tokens[:-1]).lower())
        first_initial = last_tok_clean[0].lower()
        return (surname, first_initial)

    # Standard "First [Middle] Last"
    surname = _NON_ALNUM_RE.sub("", tokens[-1].lower())
    first_initial = _NON_ALNUM_RE.sub("", tokens[0].lower())[:1]
    return (surname, first_initial)


def _normalize_author_full_tokens(author: str) -> tuple[str, str]:
    """Extract `(surname, full_first_token)` to catch subtle first-name or surname tampering (M04)."""
    raw = unicodedata.normalize("NFKD", author or "")
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = raw.replace("{", "").replace("}", "").strip()
    if not raw:
        return ("", "")
    if "," in raw:
        last_part, first_part = [p.strip() for p in raw.split(",", 1)]
        surname = _NON_ALNUM_RE.sub("", last_part.lower())
        first_tokens = [_NON_ALNUM_RE.sub("", t.lower()) for t in re.split(r"[\s.-]+", first_part) if t]
        first_tok = first_tokens[0] if first_tokens else ""
        return (surname, first_tok)

    tokens = [t for t in re.split(r"\s+", raw) if t]
    if len(tokens) == 1:
        return (_NON_ALNUM_RE.sub("", tokens[0].lower()), "")
    last_clean = tokens[-1].replace(".", "")
    if last_clean.isupper() and 1 <= len(last_clean) <= 3:
        surname = _NON_ALNUM_RE.sub("", "".join(tokens[:-1]).lower())
        return (surname, last_clean.lower())
    surname = _NON_ALNUM_RE.sub("", tokens[-1].lower())
    first_tok = _NON_ALNUM_RE.sub("", tokens[0].lower())
    return (surname, first_tok)


def _authors_match_strict(bib_author: str, api_author: str) -> bool:
    """Strict per-position co-author verification (catches M04 altered co-author surname or first name)."""
    b_sur, b_first = _normalize_author_full_tokens(bib_author)
    a_sur, a_first = _normalize_author_full_tokens(api_author)
    if not b_sur or not a_sur or b_sur != a_sur:
        return False
    if not b_first or not a_first:
        return b_first == a_first
    # If both provide full first names (>1 char), require exact match; if one is initial(s), match prefix
    if len(b_first) > 1 and len(a_first) > 1:
        if b_first == a_first:
            return True
        # Handle PubMed multi-initial string like "ik" vs given "ingo"
        if len(a_first) <= 3 and len(b_first) > 3 and b_first.startswith(a_first[0]):
            return True
        if len(b_first) <= 3 and len(a_first) > 3 and a_first.startswith(b_first[0]):
            return True
        return False
    return b_first[0] == a_first[0]


def make_cite_key(authors: Sequence[str], year: int, title: str) -> str:
    """Generate a deterministic ASCII BibTeX citation key."""
    first_surname = normalize_author_key(authors[0])[0] if authors else "anon"
    first_surname = first_surname or "anon"
    stop_words = {"a", "an", "the", "of", "in", "on", "for", "with", "and", "to"}
    title_words = [w for w in normalize_title(title).split() if w not in stop_words]
    first_word = title_words[0] if title_words else "ref"
    return f"{first_surname}{year}{first_word}"


def entry_from_crossref(
    crossref_payload: Mapping[str, Any],
    *,
    cite_key: Optional[str] = None,
) -> BibEntry:
    """Convert a CrossRef `/works/{doi}` JSON payload into a verified `BibEntry`."""
    msg = crossref_payload.get("message") if isinstance(crossref_payload.get("message"), Mapping) else crossref_payload
    raw_titles = msg.get("title") or []
    title = str(raw_titles[0] if isinstance(raw_titles, list) and raw_titles else raw_titles or "").strip()
    if not title:
        raise ValueError("CrossRef payload missing title")

    authors: list[str] = []
    for author_obj in msg.get("author") or []:
        if not isinstance(author_obj, Mapping):
            continue
        family = str(author_obj.get("family") or "").strip()
        given = str(author_obj.get("given") or "").strip()
        if family and given:
            authors.append(f"{family}, {given}")
        elif family:
            authors.append(family)
        elif author_obj.get("name"):
            authors.append(str(author_obj["name"]).strip())
    if not authors:
        raise ValueError("CrossRef payload missing authors")

    year = 0
    for date_key in ("published-print", "published-online", "issued", "created"):
        date_block = msg.get(date_key)
        if isinstance(date_block, Mapping):
            dp = date_block.get("date-parts")
            if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
                year = int(dp[0][0])
                break
    if year < 1800:
        raise ValueError("CrossRef payload missing valid publication year")

    container = msg.get("container-title") or []
    journal = str(container[0] if isinstance(container, list) and container else container or "").strip()
    doi = str(msg.get("DOI") or msg.get("doi") or "").strip() or None
    volume = str(msg.get("volume") or "").strip() or None
    number = str(msg.get("issue") or "").strip() or None
    pages = str(msg.get("page") or "").strip() or None
    url = str(msg.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip() or None

    resolved_key = cite_key or make_cite_key(authors, year, title)
    return BibEntry(
        cite_key=resolved_key,
        entry_type="article",
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        doi=doi,
        volume=volume,
        number=number,
        pages=pages,
        url=url,
    )


def entry_from_pubmed_esummary(
    esummary_payload: Mapping[str, Any],
    pmid: str,
    *,
    cite_key: Optional[str] = None,
) -> BibEntry:
    """Convert a PubMed `esummary.fcgi?db=pubmed&retmode=json` payload into a verified `BibEntry`."""
    clean_pmid = re.sub(r"^PMID:\s*", "", str(pmid).strip(), flags=re.IGNORECASE)
    result_map = esummary_payload.get("result") or {}
    rec = result_map.get(clean_pmid)
    if not isinstance(rec, Mapping):
        raise ValueError(f"PubMed esummary payload missing record for PMID {clean_pmid}")

    title = str(rec.get("title") or "").strip().rstrip(".")
    if not title:
        raise ValueError(f"PubMed PMID {clean_pmid} missing title")

    authors: list[str] = []
    for a in rec.get("authors") or []:
        if isinstance(a, Mapping) and a.get("name"):
            authors.append(str(a["name"]).strip())
        elif isinstance(a, str) and a.strip():
            authors.append(a.strip())
    if not authors:
        raise ValueError(f"PubMed PMID {clean_pmid} missing authors")

    pubdate = str(rec.get("pubdate") or rec.get("epubdate") or "")
    ym = re.search(r"\b(19|20)\d{2}\b", pubdate)
    if not ym:
        raise ValueError(f"PubMed PMID {clean_pmid} missing publication year in {pubdate!r}")
    year = int(ym.group(0))

    doi: Optional[str] = None
    for aid in rec.get("articleids") or []:
        if isinstance(aid, Mapping) and str(aid.get("idtype") or "").lower() == "doi":
            doi = str(aid.get("value") or "").strip() or None
            break

    journal = str(rec.get("fulljournalname") or rec.get("source") or "").strip()
    volume = str(rec.get("volume") or "").strip() or None
    number = str(rec.get("issue") or "").strip() or None
    pages = str(rec.get("pages") or "").strip() or None

    resolved_key = cite_key or make_cite_key(authors, year, title)
    return BibEntry(
        cite_key=resolved_key,
        entry_type="article",
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        doi=doi,
        pmid=clean_pmid,
        volume=volume,
        number=number,
        pages=pages,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{clean_pmid}/",
    )


def render_bibtex(entries: Sequence[BibEntry]) -> str:
    """Render deterministic `refs.bib` contents from verified `BibEntry` records."""
    blocks: list[str] = []
    for entry in entries:
        lines = [f"@{entry.entry_type}{{{entry.cite_key},"]
        lines.append(f"  author = {{{' and '.join(entry.authors)}}},")
        lines.append(f"  title = {{{{{entry.title}}}}},")
        if entry.journal:
            lines.append(f"  journal = {{{entry.journal}}},")
        lines.append(f"  year = {{{entry.year}}},")
        if entry.volume:
            lines.append(f"  volume = {{{entry.volume}}},")
        if entry.number:
            lines.append(f"  number = {{{entry.number}}},")
        if entry.pages:
            lines.append(f"  pages = {{{entry.pages}}},")
        if entry.doi:
            lines.append(f"  doi = {{{entry.doi}}},")
        if entry.pmid:
            lines.append(f"  pmid = {{{entry.pmid}}},")
        if entry.url:
            lines.append(f"  url = {{{entry.url}}},")
        # Remove trailing comma on final field
        lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def parse_bibtex(bib_text: str) -> list[BibEntry]:
    """Deterministically parse a `refs.bib` string into `BibEntry` records."""
    entries: list[BibEntry] = []
    for m in _BIB_ENTRY_RE.finditer(bib_text):
        entry_type = m.group(1).strip().lower()
        cite_key = m.group(2).strip()
        body = m.group(3)
        fields: dict[str, str] = {}
        for fm in _BIB_FIELD_RE.finditer(body):
            key = fm.group(1).strip().lower()
            val = fm.group(2) if fm.group(2) is not None else (fm.group(3) if fm.group(3) is not None else fm.group(4))
            cleaned = " ".join((val or "").split()).strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                cleaned = cleaned[1:-1].strip()
            fields[key] = cleaned

        raw_authors = fields.get("author", "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", raw_authors) if a.strip()]
        year_str = fields.get("year", "0")
        ym = re.search(r"\d{4}", year_str)
        year = int(ym.group(0)) if ym else 1900

        entries.append(
            BibEntry(
                cite_key=cite_key,
                entry_type=entry_type,
                title=fields.get("title", ""),
                authors=authors or ["Unknown"],
                year=year,
                journal=fields.get("journal", ""),
                doi=fields.get("doi") or None,
                pmid=fields.get("pmid") or None,
                volume=fields.get("volume") or None,
                number=fields.get("number") or None,
                pages=fields.get("pages") or None,
                url=fields.get("url") or None,
            )
        )
    return entries


def verify_bibtex_entry(
    bib_entry: BibEntry,
    api_entry: BibEntry,
) -> BibVerificationResult:
    """Enforce `norm_title(bib) == norm_title(api)` and exact co-author list verification.

    Catches `M04` (altered co-author name in `refs.bib` while keeping a valid DOI) as well as
    title hallucination, missing/extra co-authors, and year/DOI drift.
    """
    errors: list[str] = []

    norm_bib_title = normalize_title(bib_entry.title)
    norm_api_title = normalize_title(api_entry.title)
    title_match = bool(norm_bib_title) and (norm_bib_title == norm_api_title)
    if not title_match:
        errors.append(
            f"TITLE_MISMATCH[{bib_entry.cite_key}]: norm_title(bib)={norm_bib_title!r} != norm_title(api)={norm_api_title!r}"
        )

    year_match = bib_entry.year == api_entry.year
    if not year_match:
        errors.append(
            f"YEAR_MISMATCH[{bib_entry.cite_key}]: bib year {bib_entry.year} != api year {api_entry.year}"
        )

    if bib_entry.doi and api_entry.doi:
        if bib_entry.doi.strip().lower() != api_entry.doi.strip().lower():
            errors.append(
                f"DOI_MISMATCH[{bib_entry.cite_key}]: bib DOI {bib_entry.doi!r} != api DOI {api_entry.doi!r}"
            )

    authors_exact_match = True
    if len(bib_entry.authors) != len(api_entry.authors):
        authors_exact_match = False
        errors.append(
            f"COAUTHOR_COUNT_MISMATCH[{bib_entry.cite_key}]: bib has {len(bib_entry.authors)} authors, "
            f"API has {len(api_entry.authors)} authors"
        )
    else:
        for idx, (b_auth, a_auth) in enumerate(zip(bib_entry.authors, api_entry.authors), start=1):
            if not _authors_match_strict(b_auth, a_auth):
                authors_exact_match = False
                errors.append(
                    f"COAUTHOR_MISMATCH[{bib_entry.cite_key}:pos={idx}]: "
                    f"bib author {b_auth!r} != API author {a_auth!r}"
                )

    return BibVerificationResult(
        cite_key=bib_entry.cite_key,
        doi=bib_entry.doi or api_entry.doi,
        pmid=bib_entry.pmid or api_entry.pmid,
        title_match=title_match,
        authors_exact_match=authors_exact_match,
        year_match=year_match,
        passed=len(errors) == 0,
        errors=errors,
    )


class BibTeXBuilder:
    """Programmatic `refs.bib` compiler backed by allowlisted cached CrossRef & PubMed APIs."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def fetch_from_doi(self, doi: str, *, cite_key: Optional[str] = None) -> BibEntry:
        clean_doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        url = CROSSREF_WORK_URL.format(doi=quote(clean_doi, safe="/"))
        payload = self.bio_client.get_json(url)
        return entry_from_crossref(payload, cite_key=cite_key)

    def fetch_from_pmid(self, pmid: str, *, cite_key: Optional[str] = None) -> BibEntry:
        clean_pmid = re.sub(r"^PMID:\s*", "", str(pmid).strip(), flags=re.IGNORECASE)
        payload = self.bio_client.get_json(
            PUBMED_ESUMMARY_URL,
            params={"db": "pubmed", "id": clean_pmid, "retmode": "json"},
        )
        return entry_from_pubmed_esummary(payload, clean_pmid, cite_key=cite_key)

    def build_refs_bib(
        self,
        *,
        dois: Sequence[str] = (),
        pmids: Sequence[str] = (),
    ) -> tuple[list[BibEntry], str]:
        """Fetch authoritative metadata for DOIs and PMIDs and compile verified `refs.bib` text."""
        entries: list[BibEntry] = []
        used_keys: set[str] = set()

        def _dedup_key(entry: BibEntry) -> BibEntry:
            base = entry.cite_key
            key = base
            suffix = 2
            while key in used_keys:
                key = f"{base}_{suffix}"
                suffix += 1
            used_keys.add(key)
            return entry.model_copy(update={"cite_key": key})

        for doi in dois:
            entries.append(_dedup_key(self.fetch_from_doi(doi)))
        for pmid in pmids:
            entries.append(_dedup_key(self.fetch_from_pmid(pmid)))

        return entries, render_bibtex(entries)

    def verify_bib_text(self, bib_text: str) -> list[BibVerificationResult]:
        """Parse a `refs.bib` file and verify every entry against live/cached CrossRef or PubMed metadata."""
        parsed = parse_bibtex(bib_text)
        results: list[BibVerificationResult] = []
        for entry in parsed:
            if entry.doi:
                api_entry = self.fetch_from_doi(entry.doi, cite_key=entry.cite_key)
                results.append(verify_bibtex_entry(entry, api_entry))
            elif entry.pmid:
                api_entry = self.fetch_from_pmid(entry.pmid, cite_key=entry.cite_key)
                results.append(verify_bibtex_entry(entry, api_entry))
            else:
                results.append(
                    BibVerificationResult(
                        cite_key=entry.cite_key,
                        title_match=False,
                        authors_exact_match=False,
                        year_match=False,
                        passed=False,
                        errors=[
                            f"MISSING_IDENTIFIER[{entry.cite_key}]: BibTeX entry lacks both DOI and PMID for API verification"
                        ],
                    )
                )
        return results
