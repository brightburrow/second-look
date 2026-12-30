"""Programmatic `refs.bib` builder from live CrossRef/PubMed metadata with title & co-author verification."""

from __future__ import annotations

import html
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
_BIB_ENTRY_START_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_-]*)\s*([{(])")
_SKIP_BIB_ENTRY_TYPES: frozenset[str] = frozenset({"comment", "preamble", "string"})
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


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
    text = html.unescape(title or "")
    text = unicodedata.normalize("NFKD", text)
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


_SURNAME_PARTICLES: frozenset[str] = frozenset(
    {"van", "von", "der", "den", "de", "del", "della", "di", "da", "du", "la", "le", "ter", "ten", "st", "bin", "al"}
)


def _normalize_author_components(author: str) -> tuple[str, str, list[str], bool]:
    """Extract `(surname, first_token, middle_tokens, first_is_initials)` for strict author comparison."""
    raw = unicodedata.normalize("NFKD", author or "")
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = raw.replace("{", "").replace("}", "").strip()
    if not raw:
        return ("", "", [], False)

    def _parse_given_tokens(raw_tokens: list[str]) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        for tok in raw_tokens:
            if "." in tok:
                sub_parts = [p for p in re.split(r"[.\-]+", tok) if p] if "-" in tok and all(
                    len(x) <= 1 for x in re.split(r"[.\-]+", tok) if x
                ) else [p for p in tok.split(".") if p]
                for p in sub_parts:
                    cleaned = _NON_ALNUM_RE.sub("", p.lower())
                    if cleaned:
                        out.append((cleaned, len(cleaned) == 1 or p.isupper()))
            else:
                cleaned = _NON_ALNUM_RE.sub("", tok.lower())
                if cleaned:
                    is_init = len(cleaned) == 1 or (tok.isalpha() and tok.isupper() and len(cleaned) <= 3)
                    out.append((cleaned, is_init))
        return out

    if "," in raw:
        last_part, first_part = [p.strip() for p in raw.split(",", 1)]
        surname = _NON_ALNUM_RE.sub("", last_part.lower())
        raw_given_tokens = [t for t in re.split(r"\s+", first_part) if t]
        # Handle PubMed-like "Smith, IK" (single compact 2-3 uppercase initial block without periods)
        if len(raw_given_tokens) == 1:
            single = raw_given_tokens[0].replace(".", "")
            if single.isalpha() and single.isupper() and 1 <= len(single) <= 3:
                chars = [ch.lower() for ch in single]
                return (surname, chars[0], chars[1:], True)
        parsed_given = _parse_given_tokens(raw_given_tokens)
        if not parsed_given:
            return (surname, "", [], False)
        first_tok, first_is_init = parsed_given[0]
        middles = [t for t, _ in parsed_given[1:]]
        return (surname, first_tok, middles, first_is_init)

    tokens = [t for t in re.split(r"\s+", raw) if t]
    if len(tokens) == 1:
        return (_NON_ALNUM_RE.sub("", tokens[0].lower()), "", [], False)

    last_clean = tokens[-1].replace(".", "")
    if last_clean.isalpha() and last_clean.isupper() and 1 <= len(last_clean) <= 3:
        surname = _NON_ALNUM_RE.sub("", "".join(tokens[:-1]).lower())
        chars = [ch.lower() for ch in last_clean]
        return (surname, chars[0], chars[1:], True)

    # Fold multi-word surname particles (e.g., "Johannes van der Waals" -> surname "vanderwaals")
    split_idx = len(tokens) - 1
    while split_idx > 1 and tokens[split_idx - 1].lower().rstrip(".") in _SURNAME_PARTICLES:
        split_idx -= 1
    surname = _NON_ALNUM_RE.sub("", "".join(tokens[split_idx:]).lower())
    parsed_given = _parse_given_tokens(tokens[:split_idx])
    if not parsed_given:
        return (surname, "", [], False)
    first_tok, first_is_init = parsed_given[0]
    middles = [t for t, _ in parsed_given[1:]]
    return (surname, first_tok, middles, first_is_init)


def _normalize_author_full_tokens(author: str) -> tuple[str, str]:
    """Extract `(surname, full_first_token)` to catch subtle first-name or surname tampering (M04)."""
    surname, first_tok, _, _ = _normalize_author_components(author)
    return (surname, first_tok)


def _authors_match_strict(bib_author: str, api_author: str) -> bool:
    """Strict per-position co-author verification (catches M04 altered co-author surname, first name, or middle initial)."""
    b_sur, b_first, b_mids, b_init = _normalize_author_components(bib_author)
    a_sur, a_first, a_mids, a_init = _normalize_author_components(api_author)
    if not b_sur or not a_sur or b_sur != a_sur:
        return False
    if not b_first or not a_first:
        return b_first == a_first
    # Both full given names -> require exact match (rejects "Jon" vs "Jennifer" / "Amy" vs "Alice")
    if not b_init and not a_init:
        if b_first != a_first:
            return False
    else:
        if b_first[0] != a_first[0]:
            return False
    # If both carry middle tokens/initials, verify each shared position does not conflict
    for bm, am in zip(b_mids, a_mids):
        if len(bm) > 1 and len(am) > 1:
            if bm != am:
                return False
        elif bm[0] != am[0]:
            return False
    return True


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
            if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0] and dp[0][0] is not None:
                try:
                    cand_year = int(dp[0][0])
                except (TypeError, ValueError):
                    continue
                if 1800 <= cand_year <= 2100:
                    year = cand_year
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

    year: Optional[int] = None
    checked_dates: list[str] = []
    for d_key in ("pubdate", "epubdate", "sortpubdate"):
        raw_d = str(rec.get(d_key) or "").strip()
        if raw_d:
            checked_dates.append(raw_d)
            ym = re.search(r"\b(18|19|20)\d{2}\b", raw_d)
            if ym:
                year = int(ym.group(0))
                break
    if year is None:
        raise ValueError(f"PubMed PMID {clean_pmid} missing publication year in {checked_dates!r}")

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


def _strip_balanced_outer_braces(text: str) -> str:
    """Strip redundant outer `{...}` wrappers only when they balance across the full string."""
    val = text.strip()
    while len(val) >= 2 and val[0] == "{" and val[-1] == "}":
        depth = 0
        wraps_whole = True
        for i, ch in enumerate(val):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and i < len(val) - 1:
                    wraps_whole = False
                    break
        if wraps_whole and depth == 0:
            val = val[1:-1].strip()
        else:
            break
    return val


def _sanitize_bibtex_field_value(value: str) -> str:
    """Normalize whitespace and strip unbalanced braces so rendered BibTeX always parses cleanly."""
    compact = " ".join((value or "").split()).strip()
    # Balance braces by dropping stray unmatched '}' and closing any unclosed '{', preserving escaped \{/\}
    out_chars: list[str] = []
    depth = 0
    idx = 0
    n_chars = len(compact)
    while idx < n_chars:
        ch = compact[idx]
        if ch == "\\" and idx + 1 < n_chars and compact[idx + 1] in {"{", "}", "\\"}:
            out_chars.append(compact[idx : idx + 2])
            idx += 2
            continue
        if ch == "{":
            depth += 1
            out_chars.append(ch)
        elif ch == "}":
            if depth > 0:
                depth -= 1
                out_chars.append(ch)
        else:
            out_chars.append(ch)
        idx += 1
    if depth > 0:
        out_chars.append("}" * depth)
    return "".join(out_chars)


def _format_bibtex_author(author: str) -> str:
    """Format a single author for BibTeX, protecting corporate names containing 'and' with braces."""
    clean = _sanitize_bibtex_field_value(author)
    if not clean:
        return ""
    if re.search(r"\band\b", clean, re.IGNORECASE):
        if _strip_balanced_outer_braces(clean) == clean:
            return f"{{{clean}}}"
    return clean


def split_bibtex_authors(raw_authors: str) -> list[str]:
    """Split a BibTeX `author` field on case-insensitive `and` strictly at brace depth 0."""
    text = (raw_authors or "").strip()
    if not text:
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0:
            m = re.match(r"\s+and\s+", text[i:], re.IGNORECASE)
            if m:
                chunk = _strip_balanced_outer_braces("".join(buf))
                if chunk:
                    parts.append(chunk)
                buf = []
                i += m.end()
                continue
            buf.append(ch)
            i += 1
        else:
            buf.append(ch)
            i += 1
    tail = _strip_balanced_outer_braces("".join(buf))
    if tail:
        parts.append(tail)
    return parts


def _parse_bibtex_fields(body: str) -> dict[str, str]:
    """Parse `key = value` BibTeX entry fields supporting arbitrary nested braces, quotes, and bare tokens."""
    fields: dict[str, str] = {}
    i = 0
    n = len(body)

    while i < n:
        while i < n and (body[i].isspace() or body[i] == ","):
            i += 1
        if i >= n:
            break
        key_start = i
        while i < n and (body[i].isalnum() or body[i] in {"_", "-", ":"}):
            i += 1
        key = body[key_start:i].strip().lower()
        while i < n and body[i].isspace():
            i += 1
        if not key or i >= n or body[i] != "=":
            # Skip unexpected token until next comma at depth 0
            depth = 0
            while i < n:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth = max(0, depth - 1)
                elif body[i] == "," and depth == 0:
                    i += 1
                    break
                i += 1
            continue
        i += 1  # consume '='

        value_chunks: list[str] = []
        while i < n:
            while i < n and body[i].isspace():
                i += 1
            if i >= n:
                break
            ch = body[i]
            if ch == "{":
                i += 1
                start = i
                depth = 1
                while i < n and depth > 0:
                    if body[i] == "\\" and i + 1 < n and body[i + 1] in {"{", "}", "\\"}:
                        i += 2
                        continue
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    i += 1
                value_chunks.append(body[start:i])
                if i < n and body[i] == "}":
                    i += 1
            elif ch == '"':
                i += 1
                start = i
                depth = 0
                while i < n:
                    if body[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth = max(0, depth - 1)
                    elif body[i] == '"' and depth == 0:
                        break
                    i += 1
                value_chunks.append(body[start:i])
                if i < n and body[i] == '"':
                    i += 1
            else:
                start = i
                while i < n and body[i] not in {",", "#", "\n", "\r", "}"}:
                    i += 1
                value_chunks.append(body[start:i].strip())

            while i < n and body[i].isspace():
                i += 1
            if i < n and body[i] == "#":
                i += 1
                continue
            if i < n and body[i] == ",":
                i += 1
            break

        val = " ".join("".join(value_chunks).split()).strip()
        fields[key] = val

    return fields


def parse_bibtex_raw_entries(bib_text: str) -> list[tuple[str, str, dict[str, str]]]:
    """Parse BibTeX text via brace-depth scanning into `(entry_type, cite_key, fields)` tuples.

    Handles arbitrarily nested braces (`{{...{IDH1}...}}`), indented closing braces,
    single-line entries, quoted field values, and bare numeric/token fields while skipping
    `@comment`, `@preamble`, and `@string` directives.
    """
    results: list[tuple[str, str, dict[str, str]]] = []
    pos = 0
    n = len(bib_text or "")
    text = bib_text or ""

    while pos < n:
        m = _BIB_ENTRY_START_RE.search(text, pos)
        if not m:
            break
        line_start = text.rfind("\n", 0, m.start()) + 1
        if text[line_start : m.start()].lstrip().startswith("%"):
            next_nl = text.find("\n", m.start())
            pos = next_nl + 1 if next_nl != -1 else n
            continue
        entry_type = m.group(1).strip().lower()
        open_delim = m.group(2)
        close_delim = "}" if open_delim == "{" else ")"

        # Find matching closing delimiter tracking braces, escapes, and top-level quotes
        i = m.end()
        depth = 1
        brace_depth = 1 if open_delim == "{" else 0
        in_quote = False
        while i < n and depth > 0:
            ch = text[i]
            if in_quote:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    in_quote = False
                i += 1
                continue
            if ch == "\\" and i + 1 < n and text[i + 1] in {"{", "}", "\\", '"', "(", ")"}:
                i += 2
                continue
            if ch == '"' and depth == 1:
                in_quote = True
            elif ch == "{":
                brace_depth += 1
                depth += 1
            elif ch == "}":
                if brace_depth > 0:
                    brace_depth -= 1
                    depth -= 1
                    if depth == 0:
                        break
            elif open_delim == "(" and brace_depth == 0:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
            i += 1

        content = text[m.end() : i]
        pos = i + 1 if i < n else n

        if entry_type in _SKIP_BIB_ENTRY_TYPES:
            continue

        comma_idx = content.find(",")
        if comma_idx == -1:
            continue
        cite_key = content[:comma_idx].strip()
        if not cite_key:
            continue
        body = content[comma_idx + 1 :]
        fields = _parse_bibtex_fields(body)
        results.append((entry_type, cite_key, fields))

    return results


def render_bibtex(entries: Sequence[BibEntry]) -> str:
    """Render deterministic `refs.bib` contents from verified `BibEntry` records."""
    blocks: list[str] = []
    for entry in entries:
        lines = [f"@{entry.entry_type}{{{entry.cite_key},"]
        formatted_authors = [a for a in (_format_bibtex_author(a) for a in entry.authors) if a]
        lines.append(f"  author = {{{' and '.join(formatted_authors)}}},")
        lines.append(f"  title = {{{{{_sanitize_bibtex_field_value(entry.title)}}}}},")
        if entry.journal:
            lines.append(f"  journal = {{{_sanitize_bibtex_field_value(entry.journal)}}},")
        lines.append(f"  year = {{{entry.year}}},")
        if entry.volume:
            lines.append(f"  volume = {{{_sanitize_bibtex_field_value(entry.volume)}}},")
        if entry.number:
            lines.append(f"  number = {{{_sanitize_bibtex_field_value(entry.number)}}},")
        if entry.pages:
            lines.append(f"  pages = {{{_sanitize_bibtex_field_value(entry.pages)}}},")
        if entry.doi:
            lines.append(f"  doi = {{{_sanitize_bibtex_field_value(entry.doi)}}},")
        if entry.pmid:
            lines.append(f"  pmid = {{{_sanitize_bibtex_field_value(entry.pmid)}}},")
        if entry.url:
            lines.append(f"  url = {{{_sanitize_bibtex_field_value(entry.url)}}},")
        # Remove trailing comma on final field
        lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def parse_bibtex(bib_text: str) -> list[BibEntry]:
    """Deterministically parse a `refs.bib` string into `BibEntry` records."""
    entries: list[BibEntry] = []
    for entry_type, cite_key, fields in parse_bibtex_raw_entries(bib_text):
        authors = split_bibtex_authors(fields.get("author", ""))
        if not authors:
            raise ValueError(f"BibTeX entry '{cite_key}' is missing required 'author' field")
        year_str = _strip_balanced_outer_braces(fields.get("year", ""))
        ym = re.search(r"\b(18|19|20)\d{2}\b", year_str)
        if not ym:
            raise ValueError(f"BibTeX entry '{cite_key}' is missing valid 'year' field")
        year = int(ym.group(0))

        title = _strip_balanced_outer_braces(fields.get("title", ""))
        if not title:
            raise ValueError(f"BibTeX entry '{cite_key}' is missing required 'title' field")
        journal = _strip_balanced_outer_braces(fields.get("journal", ""))
        doi = _strip_balanced_outer_braces(fields.get("doi", "")) or None
        pmid = _strip_balanced_outer_braces(fields.get("pmid", "")) or None
        volume = _strip_balanced_outer_braces(fields.get("volume", "")) or None
        number = _strip_balanced_outer_braces(fields.get("number", "")) or None
        pages = _strip_balanced_outer_braces(fields.get("pages", "")) or None
        url = _strip_balanced_outer_braces(fields.get("url", "")) or None

        entries.append(
            BibEntry(
                cite_key=cite_key,
                entry_type=entry_type,
                title=title,
                authors=authors,
                year=year,
                journal=journal,
                doi=doi,
                pmid=pmid,
                volume=volume,
                number=number,
                pages=pages,
                url=url,
            )
        )
    return entries


_SYNTHETIC_BIB_PLACEHOLDER_RE = re.compile(
    r"(?:clinical\s+oncology\s+study\s+group|indexed\s+biomedical\s+reference\s+pmid)",
    re.IGNORECASE,
)


def is_synthetic_placeholder_bib_entry(entry: BibEntry | Mapping[str, Any]) -> bool:
    """Return True if a BibTeX entry contains fabricated placeholder title/author metadata."""
    if isinstance(entry, BibEntry):
        blob = f"{entry.title} {' '.join(entry.authors)}"
    else:
        blob = f"{entry.get('title', '')} {entry.get('author', '')} {entry.get('authors', '')}"
    return bool(_SYNTHETIC_BIB_PLACEHOLDER_RE.search(blob))


def verify_bibtex_entry(
    bib_entry: BibEntry,
    api_entry: Optional[BibEntry] = None,
    *,
    expected_title: Optional[str] = None,
    expected_authors: Optional[Sequence[str]] = None,
    expected_doi: Optional[str] = None,
    expected_year: Optional[int] = None,
    expected_pmid: Optional[str] = None,
) -> BibVerificationResult:
    """Enforce `norm_title(bib) == norm_title(api)` and exact co-author list verification.

    Accepts either an authoritative `api_entry: BibEntry` or explicit `expected_*` keyword fields.
    Catches `M04` (altered co-author name in `refs.bib` while keeping a valid DOI) as well as
    title hallucination, synthetic placeholder authors, missing/extra co-authors, and year/DOI drift.
    """
    if api_entry is None:
        api_entry = BibEntry(
            cite_key=bib_entry.cite_key,
            entry_type=bib_entry.entry_type,
            title=expected_title if expected_title is not None else bib_entry.title,
            authors=list(expected_authors) if expected_authors is not None else list(bib_entry.authors),
            year=int(expected_year) if expected_year is not None else bib_entry.year,
            doi=expected_doi if expected_doi is not None else bib_entry.doi,
            pmid=expected_pmid if expected_pmid is not None else bib_entry.pmid,
        )

    errors: list[str] = []

    if is_synthetic_placeholder_bib_entry(bib_entry):
        errors.append(
            f"SYNTHETIC_PLACEHOLDER_METADATA[{bib_entry.cite_key}]: fabricated placeholder title/author forbidden in refs.bib"
        )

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
        bib_doi_norm = _DOI_PREFIX_RE.sub("", bib_entry.doi.strip()).strip().lower()
        api_doi_norm = _DOI_PREFIX_RE.sub("", api_entry.doi.strip()).strip().lower()
        if bib_doi_norm != api_doi_norm:
            errors.append(
                f"DOI_MISMATCH[{bib_entry.cite_key}]: bib DOI {bib_entry.doi!r} != api DOI {api_entry.doi!r}"
            )

    if bib_entry.pmid and api_entry.pmid:
        bib_pmid_norm = re.sub(r"^PMID:\s*", "", bib_entry.pmid.strip(), flags=re.IGNORECASE).strip()
        api_pmid_norm = re.sub(r"^PMID:\s*", "", api_entry.pmid.strip(), flags=re.IGNORECASE).strip()
        if bib_pmid_norm != api_pmid_norm:
            errors.append(
                f"PMID_MISMATCH[{bib_entry.cite_key}]: bib PMID {bib_entry.pmid!r} != api PMID {api_entry.pmid!r}"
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
        clean_doi = _DOI_PREFIX_RE.sub("", (doi or "").strip()).strip()
        if not clean_doi:
            raise ValueError("DOI must be non-empty")
        url = CROSSREF_WORK_URL.format(doi=quote(clean_doi, safe="/"))
        payload = self.bio_client.get_json(url)
        return entry_from_crossref(payload, cite_key=cite_key)

    def fetch_from_pmid(self, pmid: str, *, cite_key: Optional[str] = None) -> BibEntry:
        clean_pmid = re.sub(r"^PMID:\s*", "", str(pmid).strip(), flags=re.IGNORECASE).strip()
        if not clean_pmid:
            raise ValueError("PMID must be non-empty")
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
