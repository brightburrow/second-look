"""Deterministic `[S1]..[SN]` sentence-boundary compiler with UTF-8 byte offsets and programmatic hydration."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.policy import wrap_untrusted_source
from patient_harness.schemas.contracts import SentenceRef

ProvenanceKind = Literal[
    "CLINICAL_RECORD",
    "DONOR_VERIFIED_UPDATE",
    "BIO_API_GROUNDED",
    "THIRD_PARTY_AGENT_COMMENT",
]

# Abbreviations / tokens that must NOT trigger a sentence split on their trailing period.
_NON_BREAKING_ABBREV: frozenset[str] = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "vs",
        "eg",
        "e.g",
        "ie",
        "i.e",
        "al",
        "fig",
        "figs",
        "no",
        "nos",
        "ref",
        "refs",
        "sec",
        "vol",
        "approx",
        "inc",
        "ltd",
        "jr",
        "sr",
        "st",
        "u.s",
        "u.s.a",
    }
)

_SINGLE_LETTER_BREAK_PREFIXES: frozenset[str] = frozenset(
    {
        "stage",
        "grade",
        "type",
        "group",
        "arm",
        "phase",
        "cohort",
        "class",
        "vitamin",
        "hepatitis",
        "level",
        "part",
        "section",
        "appendix",
        "figure",
        "table",
        "exon",
        "lane",
        "channel",
        "tier",
        "point",
    }
)

# Candidate sentence-ending punctuation followed by whitespace (or end of line).
_CANDIDATE_END_RE = re.compile(r"([.!?]+[\"”'\)\]]*)(?=\s+|$)")


class SentenceRecord(BaseModel):
    """Single compiled sentence `[S#]` with exact UTF-8 byte offsets into its source document."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    sentence_idx: int = Field(ge=1)
    text: str = Field(min_length=1)
    utf8_start: int = Field(ge=0)
    utf8_end: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)
    provenance: ProvenanceKind = "BIO_API_GROUNDED"

    @property
    def label(self) -> str:
        return f"[S{self.sentence_idx}]"


def _char_to_utf8_offset(text: str, char_idx: int) -> int:
    return len(text[:char_idx].encode("utf-8"))


def _is_non_breaking_period(text: str, punct_start: int, punct_end: int) -> bool:
    """Return True if the period at `[punct_start:punct_end]` is an abbreviation, decimal, or HGVS prefix."""
    punct = text[punct_start:punct_end]
    if not punct.startswith("."):
        return False

    # Decimal number like 14.93 or version like v2.11 (no whitespace after period handled by regex,
    # but handle cases like "1." numbered list prefix when followed by short space + text).
    if punct_start > 0 and text[punct_start - 1].isdigit():
        # Check if this is a standalone list number at start of line like "1. "
        line_start = text.rfind("\n", 0, punct_start) + 1
        prefix_on_line = text[line_start:punct_start].strip()
        if prefix_on_line.isdigit() and len(prefix_on_line) <= 3:
            return True

    # Look back for the token immediately preceding the period
    lookback = text[max(0, punct_start - 15) : punct_start]
    m = re.search(r"([A-Za-z](?:[A-Za-z.]*[A-Za-z])?)$", lookback)
    if m:
        token = m.group(1).lower()
        if token in _NON_BREAKING_ABBREV:
            return True
        # Single-letter uppercase middle initial like "J. Smith" (NOT "/L.", "5 g.", "Stage A.", etc.)
        if len(token) == 1 and text[punct_start - 1].isupper():
            before_pos = punct_start - 1
            if before_pos == 0 or text[before_pos - 1].isspace():
                prev_word_m = re.search(r"([A-Za-z]+)\s+$", text[:before_pos])
                if prev_word_m and prev_word_m.group(1).lower() in _SINGLE_LETTER_BREAK_PREFIXES:
                    return False
                after = text[punct_end:].lstrip()
                if after and after[0].isupper():
                    return True

    # Handle "et al." explicitly
    if lookback.lower().endswith("et al"):
        return True

    return False


def split_sentences_with_utf8_offsets(
    raw_text: str,
    *,
    source_id: str = "doc",
    provenance: ProvenanceKind = "BIO_API_GROUNDED",
) -> list[SentenceRecord]:
    """Deterministically compile `raw_text` into `[S1]..[SN]` with exact UTF-8 byte offsets & SHA-256.

    Invariant: for every returned `rec`,
      `raw_text.encode("utf-8")[rec.utf8_start:rec.utf8_end].decode("utf-8") == rec.text`
    """
    if not raw_text or not raw_text.strip():
        return []

    raw_bytes = raw_text.encode("utf-8")
    n = len(raw_text)
    spans: list[tuple[int, int]] = []

    # Process paragraph-by-paragraph (blank-line delimited) while preserving exact char offsets in raw_text.
    para_iter = list(re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", raw_text))
    for para_match in para_iter:
        p_start, p_end = para_match.span()
        seg_start = p_start

        for m in _CANDIDATE_END_RE.finditer(raw_text, p_start, p_end):
            punct_start, punct_end = m.span()
            if _is_non_breaking_period(raw_text, punct_start, punct_end):
                continue

            # Advance past trailing whitespace after punctuation to check next token
            next_idx = punct_end
            while next_idx < p_end and raw_text[next_idx].isspace():
                next_idx += 1

            # Split at sentence boundary if at paragraph end OR next token starts a new sentence
            # (capital letter, digit, quote, bracket, or newline).
            has_newline = "\n" in raw_text[punct_end:next_idx]
            next_starts_sentence = (
                next_idx >= p_end
                or has_newline
                or raw_text[next_idx].isupper()
                or raw_text[next_idx].isdigit()
                or raw_text[next_idx] in {'"', "“", "'", "(", "[", "-"}
            )
            if not next_starts_sentence:
                continue

            # Trim leading/trailing whitespace strictly inside [seg_start, punct_end]
            s_lo = seg_start
            while s_lo < punct_end and raw_text[s_lo].isspace():
                s_lo += 1
            s_hi = punct_end
            while s_hi > s_lo and raw_text[s_hi - 1].isspace():
                s_hi -= 1
            if s_hi > s_lo:
                spans.append((s_lo, s_hi))
            seg_start = next_idx

        # Trailing text in paragraph without terminal punctuation
        if seg_start < p_end:
            s_lo = seg_start
            while s_lo < p_end and raw_text[s_lo].isspace():
                s_lo += 1
            s_hi = p_end
            while s_hi > s_lo and raw_text[s_hi - 1].isspace():
                s_hi -= 1
            if s_hi > s_lo:
                spans.append((s_lo, s_hi))

    records: list[SentenceRecord] = []
    for idx, (c_start, c_end) in enumerate(spans, start=1):
        u_start = _char_to_utf8_offset(raw_text, c_start)
        u_end = _char_to_utf8_offset(raw_text, c_end)
        exact_bytes = raw_bytes[u_start:u_end]
        exact_text = exact_bytes.decode("utf-8")
        records.append(
            SentenceRecord(
                source_id=source_id,
                sentence_idx=idx,
                text=exact_text,
                utf8_start=u_start,
                utf8_end=u_end,
                sha256=hashlib.sha256(exact_bytes).hexdigest(),
                provenance=provenance,
            )
        )
    return records


class SentenceIndex:
    """In-memory `[S1]..[SN]` evidence store for programmatic `SentenceRef` hydration.

    Guarantees LLMs emit only `(source_id, sentence_ids)` while Python hydrates exact verbatim
    substrings, UTF-8 byte spans, and SHA-256 digests directly from source bytes.
    """

    def __init__(self) -> None:
        self._raw_docs: dict[str, str] = {}
        self._provenance: dict[str, ProvenanceKind] = {}
        self._records: dict[str, list[SentenceRecord]] = {}
        self._by_idx: dict[str, dict[int, SentenceRecord]] = {}

    def index_document(
        self,
        source_id: str,
        raw_text: str,
        *,
        provenance: ProvenanceKind = "BIO_API_GROUNDED",
    ) -> list[SentenceRecord]:
        """Compile and store `[S1]..[SN]` sentences for `source_id`."""
        clean_id = source_id.strip()
        if not clean_id:
            raise ValueError("source_id must be non-empty")
        records = split_sentences_with_utf8_offsets(
            raw_text,
            source_id=clean_id,
            provenance=provenance,
        )
        self._raw_docs[clean_id] = raw_text
        self._provenance[clean_id] = provenance
        self._records[clean_id] = records
        self._by_idx[clean_id] = {r.sentence_idx: r for r in records}
        return records

    def has_document(self, source_id: str) -> bool:
        return source_id in self._records

    def get_records(self, source_id: str) -> list[SentenceRecord]:
        if source_id not in self._records:
            raise KeyError(f"Unknown source_id in SentenceIndex: {source_id!r}")
        return list(self._records[source_id])

    def get_sentence(self, source_id: str, sentence_idx: int) -> SentenceRecord:
        if source_id not in self._by_idx:
            raise KeyError(f"Unknown source_id in SentenceIndex: {source_id!r}")
        doc_map = self._by_idx[source_id]
        if sentence_idx not in doc_map:
            raise KeyError(
                f"Sentence index S{sentence_idx} not found in '{source_id}' "
                f"(valid range: 1..{len(doc_map)})"
            )
        return doc_map[sentence_idx]

    def format_for_prompt(
        self,
        source_id: str,
        *,
        sentence_ids: Optional[Sequence[int]] = None,
        wrap_untrusted: Optional[bool] = None,
    ) -> str:
        """Render indexed `[S1]..[SN]` block for LLM prompt injection, delimiting untrusted text."""
        records = (
            [self.get_sentence(source_id, sid) for sid in sentence_ids]
            if sentence_ids is not None
            else self.get_records(source_id)
        )
        body = "\n".join(f"[S{r.sentence_idx}] {r.text}" for r in records)
        prov = self._provenance[source_id]
        should_wrap = (
            wrap_untrusted
            if wrap_untrusted is not None
            else (prov == "THIRD_PARTY_AGENT_COMMENT")
        )
        if should_wrap:
            return wrap_untrusted_source(body, source_label=prov)
        return body

    def hydrate_ref(
        self,
        source_id: str,
        sentence_ids: int | Sequence[int],
    ) -> SentenceRef:
        """Programmatically hydrate a `SentenceRef` from `(source_id, sentence_ids)`.

        Never trusts LLM-transcribed quote strings — always reconstructs exact text, UTF-8 byte
        span, and SHA-256 directly from the compiled index.
        """
        if isinstance(sentence_ids, bool):
            raise TypeError("sentence_ids must be an int or sequence of ints, not bool")
        if isinstance(sentence_ids, int):
            ids = [sentence_ids]
        else:
            ids = []
            for item in sentence_ids:
                if isinstance(item, bool):
                    raise TypeError("sentence_ids entries must be ints, not bool")
                ids.append(int(item))
        if not ids:
            raise ValueError("sentence_ids must contain at least one 1-based sentence index")

        records = [self.get_sentence(source_id, sid) for sid in ids]
        # Join in the exact format verified by Stage 6A preflight_gate.check_verbatim_quotes
        hydrated = " ".join(r.text.strip() for r in records)
        span_start = min(r.utf8_start for r in records)
        span_end = max(r.utf8_end for r in records)
        digest = hashlib.sha256(hydrated.encode("utf-8")).hexdigest()
        return SentenceRef(
            doc_id=source_id,
            sentence_ids=ids,
            provenance=self._provenance[source_id],
            hydrated_verbatim=hydrated,
            utf8_byte_span=(span_start, span_end),
            sha256=digest,
        )

    def verify_ref(self, ref: SentenceRef) -> tuple[bool, str]:
        """Verify that a `SentenceRef`'s verbatim quote, UTF-8 span, and SHA-256 match the index."""
        try:
            expected = self.hydrate_ref(ref.doc_id, ref.sentence_ids)
        except KeyError as exc:
            return False, str(exc)

        if ref.provenance != expected.provenance:
            return (
                False,
                f"Provenance mismatch for {ref.doc_id} S{ref.sentence_ids}: "
                f"got {ref.provenance!r}, expected {expected.provenance!r}",
            )
        if ref.hydrated_verbatim is None:
            return False, f"SentenceRef {ref.doc_id} S{ref.sentence_ids} missing hydrated_verbatim"
        if ref.hydrated_verbatim.strip() != (expected.hydrated_verbatim or "").strip():
            return (
                False,
                f"Verbatim mismatch for {ref.doc_id} S{ref.sentence_ids} (possible shifted [S#] or truncation)",
            )
        if ref.utf8_byte_span is not None and ref.utf8_byte_span != expected.utf8_byte_span:
            return (
                False,
                f"UTF-8 byte span mismatch for {ref.doc_id} S{ref.sentence_ids}: "
                f"got {ref.utf8_byte_span}, expected {expected.utf8_byte_span}",
            )
        if ref.sha256 is not None and ref.sha256 != expected.sha256:
            return (
                False,
                f"SHA-256 mismatch for {ref.doc_id} S{ref.sentence_ids}: "
                f"got {ref.sha256}, expected {expected.sha256}",
            )
        return True, "OK"

    def export_source_sentences_map(self) -> dict[str, dict[int, str]]:
        """Export `{doc_id: {sentence_idx: text}}` directly compatible with Stage 6A `run_preflight_gate`."""
        return {
            doc_id: {r.sentence_idx: r.text for r in recs}
            for doc_id, recs in self._records.items()
        }
