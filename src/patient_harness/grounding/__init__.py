"""Stage 3 deterministic `[S#]` sentence indexing, offline ontology tables, and programmatic BibTeX."""

from patient_harness.grounding.bibtex_builder import (
    BibEntry,
    BibTeXBuilder,
    BibVerificationResult,
    normalize_author_key,
    normalize_title,
    parse_bibtex,
    parse_bibtex_raw_entries,
    render_bibtex,
    split_bibtex_authors,
    verify_bibtex_entry,
)
from patient_harness.grounding.ontology_tables import (
    CPIC_PGX_TABLE,
    GLIOMA_BIOMARKER_TABLE,
    HGNC_GENE_TABLE,
    MONDO_DISEASE_TABLE,
    build_compact_ontology_context,
    lookup_cpic_gene,
    lookup_glioma_biomarker,
    lookup_mondo,
    resolve_hgnc_symbol,
)
from patient_harness.grounding.sentence_index import (
    SentenceIndex,
    SentenceRecord,
    split_sentences_with_utf8_offsets,
)

__all__ = [
    "BibEntry",
    "BibTeXBuilder",
    "BibVerificationResult",
    "CPIC_PGX_TABLE",
    "GLIOMA_BIOMARKER_TABLE",
    "HGNC_GENE_TABLE",
    "MONDO_DISEASE_TABLE",
    "SentenceIndex",
    "SentenceRecord",
    "build_compact_ontology_context",
    "lookup_cpic_gene",
    "lookup_glioma_biomarker",
    "lookup_mondo",
    "normalize_author_key",
    "normalize_title",
    "parse_bibtex",
    "parse_bibtex_raw_entries",
    "render_bibtex",
    "resolve_hgnc_symbol",
    "split_bibtex_authors",
    "split_sentences_with_utf8_offsets",
    "verify_bibtex_entry",
]
