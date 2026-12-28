"""Deterministic Stage 5B draft deliverable builders, 300-DPI figures, and Stage 7 sealing."""

from patient_harness.builders.figure_builder import (
    FAERS_NON_SIG_COLOR,
    FAERS_REPORTING_BIAS_FOOTNOTE,
    build_all_figures,
    build_faers_volcano_figure,
    build_lab_trajectory_figure,
)
from patient_harness.builders.render_deliverables import (
    DraftBundle,
    SealedDelivery,
    build_default_bibtex,
    render_draft_deliverables,
    render_markdown_to_pdf,
    seal_verified_deliverables,
    verify_bibtex_metadata,
    verify_sha256sums,
)

__all__ = [
    "FAERS_NON_SIG_COLOR",
    "FAERS_REPORTING_BIAS_FOOTNOTE",
    "DraftBundle",
    "SealedDelivery",
    "build_all_figures",
    "build_default_bibtex",
    "build_faers_volcano_figure",
    "build_lab_trajectory_figure",
    "render_draft_deliverables",
    "render_markdown_to_pdf",
    "seal_verified_deliverables",
    "verify_bibtex_metadata",
    "verify_sha256sums",
]
