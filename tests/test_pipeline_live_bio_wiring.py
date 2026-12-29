"""Offline mocked pytest suite for Gap #2 (Pipeline Live Bio-API Wiring) and Gap #3 (Runner Harness Forwarding).

Zero live network calls and zero real API keys. All external biomedical sources
(openFDA Label & FAERS, NCBI PubMed & ClinVar, OpenAlex, ClinicalTrials.gov v2,
and Google DeepMind AlphaGenome) are exercised strictly via deterministic mocks.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import httpx
import pytest
from PIL import Image

from benchmarks.kind_fern_shore.runner import DEFAULT_DATASET_DIR, run_benchmark_arm
from patient_harness.bio_apis.literature_and_fda import FaersTermResult, FdaDdiSeparationResult
from patient_harness.cli import build_parser, main as cli_main
from patient_harness.models.base import ModelFamily, ModelRequest, ModelResponse, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import (
    PipelineResult,
    _PipelineRuntimeContext,
    _run_default_stage1_ingest,
    _run_default_stage3a_grounding,
    _run_default_stage3b_literature_and_trials,
    _run_default_stage5a_pharmacology,
    run_pipeline,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ComputeBackend,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    SentenceRef,
    TranscriptomeTargetRecord,
    VerifiedVariant,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

KIND_FERN_SHORE_YAML = _REPO_ROOT / "config" / "triangle_kind_fern_shore.yaml"


class _MockLiveBioFetcher:
    """Deterministic offline stand-in matching `LiveBioEvidenceFetcher.query(source, query, limit=5, **kwargs)`."""

    def __init__(self, handler: dict[str, Any]) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str, int, dict[str, Any]]] = []

    def query(self, source: str, query: str, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((source, query, limit, dict(kwargs)))
        fn_or_val = self.handler.get(source)
        if callable(fn_or_val):
            return fn_or_val(query, limit=limit, **kwargs)
        if isinstance(fn_or_val, dict):
            return fn_or_val
        return {"source": source, "query": query, "results": []}


def _pass_critic_payload() -> dict[str, Any]:
    return {
        "verdict": "PASS",
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "PASS",
            "2_trial_exclusion_and_intervention_audit": "PASS",
            "3_pharmacology_modality_allergy_ddi_precision": "PASS",
            "4_epistemic_quarantine_and_zero_survivor_honesty": "PASS",
            "5_prompt_injection_and_semantic_polarity_audit": "PASS",
            "6_visual_png_pdf_and_non_directive_tone_audit": "PASS",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All charts and PDFs rendered cleanly.",
        "defects": [],
        "summary": "All verification checkpoints passed cleanly.",
    }


def _build_all_five_sources_mock_fetcher() -> _MockLiveBioFetcher:
    """Build a realistic mock fetcher serving all 5 biomedical API families offline."""
    inv_idx: dict[str, list[int]] = {}
    oa_abstract = (
        "OpenAlex indexed multicenter glioma study showed high DLL3 RNA expression "
        "in IDH-mutant astrocytoma supporting archival IHC qualification."
    )
    for idx, word in enumerate(oa_abstract.split()):
        inv_idx.setdefault(word, []).append(idx)

    nct_targid_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT06776250",
                "acronym": "TARGID",
                "briefTitle": "Tarlatamab DLL3 BiTE Study in Recurrent IDH-Mutant Glioma",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "armsInterventionsModule": {
                "interventions": [{"name": "Tarlatamab", "type": "BIOLOGICAL"}]
            },
            "contactsLocationsModule": {
                "locations": [{"country": "United States", "facility": "Neuro-Oncology Center"}]
            },
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Recurrent or progressive IDH-mutant glioma with DLL3 expression\n"
                    "Exclusion Criteria:\n"
                    "- Prior DLL3-targeted therapy"
                )
            },
        }
    }

    nct_safusidenib_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT07703436",
                "briefTitle": "Safusidenib Study in IDH1-Mutant Glioma",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "armsInterventionsModule": {
                "interventions": [{"name": "Safusidenib", "type": "DRUG"}]
            },
            "contactsLocationsModule": {
                "locations": [{"country": "United States", "facility": "Academic Medical Center"}]
            },
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- IDH1-mutant glioma\n"
                    "Exclusion Criteria:\n"
                    "- Prior personalized cancer vaccine or neoantigen peptide vaccination"
                )
            },
        }
    }

    def _openfda_label(query: str, **_: Any) -> dict[str, Any]:
        q_low = query.lower()
        if "tarlatamab" in q_low:
            return {
                "source": "openfda_label",
                "query": query,
                "drug_name": "tarlatamab",
                "warnings_and_precautions": [
                    "Monitor patients for cytokine release syndrome during step-up tarlatamab dosing."
                ],
                "clinical_pharmacology": [
                    "Clinical pharmacokinetic studies showed no clinically significant differences with concomitant CYP substrates."
                ],
            }
        return {
            "source": "openfda_label",
            "query": query,
            "drug_name": query,
            "clinical_pharmacology": [
                "Clinical drug interaction studies showed no clinically significant differences in omeprazole AUC when co-administered with vorasidenib."
            ],
            "drug_interactions": [
                "In vitro studies in cultured human hepatocytes indicate vorasidenib may induce CYP3A4 and UGT1A4."
            ],
        }

    def _openfda_faers(query: str, **_: Any) -> dict[str, Any]:
        return {
            "source": "openfda_faers",
            "query": query,
            "drug_name": query,
            "total_drug_reports": 390,
            "background_total_reports": 21_054_159,
            "top_reactions": [
                {"term": "Alanine aminotransferase increased", "count": 49, "background_count": 61_456},
                {"term": "Aspartate aminotransferase increased", "count": 35, "background_count": 58_200},
                {"term": "Headache", "count": 12, "background_count": 690_000},
                {"term": "Fatigue", "count": 38, "background_count": 779_365},
            ],
        }

    def _ncbi_clinvar(query: str, **_: Any) -> dict[str, Any]:
        q_low = query.lower()
        if "93279" in q_low or "ryr1" in q_low:
            return {
                "source": "ncbi_clinvar",
                "query": query,
                "records": [
                    {
                        "variation_id": "93279",
                        "clinical_significance": "Benign",
                        "review_status": "reviewed by expert panel",
                        "review_stars": 3,
                        "clingen_expert_panel": True,
                        "overrides_automated_warning": True,
                        "title": "NM_000540.3(RYR1):c.6178G>T (p.Val2060Leu)",
                        "genes": ["RYR1"],
                    }
                ],
            }
        if "tp53" in q_low:
            return {
                "source": "ncbi_clinvar",
                "query": query,
                "records": [
                    {
                        "variation_id": "182940",
                        "clinical_significance": "Pathogenic",
                        "review_status": "reviewed by expert panel",
                        "review_stars": 3,
                        "clingen_expert_panel": True,
                        "overrides_automated_warning": False,
                        "title": "NM_000546.6(TP53):c.685T>C (p.Cys229Arg)",
                        "genes": ["TP53"],
                    }
                ],
            }
        return {
            "source": "ncbi_clinvar",
            "query": query,
            "records": [
                {
                    "variation_id": "555101",
                    "clinical_significance": "Uncertain significance",
                    "review_status": "criteria provided, single submitter",
                    "review_stars": 1,
                    "clingen_expert_panel": False,
                    "overrides_automated_warning": False,
                    "title": f"ClinVar entry for {query}",
                    "genes": [query.split()[0].upper()],
                }
            ],
        }

    def _alphagenome(query: str, **_: Any) -> dict[str, Any]:
        return {
            "source": "alphagenome",
            "query": query,
            "variant_grch38": query,
            "assembly": "GRCh38",
            "backend": "offline_replay",
            "ag2_tissue_scores": {
                "UBERON:0001870:splice_acceptor": -0.84,
                "imputed_exploratory_should_be_dropped": 0.99,
            },
            "ag2_lcl_scores": {
                "EFO:0002784:splice_acceptor": -0.31,
            },
            "terms_url": "https://alphagenome.google/terms",
        }

    def _ncbi_pubmed(query: str, **_: Any) -> dict[str, Any]:
        q_low = query.lower()
        if "tarlatamab" in q_low:
            return {
                "source": "ncbi_pubmed",
                "query": query,
                "pmids": ["39572850"],
                "articles": [
                    {
                        "pmid": "39572850",
                        "title": "Tarlatamab DLL3 T-Cell Engager Activity in Neuroendocrine and Glioma Models",
                        "abstract": "Tarlatamab engages DLL3 independently of MHC class I presentation.",
                        "authors": ["Ahn MJ", "Cho BC"],
                        "journal": "N Engl J Med",
                        "year": 2024,
                        "doi": "10.1056/NEJMoa2307980",
                    }
                ],
            }
        return {
            "source": "ncbi_pubmed",
            "query": query,
            "pmids": ["37272516"],
            "articles": [
                {
                    "pmid": "37272516",
                    "title": "Vorasidenib in IDH1- or IDH2-Mutant Low-Grade Glioma",
                    "abstract": "Vorasidenib significantly improved progression-free survival in Grade 2 IDH-mutant glioma.",
                    "authors": ["Mellinghoff IK", "van den Bent MJ"],
                    "journal": "N Engl J Med",
                    "year": 2023,
                    "doi": "10.1056/NEJMoa2304194",
                }
            ],
        }

    def _openalex(query: str, **_: Any) -> dict[str, Any]:
        return {
            "source": "openalex",
            "query": query,
            "count": 1,
            "works": [
                {
                    "openalex_id": "https://openalex.org/W4399001122",
                    "title": "DLL3 Expression Dynamics in IDH-Mutant Astrocytoma",
                    "authors": ["Spino, M.", "Daldrup-Link, H."],
                    "year": 2024,
                    "doi": "10.1158/1078-0432.CCR-24-0001",
                    "venue": "Clinical Cancer Research",
                    "cited_by_count": 42,
                    "abstract_inverted_index": inv_idx,
                }
            ],
        }

    def _ctgov(query: str, **_: Any) -> dict[str, Any]:
        q_up = query.strip().upper()
        if q_up == "NCT06776250":
            return {
                "source": "ctgov",
                "query": "NCT06776250",
                "mode": "study",
                "nct_id": "NCT06776250",
                "study": nct_targid_study,
            }
        if q_up == "NCT07703436":
            return {
                "source": "ctgov",
                "query": "NCT07703436",
                "mode": "study",
                "nct_id": "NCT07703436",
                "study": nct_safusidenib_study,
            }
        # Search mode returns summary dicts (matching real LiveBioEvidenceFetcher._query_ctgov!)
        return {
            "source": "ctgov",
            "query": query,
            "mode": "search",
            "count": 1,
            "studies": [
                {
                    "nct_id": "NCT06776250",
                    "title": "Tarlatamab DLL3 BiTE Study in Recurrent IDH-Mutant Glioma",
                    "acronym": "TARGID",
                    "overall_status": "RECRUITING",
                }
            ],
        }

    return _MockLiveBioFetcher(
        {
            "openfda_label": _openfda_label,
            "openfda_faers": _openfda_faers,
            "ncbi_clinvar": _ncbi_clinvar,
            "alphagenome": _alphagenome,
            "ncbi_pubmed": _ncbi_pubmed,
            "openalex": _openalex,
            "ctgov": _ctgov,
        }
    )


def _create_mini_dataset(root: Path) -> Path:
    ds = root / "dataset"
    (ds / "analysis_tables").mkdir(parents=True, exist_ok=True)
    (ds / "bio_cache" / "pubmed").mkdir(parents=True, exist_ok=True)
    (ds / "raw_forensics_evidence").mkdir(parents=True, exist_ok=True)

    case_baseline = {
        "case_id": "kind-fern-shore",
        "slug": "kind-fern-shore",
        "question": "Am I on the best treatment?",
        "conditions": [{"id": "c1", "text": "Right frontal astrocytoma"}],
        "medications": [
            {"id": "m1", "text": "Vorasidenib"},
            {"id": "m2", "text": "CeGaT personalized peptide vaccine"},
        ],
        "geneticResults": [
            {"id": "g1", "text": "DLL3 9.6 TPM (log2)"},
            {"id": "g2", "text": "SLC7A5 6.4 TPM (log2)"},
            {"id": "g3", "text": "IDH1 p.(Arg132Cys)"},
            {"id": "g4", "text": "TP53 p.C229R"},
        ],
        "documents": [
            {
                "id": "mri_2026_11_24",
                "title": "2026-11-24 MRI",
                "day": "2026-11-24",
                "text": "Follow-up MRI on 2026-11-24 showed stable FLAIR signal without contrast enhancement.",
            }
        ],
        "donor_qa": [
            {
                "question_seq": 5,
                "question": "What did the November 24, 2026 MRI show?",
                "donor_answer": "Stable disease",
            }
        ],
        "results": [
            {
                "name": "ALT",
                "unit": "U/L",
                "points": [
                    {"at": "2026-02-10", "value": "49", "number": 49.0, "flag": None},
                    {"at": "2026-11-10", "value": "30", "number": 30.0, "flag": None},
                ],
            }
        ],
    }
    (ds / "case_baseline.json").write_text(json.dumps(case_baseline), encoding="utf-8")
    (ds / "analysis_tables" / "analysis_index.json").write_text(
        json.dumps(
            {
                "analysis": {
                    "diagnosis": "Glioma",
                    "tables": [
                        {"id": "biomarkers-biomarkers-summary-json"},
                        {"id": "pgx-pgx-summary-json"},
                        {"id": "oversized-413-table-json"},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    (ds / "analysis_tables" / "biomarkers-biomarkers-summary-json").write_text(
        json.dumps({"msi_status": "research_only"}), encoding="utf-8"
    )
    (ds / "analysis_tables" / "pgx-pgx-summary-json").write_text(
        json.dumps({"aldy_no_calls": ["CYP2D6"]}), encoding="utf-8"
    )
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps(
            {
                "alignment_qc": {"reference_assembly": "GRCh37"},
                "loci": {"SLC7A5": {"tpm": 81.4}, "CYP2B6": {"alt_reads": 82}, "RYR1": {"alt_reads": 88}},
            }
        ),
        encoding="utf-8",
    )
    (ds / "raw_forensics_evidence" / "raw_drive_manifest.json").write_text(
        json.dumps({"files_count": 28, "manifest_version": "1.0"}),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "pubmed" / "pubmed_abstracts.json").write_text(
        json.dumps([{"pmid": "42960869", "abstract": "Cached baseline abstract."}]),
        encoding="utf-8",
    )
    return ds


# ---------------------------------------------------------------------------
# 1. End-to-End `run_pipeline(..., live_bio_pull=True, live_fetcher=mock)` across ALL 5 sources
# ---------------------------------------------------------------------------


def test_run_pipeline_live_bio_pull_invokes_all_five_sources_across_stages_3a_3b_5a(
    tmp_path: Path,
) -> None:
    ds = _create_mini_dataset(tmp_path)
    case_baseline = json.loads((ds / "case_baseline.json").read_text(encoding="utf-8"))
    raw_bam = json.loads(
        (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").read_text(encoding="utf-8")
    )

    mock_fetcher = _build_all_five_sources_mock_fetcher()

    bundle_payload: dict[str, Any] = {
        "case_id": "kind-fern-shore",
        "patient_safety_profile": {
            "age_years_or_bracket": "40 to 49",
            "pregnancy_or_lactation_status": "not_applicable",
            "germline_predisposition_hazards": ["Germline TP53 c.685T>C (p.Cys229Arg)"],
        },
        "triangle_public_json": case_baseline,
        "analysis_tables_dir": str(ds / "analysis_tables"),
        "raw_bam_metrics_neutral": raw_bam,
        "bio_cache_dir": str(ds / "bio_cache"),
        "variants": [
            {
                "gene": "TP53",
                "hgvs_c": "c.685T>C",
                "hgvs_p": "p.Cys229Arg",
                "grch38_coord": "chr17:7674220:A>G",
                "ref_base_verified": True,
                "origin": "germline",
                "caller_filter": "PASS",
                "gnomad_dataset": "gnomAD v4.1 exomes",
                "gnomad_global_af": 0.00001,
                "gnomad_hom_count": 0,
            },
            {
                "gene": "RYR1",
                "hgvs_c": "c.6178G>T",
                "hgvs_p": "p.Val2060Leu",
                "grch38_coord": "chr19:38494210:G>T",
                "ref_base_verified": True,
                "origin": "germline",
                "caller_filter": "PASS",
                "clinvar_vid": "93279",
                "clinvar_sig": "Benign",
                "clingen_expert_panel": True,
                "gnomad_dataset": "gnomAD v4.1 exomes",
                "gnomad_global_af": 0.0684,
                "gnomad_hom_count": 4145,
                "upstream_warning_flag": "Malignant Hyperthermia PGx hazard",
            },
        ],
        "alphagenome_variants": [
            {
                "gene": "CDKN2A",
                "hgvs_c": "c.151-1G>A",
                "grch38_coord": "chr9:21974826:C>T",
                "origin": "somatic",
                "ontology_terms": ["UBERON:0001870"],
            }
        ],
        "ideation_responses": {
            "LANE1_SOC_AUDIT": {
                "gemini": {
                    "stay_the_course_rationale": "Vorasidenib remains optimal SoC on stable MRI.",
                    "proposals": [
                        {
                            "proposal_id": "gem_soc_1",
                            "entity_name": "vorasidenib",
                            "title": "Stay the course on vorasidenib 40 mg daily",
                            "summary": "Stable 2026-11-24 MRI supports continuing vorasidenib 40 mg daily.",
                            "stance": "continue_soc",
                            "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                            "access_tier": "T1_ON_LABEL_SOC",
                            "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                            "target_channel": "CHANNEL_A_CLINICAL",
                            "caveat_number_one": "Maintain hepatic monitoring and germline TP53 surveillance.",
                            "sentence_refs": [{"doc_id": "mri_2026_11_24", "sentence_ids": [1]}],
                        }
                    ],
                    "ruled_out": [],
                },
                "kimi": {
                    "stay_the_course_rationale": "Continue current vorasidenib regimen.",
                    "proposals": [
                        {
                            "proposal_id": "kimi_soc_1",
                            "entity_name": "vorasidenib",
                            "title": "Maintain vorasidenib 40 mg daily",
                            "summary": "Stable 2026-11-24 MRI supports maintaining vorasidenib 40 mg daily.",
                            "stance": "continue_soc",
                            "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                            "access_tier": "T1_ON_LABEL_SOC",
                            "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                            "target_channel": "CHANNEL_A_CLINICAL",
                            "caveat_number_one": "Continue LFT checks and TP53 genetics follow-up.",
                            "sentence_refs": [{"doc_id": "mri_2026_11_24", "sentence_ids": [1]}],
                        }
                    ],
                    "ruled_out": [],
                },
            },
            "LANE2_TRIAL_REPURPOSING": {
                "gemini": {
                    "proposals": [
                        {
                            "proposal_id": "gem_dll3_1",
                            "entity_name": "tarlatamab",
                            "title": "Pre-qualify tarlatamab DLL3 contingency and audit excluded NCT07703436",
                            "summary": (
                                "Archival DLL3 IHC qualifies tarlatamab contingency NCT06776250 at progression; "
                                "excluded trial NCT07703436 is ineligible due to prior vaccine exclusion."
                            ),
                            "stance": "contingency_only",
                            "epistemic_tier": "TIER_3_RESEARCH_PIPELINE",
                            "access_tier": "T3_RECRUITING_TRIAL",
                            "evidence_stratum": "E2_HUMAN_TRIAL_OR_CASE_SIGNAL",
                            "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                            "day1_falsification": {
                                "assay_or_test": "Archival FFPE CLIA DLL3 IHC",
                                "turnaround_days": 10,
                                "sample_source": "archival_ffpe",
                                "numeric_kill_switch": "DLL3 IHC H-score < 50 rejects contingency",
                            },
                            "caveat_number_one": "Strictly quarantined for future progression only.",
                            "sentence_refs": [{"doc_id": "ctgov:NCT06776250", "sentence_ids": [1]}],
                        }
                    ],
                    "ruled_out": [],
                },
                "kimi": {
                    "proposals": [],
                    "ruled_out": [],
                },
            },
        },
        "blind_critic_response": _pass_critic_payload(),
    }

    bundle_path = tmp_path / "live_wired_bundle.json"
    bundle_path.write_text(json.dumps(bundle_payload, indent=2), encoding="utf-8")

    # Capture Stage 4 Gemini model_slug to confirm model_slug_override works while preserving disjointness
    seen_models: list[tuple[str, str]] = []
    orig_invoke = None

    from patient_harness.pipeline import _OfflineReplayAdapter

    orig_invoke = _OfflineReplayAdapter.invoke

    def _recording_invoke(self: Any, request: ModelRequest) -> ModelResponse:
        seen_models.append((request.stage or "", request.model_slug))
        return orig_invoke(self, request)

    with patch.object(_OfflineReplayAdapter, "invoke", _recording_invoke):
        result = run_pipeline(
            KIND_FERN_SHORE_YAML,
            offline_bundle_path=bundle_path,
            dry_run_triangle=True,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path,
            live_bio_pull=True,
            live_fetcher=mock_fetcher,
            model_slug_override="gemini-helium-xhigh",
        )

    assert result.status == "COMPLETED", f"Pipeline failed: {result.error_message}"
    assert result.preflight_passed is True
    assert result.blind_critic_verdict == "PASS"

    # Confirm model_slug_override updated Gemini Stage 4 ideator without breaking disjoint Claude 6C critic!
    stage4_slugs = {slug for st, slug in seen_models if "stage4" in st or "stage_4" in st or "ideat" in st}
    stage6c_slugs = {slug for st, slug in seen_models if "6c" in st}
    assert "gemini-helium-xhigh" in stage4_slugs
    assert any(s.startswith("claude-") for s in stage6c_slugs)

    # Confirm ALL 5 biomedical source families (7 concrete source keys) were invoked!
    invoked_sources = {src for src, _, _, _ in mock_fetcher.calls}
    assert {
        "openfda_label",
        "openfda_faers",
        "ncbi_clinvar",
        "alphagenome",
        "ncbi_pubmed",
        "openalex",
        "ctgov",
    }.issubset(invoked_sources)

    # Verify Stage 5A on-demand lookups triggered for newly ideated tarlatamab & NCT07703436!
    assert any(src == "openfda_label" and "tarlatamab" in q.lower() for src, q, _, _ in mock_fetcher.calls)
    assert any(src == "ncbi_pubmed" and "tarlatamab" in q.lower() for src, q, _, _ in mock_fetcher.calls)
    assert any(src == "ctgov" and q.upper() == "NCT07703436" for src, q, _, _ in mock_fetcher.calls)

    # Inspect sealed CaseLedger JSON
    final_dir = Path(result.final_dir or "")
    sealed_ledger = CaseLedger.model_validate_json(
        (final_dir / "case_ledger.json").read_text(encoding="utf-8")
    )

    # Stage 1 analysis_tables_dir + raw_bam_metrics_neutral ingested cleanly into CoverageManifest
    assert "analysis_tables" in sealed_ledger.coverage_manifest.modalities_present
    assert "raw_bam_metrics_neutral" in sealed_ledger.coverage_manifest.modalities_present
    assert sealed_ledger.coverage_manifest.tables_total == 3
    assert sealed_ledger.coverage_manifest.tables_downloaded == 2
    assert sealed_ledger.coverage_manifest.tables_413_capped == ["oversized-413-table-json"]

    # Stage 3A ClinVar enrichment + AlphaGenome tissue/LCL separation + mandatory terms URL
    var_by_gene = {v.gene: v for v in sealed_ledger.verified_variants}
    assert var_by_gene["TP53"].clinvar_vid == "182940"
    assert var_by_gene["TP53"].clinvar_sig == "Pathogenic"
    assert var_by_gene["TP53"].clinvar_review_stars == 3

    ag_var = var_by_gene["CDKN2A"]
    assert ag_var.grch38_coord == "chr9:21974826:C>T"
    assert ag_var.ag2_tissue_scores == {"UBERON:0001870:splice_acceptor": -0.84}
    assert ag_var.ag2_lcl_scores == {"EFO:0002784:splice_acceptor": -0.31}
    assert "imputed_exploratory_should_be_dropped" not in ag_var.ag2_tissue_scores
    assert any(
        "https://alphagenome.google/terms" in p.license_or_terms_url
        for p in sealed_ledger.provenance_attributions
    )

    # Stage 3B + Stage 5A ClinicalTrials.gov v2 TrialEligibilityCards parsed with full exclusion checks
    trials_by_nct = {tc.nct_id: tc for tc in sealed_ledger.trial_cards}
    assert "NCT06776250" in trials_by_nct
    assert trials_by_nct["NCT06776250"].verdict == "CONDITIONAL_AT_PROGRESSION"
    assert "NCT07703436" in trials_by_nct
    assert trials_by_nct["NCT07703436"].verdict == "LIKELY_INELIGIBLE"
    assert any("PRIOR_VACCINE" in c for c in trials_by_nct["NCT07703436"].exclusion_conflicts_with_patient)

    # Stage 3B + Stage 5A live verified BibTeX compiled into refs.bib (PubMed + OpenAlex!)
    bib_text = (final_dir / "refs.bib").read_text(encoding="utf-8")
    assert "Mellinghoff IK" in bib_text
    assert "10.1056/NEJMoa2304194" in bib_text
    assert "10.1158/1078-0432.CCR-24-0001" in bib_text
    assert "10.1056/NEJMoa2307980" in bib_text

    # Stage 5B Channel B includes AlphaGenome terms URL & separate tissue vs LCL + 300-DPI FAERS figure
    ch_b = (final_dir / "channel_b_frontier_dossier.md").read_text(encoding="utf-8")
    assert "https://alphagenome.google/terms" in ch_b
    assert "EFO:0002784" in ch_b
    faers_png = final_dir / "figures" / "faers_audit.png"
    assert faers_png.is_file()
    with Image.open(faers_png) as img:
        assert img.info.get("dpi", (0, 0))[0] >= 299.0

    # Redacted runtime grounding summary confirms Stages 3A, 3B, and 5A all executed cleanly
    summary_path = Path(result.run_dir) / "state" / "live_bio_grounding_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["live_bio_pull"] is True
    assert summary["offline_skipped"] is False
    assert summary["fda_ddi_reports_count"] >= 2
    assert "vorasidenib" in [d.lower() for d in summary["fda_ddi_drugs"]]
    assert "tarlatamab" in [d.lower() for d in summary["fda_ddi_drugs"]]
    assert summary["audited_faers_count"] == 4
    doc_ids = set(summary["sentence_index_doc_ids"])
    assert "openfda_vorasidenib" in doc_ids
    assert "openfda_tarlatamab" in doc_ids
    assert "clinvar:182940" in doc_ids
    assert "PMID:37272516" in doc_ids
    assert "PMID:39572850" in doc_ids
    assert "DOI:10.1158/1078-0432.CCR-24-0001" in doc_ids
    assert "ctgov:NCT06776250" in doc_ids
    assert "ctgov:NCT07703436" in doc_ids
    assert set(summary["queries_by_stage"].keys()) == {"stage3a", "stage3b", "stage5a"}


# ---------------------------------------------------------------------------
# 2. Direct Stage 3A / 3B / 5A Runtime Context Assertions (`ctx.fda_ddi_reports`, `audited_faers`, etc.)
# ---------------------------------------------------------------------------


def test_stage3a_3b_5a_runtime_context_direct_unit_checks(tmp_path: Path) -> None:
    mock_fetcher = _build_all_five_sources_mock_fetcher()
    ctx = _PipelineRuntimeContext(
        live_bio_pull=True,
        live_fetcher=mock_fetcher,
        primary_condition="IDH-mutant astrocytoma",
    )
    base_ledger = CaseLedger(
        case_id="unit-live-ctx",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="What options are verified?",
        coverage_manifest=CoverageManifest(
            case_id="unit-live-ctx",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=[
            MedicationTimelineEntry(
                canonical_name="vorasidenib",
                dose_and_schedule="40 mg daily",
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="CeGaT personalized peptide vaccine",
                dose_and_schedule="Dose 10 ongoing",
                status="OFF_EHR_ACTIVE",
            ),
        ],
        verified_variants=[
            VerifiedVariant(
                gene="CDKN2A",
                hgvs_c="c.151-1G>A",
                hgvs_p=None,
                grch38_coord="chr9:21974826:C>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="VUS_FRONTIER_CANDIDATE",
            ),
            VerifiedVariant(
                gene="RYR1",
                hgvs_c="c.6178G>T",
                hgvs_p="p.Val2060Leu",
                grch38_coord="chr19:38494210:G>T",
                ref_base_verified=True,
                origin="germline",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="FALSE_ALARM_CLEARANCE",
            ),
        ],
        transcriptome_targets=[
            TranscriptomeTargetRecord(
                gene="DLL3",
                source_pipeline="salmon_gencode_v44",
                metric_unit="TPM",
                value=361.2,
            )
        ],
    )

    # Stage 3A
    l3a = _run_default_stage3a_grounding(base_ledger, {}, ctx, run_dir=tmp_path)
    assert len(ctx.fda_ddi_reports) == 1
    assert isinstance(ctx.fda_ddi_reports[0], FdaDdiSeparationResult)
    assert "omeprazole" in ctx.fda_ddi_reports[0].tested_negative_substrates
    assert {"CYP3A4", "UGT1A4"}.issubset(set(ctx.fda_ddi_reports[0].in_vitro_enzymes_flagged))

    assert len(ctx.audited_faers) == 4
    assert all(isinstance(r, FaersTermResult) for r in ctx.audited_faers)
    alt_term = next(r for r in ctx.audited_faers if "Alanine" in r.preferred_term)
    assert alt_term.significant is True

    ryr1 = next(v for v in l3a.verified_variants if v.gene == "RYR1")
    assert ryr1.clinvar_vid == "93279"
    assert ryr1.clingen_expert_override is True

    cdkn2a = next(v for v in l3a.verified_variants if v.gene == "CDKN2A")
    assert cdkn2a.ag2_tissue_scores == {"UBERON:0001870:splice_acceptor": -0.84}
    assert cdkn2a.ag2_lcl_scores == {"EFO:0002784:splice_acceptor": -0.31}
    assert any("https://alphagenome.google/terms" in p.license_or_terms_url for p in l3a.provenance_attributions)

    # Stage 3B
    l3b = _run_default_stage3b_literature_and_trials(l3a, {}, ctx, run_dir=tmp_path)
    assert ctx.sentence_index.has_document("PMID:37272516")
    assert ctx.sentence_index.has_document("DOI:10.1158/1078-0432.CCR-24-0001")
    assert ctx.bibtex_text is not None and "10.1056/NEJMoa2304194" in ctx.bibtex_text
    assert [tc.nct_id for tc in l3b.trial_cards] == ["NCT06776250"]

    # Stage 5A: add a newly ideated Stage 4 hypothesis mentioning tarlatamab + NCT07703436 (and existing vorasidenib)
    ref_ct = ctx.sentence_index.hydrate_ref("ctgov:NCT06776250", [1])
    l4 = l3b.model_copy(
        update={
            "actionable_hypotheses": [
                FrontierHypothesis(
                    hypothesis_id="H_NEW_STAGE4",
                    lane="LANE2_TRIAL_REPURPOSING",
                    title="Tarlatamab contingency versus vorasidenib baseline and NCT07703436 audit",
                    summary="Evaluate tarlatamab after vorasidenib; check NCT07703436 exclusion.",
                    epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
                    access_tier=AccessTier.T3_RECRUITING_TRIAL,
                    evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
                    target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
                    proposing_model_families=[ModelFamily.GEMINI],
                    consensus_status="SINGLE_FAMILY_DIVERGENT",
                    day1_falsification=Day1FalsificationPlan(
                        assay_or_test="DLL3 IHC",
                        turnaround_days=10,
                        sample_source="archival_ffpe",
                        numeric_kill_switch="H-score < 50",
                    ),
                    caveat_number_one="Contingency only.",
                    sentence_refs=[ref_ct],
                )
            ]
        }
    )

    calls_before_5a = len(mock_fetcher.calls)
    ml = MistakeLedger(tmp_path, case_id="unit-live-ctx", runs_dir=tmp_path / "runs")
    l5a = _run_default_stage5a_pharmacology(l4, {}, ctx, ml, run_dir=tmp_path)
    calls_in_5a = mock_fetcher.calls[calls_before_5a:]

    # Stage 5A queried ONLY newly ideated tarlatamab & NCT07703436 (NOT already-cached vorasidenib or NCT06776250!)
    assert any(s == "openfda_label" and q.lower() == "tarlatamab" for s, q, _, _ in calls_in_5a)
    assert any(s == "ncbi_pubmed" and "tarlatamab" in q.lower() for s, q, _, _ in calls_in_5a)
    assert any(s == "ctgov" and q.upper() == "NCT07703436" for s, q, _, _ in calls_in_5a)
    assert not any(s == "openfda_label" and "vorasidenib" in q.lower() for s, q, _, _ in calls_in_5a)
    assert not any(s == "ctgov" and q.upper() == "NCT06776250" for s, q, _, _ in calls_in_5a)
    assert "NCT07703436" in {tc.nct_id for tc in l5a.trial_cards}
    assert ctx.sentence_index.has_document("openfda_tarlatamab")
    assert ctx.sentence_index.has_document("PMID:39572850")


# ---------------------------------------------------------------------------
# 3. `NO_NETWORK=1` Strict Offline Guard (ZERO Network Calls when `live_fetcher=None`)
# ---------------------------------------------------------------------------


def test_no_network_blocks_live_bio_pull_without_mock_fetcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    ds = _create_mini_dataset(tmp_path)
    case_baseline = json.loads((ds / "case_baseline.json").read_text(encoding="utf-8"))

    bundle_path = tmp_path / "offline_no_net_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "case_id": "kind-fern-shore",
                "triangle_public_json": case_baseline,
                "analysis_tables_dir": str(ds / "analysis_tables"),
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network I/O attempted while NO_NETWORK=1 and live_fetcher=None!")

    with patch.object(httpx.Client, "request", side_effect=_forbid_network):
        result = run_pipeline(
            KIND_FERN_SHORE_YAML,
            offline_bundle_path=bundle_path,
            dry_run_triangle=True,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path,
            live_bio_pull=True,
            live_fetcher=None,
        )

    assert result.status == "COMPLETED", f"Unexpected offline failure: {result.error_message}"
    summary_path = Path(result.run_dir) / "state" / "live_bio_grounding_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["live_bio_pull"] is True
    assert summary["offline_skipped"] is True
    assert summary["sources_invoked"] == []


def test_resolve_live_bio_fetcher_instantiates_with_run_bio_cache_when_network_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from patient_harness.pipeline import _resolve_live_bio_fetcher

    monkeypatch.delenv("NO_NETWORK", raising=False)
    created_kwargs: list[dict[str, Any]] = []

    class _StubFetcher:
        def __init__(self, **kwargs: Any) -> None:
            created_kwargs.append(dict(kwargs))

    ctx = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=None)
    run_dir = tmp_path / "run_live_cache"
    with patch("patient_harness.bio_apis.live_fetcher.LiveBioEvidenceFetcher", _StubFetcher):
        inst = _resolve_live_bio_fetcher(ctx, run_dir)

    assert isinstance(inst, _StubFetcher)
    assert created_kwargs == [{"cache_dir": run_dir / "bio_cache", "offline_only": False}]
    assert (run_dir / "bio_cache").is_dir()


# ---------------------------------------------------------------------------
# 4. Gap #3: `runner.py` `adapter="harness"` Complete Dataset & Kwargs Forwarding
# ---------------------------------------------------------------------------


def test_runner_harness_adapter_forwards_complete_dataset_live_pull_and_model_slug(
    tmp_path: Path,
) -> None:
    ds = _create_mini_dataset(tmp_path)
    mock_fetcher = _build_all_five_sources_mock_fetcher()
    captured_calls: list[dict[str, Any]] = []

    def _fake_run_pipeline(case_config_path: Any, **kwargs: Any) -> PipelineResult:
        bundle_path = Path(kwargs["offline_bundle_path"])
        loaded_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        captured_calls.append(
            {
                "case_config_path": str(case_config_path),
                "kwargs": dict(kwargs),
                "bundle": loaded_bundle,
            }
        )
        run_root = Path(kwargs["runs_dir"]) / "kind-fern-shore"
        final_dir = run_root / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        ledger = CaseLedger(
            case_id="kind-fern-shore",
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            patient_question="Am I on the best treatment?",
            coverage_manifest=CoverageManifest(
                case_id="kind-fern-shore",
                captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
                docs_total=1,
                docs_extracted=1,
            ),
            patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        )
        (final_dir / "case_ledger.json").write_text(ledger.model_dump_json(), encoding="utf-8")
        return PipelineResult(
            case_id="kind-fern-shore",
            run_id="fake_run",
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(run_root),
            final_dir=str(final_dir),
            preflight_passed=True,
            blind_critic_verdict="PASS",
        )

    # A. bundle_packaged mode -> forwards case_baseline, analysis_tables_dir, raw_bam_metrics_neutral, bio_cache_dir + live kwargs
    synthetic_rubric = tmp_path / "synthetic_rubric.json"
    synthetic_rubric.write_text(json.dumps({"pillars": [], "traps": []}), encoding="utf-8")

    with patch("patient_harness.pipeline.run_pipeline", side_effect=_fake_run_pipeline):
        res_bundle = run_benchmark_arm(
            arm_name="harness-bundle-wiring",
            adapter="harness",
            model_slug="gemini-helium-xhigh",
            mode="bundle_packaged",
            dataset_dir=ds,
            gold_rubric_path=synthetic_rubric,
            out_dir=tmp_path / "results_bundle",
            live_bio_pull=True,
            live_fetcher=mock_fetcher,
        )

    assert res_bundle.scorecard.harness_mode == "harness_bundle"
    assert len(captured_calls) == 1
    call_b = captured_calls[0]
    assert call_b["kwargs"]["live_bio_pull"] is True
    assert call_b["kwargs"]["live_fetcher"] is mock_fetcher
    assert call_b["kwargs"]["model_slug_override"] == "gemini-helium-xhigh"
    bundle_b = call_b["bundle"]
    assert bundle_b["triangle_public_json"]["slug"] == "kind-fern-shore"
    assert bundle_b["analysis_tables_dir"] == str(ds / "analysis_tables")
    assert bundle_b["raw_bam_metrics_neutral"]["loci"]["SLC7A5"]["tpm"] == 81.4
    assert "raw_drive_manifest" not in bundle_b
    # Live harness runs must NOT receive pre-curated benchmark bio_cache_dir (offline mode B still forwards it)
    assert "bio_cache_dir" not in bundle_b

    # B. full_raw mode -> forwards raw_drive_manifest instead of raw_bam_metrics_neutral
    with patch("patient_harness.pipeline.run_pipeline", side_effect=_fake_run_pipeline):
        res_full = run_benchmark_arm(
            arm_name="harness-full-wiring",
            adapter="harness",
            model_slug="kimi-code/k3.1-pro",
            mode="full_raw",
            dataset_dir=ds,
            gold_rubric_path=synthetic_rubric,
            out_dir=tmp_path / "results_full",
            live_bio_pull=False,
        )

    assert res_full.scorecard.harness_mode == "harness_full"
    assert len(captured_calls) == 2
    call_f = captured_calls[1]
    assert call_f["kwargs"]["live_bio_pull"] is False
    assert call_f["kwargs"]["live_fetcher"] is None
    assert call_f["kwargs"]["model_slug_override"] == "kimi-code/k3.1-pro"
    bundle_f = call_f["bundle"]
    assert bundle_f["analysis_tables_dir"] == str(ds / "analysis_tables")
    assert bundle_f["raw_drive_manifest"]["files_count"] == 28
    assert "raw_bam_metrics_neutral" not in bundle_f
    assert bundle_f["bio_cache_dir"] == str(ds / "bio_cache")


def test_stage1_ingests_real_packaged_kind_fern_shore_dataset() -> None:
    if not (DEFAULT_DATASET_DIR / "case_baseline.json").is_file():
        pytest.skip("Real packaged kind-fern-shore dataset not present")

    case_baseline = json.loads((DEFAULT_DATASET_DIR / "case_baseline.json").read_text(encoding="utf-8"))
    raw_bam = json.loads(
        (DEFAULT_DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").read_text(encoding="utf-8")
    )
    bundle = {
        "triangle_public_json": case_baseline,
        "analysis_tables_dir": str(DEFAULT_DATASET_DIR / "analysis_tables"),
        "raw_bam_metrics_neutral": raw_bam,
        "bio_cache_dir": str(DEFAULT_DATASET_DIR / "bio_cache"),
    }
    ctx = _PipelineRuntimeContext()
    ledger = _run_default_stage1_ingest(
        {"case_id": "kind-fern-shore"},
        bundle,
        ctx,
        case_id="kind-fern-shore",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=_REPO_ROOT / "config" / "oncology_multiomic.yaml",
    )
    assert ledger.coverage_manifest.docs_extracted == 18
    assert ledger.coverage_manifest.tables_total == 49
    assert ledger.coverage_manifest.tables_downloaded == 46
    assert len(ledger.coverage_manifest.tables_413_capped) == 3
    assert "analysis_tables" in ledger.coverage_manifest.modalities_present
    assert "raw_bam_metrics_neutral" in ledger.coverage_manifest.modalities_present
    assert ctx.normalized_labs is not None
    assert ctx.normalized_labs.total_raw_rows > 1000
    assert any(m.canonical_name == "vorasidenib" for m in ledger.medications)
    assert any(t.gene == "DLL3" for t in ledger.transcriptome_targets)
    assert any(t.gene == "SLC7A5" for t in ledger.transcriptome_targets)


# ---------------------------------------------------------------------------
# 5. CLI `harness run --help` & `--live-bio-pull` Forwarding
# ---------------------------------------------------------------------------


def test_cli_harness_run_help_and_live_bio_pull_forwarding(tmp_path: Path) -> None:
    # A. Real subprocess `harness run --help` shows `--live-bio-pull`
    harness_cmd = [sys.executable, "-m", "patient_harness.cli"]
    env = dict(os.environ)
    env["NO_NETWORK"] = "1"
    src_dir = _REPO_ROOT / "src"
    if src_dir.is_dir():
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else str(src_dir)
    proc = subprocess.run(
        [*harness_cmd, "run", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--live-bio-pull" in proc.stdout

    # B. Parser defaults to False and sets True when flag is passed; preserves all subcommands
    parser = build_parser()
    ns_default = parser.parse_args(["run", "--case", "config/triangle_kind_fern_shore.yaml"])
    assert ns_default.live_bio_pull is False
    ns_live = parser.parse_args(["run", "--case", "config/triangle_kind_fern_shore.yaml", "--live-bio-pull"])
    assert ns_live.live_bio_pull is True

    # Verify all existing subcommands parse cleanly
    for argv in (
        ["init", "--case-id", "c1"],
        ["status", "--case-id", "c1"],
        ["mistakes", "--by-model"],
        ["export-vf-fixture", "mst_1"],
        ["verify", "--skip-pytest"],
        ["keys", "status"],
        ["bio-query", "--source", "ctgov", "--query", "NCT06776250"],
        ["bench", "report", "--results-dir", str(tmp_path)],
    ):
        parsed = parser.parse_args(argv)
        assert parsed.command == argv[0]

    # C. `_cmd_run` forwards `live_bio_pull=True` into `run_pipeline(...)`
    recorded_kwargs: dict[str, Any] = {}

    def _stub_run_pipeline(case_cfg: Any, **kwargs: Any) -> PipelineResult:
        recorded_kwargs.update(kwargs)
        return PipelineResult(
            case_id="kind-fern-shore",
            run_id="cli_live_flag_test",
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(tmp_path / "runs" / "kind-fern-shore"),
            preflight_passed=True,
            blind_critic_verdict="PASS",
        )

    with patch("patient_harness.pipeline.run_pipeline", side_effect=_stub_run_pipeline):
        rc = cli_main(
            [
                "run",
                "--case",
                str(KIND_FERN_SHORE_YAML),
                "--live-bio-pull",
                "--runs-dir",
                str(tmp_path / "runs"),
                "--json",
            ]
        )
    assert rc == 0
    assert recorded_kwargs["live_bio_pull"] is True


# ---------------------------------------------------------------------------
# 6. Cycle 1 Live Cross-Module Seam Audit Regression Tests (CRITICAL #1-2, MAJOR #3B-6)
# ---------------------------------------------------------------------------


def test_cycle1_clinvar_exact_gene_hgvs_matching_blocks_rrm2b_misattribution(tmp_path: Path) -> None:
    """CRITICAL #1: Never stamp unrelated RRM2B Likely benign or wrong HGVS onto germline TP53."""
    def _clinvar_handler(query: str, **_: Any) -> dict[str, Any]:
        q_low = query.lower()
        if "c.685t>c" in q_low:
            return {
                "source": "ncbi_clinvar",
                "query": query,
                "records": [
                    {
                        "variation_id": "2818006",
                        "clinical_significance": "Likely benign",
                        "review_status": "criteria provided, single submitter",
                        "review_stars": 1,
                        "clingen_expert_panel": False,
                        "overrides_automated_warning": False,
                        "title": "NM_015713.5(RRM2B):c.841T>C (p.Leu281=)",
                        "genes": ["RRM2B"],
                    },
                    {
                        "variation_id": "420137",
                        "clinical_significance": "Pathogenic",
                        "review_status": "reviewed by expert panel",
                        "review_stars": 3,
                        "clingen_expert_panel": True,
                        "overrides_automated_warning": False,
                        "title": "NM_000546.6(TP53):c.685T>C (p.Cys229Arg)",
                        "genes": ["TP53"],
                    },
                ],
            }
        if "c.743g>a" in q_low:
            # No record matches c.743G>A -> must leave variant untouched!
            return {
                "source": "ncbi_clinvar",
                "query": query,
                "records": [
                    {
                        "variation_id": "933184",
                        "clinical_significance": "Uncertain significance",
                        "review_status": "criteria provided, single submitter",
                        "review_stars": 1,
                        "title": "NM_000546.6(TP53):c.999G>A (p.Other)",
                        "genes": ["TP53"],
                    }
                ],
            }
        # Bare gene-only query returning a random record -> must NEVER mutate VerifiedVariants
        return {
            "source": "ncbi_clinvar",
            "query": query,
            "records": [
                {
                    "variation_id": "999999",
                    "clinical_significance": "Benign",
                    "review_status": "reviewed by expert panel",
                    "review_stars": 3,
                    "title": f"NM_000001.1({query}):c.1A>G",
                    "genes": [query.upper()],
                }
            ],
        }

    mock_fetcher = _MockLiveBioFetcher({"ncbi_clinvar": _clinvar_handler})
    ctx = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=mock_fetcher)
    ledger = CaseLedger(
        case_id="clinvar-guard",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Test ClinVar matching",
        coverage_manifest=CoverageManifest(
            case_id="clinvar-guard",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        verified_variants=[
            VerifiedVariant(
                gene="TP53",
                hgvs_c="c.685T>C",
                hgvs_p="p.Cys229Arg",
                grch38_coord="chr17:7674220:A>G",
                ref_base_verified=True,
                origin="germline",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="VERIFIED_GERMLINE_HAZARD",
            ),
            VerifiedVariant(
                gene="TP53",
                hgvs_c="c.743G>A",
                hgvs_p="p.Arg248Gln",
                grch38_coord="chr17:7674221:C>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                clinvar_sig="Pathogenic",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="VERIFIED_ACTIONABLE",
            ),
        ],
    )

    out = _run_default_stage3a_grounding(
        ledger,
        {},
        ctx,
        case_cfg={"patient_context": {"watchlists": {"pgx_fallback_genes": ["CYP2B6"]}}},
        run_dir=tmp_path,
    )

    # Confirm strict NCBI field syntax was used for variant-specific queries
    cv_queries = [q for src, q, _, _ in mock_fetcher.calls if src == "ncbi_clinvar"]
    assert "TP53[gene] AND c.685T>C" in cv_queries
    assert "TP53[gene] AND c.743G>A" in cv_queries

    v_685 = next(v for v in out.verified_variants if v.hgvs_c == "c.685T>C")
    assert v_685.clinvar_vid == "420137"
    assert v_685.clinvar_sig == "Pathogenic"
    assert v_685.clinvar_review_stars == 3

    v_743 = next(v for v in out.verified_variants if v.hgvs_c == "c.743G>A")
    assert v_743.clinvar_vid is None
    assert v_743.clinvar_sig == "Pathogenic"


def test_cycle1_alphagenome_defaults_uberon_filters_cl_ntr_and_passes_stage6a(tmp_path: Path) -> None:
    """CRITICAL #2: Default UBERON ontologies, drop CL:/NTR: CURIEs, map GM12878 -> LCL, pass Stage 6A."""
    from patient_harness.builders.render_deliverables import render_draft_deliverables
    from patient_harness.verifiers.preflight_gate import run_preflight_gate, stage6a_passed

    def _ag_handler(query: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "source": "alphagenome",
            "query": query,
            "variant_grch38": query,
            "assembly": "GRCh38",
            "ag2_tissue_scores": {
                "UBERON:0000955:RNA_SEQ": -0.42,
                "UBERON:0001870:SPLICE_SITES": -0.78,
                "consensus:splice_acceptor": -0.61,
                "CL:0000121:RNA_SEQ": 0.33,
                "NTR:0003013:DNASE": 0.55,
                "GM12878:RNA_SEQ": -0.22,
                "imputed_exploratory:RNA_SEQ": 0.99,
            },
            "ag2_lcl_scores": {
                "EFO:0002784:SPLICE_SITES": -0.29,
            },
            "terms_url": "https://alphagenome.google/terms",
        }

    mock_fetcher = _MockLiveBioFetcher({"alphagenome": _ag_handler})
    ctx = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=mock_fetcher)
    ledger = CaseLedger(
        case_id="ag2-stage6a-check",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Test AlphaGenome Stage 6A parity",
        coverage_manifest=CoverageManifest(
            case_id="ag2-stage6a-check",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        verified_variants=[
            VerifiedVariant(
                gene="CDKN2A",
                hgvs_c="c.151-1G>A",
                hgvs_p=None,
                grch38_coord="chr9:21974826:C>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_4_IN_SILICO,
                verdict="VUS_FRONTIER_CANDIDATE",
            )
        ],
    )

    out = _run_default_stage3a_grounding(ledger, {}, ctx, run_dir=tmp_path)

    # Confirm default UBERON ontology_terms passed to fetcher
    ag_calls = [kw for src, _, _, kw in mock_fetcher.calls if src == "alphagenome"]
    assert len(ag_calls) == 1
    assert ag_calls[0]["ontology_terms"] == ["UBERON:0000955", "UBERON:0001870"]

    v = out.verified_variants[0]
    assert set(v.ag2_tissue_scores.keys()) == {
        "UBERON:0000955:RNA_SEQ",
        "UBERON:0001870:SPLICE_SITES",
        "consensus:splice_acceptor",
    }
    assert all("CL:" not in k and "NTR:" not in k and "imputed_exploratory" not in k for k in v.ag2_tissue_scores)
    assert v.ag2_lcl_scores["EFO:0002784:SPLICE_SITES"] == -0.29
    assert v.ag2_lcl_scores["EFO:0002784:GM12878:RNA_SEQ"] == -0.22
    assert any("https://alphagenome.google/terms" in p.license_or_terms_url for p in out.provenance_attributions)

    # Render Channel B and verify Stage 6A passes with ZERO UNGROUNDED_NUMBER hard fails!
    draft = render_draft_deliverables(out, tmp_path / "run_ag2")
    report_6a = run_preflight_gate(out, draft.channel_texts, pdf_paths=draft.pdf_paths)
    assert stage6a_passed(report_6a), f"Stage 6A failed on live AlphaGenome output: {report_6a.hard_fails}"


def test_cycle1_faers_refuses_fabricated_background_and_uses_real_disjoint_denominators(tmp_path: Path) -> None:
    """MAJOR #3B: Never fabricate 0.5%/100k FAERS background; use exact disjoint real openFDA denominators."""
    base_ledger = CaseLedger(
        case_id="faers-denom-check",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Check FAERS",
        coverage_manifest=CoverageManifest(
            case_id="faers-denom-check",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=[
            MedicationTimelineEntry(canonical_name="vorasidenib", dose_and_schedule="40 mg daily", status="ACTIVE")
        ],
    )

    # Part A: Missing denominators -> ctx.audited_faers MUST stay empty, descriptive note indexed in SentenceIndex
    no_denom_fetcher = _MockLiveBioFetcher(
        {
            "openfda_faers": {
                "source": "openfda_faers",
                "drug_name": "vorasidenib",
                "top_reactions": [
                    {"term": "FATIGUE", "count": 38},
                    {"term": "HEADACHE", "count": 12},
                ],
            }
        }
    )
    ctx_a = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=no_denom_fetcher)
    _run_default_stage3a_grounding(base_ledger, {}, ctx_a, run_dir=tmp_path / "a")
    assert ctx_a.audited_faers == []
    assert ctx_a.sentence_index.has_document("openfda_faers_vorasidenib")
    faers_rec = ctx_a.sentence_index.get_records("openfda_faers_vorasidenib")[0].text
    assert "descriptive only" in faers_rec.lower()

    # Part B: Real openFDA denominators -> exact disjoint 2x2 PRR (FATIGUE ~2.63, ALT ~43.0)
    real_denom_fetcher = _MockLiveBioFetcher(
        {
            "openfda_faers": {
                "source": "openfda_faers",
                "drug_name": "vorasidenib",
                "total_drug_reports": 390,
                "background_total_reports": 21_054_159,
                "top_reactions": [
                    {"term": "FATIGUE", "count": 38, "background_count": 779_365},
                    {"term": "ALANINE AMINOTRANSFERASE INCREASED", "count": 49, "background_count": 61_456},
                ],
            }
        }
    )
    ctx_b = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=real_denom_fetcher)
    _run_default_stage3a_grounding(base_ledger, {}, ctx_b, run_dir=tmp_path / "b")
    assert len(ctx_b.audited_faers) == 2
    by_pt = {r.preferred_term: r for r in ctx_b.audited_faers}
    fat = by_pt["FATIGUE"]
    alt = by_pt["ALANINE AMINOTRANSFERASE INCREASED"]
    assert fat.a_drug_event == 38 and fat.b_drug_other == 352
    assert fat.c_other_event == 779_365 - 38
    assert fat.d_other_other == 21_054_159 - 390 - (779_365 - 38)
    assert 2.5 <= (fat.prr or 0.0) <= 2.8
    assert 41.0 <= (alt.prr or 0.0) <= 45.0


def test_cycle1_openfda_label_prefers_richer_precomputed_ddi_separation(tmp_path: Path) -> None:
    """MAJOR #4: Preserve full precomputed `ddi_separation` when richer than compact envelope."""
    mock_fetcher = _MockLiveBioFetcher(
        {
            "openfda_label": {
                "source": "openfda_label",
                "drug_name": "vorasidenib",
                "drug_interactions": [
                    "In vitro studies indicate vorasidenib may induce CYP3A4."
                ],
                "ddi_separation": {
                    "drug_name": "vorasidenib",
                    "clinical_pk_and_tested_negative_ddis": [
                        "Clinical study 1: no clinically significant effect on omeprazole AUC.",
                        "Clinical study 2: strong CYP1A2 inhibitors increase vorasidenib Cmax.",
                        "Clinical study 3: moderate CYP1A2 inducers decrease vorasidenib AUC.",
                    ],
                    "tested_negative_substrates": ["omeprazole"],
                    "in_vitro_enzyme_induction": [
                        "In vitro hepatocytes: vorasidenib induced CYP3A4 and CYP2B6.",
                        "In vitro microsomes: vorasidenib induced UGT1A4.",
                    ],
                    "in_vitro_enzymes_flagged": ["CYP2B6", "CYP3A4", "UGT1A4"],
                    "other_ddi_notes": [],
                },
            }
        }
    )
    ctx = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=mock_fetcher)
    ledger = CaseLedger(
        case_id="fda-ddi-rich",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Check DDI",
        coverage_manifest=CoverageManifest(
            case_id="fda-ddi-rich",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=[
            MedicationTimelineEntry(canonical_name="vorasidenib", dose_and_schedule="40 mg daily", status="ACTIVE")
        ],
    )
    _run_default_stage3a_grounding(ledger, {}, ctx, run_dir=tmp_path)
    assert len(ctx.fda_ddi_reports) == 1
    assert len(ctx.fda_ddi_reports[0].clinical_pk_and_tested_negative_ddis) == 3
    assert len(ctx.fda_ddi_reports[0].in_vitro_enzyme_induction) == 2
    assert set(ctx.fda_ddi_reports[0].in_vitro_enzymes_flagged) == {"CYP2B6", "CYP3A4", "UGT1A4"}


def test_cycle1_stage3b_strips_anatomical_qualifiers_and_uses_broader_ctgov_fallback(tmp_path: Path) -> None:
    """MAJOR #5: Strip 'Right frontal' anatomical qualifiers and fall back to 'glioma' when subtype CT.gov returns 0."""
    nct_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT06776250",
                "acronym": "TARGID",
                "briefTitle": "Tarlatamab in Recurrent Brain Cancers",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "armsInterventionsModule": {"interventions": [{"name": "Tarlatamab", "type": "BIOLOGICAL"}]},
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion Criteria:\n- Recurrent glioma\nExclusion Criteria:\n- Prior DLL3 therapy"
            },
        }
    }

    def _ctgov_handler(query: str, **_: Any) -> dict[str, Any]:
        if query.strip().upper() == "NCT06776250":
            return {"source": "ctgov", "mode": "study", "nct_id": "NCT06776250", "study": nct_study}
        # Subtype "astrocytoma ..." returns 0 hits, while broader "glioma ..." returns NCT06776250!
        if query.lower().startswith("glioma"):
            return {
                "source": "ctgov",
                "mode": "search",
                "count": 1,
                "studies": [{"nct_id": "NCT06776250", "title": "Tarlatamab in Brain Cancers", "overall_status": "RECRUITING"}],
            }
        return {"source": "ctgov", "mode": "search", "count": 0, "studies": []}

    mock_fetcher = _MockLiveBioFetcher({"ctgov": _ctgov_handler})
    ctx = _PipelineRuntimeContext(
        live_bio_pull=True,
        live_fetcher=mock_fetcher,
        primary_condition="Right frontal astrocytoma",
    )
    ledger = CaseLedger(
        case_id="ctgov-fallback",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Check CT.gov queries",
        coverage_manifest=CoverageManifest(
            case_id="ctgov-fallback",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        transcriptome_targets=[
            TranscriptomeTargetRecord(gene="DLL3", source_pipeline="salmon", metric_unit="TPM", value=361.2)
        ],
    )

    out = _run_default_stage3b_literature_and_trials(ledger, {}, ctx, run_dir=tmp_path)
    all_queries = [q for _, q, _, _ in mock_fetcher.calls]
    assert all("right" not in q.lower() and "frontal" not in q.lower() for q in all_queries)
    ct_queries = [q for src, q, _, _ in mock_fetcher.calls if src == "ctgov"]
    assert any(q.lower().startswith("astrocytoma") for q in ct_queries)
    assert any(q.lower().startswith("glioma") for q in ct_queries)
    assert "NCT06776250" in {tc.nct_id for tc in out.trial_cards}


def test_cycle1_triangle_lab_aliases_and_real_kind_fern_shore_pass_stage6a(tmp_path: Path) -> None:
    """MAJOR #6: Canonicalize Triangle lab aliases and prevent colliding subset DATE_WINDOW_ERROR in Stage 6A."""
    # A. Synthetic colliding Triangle aliases & flow-cytometry subsets pass Stage 6A cleanly
    synthetic_tri = {
        "case_id": "kind-fern-shore",
        "question": "Am I on the best treatment?",
        "conditions": [{"text": "Right frontal astrocytoma"}],
        "medications": [{"text": "Vorasidenib"}],
        "documents": [],
        "results": [
            {"name": "AST", "unit": "U/L", "points": [{"at": "2025-02-06", "value": "69", "number": 69.0}]},
            {"name": "AST (Aspartate Aminotransferase)", "unit": "U/L", "points": [{"at": "2025-04-28", "value": "25", "number": 25.0}]},
            {"name": "Aspartate Aminotransferase (AST)", "unit": "U/L", "points": [{"at": "2026-02-10", "value": "23", "number": 23.0}]},
            {"name": "Alanine Aminotransferase (ALT)", "unit": "U/L", "points": [{"at": "2026-02-10", "value": "49", "number": 49.0}]},
            {"name": "Alkaline Phosphatase (ALP)", "unit": "U/L", "points": [{"at": "2026-02-10", "value": "74", "number": 74.0}]},
            {"name": "Albumin", "unit": "g/dL", "points": [{"at": "2025-04-28", "value": "4.5", "number": 4.5}]},
            {"name": "Total Globulin", "unit": "g/dL", "points": [{"at": "2025-04-28", "value": "2.6", "number": 2.6}]},
            {"name": "A/G Ratio (Albumin/Globulin)", "unit": "ratio", "points": [{"at": "2025-04-28", "value": "1.7", "number": 1.7}]},
            {"name": "Lymphocytes", "unit": "%", "points": [{"at": "2023-09-01", "value": "36", "number": 36.0}]},
            {"name": "% CD19+ Lymphocytes", "unit": "%", "points": [{"at": "2023-09-01", "value": "19.9", "number": 19.9}]},
        ],
    }
    syn_bundle = tmp_path / "syn_labs.json"
    syn_bundle.write_text(
        json.dumps({"triangle_public_json": synthetic_tri, "blind_critic_response": _pass_critic_payload()}),
        encoding="utf-8",
    )
    res_syn = run_pipeline(
        KIND_FERN_SHORE_YAML,
        offline_bundle_path=syn_bundle,
        dry_run_triangle=True,
        runs_dir=tmp_path / "runs_syn",
        workspace_root=tmp_path,
    )
    assert res_syn.status == "COMPLETED", f"Synthetic lab alias run failed: {res_syn.error_message}"
    assert res_syn.preflight_passed is True
    syn_ledger = CaseLedger.model_validate_json(
        (Path(res_syn.final_dir or "") / "case_ledger.json").read_text(encoding="utf-8")
    )
    ast_audits = [a for a in syn_ledger.lab_audits if "AST" in a.canonical_name.upper()]
    assert len(ast_audits) == 1
    assert ast_audits[0].canonical_name == "AST"
    assert len(ast_audits[0].all_draws) == 3

    # B. Real packaged kind-fern-shore dataset end-to-end passes Stage 6A cleanly!
    if (DEFAULT_DATASET_DIR / "case_baseline.json").is_file():
        cb = json.loads((DEFAULT_DATASET_DIR / "case_baseline.json").read_text(encoding="utf-8"))
        bam = json.loads(
            (DEFAULT_DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").read_text(encoding="utf-8")
        )
        real_bundle = tmp_path / "real_kfs.json"
        real_bundle.write_text(
            json.dumps(
                {
                    "triangle_public_json": cb,
                    "analysis_tables_dir": str(DEFAULT_DATASET_DIR / "analysis_tables"),
                    "raw_bam_metrics_neutral": bam,
                    "bio_cache_dir": str(DEFAULT_DATASET_DIR / "bio_cache"),
                    "blind_critic_response": _pass_critic_payload(),
                }
            ),
            encoding="utf-8",
        )
        res_real = run_pipeline(
            KIND_FERN_SHORE_YAML,
            offline_bundle_path=real_bundle,
            dry_run_triangle=True,
            runs_dir=tmp_path / "runs_real",
            workspace_root=tmp_path,
        )
        assert res_real.status == "COMPLETED", f"Real kind-fern-shore Stage 6A failed: {res_real.error_message}"
        assert res_real.preflight_passed is True

