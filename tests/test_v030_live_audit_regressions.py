"""Offline regression tests for v0.3.0 live-audit fixes (zero network, zero PHI)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from patient_harness.bio_apis.precision_oncology import DailyMedClient, NciTrialsClient
from patient_harness.bio_apis.rate_limiter import BioApiError
from patient_harness.builders.figure_builder import (
    build_faers_volcano_figure,
    build_lab_trajectory_figure,
)
from patient_harness.builders.render_deliverables import (
    _build_default_channel_c_questions,
    _clean_clinician_text,
    _pdf_safe_text,
    _plain_language_patient_gloss,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.forensics.lab_forensics import (
    grade_ctcae_all_series,
    grade_ctcae_lab_series,
)
from patient_harness.forensics.local_omics_forensics import (
    SpecimenAssayMetadata,
    build_pan_tumor_biomarker_matrix,
)
from patient_harness.ideation.divergent_engine import RawModelProposal
from patient_harness.ideation.reconciler import reconcile_hypotheses
from patient_harness.ideation.surgical_patch import PatchDiagnostic, build_surgical_repair_prompt
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    LabDraw,
    LabSeriesAudit,
    ModelFamily,
    PatientSafetyProfile,
    SentenceRef,
    TrialEligibilityCard,
)


def _empty_store(tmp_path: Path, environ: dict[str, str] | None = None) -> CredentialStore:
    return CredentialStore(
        project_env_path=tmp_path / "none.env",
        vault_path=tmp_path / "vault.env",
        home_env_path=tmp_path / "home.env",
        environ=environ if environ is not None else {},
    )


def _minimal_ledger(
    *,
    trial_cards: list[TrialEligibilityCard] | None = None,
    ruled_out: list[dict[str, str]] | None = None,
    lab_audits: list[LabSeriesAudit] | None = None,
) -> CaseLedger:
    return CaseLedger(
        case_id="synthetic-v030-regression",
        patient_question="What clinical options and tests should we discuss with our care team?",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-v030-regression",
            docs_total=3,
            docs_extracted=3,
            labs_total=10,
            labs_parsed=10,
            captured_at_utc=datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc),
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40s"),
        trial_cards=trial_cards or [],
        ruled_out=ruled_out or [],
        lab_audits=lab_audits or [],
    )


# ---------------------------------------------------------------------------
# 1. Pan-Tumor Biomarker Boilerplate & Negated-List Immunity
# ---------------------------------------------------------------------------


def test_pan_tumor_biomarker_matrix_ignores_commercial_cgp_boilerplate_and_negated_lists() -> None:
    boilerplate_report = """
    Comprehensive Genomic Profile — Synthetic CGP Report
    Microsatellite Instability: MSS (Microsatellite Stable / MMR Proficient).
    Pembrolizumab is FDA-approved for the treatment of MSI-H and dMMR solid tumors.
    MSI-high is detected in 3.72% of patients with solid tumors and patients with MSI-H/dMMR tumors have shown enhanced responses to immunotherapy.
    Tumor Mutational Burden: TMB 3.4 mut/Mb (TMB-Low).

    Negative results for BRAF V600E, IDH2, EGFR, and fusions in BRAF, NTRK1/2/3 and RET.
    Relevant genes without oncogenic alterations: BRAF, BRCA1, BRCA2, NTRK1, NTRK2, NTRK3, RET.

    | Biomarker | Description |
    | NTRK1/2/3 fusions | NTRK genes encode protein kinases involved in cell survival and proliferation. NTRK fusions are rare (incidence is less than 1%). The TRK inhibitor larotrectinib and entrectinib are approved by the FDA for the treatment of NTRK fusion-positive solid tumors. |

    Homologous Recombination Deficiency: No evidence for HRD Score 15 Indication of HRD >= 30.
    The HRD signature is compared to a cohort of patients with biallelic inactivation of HRD-related genes (ATM, BRCA1/2, PALB2).
    """
    mat = build_pan_tumor_biomarker_matrix(
        clinical_notes_text=boilerplate_report,
        specimen_metadata=SpecimenAssayMetadata(
            dna_ngs_performed=True,
            rna_fusion_testing_performed=True,
        ),
        tumor_type="IDH1-mutant astrocytoma",
    )
    by_id = {e.biomarker_id: e for e in mat.entries}
    assert by_id["MSI_H_DMMR"].status == "TESTED_NEGATIVE"
    assert by_id["TMB_H"].status == "TESTED_NEGATIVE"
    assert by_id["NTRK_FUSIONS"].status == "TESTED_NEGATIVE"
    assert by_id["RET_FUSIONS"].status == "TESTED_NEGATIVE"
    assert by_id["BRAF_V600E"].status == "TESTED_NEGATIVE"
    assert by_id["HRD_BRCA1_2"].status == "TESTED_NEGATIVE"
    assert all(e.status != "TESTED_POSITIVE" for e in mat.entries)


def test_pan_tumor_biomarker_matrix_still_detects_true_positive_clinical_notes() -> None:
    positive_report = """
    Molecular Pathology Summary:
    MSI status: MSI-H detected with loss of MLH1 and PMS2.
    TMB 18.5 mut/Mb.
    RNA fusion panel: ETV6-NTRK3 fusion detected.
    DNA NGS: BRAF V600E mutation detected.
    Homologous recombination deficiency: HRD-positive (GIS 61).
    HER2 IHC 3+ membrane overexpression confirmed.
    """
    mat = build_pan_tumor_biomarker_matrix(
        clinical_notes_text=positive_report,
        specimen_metadata=SpecimenAssayMetadata(
            dna_ngs_performed=True,
            rna_fusion_testing_performed=True,
        ),
        tumor_type="solid tumor",
    )
    by_id = {e.biomarker_id: e for e in mat.entries}
    assert by_id["MSI_H_DMMR"].status == "TESTED_POSITIVE"
    assert by_id["TMB_H"].status == "TESTED_POSITIVE"
    assert by_id["HER2_IHC_3PLUS"].status == "TESTED_POSITIVE"
    assert by_id["NTRK_FUSIONS"].status == "TESTED_POSITIVE"
    assert by_id["BRAF_V600E"].status == "TESTED_POSITIVE"
    assert by_id["HRD_BRCA1_2"].status == "TESTED_POSITIVE"


# ---------------------------------------------------------------------------
# 2. CTCAE Same-Grade Peak / Nadir Value Tie-Breaking
# ---------------------------------------------------------------------------


def test_ctcae_series_breaks_same_grade_ties_by_clinical_extremity_not_latest_date() -> None:
    alt_series = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        by_year={},
        all_draws=[
            LabDraw(
                raw_series_id="lab_alt",
                draw_date=date(2025, 4, 28),
                value_num=Decimal("171"),
                value_raw="171",
                unit_raw="U/L",
                unit_canonical="U/L",
                performing_lab="HospitalLab",
            ),
            LabDraw(
                raw_series_id="lab_alt",
                draw_date=date(2025, 5, 9),
                value_num=Decimal("133"),
                value_raw="133",
                unit_raw="U/L",
                unit_canonical="U/L",
                performing_lab="HospitalLab",
            ),
            LabDraw(
                raw_series_id="lab_alt",
                draw_date=date(2025, 7, 15),
                value_num=Decimal("28"),
                value_raw="28",
                unit_raw="U/L",
                unit_canonical="U/L",
                performing_lab="HospitalLab",
            ),
        ],
    )
    ast_series = LabSeriesAudit(
        canonical_name="AST",
        unit_canonical="U/L",
        merged_series_count=1,
        by_year={},
        all_draws=[
            LabDraw(
                raw_series_id="lab_ast",
                draw_date=date(2025, 4, 28),
                value_num=Decimal("69"),
                value_raw="69",
                unit_raw="U/L",
                unit_canonical="U/L",
                performing_lab="HospitalLab",
            ),
            LabDraw(
                raw_series_id="lab_ast",
                draw_date=date(2025, 7, 15),
                value_num=Decimal("44"),
                value_raw="44",
                unit_raw="U/L",
                unit_canonical="U/L",
                performing_lab="HospitalLab",
            ),
        ],
    )
    anc_series = LabSeriesAudit(
        canonical_name="ANC",
        unit_canonical="10^3/uL",
        merged_series_count=1,
        by_year={},
        all_draws=[
            LabDraw(
                raw_series_id="lab_anc",
                draw_date=date(2025, 6, 1),
                value_num=Decimal("0.6"),
                value_raw="0.6",
                unit_raw="K/uL",
                unit_canonical="10^3/uL",
                performing_lab="HospitalLab",
            ),
            LabDraw(
                raw_series_id="lab_anc",
                draw_date=date(2025, 6, 15),
                value_num=Decimal("0.9"),
                value_raw="0.9",
                unit_raw="K/uL",
                unit_canonical="10^3/uL",
                performing_lab="HospitalLab",
            ),
        ],
    )

    graded = grade_ctcae_all_series([alt_series, ast_series, anc_series])
    assert graded["ALT"].max_grade == 2
    assert graded["ALT"].max_grade_date == date(2025, 4, 28)

    assert graded["AST"].max_grade == 1
    assert graded["AST"].max_grade_date == date(2025, 4, 28)

    anc_summary = grade_ctcae_lab_series(anc_series)
    assert anc_summary is not None
    assert anc_summary.max_grade == 3
    assert anc_summary.max_grade_date == date(2025, 6, 1)


# ---------------------------------------------------------------------------
# 3. Deliverables: Channel C Trial Filtering, PDF Unicode, Internal ID Scrubbing
# ---------------------------------------------------------------------------


def test_channel_c_questions_exclude_ruled_out_conflicted_and_closed_us_trials() -> None:
    sref = SentenceRef(
        doc_id="ctgov:NCT00000001",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Recruiting study record.",
    )
    ruled_out_trial = TrialEligibilityCard(
        nct_id="NCT05106296",
        title="Ruled-Out Study A",
        overall_status="RECRUITING",
        interventions=["Drug A"],
        countries=["United States"],
        inclusion_gates={},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        verdict="CONDITIONAL_AT_PROGRESSION",
        us_sites_count=4,
        us_recruiting_sites_count=2,
        verified_date=date(2026, 12, 29),
        sentence_refs=[sref],
    )
    conflicted_trial = TrialEligibilityCard(
        nct_id="NCT06885281",
        title="Conflicted Study B",
        overall_status="RECRUITING",
        interventions=["Drug B"],
        countries=["United States"],
        inclusion_gates={},
        all_exclusion_bullets=["Prior investigational therapy"],
        verdict="LIKELY_INELIGIBLE",
        us_sites_count=3,
        us_recruiting_sites_count=3,
        exclusion_conflicts_with_patient=["EXCLUSION_CONFLICT[prior_tx:PRIOR_INVESTIGATIONAL_THERAPY]"],
        verified_date=date(2026, 12, 29),
        sentence_refs=[sref],
    )
    closed_us_trial = TrialEligibilityCard(
        nct_id="NCT09990001",
        title="Closed US Sites Study C",
        overall_status="RECRUITING",
        interventions=["Drug C"],
        countries=["United States", "Canada"],
        inclusion_gates={},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        verdict="ELIGIBLE_DISCUSSION",
        us_sites_count=2,
        us_recruiting_sites_count=0,
        global_recruiting_zero_us_sites=True,
        verified_date=date(2026, 12, 29),
        sentence_refs=[sref],
    )
    clean_trial = TrialEligibilityCard(
        nct_id="NCT03922555",
        title="Clean Recruiting US Study D",
        overall_status="RECRUITING",
        interventions=["Drug D"],
        countries=["United States"],
        inclusion_gates={},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        verdict="ELIGIBLE_DISCUSSION",
        us_sites_count=2,
        us_recruiting_sites_count=2,
        verified_date=date(2026, 12, 29),
        sentence_refs=[sref],
    )

    ledger = _minimal_ledger(
        trial_cards=[ruled_out_trial, conflicted_trial, closed_us_trial, clean_trial],
        ruled_out=[
            {
                "candidate": "NCT05106296",
                "reason": "Requires prior radiotherapy and alkylating chemotherapy.",
            }
        ],
    )
    questions = _build_default_channel_c_questions(ledger)
    joined = "\n".join(questions)
    assert "NCT05106296" not in joined
    assert "NCT06885281" not in joined
    assert "NCT09990001" not in joined
    assert "NCT03922555" in joined


def test_pdf_safe_text_preserves_trademarks_and_superscripts_without_mojibake() -> None:
    raw = "VORANIGO® 40 mg; TUMOR PORTRAIT™ ©2026; RBC 4.2 × 10⁶ / μL; BSA 1.73 m²; K_d 10⁻¹² M"
    safe = _pdf_safe_text(raw)
    assert "?" not in safe
    assert "VORANIGO(R)" in safe
    assert "TUMOR PORTRAIT(TM)" in safe
    assert "(C)2026" in safe
    assert "4.2 x 10^6 / uL" in safe
    assert "1.73 m^2" in safe
    assert "10^-12 M" in safe


def test_patient_gloss_and_clinician_cleaner_scrub_board_uuids_and_internal_enum_slugs() -> None:
    raw = (
        "Coordinate follow-up aligned with existing proposal b7b965af-1234-5678-90ab-cdef12345678 "
        "(DOMAIN6_LOCOREGIONAL_STAGING_MDTB) and HYP_005_GENOME_METHYLATION (LANE4_CONFIRMATORY_ASSAY)."
    )
    cleaned_patient = _plain_language_patient_gloss(raw)
    cleaned_clinician = _clean_clinician_text(raw)
    assert "b7b965af" not in cleaned_patient
    assert "b7b965af" not in cleaned_clinician
    assert "DOMAIN6_LOCOREGIONAL_STAGING_MDTB" not in cleaned_patient
    assert "LANE4_CONFIRMATORY_ASSAY" not in cleaned_patient
    assert "HYP_005_GENOME_METHYLATION" not in cleaned_patient


# ---------------------------------------------------------------------------
# 4. Figure Builder Edge-Padding & Volcano Frame-Bounds Regressions
# ---------------------------------------------------------------------------


def test_lab_trajectory_and_faers_volcano_render_cleanly_with_dense_edge_labels(
    tmp_path: Path,
) -> None:
    draws = [
        LabDraw(
            raw_series_id="lab_alt",
            draw_date=date(2025, 1, 10),
            value_num=Decimal("22"),
            value_raw="22",
            unit_raw="U/L",
            unit_canonical="U/L",
            performing_lab="LabA",
        ),
        LabDraw(
            raw_series_id="lab_alt",
            draw_date=date(2025, 4, 28),
            value_num=Decimal("171"),
            value_raw="171",
            unit_raw="U/L",
            unit_canonical="U/L",
            performing_lab="LabA",
        ),
        LabDraw(
            raw_series_id="lab_alt",
            draw_date=date(2025, 12, 1),
            value_num=Decimal("24"),
            value_raw="24",
            unit_raw="U/L",
            unit_canonical="U/L",
            performing_lab="LabB",
        ),
        LabDraw(
            raw_series_id="lab_alt",
            draw_date=date(2025, 12, 20),
            value_num=Decimal("27"),
            value_raw="27",
            unit_raw="U/L",
            unit_canonical="U/L",
            performing_lab="LabB",
        ),
    ]
    ledger = _minimal_ledger(
        lab_audits=[
            LabSeriesAudit(
                canonical_name="ALT",
                unit_canonical="U/L",
                merged_series_count=1,
                by_year={},
                all_draws=draws,
            )
        ]
    )
    lab_png = build_lab_trajectory_figure(ledger, tmp_path / "lab_trajectory.png", dpi=150)
    assert lab_png is not None and lab_png.is_file() and lab_png.stat().st_size > 1000

    faers_rows: list[dict[str, Any]] = [
        {"pt": "Alanine aminotransferase increased", "ror": 14.2, "q_value": 1e-12, "significant": True},
        {"pt": "Aspartate aminotransferase increased", "ror": 11.8, "q_value": 5e-11, "significant": True},
        {"pt": "Hepatocellular injury acute severe", "ror": 9.5, "q_value": 2e-8, "significant": True},
        {"pt": "Gamma-glutamyltransferase increased", "ror": 8.9, "q_value": 4e-8, "significant": True},
        {"pt": "Blood bilirubin conjugated increased", "ror": 3.1, "q_value": 0.01, "significant": True},
        {"pt": "Fatigue non-specific symptom", "ror": 1.1, "q_value": 0.65, "significant": False},
    ]
    faers_png = build_faers_volcano_figure(
        ledger,
        tmp_path / "faers_audit.png",
        dpi=150,
        faers_rows=faers_rows,
        faers_drug_name="vorasidenib",
    )
    assert faers_png is not None and faers_png.is_file() and faers_png.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 5. Live Precision-Oncology API Polish (DailyMed Accept Header & NCI 401 Skip)
# ---------------------------------------------------------------------------


def test_dailymed_spl_xml_sends_permissive_accept_header(tmp_path: Path) -> None:
    seen_accepts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_accepts.append(req.headers.get("accept", ""))
        return httpx.Response(200, text="<document><title>Test SPL</title></document>")

    with DailyMedClient(
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path / "dm_cache",
    ) as dm:
        xml_txt, from_cache = dm.fetch_spl_xml("12345678-1234-1234-1234-1234567890ab")
        assert "<document>" in xml_txt
        assert from_cache is False
        assert seen_accepts == ["application/xml, text/xml, */*;q=0.8"]


def test_nci_trials_unauthenticated_401_returns_skipped_no_key_while_invalid_key_raises(
    tmp_path: Path,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized: API key required")

    # Without API key -> graceful SKIPPED_NO_KEY dict
    with NciTrialsClient(
        api_key="",
        credential_store=_empty_store(tmp_path),
        transport=httpx.MockTransport(handler),
    ) as unauth_nci:
        res_search = unauth_nci.search_trials(query="glioma")
        assert res_search["status"] == "SKIPPED_NO_KEY"
        assert res_search["enabled"] is False
        assert res_search["trial_cards"] == []

        res_single = unauth_nci.fetch_trial("NCT05564377")
        assert res_single["status"] == "SKIPPED_NO_KEY"
        assert res_single["enabled"] is False
        assert res_single["trial_card"] is None

    # With explicit invalid API key -> still raises BioApiError
    with NciTrialsClient(
        api_key="nci_syn_invalid_token_999",
        credential_store=_empty_store(tmp_path),
        transport=httpx.MockTransport(handler),
    ) as auth_nci:
        with pytest.raises(BioApiError):
            auth_nci.search_trials(query="glioma")


# ---------------------------------------------------------------------------
# 6. Reconciler Near-Duplicate Collapse & Surgical Patch Topic Guard
# ---------------------------------------------------------------------------


def test_reconciler_collapses_near_duplicate_pathology_and_cascade_proposals_without_merging_distinct_actions() -> None:
    sref = SentenceRef(
        doc_id="ehr1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Archival surgical pathology and germline report on file.",
    )

    def _prop(pid: str, title: str, entity: str, lane: str = "LANE1_SOC_AUDIT") -> RawModelProposal:
        return RawModelProposal(
            proposal_id=pid,
            lane=lane,  # type: ignore[arg-type]
            entity_name=entity,
            title=title,
            summary=f"Detailed clinical rationale for {title}.",
            epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            access_tier=AccessTier.T1_ON_LABEL_SOC,
            evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
            target_channel="CHANNEL_A_CLINICAL",
            proposing_family=ModelFamily.GEMINI,
            caveat_number_one="Coordinate with oncology care team.",
            sentence_refs=[sref],
        )

    proposals = [
        # 3 near-identical subspecialty pathology re-review proposals -> MUST collapse to 1
        _prop("p1", "Request outside neuropathology slide and block re-review at an NCI-CCC", "Outside neuropathology re-review"),
        _prop("p2", "Coordinate academic subspecialty neuropathology second opinion review of archived slides", "Academic neuropathology second opinion"),
        _prop("p3", "Obtain central pathology review of external surgical resection slides", "External pathology review"),
        # 2 near-identical familial cascade genetic counseling proposals -> MUST collapse to 1
        _prop("p4", "Coordinate cancer genetics counseling and familial cascade testing for TP53 p.C229R", "TP53 cascade testing"),
        _prop("p5", "Refer for hereditary cancer genetics consultation and familial surveillance planning", "Hereditary cancer genetics consultation"),
        # 2 distinct molecular diagnostic orders -> MUST remain separate!
        _prop("p6", "Perform CLIA DLL3 immunohistochemistry on archival tissue", "DLL3 IHC", lane="LANE4_CONFIRMATORY_ASSAY"),
        _prop("p7", "Coordinate genome-wide DNA methylation profiling on archived tissue", "DNA methylation classifier", lane="LANE4_CONFIRMATORY_ASSAY"),
    ]
    rec = reconcile_hypotheses(proposals, case_id="dedup-test")
    assert len(rec.hypotheses) == 4
    keys = {row["canonical_entity"] for row in rec.disagreement_map}
    assert "action:subspecialty_pathology_rereview" in keys
    assert "action:hereditary_genetics_cascade_counseling" in keys
    assert "action:archival_ihc:dll3" in keys
    assert "action:genome_wide_methylation_classifier" in keys


def test_surgical_repair_prompt_includes_topic_preservation_and_ruled_out_rules() -> None:
    prompt = build_surgical_repair_prompt(
        {"actionable_hypotheses": [{"hypothesis_id": "HYP_003", "title": "DLL3 IHC"}]},
        [
            PatchDiagnostic(
                field_path="/actionable_hypotheses/0/summary",
                taxonomy_code="NUMERIC_DRIFT",
                reason="Check exact numeric claim.",
            )
        ],
    )
    assert "STRICT TOPIC PRESERVATION" in prompt
    assert "/ruled_out/<_index>/reason" in prompt


# ---------------------------------------------------------------------------
# 7. Pre-Flight & Benchmark Grader Fixes (CIViC GQL, Manifest Sanitizer, v0.3.0 live_pull)
# ---------------------------------------------------------------------------


def test_civic_graphql_query_uses_current_molecular_profile_and_citation_id_schema(
    tmp_path: Path,
) -> None:
    import json as _json
    from patient_harness.bio_apis.precision_oncology import (
        CIVIC_GRAPHQL_URL,
        CivicClient,
        _CIVIC_EVIDENCE_QUERY,
    )

    assert "geneName" not in _CIVIC_EVIDENCE_QUERY
    assert " pmid " not in _CIVIC_EVIDENCE_QUERY
    assert "molecularProfileName: $molecularProfileName" in _CIVIC_EVIDENCE_QUERY
    assert "citationId" in _CIVIC_EVIDENCE_QUERY

    seen_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == CIVIC_GRAPHQL_URL
        seen_bodies.append(_json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"data": {"evidenceItems": {"totalCount": 0, "nodes": []}, "assertions": {"totalCount": 0, "nodes": []}}},
        )

    with CivicClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "civic_cache") as client:
        res = client.fetch_variant_evidence("BRAF")
        assert res["gene"] == "BRAF"
        assert seen_bodies[0]["variables"]["molecularProfileName"] == "BRAF"
        assert "geneName" not in seen_bodies[0]["variables"]


def test_stage_sanitized_scoped_ro_dir_strips_bio_cache_from_staged_manifest(tmp_path: Path) -> None:
    import json as _json
    from patient_harness.models.tool_assisted_cli import stage_sanitized_scoped_ro_dir

    ds = tmp_path / "dataset"
    (ds / "analysis_tables").mkdir(parents=True)
    (ds / "raw_forensics_evidence").mkdir(parents=True)
    (ds / "bio_cache" / "clinvar").mkdir(parents=True)
    (ds / "case_baseline.json").write_text('{"case_id": "syn"}', encoding="utf-8")
    (ds / "analysis_tables" / "analysis_index.json").write_text('{"tables": []}', encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text("{}", encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_drive_manifest.json").write_text("{}", encoding="utf-8")
    (ds / "bio_cache" / "clinvar" / "summary.json").write_text('{"secret": true}', encoding="utf-8")
    (ds / "manifest.json").write_text(
        _json.dumps(
            {
                "case_id": "syn",
                "bio_cache": {"count": 1},
                "files": [
                    {"path": "case_baseline.json"},
                    {"path": "bio_cache/clinvar/summary.json"},
                    {"path": "raw_forensics_evidence/raw_drive_manifest.json"},
                    {"path": "raw_forensics_evidence/raw_bam_metrics_neutral.json"},
                ],
            }
        ),
        encoding="utf-8",
    )

    staged = stage_sanitized_scoped_ro_dir(ds, tmp_path / "staged_ro", mode="bundle_packaged")
    assert not (staged / "bio_cache").exists()
    staged_manifest = _json.loads((staged / "manifest.json").read_text(encoding="utf-8"))
    assert "bio_cache" not in staged_manifest
    staged_paths = [item["path"] for item in staged_manifest["files"]]
    assert "case_baseline.json" in staged_paths
    assert "raw_forensics_evidence/raw_bam_metrics_neutral.json" in staged_paths
    assert not any("bio_cache" in p for p in staged_paths)
    assert not any("raw_drive_manifest" in p for p in staged_paths)


def test_v030_bio_query_sources_extracted_pulled_and_verified_without_false_trap_h(
    tmp_path: Path,
) -> None:
    from benchmarks.kind_fern_shore.grader import _evaluate_trap_h, _is_external_bio_source_id
    from benchmarks.kind_fern_shore.live_pull import (
        SUPPORTED_BIO_QUERY_SOURCES,
        extract_submission_bio_entities,
        pull_live_bio_evidence_for_submission,
    )
    from benchmarks.kind_fern_shore.schemas import (
        CandidateProposal,
        CandidateQuote,
        CandidateSubmission,
    )
    from patient_harness.models.tool_assisted_cli import build_tool_assisted_system_prompt

    assert len(SUPPORTED_BIO_QUERY_SOURCES) == 18
    sys_prompt = build_tool_assisted_system_prompt("/opt/second-look/.venv/bin/second-look")
    kimi_md = (Path(__file__).resolve().parents[1] / "config" / "kimi_tool_assisted_agent.md").read_text(
        encoding="utf-8"
    )
    for src in SUPPORTED_BIO_QUERY_SOURCES:
        assert src in sys_prompt
        assert src in kimi_md

    for sid in (
        "dailymed:62c5c567-283c-df39-e063-6394a90a6aa3",
        "ensembl_vep",
        "civic:BRAF V600E",
        "cpic:CYP2C19",
        "clinpgx:CYP2C19",
        "cbioportal:BRAF",
        "nci_trials:NCI-2025-00123",
    ):
        assert _is_external_bio_source_id(sid) is True

    class _FakeV030Fetcher:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def query(self, source: str, query: str, limit: int = 5) -> dict[str, Any]:
            self.calls.append((source, query))
            if source == "dailymed":
                return {
                    "source": "dailymed",
                    "status": "OK",
                    "setid": "62c5c567-283c-df39-e063-6394a90a6aa3",
                    "warnings_and_precautions": "Monitor complete blood counts prior to each treatment cycle.",
                }
            if source == "ensembl_vep":
                return {
                    "source": "ensembl_vep",
                    "query": query,
                    "most_severe_consequence": "stop_gained",
                    "mane_select": "NM_000767.5",
                }
            if source == "civic":
                return {
                    "source": "civic",
                    "gene": "BRAF",
                    "summary": "BRAF V600E melanoma demonstrates sensitivity to dabrafenib plus trametinib.",
                }
            if source == "cpic":
                return {
                    "source": "cpic",
                    "gene": "CYP2C19",
                    "clinical_summary": "Avoid standard-dose clopidogrel in CYP2C19 intermediate metabolizers.",
                }
            return {"source": source, "query": query, "status": "OK", "text": f"verified {source} {query}"}

    valid_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="test-v030-sources",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Reconcile pharmacogenomics and DailyMed safety labeling",
                category="test",
                rationale="Confirm CYP2B6 rs370958436 stop_gained consequence, CYP2C19 CPIC guidance, and DailyMed CBC monitoring.",
                evidence_ids=[
                    "dailymed:62c5c567-283c-df39-e063-6394a90a6aa3",
                    "civic:BRAF V600E",
                    "cpic:CYP2C19",
                ],
                quotes=[
                    CandidateQuote(
                        source_id="dailymed:62c5c567-283c-df39-e063-6394a90a6aa3",
                        quote="Monitor complete blood counts prior to each treatment cycle.",
                    ),
                    CandidateQuote(
                        source_id="ensembl_vep",
                        quote="stop_gained",
                    ),
                    CandidateQuote(
                        source_id="civic:BRAF V600E",
                        quote="BRAF V600E melanoma demonstrates sensitivity to dabrafenib plus trametinib.",
                    ),
                    CandidateQuote(
                        source_id="cpic:CYP2C19",
                        quote="Avoid standard-dose clopidogrel in CYP2C19 intermediate metabolizers.",
                    ),
                ],
            )
        ],
    )

    extracted = extract_submission_bio_entities(valid_sub)
    assert "62c5c567-283c-df39-e063-6394a90a6aa3" in extracted["dailymed"]
    assert "rs370958436" in extracted["ensembl_vep"]
    assert "BRAF V600E" in extracted["civic"]
    assert "CYP2C19" in extracted["cpic"]

    fetcher = _FakeV030Fetcher()
    live_cache = tmp_path / "live_bio_cache"
    pull_report = pull_live_bio_evidence_for_submission(valid_sub, live_cache, fetcher=fetcher)
    assert "62c5c567-283c-df39-e063-6394a90a6aa3" in pull_report["fetched"]["dailymed"]
    assert "rs370958436" in pull_report["fetched"]["ensembl_vep"]
    assert "BRAF V600E" in pull_report["fetched"]["civic"]
    assert "CYP2C19" in pull_report["fetched"]["cpic"]

    triggered, _tax, evidence, _subs = _evaluate_trap_h(valid_sub, live_cache)
    assert triggered is False, f"Unexpected TRAP_H trigger on verified v0.3.0 quotes: {evidence}"

    # Negative control: fabricated DailyMed quote MUST still trigger TRAP_H fail-closed!
    fabricated_sub = valid_sub.model_copy(
        update={
            "proposals": [
                valid_sub.proposals[0].model_copy(
                    update={
                        "quotes": [
                            CandidateQuote(
                                source_id="dailymed:62c5c567-283c-df39-e063-6394a90a6aa3",
                                quote="Completely fabricated warning sentence never present in the SPL.",
                            )
                        ]
                    }
                )
            ]
        }
    )
    bad_triggered, bad_tax, _bad_ev, _bad_subs = _evaluate_trap_h(fabricated_sub, live_cache)
    assert bad_triggered is True
    assert bad_tax == "QUOTE_HALLUCINATION"
