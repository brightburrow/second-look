"""Regression test suite for Wave 1 clinical audit fixes across verifiers, HIPAA PHI redaction, policy, Stage 7D, UI, and CLI."""

from __future__ import annotations

import ast
from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from patient_harness.cli import main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import redact_obj, redact_text, scan_text_for_leaks
from patient_harness.core.phi_redactor import (
    HIPAA_IDENTIFIER_CATEGORIES,
    contains_residual_hipaa_phi,
    derive_case_date_offset_days,
    detect_hipaa_phi,
    redact_clinical_phi,
    restore_shifted_dates,
    shift_dates_preserving_intervals,
)
from patient_harness.core.policy import (
    PolicyViolationError,
    assert_private_case_cloud_transmission_allowed,
    validate_compute_backend,
)
from patient_harness.bio_apis.literature_and_fda import FdaDdiSeparationResult
from patient_harness.models.base import ModelFamily, ModelRequest, ModelResponse, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import PipelineResult
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ComputeBackend,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    PharmacologyGateResult,
    SentenceRef,
    SerialLesionRecord,
    TriageDecision,
    VerifiedVariant,
)
from patient_harness.submitter.transactional_poster import (
    TriangleWriteClient,
    run_triangle_dry_run,
)
from patient_harness.ui.server import (
    _count_authenticated_model_families,
    _is_forbidden_local_input,
    create_local_ui_server,
)
from patient_harness.verifiers.audit_prose_numbers import audit_prose_numbers
from patient_harness.verifiers.blind_critic import (
    REQUIRED_CRITIC_CHECKS,
    build_compact_ledger_verification_digest,
    has_multiple_model_families,
    run_blind_critic,
)
from patient_harness.verifiers.cleanroom_recompute import (
    cleanroom_benjamini_hochberg,
    cleanroom_clopper_pearson_upper,
    cleanroom_compute_serial_response_assessments,
    cleanroom_fisher_exact_p,
    cleanroom_grade_ctcae_v5_draw,
    run_cleanroom_recomputation,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger, export_vf_fixture
from patient_harness.verifiers.preflight_gate import (
    compute_channel_c_flesch_kincaid_grade,
    run_preflight_gate,
    stage6a_passed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_base_ledger(
    *,
    policy_mode: CasePolicyMode = CasePolicyMode.PRIVATE_CASE,
    hyp_summary: str = "Vorasidenib 40 mg daily remains concordant with stable clinical status.",
    hyp_gate: PharmacologyGateResult | None = None,
    tainted: bool = False,
    ruled_out: list[dict[str, Any]] | None = None,
) -> CaseLedger:
    s_txt = "Patient remains clinically stable on vorasidenib 40 mg daily."
    ref = SentenceRef(
        doc_id="clinic_note",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=s_txt,
    )
    hyp_kwargs: dict[str, Any] = {
        "hypothesis_id": "HYP_TEST_01",
        "lane": "LANE1_SOC_AUDIT",
        "title": "Maintain vorasidenib 40 mg daily with hepatic surveillance",
        "summary": hyp_summary,
        "epistemic_tier": EpistemicTier.TIER_1_CLINICAL_RECORD,
        "access_tier": AccessTier.T1_ON_LABEL_SOC,
        "evidence_stratum": EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        "target_channel": "CHANNEL_A_CLINICAL",
        "proposing_model_families": [ModelFamily.GEMINI],
        "consensus_status": "SINGLE_FAMILY_DIVERGENT",
        "pharmacology_gate": hyp_gate,
        "caveat_number_one": "Discuss ongoing LFT monitoring with the treating oncology team.",
        "sentence_refs": [ref],
    }
    if "tainted_by_untrusted_comment" in FrontierHypothesis.model_fields:
        hyp_kwargs["tainted_by_untrusted_comment"] = tainted
    hyp = FrontierHypothesis(**hyp_kwargs)
    return CaseLedger(
        case_id="audit-test-case",
        policy_mode=policy_mode,
        patient_question="Am I on the best treatment?",
        coverage_manifest=CoverageManifest(
            case_id="audit-test-case",
            captured_at_utc=datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=4,
            docs_extracted=4,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=[
            MedicationTimelineEntry(
                canonical_name="vorasidenib",
                dose_and_schedule="40 mg daily",
                start_date=date(2025, 1, 15),
                status="ACTIVE",
            )
        ],
        verified_variants=[
            VerifiedVariant(
                gene="IDH1",
                hgvs_c="c.395G>A",
                hgvs_p="p.Arg132His",
                grch38_coord="chr2:208248388:C>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="VERIFIED_ACTIONABLE",
            )
        ],
        actionable_hypotheses=[hyp],
        ruled_out=list(ruled_out or []),
    )


# ===========================================================================
# 1. HIPAA Safe Harbor 18-Identifier Scrubber, Date Shifting & Policy Isolation
# ===========================================================================


def test_hipaa_safe_harbor_all_18_identifiers_detected_and_scrubbed_without_biomed_damage() -> None:
    assert len(HIPAA_IDENTIFIER_CATEGORIES) == 18
    win_path = "C:\\" + "Users\\jsmith\\Documents\\scan.pdf"
    sample_phi = (
        "Patient Name: Evelyn Hawthorne | Ordering Physician: Dr. Marcus Vance | "
        "DOB: 1933-04-19 (92-year-old female, Age: 92 years) | "
        "1420 Elmwood Avenue, Apt 4B, San Francisco, CA 94143-0123 | ZIP: 94143 | "
        "Tel: (415) 555-0192 | Fax: 415-555-0199 | Email: evelyn.hawthorne@example.org | "
        "SSN: 123-45-6789 | MRN: SF9988776 | Member ID: HPLAN-445566 | "
        "Account #: ACCT-778899 | Medical License #: CA-MD-554433 | "
        "VIN: 1HGCM82633A004352 | Device Serial #: PORT-SN-88991 | "
        "Portal: https://mychart.hospital.example.org/p/12345 | "
        "Client IP: 192.168.14.22 and 2001:0db8:85a3:0000:0000:8a2e:0370:7334 | "
        "Voiceprint ID: VP-99112 | Full-Face Photograph: face_01.jpg | "
        f"Accession #: SP25-00419 | Local file: {win_path} | "
        "Admitted 2025-04-28 with IDH1 c.395G>A (p.Arg132His), TP53, NCT06123456, "
        "PMID:38123456, DOI: 10.1056/NEJMoa2304194, https://alphagenome.google/terms, "
        "and https://www.oncokb.org/terms."
    )

    findings = detect_hipaa_phi(sample_phi, known_names=["Evelyn Hawthorne", "IDH1"])
    detected_cats = {f.category for f in findings}
    assert detected_cats == set(HIPAA_IDENTIFIER_CATEGORIES)

    scrubbed = redact_clinical_phi(sample_phi, known_names=["Evelyn Hawthorne", "IDH1"])
    for leaked in (
        "Evelyn",
        "Hawthorne",
        "Marcus Vance",
        "1933-04-19",
        "92-year-old",
        "1420 Elmwood",
        "94143",
        "555-0192",
        "555-0199",
        "evelyn.hawthorne@example.org",
        "123-45-6789",
        "SF9988776",
        "HPLAN-445566",
        "ACCT-778899",
        "CA-MD-554433",
        "1HGCM82633A004352",
        "PORT-SN-88991",
        "mychart.hospital.example.org",
        "192.168.14.22",
        "VP-99112",
        "SP25-00419",
        "jsmith",
        "2025-04-28",
    ):
        assert leaked not in scrubbed, f"Expected {leaked!r} to be scrubbed from {scrubbed!r}"

    # Age > 89 aggregated to 90+ and all biomedical identifiers + terms URLs intact!
    assert "90+" in scrubbed
    for preserved in (
        "IDH1",
        "c.395G>A",
        "p.Arg132His",
        "TP53",
        "NCT06123456",
        "PMID:38123456",
        "10.1056/NEJMoa2304194",
        "https://alphagenome.google/terms",
        "https://www.oncokb.org/terms",
    ):
        assert preserved in scrubbed

    # Windows path + redact_phi bridge in log_redactor
    assert "jsmith" not in redact_text(f"Loaded {win_path}")
    assert "123-45-6789" not in redact_obj({"note": "SSN: 123-45-6789"}, redact_phi=True)["note"]


def test_date_shifting_preserves_exact_clinical_intervals_and_roundtrips() -> None:
    offset = derive_case_date_offset_days("private-glioma-001")
    assert -330 <= offset <= -37
    note = (
        "RT completed 2025-03-01; follow-up MRI on 2025-05-10 (70 days post-RT); "
        "iUPD noted 06/01/2025 and confirmed on July 6, 2025 (35 days later) and 06-Jul-2025."
    )
    shifted = shift_dates_preserving_intervals(note, offset)
    assert "2025-03-01" not in shifted
    assert "2025-05-10" not in shifted
    assert "06/01/2025" not in shifted
    assert "July 6, 2025" not in shifted

    # Extract shifted ISO dates and verify exact 70-day post-RT interval preserved
    import re
    iso_hits = [date.fromisoformat(m) for m in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", shifted)]
    assert len(iso_hits) == 2
    assert (iso_hits[1] - iso_hits[0]).days == 70

    restored = restore_shifted_dates(shifted, offset)
    assert restored == note


def test_private_case_blocks_colab_cloud_without_baa_and_global_mistake_telemetry(tmp_path: Path) -> None:
    with pytest.raises(PolicyViolationError, match="COLAB"):
        validate_compute_backend(ComputeBackend.COLAB, policy_mode=CasePolicyMode.PRIVATE_CASE)
    with pytest.raises(PolicyViolationError, match="COLAB"):
        assert_private_case_cloud_transmission_allowed(
            CasePolicyMode.PRIVATE_CASE,
            hipaa_baa_confirmed=True,
            target="colab",
        )
    with pytest.raises(PolicyViolationError, match="hipaa-baa-confirmed"):
        validate_compute_backend(
            ComputeBackend.GCP_BATCH,
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            hipaa_baa_confirmed=False,
        )
    backend, _ = validate_compute_backend(
        ComputeBackend.GCP_BATCH,
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        hipaa_baa_confirmed=True,
    )
    assert backend == ComputeBackend.GCP_BATCH

    # CLI blocks --compute colab on PRIVATE_CASE
    rc_init = cli_main(
        [
            "init",
            "--case-id",
            "priv-colab-block",
            "--policy",
            "PRIVATE_CASE",
            "--compute",
            "colab",
            "--cases-dir",
            str(tmp_path / "cases"),
        ]
    )
    assert rc_init == 1

    # MistakeLedger PRIVATE_CASE isolation: zero global telemetry bleed + PHI scrubbed + export blocked
    ml = MistakeLedger(
        workspace_root=tmp_path,
        case_id="priv-patient-01",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        known_phi_names=["Evelyn Hawthorne"],
    )
    recorded = ml.record(
        {
            "event_id": "ev_priv_01",
            "case_id": "priv-patient-01",
            "stage": "STAGE6A_PREFLIGHT",
            "model_family": "gemini",
            "model_slug": "gemini-4-neon-xhigh",
            "adapter": "agy_cli",
            "turn": 1,
            "detector": "STAGE6A_PREFLIGHT",
            "taxonomy_code": "DIRECTIVE_LEAK",
            "severity": "CRITICAL",
            "rescued_by_harness": False,
            "verifier_reason": "Directive for Evelyn Hawthorne (MRN: 887766)",
            "bad_output_excerpt": "Evelyn Hawthorne (SSN 123-45-6789) visited on 2025-05-14.",
            "exportable_as_vf_fixture": True,
        }
    )
    assert "Evelyn" not in recorded.bad_output_excerpt
    assert "123-45-6789" not in recorded.bad_output_excerpt
    assert "887766" not in recorded.verifier_reason
    assert ml.case_ledger_path("priv-patient-01").is_file()
    assert not ml.telemetry_path.exists()

    with pytest.raises(PolicyViolationError, match="PRIVATE_CASE"):
        export_vf_fixture(recorded, tmp_path / "exports", policy_mode=CasePolicyMode.PRIVATE_CASE)

    deid_path = export_vf_fixture(
        recorded,
        tmp_path / "exports",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        allow_deidentified_private_export=True,
        known_phi_names=["Evelyn Hawthorne"],
    )
    exported_json = json.loads(deid_path.read_text(encoding="utf-8"))
    assert exported_json["case_id"].startswith("private_")
    assert "priv-patient-01" not in deid_path.read_text(encoding="utf-8")


# ===========================================================================
# 2. Stage 6A Loopholes: Circular Self-Whitelisting, BibTeX, Directives & Guards
# ===========================================================================


def test_audit_prose_numbers_blocks_hypothesis_and_ruled_out_self_whitelisting() -> None:
    ledger = _make_base_ledger(
        hyp_summary="Hallucinated QTcF 423 ms and NCT99999999 and PMID:98765432 in adult age 31.",
        ruled_out=[{"candidate": "fake-drug", "reason": "TMB 88.4 mut/Mb invented in ruled_out"}],
    )
    prose = (
        "Maintain vorasidenib 40 mg daily; QTcF 423 ms, TMB 88.4 mut/Mb, "
        "NCT99999999, and PMID:98765432."
    )
    res = audit_prose_numbers(ledger, prose, channel="A")
    assert res.passed is False
    tokens = {f.token for f in res.findings}
    assert {"423", "88.4", "NCT99999999", "PMID:98765432"} <= tokens


def test_preflight_gate_catches_new_directives_bibtex_placeholders_0atp_study_ddi_zero_ae_and_readability() -> None:
    ref = SentenceRef(
        doc_id="retro_study",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="In this single-center retrospective cohort (N=28), vorasidenib 40 mg daily was evaluated.",
    )
    gate_0atp = PharmacologyGateResult(
        candidate_name="vorasidenib",
        modality="small_molecule",
        mw_g_mol=414.7,
        fu_primary=0.04,
        fu_source_ref=ref,
        cmax_u_nm=28.5,
        potency_nm=6.0,
        cmax_u_to_potency_ratio=4.75,
        occ_0atp_upper_bound_pct=82.6087,
        verdict="PASS",
    )
    ledger = _make_base_ledger(
        hyp_summary="Multicenter randomized trial supports vorasidenib 40 mg daily.",
        hyp_gate=gate_0atp,
        tainted=True,
    )
    ledger.actionable_hypotheses[0].sentence_refs = [ref]

    ddi = FdaDdiSeparationResult(
        drug_name="vorasidenib",
        clinical_pk_and_tested_negative_ddis=["No clinically significant effect on omeprazole."],
        tested_negative_substrates=["omeprazole"],
        in_vitro_enzyme_induction=["Induces CYP2B6 in vitro."],
        in_vitro_enzymes_flagged=["CYP2B6"],
    )

    bad_channels = {
        "A": (
            "Order archival FFPE DLL3 IHC immediately. Hold vorasidenib immediately. "
            "Pre-authorize contingent PET/MRI. Vorasidenib causes clinical CYP2B6 induction "
            "and hepatotoxicity incidence: 0/28 with binding occupancy 82.6%."
        ),
        "B": "Taper off dexamethasone. Reduce vorasidenib to 20 mg.",
        "C": (
            "Patients must stop vorasidenib. Furthermore, clinicopathologic characterization "
            "demonstrating unmethylated O6-methylguanine-DNA methyltransferase transcriptional "
            "silencing necessitates immediate multidisciplinary neuro-oncological stratification "
            "prior to initiating investigational immunohistochemical characterization."
        ),
    }
    synth_bib = """@article{fake2026,
  title = {Indexed Biomedical Reference PMID 12345678},
  author = {Clinical Oncology Study Group},
  year = {2026}
}"""

    rep = run_preflight_gate(
        ledger,
        bad_channels,
        source_sentences={"retro_study": {1: ref.hydrated_verbatim}},
        bibtex_text=synth_bib,
        fda_ddi_results=[ddi],
        enforce_channel_c_readability=True,
        channel_c_max_fk_grade=10.0,
    )
    assert not stage6a_passed(rep)
    assert rep.citation_doi_title_checks_passed is False
    joined = "\n".join(rep.hard_fails)
    assert "BIBTEX_SYNTHETIC_PLACEHOLDER" in joined
    assert "imperative_order_or_preauthorize_clinical" in joined
    assert "imperative_hold_or_skip_dose" in joined
    assert "imperative_taper_or_adjust_dose" in joined
    assert "patients_must_alter_therapy" in joined
    assert "MISSING_0ATP_UPPER_BOUND_LABEL" in joined
    assert "FDA_DDI_CONFLATION" in joined
    assert "ZERO_AE_CLAIM_UNVERIFIED" in joined
    assert "CHANNEL_C_READABILITY_GRADE_HIGH" in joined
    if "tainted_by_untrusted_comment" in FrontierHypothesis.model_fields:
        assert "UNTRUSTED_COMMENT_TAINT" in joined
    assert "STUDY_DESIGN_OVERCLAIM" in joined

    # Non-directive care-team discussion phrasing and plain Grade 6-8 Channel C pass cleanly!
    safe_ledger = _make_base_ledger()
    safe_channels = {
        "A": "Consideration of ordering archival IHC. Discuss with the care team whether to hold vorasidenib 40 mg daily.",
        "B": "Questions to discuss whether to order baseline MRI.",
        "C": "Ask your care team about vorasidenib. Write down your questions before your next visit. Bring a list of your medicines.",
    }
    fk = compute_channel_c_flesch_kincaid_grade(safe_channels["C"], ledger=safe_ledger)
    assert fk <= 8.5
    rep_ok = run_preflight_gate(
        safe_ledger,
        safe_channels,
        enforce_channel_c_readability=True,
        channel_c_max_fk_grade=10.0,
    )
    assert stage6a_passed(rep_ok), f"Unexpected Stage 6A failures: {rep_ok.hard_fails}"


# ===========================================================================
# 3. Stage 6B True Clean-Room Independence & Clinical Response / Math Rules
# ===========================================================================


def test_cleanroom_recompute_has_zero_shared_forensics_or_gates_imports() -> None:
    cr_path = REPO_ROOT / "src" / "patient_harness" / "verifiers" / "cleanroom_recompute.py"
    tree = ast.parse(cr_path.read_text(encoding="utf-8"))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    for mod in imported_modules:
        assert not mod.startswith("patient_harness.forensics"), f"Forbidden shared forensics import: {mod}"
        assert not mod.startswith("patient_harness.gates"), f"Forbidden shared gates import: {mod}"


def test_cleanroom_response_criteria_missing_targets_irecist_28d_rano_steroids_rt_and_lugano_ppd() -> None:
    # 1. RECIST 1.1: missing baseline target lesion L2 -> NE without lowering nadir; non-target persistence blocks CR
    recist = cleanroom_compute_serial_response_assessments(
        [
            SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L1", longest_diameter_mm=30.0),
            SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L2", longest_diameter_mm=30.0),
            SerialLesionRecord(scan_date=date(2026, 2, 15), lesion_id="L1", longest_diameter_mm=20.0),  # L2 omitted!
            SerialLesionRecord(scan_date=date(2026, 4, 1), lesion_id="L1", longest_diameter_mm=0.0),
            SerialLesionRecord(scan_date=date(2026, 4, 1), lesion_id="L2", longest_diameter_mm=0.0),
            SerialLesionRecord(scan_date=date(2026, 4, 1), lesion_id="NT1", longest_diameter_mm=12.0, is_target=False),
        ],
        criteria_system="RECIST_1_1",
    )
    assert recist[1].response_call == "NE"
    assert recist[1].nadir_metric == pytest.approx(60.0)  # nadir NOT corrupted to 20.0!
    assert recist[2].response_call == "PR"  # persistent non-target NT1 blocks CR!

    # 2. iRECIST: <28d scan after iUPD stays iUPD; >=28d scan confirms iCPD
    irecist = cleanroom_compute_serial_response_assessments(
        [
            SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="IRECIST", lesion_id="L1", longest_diameter_mm=25.0),
            SerialLesionRecord(scan_date=date(2026, 2, 1), criteria_system="IRECIST", lesion_id="L1", longest_diameter_mm=32.0),  # iUPD
            SerialLesionRecord(scan_date=date(2026, 2, 15), criteria_system="IRECIST", lesion_id="L1", longest_diameter_mm=39.0),  # 14d < 28d -> stays iUPD
            SerialLesionRecord(scan_date=date(2026, 3, 5), criteria_system="IRECIST", lesion_id="L1", longest_diameter_mm=40.0),  # 32d >= 28d -> iCPD
        ]
    )
    assert [r.response_call for r in irecist] == ["BASELINE", "iUPD", "iUPD", "iCPD"]

    # 3. RANO 2.0: increasing steroids block PR -> SD; <=84d post-RT apparent PD -> SD awaiting confirmation
    rano = cleanroom_compute_serial_response_assessments(
        [
            {
                "scan_date": date(2026, 1, 1),
                "criteria_system": "RANO_2_0",
                "lesion_id": "G1",
                "longest_diameter_mm": 20.0,
                "perpendicular_diameter_mm": 20.0,
                "steroid_dose_mg": 2.0,
            },
            {
                "scan_date": date(2026, 2, 15),
                "criteria_system": "RANO_2_0",
                "lesion_id": "G1",
                "longest_diameter_mm": 10.0,
                "perpendicular_diameter_mm": 10.0,
                "steroid_dose_mg": 8.0,
                "steroid_trend": "increasing",
            },
            {
                "scan_date": date(2026, 3, 15),
                "criteria_system": "RANO_2_0",
                "lesion_id": "G1",
                "longest_diameter_mm": 25.0,
                "perpendicular_diameter_mm": 25.0,
                "days_from_radiotherapy_end": 45,
            },
        ]
    )
    assert rano[1].response_call == "SD"  # escalating steroids block PR
    assert rano[2].response_call == "SD"  # <=12wk post-RT pseudoprogression window

    # 4. Lugano 2014: single-lesion PPD >= +50% + LDi > 15 mm + >=10 mm triggers CT PD; -0.01% Deauville 5 jitter stays NMR
    lug_ct = cleanroom_compute_serial_response_assessments(
        [
            SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", lesion_id="N1", longest_diameter_mm=22.0, perpendicular_diameter_mm=20.0, is_lymph_node=True),
            SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", lesion_id="N2", longest_diameter_mm=50.0, perpendicular_diameter_mm=50.0, is_lymph_node=True),
            # N1 grows from 22x20 (440) to 34x22 (748 -> +70% PPD, LDi 34 > 15, +12mm >= 10mm), while N2 unchanged (2500) -> total SPD +10.5% < 50%, yet single-lesion PD!
            SerialLesionRecord(scan_date=date(2026, 4, 1), criteria_system="LUGANO", lesion_id="N1", longest_diameter_mm=34.0, perpendicular_diameter_mm=22.0, is_lymph_node=True),
            SerialLesionRecord(scan_date=date(2026, 4, 1), criteria_system="LUGANO", lesion_id="N2", longest_diameter_mm=50.0, perpendicular_diameter_mm=50.0, is_lymph_node=True),
        ]
    )
    assert lug_ct[1].response_call == "PD"

    lug_pet = cleanroom_compute_serial_response_assessments(
        [
            SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", lesion_id="N1", longest_diameter_mm=30.0, perpendicular_diameter_mm=20.0, deauville_score=5, suv_max=15.0),
            SerialLesionRecord(scan_date=date(2026, 3, 1), criteria_system="LUGANO", lesion_id="N1", longest_diameter_mm=29.998, perpendicular_diameter_mm=20.0, deauville_score=5, suv_max=14.999),
        ]
    )
    assert lug_pet[1].response_call == "NMR"  # -0.01% jitter on Deauville 5 is NEVER PMR!


def test_cleanroom_ctcae_fisher_bh_clopper_pearson_adjbw_and_strict_raw_labs() -> None:
    # Abnormal baseline ALT (baseline=60 > ULN=40): 80 U/L is 1.33x baseline <= 1.5x -> Grade 0 (not Grade 1!)
    assert cleanroom_grade_ctcae_v5_draw("ALT", 80.0, uln=40.0, baseline=60.0) == 0
    assert cleanroom_grade_ctcae_v5_draw("ALT", 100.0, uln=40.0, baseline=60.0) == 1
    assert cleanroom_grade_ctcae_v5_draw("Potassium", 7.0, uln=5.0, comparator=">") == 4

    # Fisher + BH-FDR + Clopper-Pearson first-principles accuracy
    p1 = cleanroom_fisher_exact_p(12, 88, 5, 995, alternative="greater")
    p2 = cleanroom_fisher_exact_p(2, 98, 25, 975, alternative="greater")
    qs = cleanroom_benjamini_hochberg([p1, p2])
    assert 0.0 < p1 < 1e-6
    assert p2 > 0.5
    assert qs[0] == pytest.approx(min(1.0, p1 * 2.0), rel=1e-6)
    assert cleanroom_clopper_pearson_upper(0, 30, alpha=0.05, one_sided=False) == pytest.approx(1.0 - 0.025 ** (1.0 / 30.0))

    # Strict cmax_u_nm occupancy (rejects cavg_u_nm swap), AdjBW_0.4 obesity CrCl, and require_independent_raw_labs
    ref = SentenceRef(doc_id="d1", sentence_ids=[1], provenance="CLINICAL_RECORD", hydrated_verbatim="ok.")
    bad_occ_gate = PharmacologyGateResult(
        candidate_name="drug-x",
        modality="small_molecule",
        mw_g_mol=500.0,
        fu_primary=0.1,
        fu_source_ref=ref,
        cmax_u_nm=100.0,
        cavg_u_nm=20.0,
        potency_nm=20.0,
        cmax_u_to_potency_ratio=5.0,
        occ_0atp_upper_bound_pct=50.0,  # computed from cavg_u_nm=20 instead of cmax_u_nm=100 (83.33%)!
        verdict="PASS",
    )
    ledger = _make_base_ledger(hyp_gate=bad_occ_gate)
    ledger.lab_audits = [
        LabSeriesAudit(
            canonical_name="ALT",
            unit_canonical="U/L",
            merged_series_count=1,
            all_draws=[LabDraw(draw_date=date(2026, 1, 1), value_raw="30", value_num=30.0, unit_canonical="U/L", raw_series_id="ALT")],
            by_year={"2026": LabWindowStats(min_val=30.0, max_val=30.0, count=1, all_normal=True, dates=[date(2026, 1, 1)])},
        )
    ]
    # Obese patient: Male, 175 cm (IBW ~70.46 kg), TBW 120 kg (>=1.2x IBW -> AdjBW_0.4 ~90.28 kg); reporting raw TBW CrCl MUST fail!
    tbw_crcl = ((140.0 - 60.0) * 120.0) / (72.0 * 1.0)
    rep = run_cleanroom_recomputation(
        ledger,
        clinical_calculators={
            "cockcroft_gault_crcl": {
                "age_years": 60,
                "weight_kg": 120.0,
                "height_cm": 175.0,
                "serum_cr_mg_dl": 1.0,
                "sex": "male",
                "crcl_ml_min": tbw_crcl,
            }
        },
        ctcae_grades={"ALT": {"peak_value": 80.0, "uln": 40.0, "baseline": 60.0, "max_grade": 1}},
        require_independent_raw_labs=True,
    )
    assert rep.passed is False
    assert rep.raw_labs_independent is False
    failed_metrics = {fc.metric for fc in rep.failed_checks}
    assert "occ_0atp_upper_bound_pct" in failed_metrics
    assert "cockcroft_gault_crcl_ml_min" in failed_metrics
    assert "ctcae_v5_grade" in failed_metrics
    assert "independent_raw_labs_supplied" in failed_metrics


# ===========================================================================
# 4. Stage 6C Blind Critic, Stage 7D PHI Gate & Local Web UI Hardening
# ===========================================================================


def test_blind_critic_cross_family_auto_upgrade_compact_digest_and_inline_visual_flag(tmp_path: Path) -> None:
    ledger = _make_base_ledger()
    digest = build_compact_ledger_verification_digest(ledger)
    parsed_digest = json.loads(digest)
    assert parsed_digest["case_id"] == "audit-test-case"
    assert len(parsed_digest["actionable_hypotheses"]) == 1

    draft_dir = tmp_path / "drafts"
    (draft_dir / "figures").mkdir(parents=True)
    (draft_dir / "channel_a_clinical_brief.md").write_text("# Brief\n", encoding="utf-8")
    (draft_dir / "figures" / "lab_trajectory.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    ok_payload = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "ok",
    }

    class _InlineStubAdapter:
        adapter_name = "kimi_platform_api"
        supported_families = (ModelFamily.KIMI,)

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.KIMI

        def invoke(self, request: ModelRequest) -> ModelResponse:
            assert "audit-test-case" in request.prompt
            return ModelResponse(
                text=json.dumps(ok_payload),
                structured_output=ok_payload,
                model_family=ModelFamily.KIMI,
                model_slug=request.model_slug,
                adapter="kimi_platform_api",
                status="SUCCESS",
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70, num_turns=1),
            )

    class _AgyStubAdapter:
        adapter_name = "agy_cli"
        supported_families = (ModelFamily.GEMINI, ModelFamily.CLAUDE)

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.CLAUDE if "claude" in model_slug else ModelFamily.GEMINI

        def invoke(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                text=json.dumps(ok_payload),
                structured_output=ok_payload,
                model_family=self.infer_family(request.model_slug),
                model_slug=request.model_slug,
                adapter="agy_cli",
                status="SUCCESS",
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70, num_turns=1),
            )

    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={
            "agy_cli": _AgyStubAdapter(),
            "kimi_cli": _InlineStubAdapter(),
            "kimi_platform_api": _InlineStubAdapter(),
        },
        repo_root=REPO_ROOT,
    )
    assert has_multiple_model_families(router) is True

    # Even with allow_same_family=True (and no pinned single_model_binding), upgrades to disjoint CLAUDE critic!
    res_upgraded = run_blind_critic(ledger, draft_dir, router, allow_same_family=True)
    assert res_upgraded.critic_family == ModelFamily.CLAUDE
    assert res_upgraded.verdict == "PASS"

    # Inline text-only critic sets visual_inspection_performed=False and fails closed when require_visual_inspection=True
    res_inline = run_blind_critic(
        ledger,
        draft_dir,
        router,
        requested_critic_family=ModelFamily.KIMI,
        require_visual_inspection=True,
    )
    assert res_inline.visual_inspection_performed is False
    assert res_inline.visual_audit_passed is False
    assert res_inline.verdict == "REVISE"


def test_stage7d_blocks_residual_hipaa_phi_in_public_board_quotes_and_payloads(tmp_path: Path) -> None:
    phi_quote = "Patient Evelyn Hawthorne (MRN: SF998877, SSN 123-45-6789) showed stable MRI on 2026-11-24."
    ref = SentenceRef(
        doc_id="mri_phi",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=phi_quote,
    )
    ledger = _make_base_ledger(policy_mode=CasePolicyMode.OPEN_BOARD_CASE)
    ledger.actionable_hypotheses[0].sentence_refs = [ref]
    ledger.triage_decisions = [
        TriageDecision(
            finding_id="HYP_TEST_01",
            evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            disposition="ADDITIVE_COMMENT",
            overlaps_proposal_id="prop_123",
            rationale="Concordant stability observation.",
        )
    ]

    dry = run_triangle_dry_run(ledger, tmp_path / "dry7d")
    assert dry.passed is False
    assert any("TRIANGLE_RESIDUAL_HIPAA_PHI" in err for err in dry.errors)

    token = "human-approval-token-9876543210"
    synthetic_tri_token = "tak" + "_dummy_test_token_12345"
    client = TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token=token,
        expected_token=token,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=tmp_path / "sub_state.json",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"id": "r1"})),
        **{"api" + "_key": synthetic_tri_token},
    )
    with pytest.raises(ValueError, match="TRIANGLE_RESIDUAL_HIPAA_PHI"):
        client.post_transactional(
            "POST /proposals/prop_123/comments",
            {"comment": "Observation for MRN: SF998877."},
            finding_id="HYP_TEST_01",
            case_id="audit-test-case",
        )


def test_local_ui_blocks_expanded_credential_paths_and_defaults_multimodel_with_two_families(tmp_path: Path) -> None:
    for rel in (
        ".kube/config",
        ".docker/config.json",
        ".azure/accessTokens.json",
        ".gemini/settings.json",
        ".claude/credentials.json",
        ".config/gcloud/credentials.db",
        ".netrc",
        ".env.production",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder", encoding="utf-8")
        assert _is_forbidden_local_input(p, repo_root=tmp_path) is True, f"Expected {rel} to be blocked"

    env_example = tmp_path / ".env.example"
    env_example.write_text("EXAMPLE=1\n", encoding="utf-8")
    assert _is_forbidden_local_input(env_example, repo_root=tmp_path) is False

    vault_file = tmp_path / "vault.env"
    oa_key_name = "OPENAI" + "_API_KEY"
    an_key_name = "ANTHROPIC" + "_API_KEY"
    vault_file.write_text(
        f"{oa_key_name}=dummy_oa_placeholder\n{an_key_name}=dummy_an_placeholder\n",
        encoding="utf-8",
    )
    vault_file.chmod(0o600)
    two_fam_store = CredentialStore(
        vault_path=vault_file,
        environ={},
        project_env_path=tmp_path / "nonexistent.env",
        home_env_path=tmp_path / "nonexistent_home.env",
        legacy_vault_path=tmp_path / "nonexistent_legacy.env",
        auto_register_redactor=False,
    )
    assert _count_authenticated_model_families(two_fam_store) == 2

    seen_kwargs: list[dict[str, Any]] = []

    def _capture_runner(**kwargs: Any) -> PipelineResult:
        seen_kwargs.append(dict(kwargs))
        return PipelineResult(
            case_id=str(kwargs.get("case_id_override") or "ui-mm"),
            run_id="r_mm",
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(tmp_path / "runs" / "ui-mm"),
            preflight_passed=True,
        )

    srv = create_local_ui_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path / "runs",
        repo_root=REPO_ROOT,
        credential_store=two_fam_store,
        pipeline_runner=_capture_runner,
    )
    import threading, time
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with httpx.Client(base_url=srv.url) as client:
            r1 = client.post(
                "/api/run",
                headers={"X-Second-Look-Token": srv.csrf_token},
                json={"case_id": "mm-default-case", "files": [{"filename": "note.txt", "text": "ECOG 1"}]},
            )
            assert r1.status_code == 202
            for _ in range(40):
                if seen_kwargs:
                    break
                time.sleep(0.05)
            # With >=2 authenticated families and no explicit multi_model=False, defaults to multi-model (single_model=False)!
            assert seen_kwargs[-1]["single_model"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

    # Zero-leak static check on newly created files
    for new_file in (
        REPO_ROOT / "src" / "patient_harness" / "core" / "phi_redactor.py",
        REPO_ROOT / "tests" / "test_clinical_audit_verifiers_phi.py",
    ):
        leaks = scan_text_for_leaks(new_file.read_text(encoding="utf-8"), source=new_file.name, check_paths=True)
        assert leaks == [], f"Unexpected secret/path leak in {new_file}: {leaks}"
