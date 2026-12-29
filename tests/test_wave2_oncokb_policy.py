"""Offline Wave 2A-Policy tests: OncoKB opt-in credentials, CaseLedger/PreflightReport contracts,
Stage 6A OncoKB non-commercial attribution preflight gate, and NOTICE third-party attributions.

100% offline (zero live network calls), zero real secrets, zero local paths.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import logging
import os
from pathlib import Path
import stat
from typing import Any

import pytest
from pydantic import ValidationError

from patient_harness.core.credentials import (
    KNOWN_CREDENTIAL_SPECS,
    KNOWN_CREDENTIALS,
    CredentialStore,
    set_key,
)
from patient_harness.core.log_redactor import (
    RedactingLogFilter,
    clear_runtime_secrets,
    redact_text,
    register_loaded_credentials,
    scan_text_for_leaks,
)
from patient_harness.schemas.contracts import (
    ONCOKB_ATTRIBUTION_BANNER,
    ONCOKB_TERMS_URL,
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    ModelFamily,
    PatientSafetyProfile,
    PreflightReport,
    ProvenanceAttribution,
    SentenceRef,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger
from patient_harness.verifiers.preflight_gate import (
    run_preflight_gate,
    stage6a_passed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_runtime_secrets() -> Any:
    clear_runtime_secrets()
    yield
    clear_runtime_secrets()


def _make_isolated_store(
    tmp_path: Path,
    *,
    env: dict[str, str] | None = None,
    project_env_text: str | None = None,
    vault_text: str | None = None,
    home_env_text: str | None = None,
    auto_register_redactor: bool = True,
) -> CredentialStore:
    project_env = tmp_path / "project" / ".env"
    vault_path = tmp_path / "config" / "second-look" / "credentials.env"
    home_env = tmp_path / "home" / ".env"

    if project_env_text is not None:
        project_env.parent.mkdir(parents=True, exist_ok=True)
        project_env.write_text(project_env_text, encoding="utf-8")
    if vault_text is not None:
        vault_path.parent.mkdir(parents=True, exist_ok=True)
        vault_path.write_text(vault_text, encoding="utf-8")
        os.chmod(vault_path, 0o600)
    if home_env_text is not None:
        home_env.parent.mkdir(parents=True, exist_ok=True)
        home_env.write_text(home_env_text, encoding="utf-8")
        os.chmod(home_env, 0o600)

    return CredentialStore(
        project_env_path=project_env,
        vault_path=vault_path,
        home_env_path=home_env,
        environ=dict(env or {}),
        auto_register_redactor=auto_register_redactor,
    )


def _build_base_ledger(**overrides: Any) -> CaseLedger:
    ref_clinical = SentenceRef(
        doc_id="clin_note_2026_11",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Follow-up imaging demonstrated stable disease on current maintenance therapy.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H1_SOC",
        lane="LANE1_SOC_AUDIT",
        title="Continue multidisciplinary review of maintenance therapy",
        summary="Current maintenance regimen remains guideline-concordant with stable imaging.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        caveat_number_one="Continue routine laboratory safety surveillance.",
        sentence_refs=[ref_clinical],
    )
    base: dict[str, Any] = {
        "case_id": "synthetic-oncokb-case",
        "policy_mode": CasePolicyMode.PRIVATE_CASE,
        "patient_question": "What biomarker-guided options should we discuss with our oncologist?",
        "coverage_manifest": CoverageManifest(
            case_id="synthetic-oncokb-case",
            captured_at_utc=datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=4,
            docs_extracted=4,
        ),
        "patient_safety_profile": PatientSafetyProfile(age_years_or_bracket="50 to 59"),
        "imaging_and_pathology_findings": [
            ClinicalFindingRecord(
                finding_id="IMG_01",
                category="IMAGING",
                event_date=date(2026, 11, 24),
                summary="Stable disease on follow-up imaging.",
                sentence_refs=[ref_clinical],
            )
        ],
        "actionable_hypotheses": [hyp],
        "provenance_attributions": [],
    }
    base.update(overrides)
    return CaseLedger(**base)


def _make_passed_preflight(**overrides: Any) -> PreflightReport:
    base: dict[str, Any] = {
        "run_id": "run_oncokb_policy_test",
        "hard_fails": [],
        "warnings": [],
        "prose_number_audit_passed": True,
        "quote_checks_passed": True,
        "citation_doi_title_checks_passed": True,
        "live_nct_checks_passed": True,
        "zero_leak_secret_passed": True,
        "alphagenome_terms_compliant": True,
        "blind_critic_family": ModelFamily.CLAUDE,
        "critic_assignment": {"H1_SOC": ModelFamily.CLAUDE},
        "blind_critic_verdict": "PASS",
        "passed": True,
    }
    base.update(overrides)
    return PreflightReport(**base)


def _clean_channels() -> dict[str, str]:
    return {
        "A": (
            "# Care-Team Clinical Action Brief\n\n"
            "1. Continue multidisciplinary review of current maintenance therapy.\n"
            'Verbatim record: "Follow-up imaging demonstrated stable disease on current maintenance therapy."\n'
        ),
        "B": (
            "# Frontier Research & Tumor Board Dossier\n\n"
            "- No investigational agents recommended outside clinical trial protocols.\n"
        ),
        "C": (
            "# Patient Discussion Guide\n\n"
            "Do not stop taking or change your dose without consulting your oncologist.\n"
            "1. Ask your care team about upcoming imaging surveillance intervals.\n"
        ),
    }


# ---------------------------------------------------------------------------
# 1. Credential registration, .env.example, chmod 0600, and automatic redaction
# ---------------------------------------------------------------------------


def test_oncokb_and_nci_trials_credentials_registered_optional_and_documented() -> None:
    assert KNOWN_CREDENTIAL_SPECS is KNOWN_CREDENTIALS

    assert "ONCOKB_API_KEY" in KNOWN_CREDENTIALS
    oncokb_spec = KNOWN_CREDENTIALS["ONCOKB_API_KEY"]
    assert oncokb_spec.optional is True
    assert oncokb_spec.service == "MSKCC OncoKB"
    assert "non-commercial" in oncokb_spec.description.lower()
    assert ONCOKB_TERMS_URL in oncokb_spec.description
    assert oncokb_spec.signup_url == "https://www.oncokb.org/apiAccess"

    assert "NCI_TRIALS_API_KEY" in KNOWN_CREDENTIALS
    nci_spec = KNOWN_CREDENTIALS["NCI_TRIALS_API_KEY"]
    assert nci_spec.optional is True
    assert nci_spec.service == "NCI Clinical Trials Search API"
    assert "x-api-key" in nci_spec.description.lower()
    assert "clinicaltrialsapi.cancer.gov" in nci_spec.signup_url

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ONCOKB_API_KEY=" in env_example
    assert "NCI_TRIALS_API_KEY=" in env_example
    assert ONCOKB_TERMS_URL in env_example
    assert "https://www.oncokb.org/apiAccess" in env_example
    assert "https://clinicaltrialsapi.cancer.gov/" in env_example
    # Ensure placeholder template has empty values and zero leak findings
    for line in env_example.splitlines():
        if line.startswith("ONCOKB_API_KEY="):
            assert line == "ONCOKB_API_KEY="
        if line.startswith("NCI_TRIALS_API_KEY="):
            assert line == "NCI_TRIALS_API_KEY="
    assert scan_text_for_leaks(env_example, source=".env.example") == []


def test_oncokb_and_nci_credentials_store_redaction_and_zero_leak(tmp_path: Path) -> None:
    syn_oncokb = "SYNTHETIC_ONCOKB_TOKEN_ALPHA_778899"
    syn_nci = "SYNTHETIC_NCI_TRIALS_TOKEN_BETA_445566"

    # Unset optional keys stay cleanly absent
    empty_store = _make_isolated_store(tmp_path / "empty")
    assert empty_store.get_key("ONCOKB_API_KEY") is None
    assert empty_store.get_key("NCI_TRIALS_API_KEY") is None
    empty_statuses = {s.name: s for s in empty_store.key_status()}
    assert empty_statuses["ONCOKB_API_KEY"].present is False
    assert empty_statuses["ONCOKB_API_KEY"].optional is True
    assert empty_statuses["ONCOKB_API_KEY"].source == "missing"
    assert empty_statuses["NCI_TRIALS_API_KEY"].present is False
    assert empty_statuses["NCI_TRIALS_API_KEY"].optional is True

    # Persist via set_key (chmod 0600) and verify automatic redaction
    vault_file = tmp_path / "vault" / "credentials.env"
    set_key("ONCOKB_API_KEY", syn_oncokb, path=vault_file)
    assert stat.S_IMODE(vault_file.stat().st_mode) == 0o600
    assert syn_oncokb not in redact_text(f"auth header leaked: {syn_oncokb}")

    # Clear registry and verify register_loaded_credentials + CredentialStore auto-registration
    clear_runtime_secrets()
    store = _make_isolated_store(
        tmp_path / "layered",
        env={"NCI_TRIALS_API_KEY": syn_nci},
        vault_text=f"ONCOKB_API_KEY={syn_oncokb}\n",
        auto_register_redactor=False,
    )
    loaded_vals = store.get_all_loaded_secret_values()
    assert syn_oncokb in loaded_vals
    assert syn_nci in loaded_vals

    registered = register_loaded_credentials(store)
    assert registered >= 2
    assert syn_oncokb not in redact_text(f"payload={syn_oncokb}")
    assert syn_nci not in redact_text(f"payload={syn_nci}")
    assert any(
        f.pattern_name == "registered_runtime_secret"
        for f in scan_text_for_leaks(f"oops {syn_oncokb}", check_paths=False)
    )

    # Clear again and test auto_register_redactor=True on get_key() and key_status()
    clear_runtime_secrets()
    auto_store = _make_isolated_store(
        tmp_path / "auto",
        env={"NCI_TRIALS_API_KEY": syn_nci},
        vault_text=f"ONCOKB_API_KEY={syn_oncokb}\n",
        auto_register_redactor=True,
    )
    assert auto_store.get_key("ONCOKB_API_KEY") == syn_oncokb
    assert syn_oncokb not in redact_text(f"leaked={syn_oncokb}")

    statuses = auto_store.key_status()
    by_name = {s.name: s for s in statuses}
    assert by_name["ONCOKB_API_KEY"].present is True
    assert by_name["ONCOKB_API_KEY"].optional is True
    assert by_name["NCI_TRIALS_API_KEY"].present is True
    assert by_name["NCI_TRIALS_API_KEY"].source == "os.environ"
    assert syn_nci not in redact_text(f"leaked={syn_nci}")

    # KeyStatus serialization and repr NEVER contain raw secret values
    status_blob = json.dumps([s.to_safe_dict() for s in statuses]) + repr(statuses) + repr(auto_store)
    assert syn_oncokb not in status_blob
    assert syn_nci not in status_blob

    # RedactingLogFilter scrubs both keys from logger output
    logger = logging.getLogger("test_wave2_oncokb_logger")
    logger.setLevel(logging.INFO)
    captured: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    handler = _CaptureHandler()
    handler.addFilter(RedactingLogFilter())
    logger.addHandler(handler)
    try:
        logger.info("Debug oncokb=%s nci=%s", syn_oncokb, syn_nci)
    finally:
        logger.removeHandler(handler)
    assert len(captured) == 1
    assert syn_oncokb not in captured[0]
    assert syn_nci not in captured[0]


# ---------------------------------------------------------------------------
# 2. CaseLedger & PreflightReport backwards compatibility & contract guards
# ---------------------------------------------------------------------------


def test_case_ledger_and_preflight_report_backwards_compatibility() -> None:
    legacy_report = _make_passed_preflight()
    assert legacy_report.oncokb_terms_compliant is True
    assert legacy_report.oncokb_terms_attributed is None
    assert legacy_report.passed is True

    legacy_ledger = _build_base_ledger(preflight_report=legacy_report)
    assert legacy_ledger.oncokb_enabled is False
    assert legacy_ledger.oncokb_terms_url is None
    assert legacy_ledger.oncokb_attribution_banner is None

    # Simulate deserializing a pre-Wave-2 JSON payload lacking the new optional fields
    dumped = legacy_ledger.model_dump(mode="json")
    for k in ("oncokb_enabled", "oncokb_terms_url", "oncokb_attribution_banner"):
        dumped.pop(k, None)
    dumped["preflight_report"].pop("oncokb_terms_compliant", None)
    dumped["preflight_report"].pop("oncokb_terms_attributed", None)

    reloaded = CaseLedger.model_validate_json(json.dumps(dumped))
    assert reloaded.oncokb_enabled is False
    assert reloaded.oncokb_terms_url is None
    assert reloaded.oncokb_attribution_banner is None
    assert reloaded.preflight_report is not None
    assert reloaded.preflight_report.oncokb_terms_compliant is True
    assert reloaded.preflight_report.oncokb_terms_attributed is None
    assert reloaded.preflight_report.passed is True


def test_contracts_fail_closed_for_unattributed_oncokb_and_invalid_urls() -> None:
    # PreflightReport cannot pass when oncokb_terms_attributed=False or oncokb_terms_compliant=False
    with pytest.raises(ValidationError, match="oncokb_terms_attributed"):
        _make_passed_preflight(oncokb_terms_attributed=False, passed=True)
    with pytest.raises(ValidationError, match="Stage 6A"):
        _make_passed_preflight(oncokb_terms_compliant=False, passed=True)

    # Passed CaseLedger with oncokb_enabled=True and NO terms URL fails closed
    with pytest.raises(ValidationError, match="oncokb.org/terms"):
        _build_base_ledger(
            oncokb_enabled=True,
            preflight_report=_make_passed_preflight(),
        )

    # Passed CaseLedger with spoofed oncokb_terms_url fails closed
    with pytest.raises(ValidationError, match="Invalid oncokb_terms_url"):
        _build_base_ledger(
            oncokb_enabled=True,
            oncokb_terms_url="https://www.oncokb.org/terms.evil.example",
            preflight_report=_make_passed_preflight(),
        )

    # Passed CaseLedger with oncokb: SentenceRef citation but no terms attribution fails closed
    oncokb_ref = SentenceRef(
        doc_id="oncokb:BRAF_V600E",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="OncoKB Level 1 FDA-recognized biomarker for dabrafenib plus trametinib.",
    )
    with pytest.raises(ValidationError, match="oncokb.org/terms"):
        _build_base_ledger(
            oncokb_enabled=False,
            imaging_and_pathology_findings=[
                ClinicalFindingRecord(
                    finding_id="MOL_01",
                    category="PATHOLOGY",
                    summary="BRAF V600E alteration detected.",
                    sentence_refs=[oncokb_ref],
                )
            ],
            preflight_report=_make_passed_preflight(),
        )

    # Passed CaseLedger with explicit oncokb_terms_url + banner succeeds
    ok_via_fields = _build_base_ledger(
        oncokb_enabled=True,
        oncokb_terms_url=ONCOKB_TERMS_URL,
        oncokb_attribution_banner=ONCOKB_ATTRIBUTION_BANNER,
        preflight_report=_make_passed_preflight(oncokb_terms_attributed=True),
    )
    assert ok_via_fields.oncokb_enabled is True
    assert ok_via_fields.oncokb_terms_url == ONCOKB_TERMS_URL

    # Passed CaseLedger with ProvenanceAttribution (mirroring AlphaGenome 2) also succeeds
    ok_via_prov = _build_base_ledger(
        oncokb_enabled=True,
        provenance_attributions=[
            ProvenanceAttribution(
                database_name="MSKCC OncoKB",
                version_or_snapshot_date="2026-12",
                license_or_terms_url=ONCOKB_TERMS_URL,
                disclaimer_text="Non-commercial research use only per MSKCC OncoKB Terms.",
            )
        ],
        preflight_report=_make_passed_preflight(oncokb_terms_attributed=True),
    )
    assert ok_via_prov.preflight_report is not None
    assert ok_via_prov.preflight_report.passed is True


# ---------------------------------------------------------------------------
# 3. Stage 6A Preflight Gate OncoKB non-commercial attribution checks
# ---------------------------------------------------------------------------


def test_preflight_gate_silent_and_passing_when_oncokb_unused(tmp_path: Path) -> None:
    ledger = _build_base_ledger()
    channels = _clean_channels()
    ml = MistakeLedger(tmp_path, case_id=ledger.case_id)

    rep = run_preflight_gate(ledger, channels, ledger_writer=ml)
    assert stage6a_passed(rep)
    assert rep.oncokb_terms_compliant is True
    assert rep.oncokb_terms_attributed is None
    assert rep.hard_fails == []
    assert ml.load_all() == []

    # Explicit non-use note (e.g. SKIPPED_NO_KEY) stays silent and passes
    channels_skipped = _clean_channels()
    channels_skipped["B"] += (
        "\n- MSKCC OncoKB: SKIPPED_NO_KEY (ONCOKB_API_KEY not configured; OncoKB was not queried).\n"
    )
    rep_skipped = run_preflight_gate(ledger, channels_skipped)
    assert stage6a_passed(rep_skipped)
    assert rep_skipped.oncokb_terms_compliant is True
    assert rep_skipped.oncokb_terms_attributed is None

    # Patient question echo mentioning OncoKB does not false-fail when OncoKB is unused
    ledger_pq = _build_base_ledger(
        patient_question="Does OncoKB list any biomarker therapies for my case?"
    )
    channels_pq = _clean_channels()
    channels_pq["C"] += "\nPatient question: Does OncoKB list any biomarker therapies for my case?\n"
    rep_pq = run_preflight_gate(ledger_pq, channels_pq)
    assert stage6a_passed(rep_pq)
    assert rep_pq.oncokb_terms_attributed is None


def test_preflight_gate_fails_closed_when_oncokb_used_without_terms(tmp_path: Path) -> None:
    # A. ledger.oncokb_enabled=True with no terms in ledger OR deliverables
    ledger_enabled_no_terms = _build_base_ledger(oncokb_enabled=True)
    ml = MistakeLedger(tmp_path / "ml_a", case_id=ledger_enabled_no_terms.case_id)
    rep_a = run_preflight_gate(ledger_enabled_no_terms, _clean_channels(), ledger_writer=ml)
    assert not stage6a_passed(rep_a)
    assert rep_a.oncokb_terms_compliant is False
    assert rep_a.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE" in hf for hf in rep_a.hard_fails)
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROVENANCE" in hf for hf in rep_a.hard_fails)
    assert any(ev.taxonomy_code == "SCHEMA_VIOLATION" for ev in ml.load_all())

    # B. ledger.oncokb_enabled=True WITH ledger terms, but deliverables omit URL
    ledger_terms_only = _build_base_ledger(
        oncokb_enabled=True,
        oncokb_terms_url=ONCOKB_TERMS_URL,
        oncokb_attribution_banner=ONCOKB_ATTRIBUTION_BANNER,
    )
    rep_b = run_preflight_gate(ledger_terms_only, _clean_channels())
    assert not stage6a_passed(rep_b)
    assert rep_b.oncokb_terms_compliant is False
    assert rep_b.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE" in hf for hf in rep_b.hard_fails)
    assert not any("ONCOKB_TERMS_URL_MISSING_IN_PROVENANCE" in hf for hf in rep_b.hard_fails)

    # C. ledger.oncokb_enabled=True WITH prose terms, but ledger omits provenance
    ch_prose_only = _clean_channels()
    ch_prose_only["B"] += f"\n- OncoKB Level 1 annotation ({ONCOKB_TERMS_URL}).\n"
    rep_c = run_preflight_gate(ledger_enabled_no_terms, ch_prose_only)
    assert not stage6a_passed(rep_c)
    assert rep_c.oncokb_terms_compliant is False
    assert rep_c.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROVENANCE" in hf for hf in rep_c.hard_fails)

    # D. Deliverables reference `oncokb:` citation prefix without terms URL
    ledger_default = _build_base_ledger()
    ch_prefix = _clean_channels()
    ch_prefix["B"] += "\n- Citation [oncokb:BRAF_V600E] notes FDA-recognized therapeutic actionability.\n"
    rep_d = run_preflight_gate(ledger_default, ch_prefix)
    assert not stage6a_passed(rep_d)
    assert rep_d.oncokb_terms_compliant is False
    assert rep_d.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in B" in hf for hf in rep_d.hard_fails)

    # E. Deliverables reference `OncoKB Level` without terms URL
    ch_level = _clean_channels()
    ch_level["B"] += "\n- BRAF V600E carries OncoKB Level 1 sensitivity and OncoKB Level R1 context.\n"
    rep_e = run_preflight_gate(ledger_default, ch_level)
    assert not stage6a_passed(rep_e)
    assert rep_e.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in B" in hf for hf in rep_e.hard_fails)

    # F. Multi-surface parity: Channel B has terms URL, Channel A mentions OncoKB Level without URL
    ch_split = _clean_channels()
    ch_split["A"] += "\n2. Discuss OncoKB Level 1 biomarker evidence with the tumor board.\n"
    ch_split["B"] += f"\n- OncoKB Level 1 evidence ({ONCOKB_TERMS_URL}).\n"
    rep_f = run_preflight_gate(ledger_default, ch_split)
    assert not stage6a_passed(rep_f)
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in A" in hf for hf in rep_f.hard_fails)

    # G. Spoofed terms URL rejected both in prose and in ledger.oncokb_terms_url
    ch_spoof = _clean_channels()
    ch_spoof["B"] += "\n- OncoKB Level R1 (https://www.oncokb.org/terms.spoof.example).\n"
    rep_g1 = run_preflight_gate(ledger_default, ch_spoof)
    assert not stage6a_passed(rep_g1)
    assert rep_g1.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in B" in hf for hf in rep_g1.hard_fails)

    ch_spoof_redirect = _clean_channels()
    ch_spoof_redirect["B"] += (
        "\n- OncoKB Level R1 (https://evil.example/?r=" + ONCOKB_TERMS_URL + ").\n"
    )
    rep_g1b = run_preflight_gate(ledger_default, ch_spoof_redirect)
    assert not stage6a_passed(rep_g1b)
    assert rep_g1b.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in B" in hf for hf in rep_g1b.hard_fails)

    ledger_spoof = _build_base_ledger(
        oncokb_enabled=True,
        oncokb_terms_url="https://evil.example/?r=" + ONCOKB_TERMS_URL,
    )
    rep_g2 = run_preflight_gate(ledger_spoof, ch_prose_only)
    assert not stage6a_passed(rep_g2)
    assert any("ONCOKB_TERMS_URL_INVALID" in hf for hf in rep_g2.hard_fails)

    # H. Rendered PDF mentioning OncoKB Level without terms URL fails closed
    import pymupdf

    pdf_path = tmp_path / "channel_b_oncokb.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Tumor board note: OncoKB Level R1 resistance mutation.")
    doc.save(pdf_path)
    doc.close()

    rep_pdf = run_preflight_gate(ledger_default, _clean_channels(), pdf_paths={"B": pdf_path})
    assert not stage6a_passed(rep_pdf)
    assert rep_pdf.oncokb_terms_attributed is False
    assert any("ONCOKB_TERMS_URL_MISSING_IN_PROSE in PDF_B" in hf for hf in rep_pdf.hard_fails)

    # I. Leaked ONCOKB_API_KEY / NCI_TRIALS_API_KEY env assignments fail closed in preflight gate
    ch_leak = _clean_channels()
    ch_leak["B"] += (
        "\nDebug: "
        + ("ONCOKB" + "_API_KEY=fake_oncokb_leak_9988")
        + " "
        + ("NCI_TRIALS" + "_API_KEY=fake_nci_leak_7766")
        + "\n"
    )
    rep_leak = run_preflight_gate(ledger_default, ch_leak)
    assert not stage6a_passed(rep_leak)
    assert rep_leak.zero_leak_secret_passed is False
    assert any("SECRET_OR_PATH_LEAK[B:secret_env_assignment]" in hf for hf in rep_leak.hard_fails)


def test_preflight_gate_passes_when_oncokb_attribution_present() -> None:
    oncokb_ref = SentenceRef(
        doc_id="oncokb:BRAF_V600E",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="BRAF V600E carries OncoKB Level 1 FDA-recognized biomarker evidence.",
    )
    oncokb_finding = ClinicalFindingRecord(
        finding_id="MOL_ONCOKB_01",
        category="PATHOLOGY",
        summary="BRAF V600E carries OncoKB Level 1 biomarker evidence.",
        sentence_refs=[oncokb_ref],
    )

    # A. Passing via CaseLedger oncokb_terms_url + oncokb_attribution_banner + prose URL
    ledger_fields = _build_base_ledger(
        oncokb_enabled=True,
        oncokb_terms_url=ONCOKB_TERMS_URL,
        oncokb_attribution_banner=ONCOKB_ATTRIBUTION_BANNER,
        imaging_and_pathology_findings=[
            *_build_base_ledger().imaging_and_pathology_findings,
            oncokb_finding,
        ],
    )
    ch_ok = _clean_channels()
    ch_ok["B"] += (
        f"\n- BRAF V600E carries OncoKB Level 1 evidence (oncokb:BRAF_V600E). "
        f"Attribution: {ONCOKB_ATTRIBUTION_BANNER}.\n"
    )
    rep_fields = run_preflight_gate(
        ledger_fields,
        ch_ok,
        blind_critic_family=ModelFamily.CLAUDE,
        blind_critic_verdict="PASS",
    )
    assert stage6a_passed(rep_fields)
    assert rep_fields.oncokb_terms_compliant is True
    assert rep_fields.oncokb_terms_attributed is True
    assert rep_fields.passed is True
    assert rep_fields.hard_fails == []

    # B. Passing via CaseLedger provenance_attributions (mirroring AlphaGenome 2) + prose URL
    ledger_prov = _build_base_ledger(
        oncokb_enabled=True,
        imaging_and_pathology_findings=[
            *_build_base_ledger().imaging_and_pathology_findings,
            oncokb_finding,
        ],
        provenance_attributions=[
            ProvenanceAttribution(
                database_name="MSKCC OncoKB",
                version_or_snapshot_date="2026-12",
                license_or_terms_url=ONCOKB_TERMS_URL,
                disclaimer_text="Non-commercial research use only per MSKCC OncoKB Terms.",
            )
        ],
    )
    rep_prov = run_preflight_gate(
        ledger_prov,
        ch_ok,
        blind_critic_family=ModelFamily.CLAUDE,
        blind_critic_verdict="PASS",
    )
    assert stage6a_passed(rep_prov)
    assert rep_prov.oncokb_terms_compliant is True
    assert rep_prov.oncokb_terms_attributed is True
    assert rep_prov.passed is True

    # C. Passing when ledger.oncokb_enabled=False but deliverables properly attribute OncoKB citation
    ledger_default = _build_base_ledger()
    ch_ok_alnum = _clean_channels()
    ch_ok_alnum["B"] += (
        f"\n- EGFR T790M carries OncoKB Level R1 resistance evidence (oncokb:EGFR_T790M). "
        f"Attribution: {ONCOKB_ATTRIBUTION_BANNER}.\n"
    )
    rep_prose = run_preflight_gate(ledger_default, ch_ok_alnum)
    assert stage6a_passed(rep_prose)
    assert rep_prose.oncokb_terms_compliant is True
    assert rep_prose.oncokb_terms_attributed is True


# ---------------------------------------------------------------------------
# 4. NOTICE third-party data source attribution coverage & zero-leak check
# ---------------------------------------------------------------------------


def test_notice_contains_all_eight_wave2_sources_and_zero_leaks() -> None:
    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")

    # Preserve pre-existing core attributions
    for existing_marker in (
        "https://alphagenome.google/terms",
        "https://open.fda.gov/",
        "https://clinicaltrials.gov/about-site/terms-conditions",
        "https://gnomad.broadinstitute.org/terms",
        "https://www.trianglehealth.com",
    ):
        assert existing_marker in notice_text

    # All 8 Wave 2 precision-oncology sources accurately attributed
    required_wave2_markers = (
        ("CIViC", "https://civicdb.org", "CC0 1.0"),
        ("CPIC", "https://cpicpgx.org", "Clinical Pharmacogenetics Implementation Consortium"),
        ("ClinPGx", "https://www.clinpgx.org", "PharmGKB"),
        ("Ensembl REST API", "https://rest.ensembl.org", "EMBL-EBI"),
        ("cBioPortal", "https://www.cbioportal.org", "TCGA"),
        ("DailyMed", "https://dailymed.nlm.nih.gov", "public domain"),
        ("NCI Clinical Trials Search API", "https://clinicaltrialsapi.cancer.gov", "National Cancer Institute"),
        ("MSKCC OncoKB", "https://www.oncokb.org", ONCOKB_TERMS_URL),
    )
    for group in required_wave2_markers:
        for marker in group:
            assert marker in notice_text, f"Missing NOTICE marker: {marker}"

    assert "GENIE" in notice_text
    assert "ONCOKB_API_KEY" in notice_text
    assert "non-commercial" in notice_text.lower()
    assert scan_text_for_leaks(notice_text, source="NOTICE") == []
    assert scan_text_for_leaks(Path(__file__).read_text(encoding="utf-8"), source=Path(__file__).name) == []
