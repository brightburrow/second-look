"""Comprehensive offline regression tests for Bio API & Model Adapter/Router fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from patient_harness.bio_apis.clinical_trials import (
    PatientTrialContext,
    build_trial_eligibility_card,
    parse_eligibility_criteria,
)
from patient_harness.bio_apis.literature_and_fda import (
    ClinVarGnomadClient,
    FdaDdiSeparationResult,
    GtexClient,
    OpenFdaClient,
    PubMedEuropePmcClient,
    audit_ddi_claim_for_in_vitro_conflation,
    parse_europe_pmc_results,
)
from patient_harness.bio_apis.live_fetcher import (
    LiveBioEvidenceFetcher,
    summarize_openfda_label,
)
from patient_harness.bio_apis.openalex_and_alphagenome import (
    AlphaGenomeClient,
    _extract_atlas_scores,
    _extract_v2_tidy_scores,
)
from patient_harness.bio_apis.rate_limiter import (
    BioApiClient,
    BioApiError,
    HostNotAllowedError,
    OfflineCacheMissError,
    TokenBucketRateLimiter,
    _is_readonly_graphql_query,
    validate_bio_api_url,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import clear_runtime_secrets
from patient_harness.models.agy_cli import (
    AgyCliAdapter,
    _extract_group_remaining_pct,
)
from patient_harness.models.base import (
    AdapterProfile,
    FailClosedAdapterError,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    TransientRateLimitError,
    extract_json_from_text,
    run_subprocess_isolated,
    scrub_subprocess_env,
)
from patient_harness.models.kimi_cli import (
    KimiCodeCliAdapter,
    KimiCodeQuotaClassifier,
    parse_kimi_stream_json,
)
from patient_harness.models.kimi_platform import (
    KimiPlatformApiAdapter,
    classify_platform_error,
)
from patient_harness.models.router import ModelRouter, RoleBinding
from patient_harness.models.tool_assisted_cli import (
    ToolAssistedAgyCliAdapter,
    ToolAssistedKimiCliAdapter,
    build_tool_assisted_agy_settings,
    stage_sanitized_scoped_ro_dir,
)


# ---------------------------------------------------------------------------
# P0 fixes (#1, #2, #3)
# ---------------------------------------------------------------------------


def test_p0_1_clinical_trials_prior_vaccine_not_triggered_on_unrelated_bullets() -> None:
    study_unrelated = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT06776250",
                "briefTitle": "TARGID Targeted Trial in IDH-Mutant Glioma",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "armsInterventionsModule": {"interventions": [{"name": "Investigational Agent X", "type": "DRUG"}]},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Histologically confirmed IDH1-mutant glioma.\n"
                    "Exclusion Criteria:\n"
                    "- Concurrent enrollment in another clinical trial.\n"
                    "- Active systemic bacterial infection.\n"
                    "- Prior invasive malignancy within 3 years.\n"
                    "- Receipt of live attenuated vaccines within 30 days prior to first dose.\n"
                )
            },
        }
    }
    ctx = PatientTrialContext(
        diagnosis="IDH1-mutant astrocytoma",
        disease_status="STABLE",
        prior_therapies=["resection", "vorasidenib 40 mg daily", "CeGaT personalized peptide vaccine"],
        prior_personalized_vaccine=True,
    )
    card = build_trial_eligibility_card(study_unrelated, ctx)
    assert card.verdict == "ELIGIBLE_DISCUSSION"
    assert card.exclusion_conflicts_with_patient == []

    # True vaccine exclusion must STILL be flagged as LIKELY_INELIGIBLE
    study_vax_excl = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT07703436", "briefTitle": "Vaccine Exclusion Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n- Adult glioma.\n"
                    "Exclusion Criteria:\n- Prior personalized peptide vaccine.\n"
                )
            },
        }
    }
    card_excl = build_trial_eligibility_card(study_vax_excl, ctx)
    assert card_excl.verdict == "LIKELY_INELIGIBLE"
    assert any("PRIOR_VACCINE" in c for c in card_excl.exclusion_conflicts_with_patient)


def test_p0_2_tool_assisted_agy_blocks_symlink_sandbox_escape(tmp_path: Path) -> None:
    # 1. use_symlinks_for_ro=True must fail closed in constructor
    with pytest.raises(FailClosedAdapterError) as ei:
        ToolAssistedAgyCliAdapter(harness_bin="/usr/bin/harness", use_symlinks_for_ro=True)
    assert ei.value.reason_code == "tool_assisted_symlink_forbidden"

    # 2. Symlink inside dataset dir pointing to outside gold_rubric.json must be blocked
    outside = tmp_path / "outside"
    outside.mkdir()
    rubric = outside / "gold_rubric.json"
    rubric.write_text('{"RUBRIC_SECRET": "LEAKED_123"}', encoding="utf-8")
    ext_secret = outside / "secret_notes.txt"
    ext_secret.write_text("TOP_SECRET", encoding="utf-8")

    ds = tmp_path / "dataset"
    bio_cache = ds / "bio_cache"
    bio_cache.mkdir(parents=True)
    (bio_cache / "legit.json").write_text('{"ok": true}', encoding="utf-8")
    os.symlink(rubric, bio_cache / "innocent_link.json")

    adapter = ToolAssistedAgyCliAdapter(harness_bin="/usr/bin/harness")
    target = tmp_path / "staged"
    target.mkdir()
    # Direct symlink to gold_rubric.json passed in scoped_ro_files must fail closed
    with pytest.raises(FailClosedAdapterError) as ei_direct:
        adapter.prepare_scoped_ro_dir([bio_cache / "innocent_link.json"], target)
    assert ei_direct.value.reason_code == "forbidden_scoped_ro_artifact"

    # Directory containing innocent_link.json -> gold_rubric.json must strip it (zero leak!)
    adapter.prepare_scoped_ro_dir([bio_cache], target)
    assert (target / "bio_cache" / "legit.json").is_file()
    assert not (target / "bio_cache" / "innocent_link.json").exists()
    all_staged_text = "".join(
        p.read_text(encoding="utf-8") for p in target.rglob("*") if p.is_file()
    )
    assert "RUBRIC_SECRET" not in all_staged_text

    # 3. Escaping non-rubric symlink inside directory is rejected fail-closed (#31a)
    (bio_cache / "innocent_link.json").unlink()
    os.symlink(ext_secret, bio_cache / "benign_name.txt")
    target2 = tmp_path / "staged2"
    target2.mkdir()
    with pytest.raises(FailClosedAdapterError) as ei3:
        adapter.prepare_scoped_ro_dir([bio_cache], target2)
    assert ei3.value.reason_code == "forbidden_scoped_ro_artifact"

    # `bio_cache/` is excluded from `stage_sanitized_scoped_ro_dir`; an escaping symlink
    # inside an allowed staged directory (`analysis_tables/`) MUST still raise ValueError.
    analysis_tables = ds / "analysis_tables"
    analysis_tables.mkdir()
    os.symlink(ext_secret, analysis_tables / "benign_table.txt")
    with pytest.raises(ValueError, match="escaping symlink"):
        stage_sanitized_scoped_ro_dir(ds, tmp_path / "staged_ds")
    (analysis_tables / "benign_table.txt").unlink()
    staged_clean = stage_sanitized_scoped_ro_dir(ds, tmp_path / "staged_ds_clean")
    assert not (staged_clean / "bio_cache").exists()

    # 3b. Internal directory symlink cycle must fail closed instead of infinite copy recursion
    (bio_cache / "benign_name.txt").unlink()
    os.symlink(bio_cache, bio_cache / "loop_dir")
    target3 = tmp_path / "staged3"
    target3.mkdir()
    with pytest.raises(FailClosedAdapterError) as ei_cyc:
        adapter.prepare_scoped_ro_dir([bio_cache], target3)
    assert ei_cyc.value.reason_code == "forbidden_scoped_ro_artifact"
    (bio_cache / "loop_dir").unlink()

    # 4. build_tool_assisted_agy_settings traverses symlinked dirs and rejects rubrics + nested repo rubrics (#31b)
    symlinked_ro = tmp_path / "ro_with_symdir"
    symlinked_ro.mkdir()
    os.symlink(outside, symlinked_ro / "linked_dir")
    with pytest.raises(ValueError):
        build_tool_assisted_agy_settings(symlinked_ro, "/usr/bin/harness")

    fake_repo = tmp_path / "repo"
    deep_rubric = fake_repo / "benchmarks" / "suite" / "nested" / "case1_gold_rubric.json"
    deep_rubric.parent.mkdir(parents=True)
    deep_rubric.write_text("{}", encoding="utf-8")
    clean_ro = tmp_path / "clean_ro"
    clean_ro.mkdir()
    settings = build_tool_assisted_agy_settings(clean_ro, "/usr/bin/harness", repo_root=fake_repo)
    assert f"read_file({deep_rubric.resolve()})" in settings["permissions"]["deny"]


def test_p0_3_agy_allow_python_exec_blocks_empty_stage() -> None:
    adapter = AgyCliAdapter()
    with pytest.raises(FailClosedAdapterError) as ei:
        adapter.build_settings(
            AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
            scoped_ro_dir="/tmp/ro",
            allow_python_exec=True,
        )
    assert ei.value.reason_code == "python_exec_stage_violation"

    # Stage 6B cleanroom remains allowed
    ok = adapter.build_settings(
        AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_dir="/tmp/ro",
        allow_python_exec=True,
        stage="stage6b",
    )
    assert "command(python3)" in ok["permissions"]["allow"]


# ---------------------------------------------------------------------------
# P1 fixes (#4 - #11)
# ---------------------------------------------------------------------------


def test_p1_4_parse_eligibility_criteria_qualified_exclusion_headers() -> None:
    text = (
        "Key Inclusion Criteria for Part 1:\n"
        "1. Adults with IDH-mutant glioma.\n"
        "2. Patients who meet the inclusion criteria for Part 1 must sign consent.\n"
        "Key Exclusion Criteria for Part 1:\n"
        "1. Prior personalized peptide vaccine.\n"
        "Key Exclusion Criteria for Part 2 and 3:\n"
        "1. Active systemic infection.\n"
        "Key Exclusion Criteria for Part 2 1. Prior cranial radiotherapy.\n"
        "Main Exclusion Criteria:\n"
        "- Pregnant or lactating.\n"
    )
    inclusions, exclusions = parse_eligibility_criteria(text)
    assert len(inclusions) == 2
    assert len(exclusions) == 4
    assert any("vaccine" in b.lower() for b in exclusions)
    assert any("radiotherapy" in b.lower() for b in exclusions)
    assert any("pregnant" in b.lower() for b in exclusions)


def test_p1_5_alphagenome_pandas_nan_and_pd_na_handling() -> None:
    # 1. tidy_scores with np.nan
    df_v2 = pd.DataFrame(
        [
            {
                "biosample_curie": np.nan,
                "ontology_curie": "UBERON:0000955",
                "output_type": "SPLICE_SITES",
                "gene_name": np.nan,
                "imputation_mode": np.nan,
                "biosample_name": np.nan,
                "track_name": np.nan,
                "raw_score": 0.42,
            }
        ]
    )
    res_v2 = _extract_v2_tidy_scores(df_v2, include_lcl_proxy=False)
    assert "UBERON:0000955:splice_sites" in res_v2["ag2_tissue_scores"]
    assert all("nan" not in k.lower() for k in res_v2["ag2_tissue_scores"])
    assert res_v2["target_genes"] == []
    assert res_v2["top_tracks"][0]["imputation_mode"] == "observed"
    assert res_v2["top_tracks"][0]["gene_name"] is None

    # 2. Atlas AnnData-like object with np.nan and pd.NA StringDtype
    adata_nan = SimpleNamespace(
        X=np.array([[0.5, 0.25]]),
        obs=pd.DataFrame({"gene_name": pd.Series([pd.NA], dtype="string")}),
        var=pd.DataFrame(
            {
                "ontology_curie": pd.Series([pd.NA, "UBERON:0000955"], dtype="string"),
                "biosample_name": pd.Series([np.nan, "brain"], dtype="object"),
                "name": pd.Series([pd.NA, "track_brain"], dtype="string"),
            }
        ),
    )
    res_atlas = _extract_atlas_scores(
        {"RNA_SEQ": adata_nan},
        canonical="chr1:100:A>G",
        explicit_tissue_ontologies=(),
        include_lcl_proxy=False,
    )
    assert res_atlas["top_tissue_curie"] == "UBERON:0000955"
    assert all("nan" not in k.lower() for k in res_atlas["ag2_tissue_scores"])


def test_p1_6_bio_api_client_redacts_200_cache_and_rejects_non_json_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_runtime_secrets()
    secret_val = "FDA_SUPER_SECRET_KEY_987654"
    monkeypatch.setenv("FDA_API_KEY", secret_val)
    store = CredentialStore(vault_path=tmp_path / "missing.enc")

    def _echo_handler(request: httpx.Request) -> httpx.Response:
        if "html" in str(request.url):
            return httpx.Response(200, text="<html><body>Maintenance</body></html>")
        return httpx.Response(200, json={"echo_url": str(request.url), "ok": True})

    transport = httpx.MockTransport(_echo_handler)
    with httpx.Client(transport=transport) as hc:
        client = BioApiClient(
            cache_dir=tmp_path / "http_cache",
            credential_store=store,
            offline_only=False,
            http_client=hc,
            sleeper=lambda _: None,
        )
        # (a) Echoed secret must be redacted in response AND disk cache
        data = client.get_json("https://api.fda.gov/drug/label.json", params={"search": "test"})
        assert secret_val not in json.dumps(data)
        cache_files = list((tmp_path / "http_cache").glob("*.json"))
        assert len(cache_files) == 1
        assert secret_val not in cache_files[0].read_text(encoding="utf-8")

        # (b) 200 HTML must raise BioApiError and NOT be written to disk cache
        with pytest.raises(BioApiError):
            client.get_json("https://api.fda.gov/drug/label.json", params={"search": "html"})
        assert len(list((tmp_path / "http_cache").glob("*.json"))) == 1
    clear_runtime_secrets()


def test_p1_7_openfda_faers_does_not_swallow_cache_miss_or_500() -> None:
    base_url = "https://api.fda.gov/drug/event.json"
    client_off = BioApiClient(offline_only=True)
    client_off.register_fixture(
        base_url,
        {"results": [{"term": "FATIGUE", "count": 10}]},
        params={
            "search": 'patient.drug.medicinalproduct:"VORASIDENIB"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 25,
        },
    )
    fda = OpenFdaClient(client_off)
    with pytest.raises(OfflineCacheMissError):
        fda.fetch_openfda_faers("vorasidenib", reactions=["HEPATOTOXICITY"])

    # HTTP 404 maps to 0, while HTTP 500 raises BioApiError
    def _handler(request: httpx.Request) -> httpx.Response:
        q = str(request.url)
        if "count=" in q:
            return httpx.Response(200, json={"results": [{"term": "FATIGUE", "count": 10}]})
        if "NO_MATCH_RX" in q:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}})
        return httpx.Response(500, text="server error")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client_live = BioApiClient(offline_only=False, http_client=hc, max_retries=0, sleeper=lambda _: None)
        fda_live = OpenFdaClient(client_live)
        res_404 = fda_live.fetch_openfda_faers("vorasidenib", reactions=["NO_MATCH_RX"])
        assert res_404["requested_reactions"]["NO_MATCH_RX"] == 0
        with pytest.raises(BioApiError):
            fda_live.fetch_openfda_faers("vorasidenib", reactions=["SERVER_BOOM"])


def test_p1_8_audit_ddi_claim_handles_negated_statements() -> None:
    ddi = FdaDdiSeparationResult(
        drug_name="vorasidenib",
        in_vitro_enzymes_flagged=["UGT1A4", "CYP2C19"],
        tested_negative_substrates=["lamotrigine", "omeprazole"],
    )
    ok_neg, viol_neg = audit_ddi_claim_for_in_vitro_conflation(
        "Clinical PK studies showed no clinically significant interaction with lamotrigine or omeprazole.",
        ddi,
    )
    assert ok_neg is True
    assert viol_neg == []

    ok_pos, viol_pos = audit_ddi_claim_for_in_vitro_conflation(
        "Vorasidenib causes a clinically significant interaction with lamotrigine and depletes levels.",
        ddi,
    )
    assert ok_pos is False
    assert len(viol_pos) >= 1


def test_p1_9_scrub_subprocess_env_preserves_no_network() -> None:
    env = scrub_subprocess_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/tmp",
            "NO_NETWORK": "1",
            "MOONSHOT_API_KEY": "sk-secret",
        }
    )
    assert env["NO_NETWORK"] == "1"
    assert "MOONSHOT_API_KEY" not in env


def test_p1_10_kimi_adapters_fail_closed_on_empty_response(tmp_path: Path) -> None:
    agent_md = tmp_path / "agent.md"
    agent_md.write_text("# Zero tool agent\n", encoding="utf-8")

    # KimiCodeCliAdapter empty stdout -> FailClosedAdapterError
    kimi = KimiCodeCliAdapter(agent_file=agent_md, kimi_bin="kimi")
    empty_proc = subprocess.CompletedProcess(args=["kimi"], returncode=0, stdout="", stderr="")
    with patch("patient_harness.models.kimi_cli.subprocess.run", return_value=empty_proc):
        with pytest.raises(FailClosedAdapterError) as ei:
            kimi.invoke(ModelRequest(prompt="Analyze", model_slug="kimi-code/k3.1-pro"))
    assert ei.value.reason_code == "kimi_empty_response"

    # ToolAssistedKimiCliAdapter tool-call-only stream (max steps exhausted) -> FailClosedAdapterError
    ta_kimi = ToolAssistedKimiCliAdapter(agent_file=agent_md, harness_bin="/usr/bin/harness", kimi_bin="kimi")
    tool_only_stdout = json.dumps(
        {"role": "assistant", "tool_calls": [{"function": {"name": "Read"}}]}
    )
    tool_proc = subprocess.CompletedProcess(args=["kimi"], returncode=0, stdout=tool_only_stdout, stderr="")
    with patch("patient_harness.models.tool_assisted_cli.subprocess.run", return_value=tool_proc):
        with pytest.raises(FailClosedAdapterError) as ei2:
            ta_kimi.invoke(
                ModelRequest(
                    prompt="Inspect",
                    model_slug="kimi-code/k3.1-pro",
                    profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                )
            )
    assert ei2.value.reason_code == "kimi_empty_response"


def test_p1_11_kimi_platform_timeout_stream_close_no_network_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_runtime_secrets()
    secret = "sk-" + "moonshot-secret99999999"

    # 1. Secret redaction in classify_platform_error
    err_auth = classify_platform_error(RuntimeError(f"Auth failed for Bearer {secret}"), model_slug="kimi-k3.1-pro")
    assert secret not in str(err_auth)
    assert secret not in err_auth.raw_error

    # 2. Connection error -> TransientRateLimitError; local filesystem OSError -> FailClosedAdapterError
    class APIConnectionError(Exception):
        pass

    err_conn = classify_platform_error(APIConnectionError("connection reset"), model_slug="kimi-k3.1-pro")
    assert isinstance(err_conn, TransientRateLimitError)
    err_fs = classify_platform_error(FileNotFoundError("missing cert bundle"), model_slug="kimi-k3.1-pro")
    assert isinstance(err_fs, FailClosedAdapterError)

    # 3. NO_NETWORK blocks lazy client creation
    monkeypatch.setenv("NO_NETWORK", "1")
    plat_live = KimiPlatformApiAdapter(api_key=secret)
    with pytest.raises(FailClosedAdapterError) as ei_net:
        plat_live.invoke(ModelRequest(prompt="Hi", model_slug="kimi-k3.1-pro"))
    assert ei_net.value.reason_code == "no_network_blocked"

    # 4. Passes request.timeout_s, closes stream on error, returns status="TIMEOUT" on timeout, fails on empty
    captured_timeout: dict[str, Any] = {}
    stream_closed = {"closed": False}

    class TimeoutStream:
        def __iter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial"))], usage=None)
            raise TimeoutError("Read timed out")

        def close(self) -> None:
            stream_closed["closed"] = True

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_timeout["timeout"] = kwargs.get("timeout")
            if kwargs["messages"][-1]["content"] == "EMPTY":
                return []
            return TimeoutStream()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    plat = KimiPlatformApiAdapter(api_key=secret, client=fake_client)
    resp_to = plat.invoke(ModelRequest(prompt="Work", model_slug="kimi-k3.1-pro", timeout_s=42.5))
    assert resp_to.status == "TIMEOUT"
    assert captured_timeout["timeout"] == 42.5
    assert stream_closed["closed"] is True

    with pytest.raises(FailClosedAdapterError) as ei_empty:
        plat.invoke(ModelRequest(prompt="EMPTY", model_slug="kimi-k3.1-pro"))
    assert ei_empty.value.reason_code == "kimi_empty_response"
    clear_runtime_secrets()


# ---------------------------------------------------------------------------
# P2 fixes (#12 - #26)
# ---------------------------------------------------------------------------


def test_p2_12_europe_pmc_null_book_details() -> None:
    hit_count, articles = parse_europe_pmc_results(
        {"hitCount": 1, "resultList": {"result": [{"title": "T", "journalTitle": None, "bookOrReportDetails": None}]}}
    )
    assert hit_count == 1
    assert articles[0]["journal"] == ""


def test_p2_13_gnomad_graphql_errors_raise_bio_api_error() -> None:
    url = "https://gnomad.broadinstitute.org/api"
    query = (
        "query VariantAF($variantId: String!, $datasetId: DatasetId!) { "
        "variant(variantId: $variantId, dataset: $datasetId) { "
        "variant_id exome { ac an homozygote_count populations { id ac an } } "
        "genome { ac an homozygote_count populations { id ac an } } } }"
    )
    client = BioApiClient(offline_only=True)
    client.register_fixture(
        url,
        {"data": {"variant": None}, "errors": [{"message": "Invalid variant ID: BAD_ID"}]},
        method="POST",
        json_body={"query": query, "variables": {"variantId": "BAD_ID", "datasetId": "gnomad_r4"}},
    )
    client.register_fixture(
        url,
        {"data": {"variant": None}, "errors": [{"message": "Variant not found"}]},
        method="POST",
        json_body={"query": query, "variables": {"variantId": "1-100-A-T", "datasetId": "gnomad_r4"}},
    )
    gnomad = ClinVarGnomadClient(client)
    with pytest.raises(BioApiError):
        gnomad.fetch_gnomad_v4("BAD_ID")

    rec = gnomad.fetch_gnomad_v4("1-100-A-T")
    assert rec.global_af == 0.0
    assert rec.is_rare_all_ancestry is True


def test_p2_14_and_15_no_network_truthy_and_https_only(monkeypatch: pytest.MonkeyPatch) -> None:
    for truthy in ("true", "TRUE", "yes", "1"):
        monkeypatch.setenv("NO_NETWORK", truthy)
        assert BioApiClient().offline_only is True

    with pytest.raises(HostNotAllowedError):
        validate_bio_api_url("http://api.openalex.org/works")
    assert validate_bio_api_url("https://api.openalex.org/works") == "api.openalex.org"


def test_p2_16_corrupt_disk_cache_and_bucket_file_recover(tmp_path: Path) -> None:
    # 1. Corrupt BioApiClient disk cache -> cache miss (OfflineCacheMissError), not JSONDecodeError
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    client = BioApiClient(cache_dir=cache_dir, offline_only=True)
    from patient_harness.bio_apis.rate_limiter import build_cache_key

    url = "https://api.openalex.org/works"
    ck = build_cache_key("GET", url)
    (cache_dir / f"{ck}.json").write_text("{corrupt truncated", encoding="utf-8")
    with pytest.raises(OfflineCacheMissError):
        client.get_json(url)

    # 2. Corrupt cross-process bucket file ("null") -> recovers cleanly
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    rl = TokenBucketRateLimiter(lock_dir=lock_dir, sleeper=lambda _: None)
    import hashlib

    safe_name = hashlib.sha256(b"api.openalex.org").hexdigest()[:16]
    (lock_dir / f"bucket_{safe_name}.json").write_text("null", encoding="utf-8")
    assert rl.acquire("api.openalex.org") == 0.0

    # 3. Corrupt AlphaGenome SDK disk cache -> returns None (cache miss)
    ag = AlphaGenomeClient(bio_client=client)
    bad_ag = tmp_path / "bad_ag.json"
    bad_ag.write_text("{bad json", encoding="utf-8")
    assert ag._read_sdk_disk_cache(bad_ag) is None


def test_p2_17_retry_after_inf_and_extreme_clamped() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def _handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "inf"})
        if calls["n"] == 2:
            return httpx.Response(429, headers={"Retry-After": "999999"})
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = BioApiClient(
            offline_only=False,
            http_client=hc,
            max_retries=3,
            backoff_base_s=0.5,
            max_retry_delay_s=5.0,
            sleeper=sleeps.append,
        )
        assert client.get_json("https://api.openalex.org/works") == {"ok": True}
    assert len(sleeps) == 2
    assert all(0.0 <= s <= 5.0 for s in sleeps)


def test_p2_18_agy_preserves_structured_output_when_denied_actions_present(tmp_path: Path) -> None:
    sample = tmp_path / "doc.txt"
    sample.write_text("evidence", encoding="utf-8")
    adapter = AgyCliAdapter()
    envelope = {
        "status": "SUCCESS",
        "response": "",
        "structured_output": {"verdict": "PASS"},
        "denied_actions": [{"action": "command", "display_name": "Bash"}],
        "conversation_id": "conv-1",
    }
    proc = subprocess.CompletedProcess(args=["agy"], returncode=0, stdout=json.dumps(envelope), stderr="")
    with patch("patient_harness.models.agy_cli.subprocess.run", return_value=proc):
        resp = adapter.invoke(
            ModelRequest(
                prompt="Audit",
                model_slug="claude-opus-5-5-high",
                profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                scoped_ro_files=[sample],
            )
        )
    assert resp.status == "SUCCESS"
    assert resp.structured_output == {"verdict": "PASS"}


def test_p2_19_kimi_stream_preserves_text_over_trailing_empty_content() -> None:
    stream = "\n".join(
        [
            json.dumps({"role": "assistant", "content": '{"ok": true}'}),
            json.dumps({"role": "assistant", "content": ""}),
        ]
    )
    parsed = parse_kimi_stream_json(stream)
    assert parsed.text == '{"ok": true}'


def test_p2_20_isolated_subprocess_timeout_kills_grandchild(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
        "time.sleep(30)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        run_subprocess_isolated(
            [sys.executable, "-c", script],
            cwd=str(tmp_path),
            env={"PATH": os.environ.get("PATH", "/usr/bin")},
            timeout=0.5,
            stdin_devnull=True,
        )
    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text().strip())
    # Give OS a brief moment to reap the SIGKILLed process group
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, f"Grandchild PID {grandchild_pid} leaked after timeout"


def test_p2_21_extract_json_from_text_handles_prose_backticks_and_multiple_blocks() -> None:
    assert extract_json_from_text('Here is my analysis:\n{"proposals": [{"title": "x"}]}') == {
        "proposals": [{"title": "x"}]
    }
    assert extract_json_from_text('```json\n{"note": "use ```code``` here"}\n```') == {
        "note": "use ```code``` here"
    }
    assert extract_json_from_text('Example:\n```\n42\n```\nFinal:\n```json\n{"proposals": []}\n```') == {
        "proposals": []
    }
    # Trailing citation brackets [1] / [1, 2] in prose must NOT clobber the JSON object
    assert extract_json_from_text('{"verdict": "PASS", "defects": []}\nNote: grounded in [1].') == {
        "verdict": "PASS",
        "defects": [],
    }
    assert extract_json_from_text('Result: {"proposals": [{"title": "X"}]}\nSources: [1, 2]') == {
        "proposals": [{"title": "X"}]
    }
    assert extract_json_from_text('Top-level list only: [{"id": 1}, {"id": 2}]') == [{"id": 1}, {"id": 2}]


def test_p2_22_and_stage6c_router_yaml_caps_adapter_settings_and_text_critic_budget() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    router = ModelRouter.from_yaml(repo_root / "config" / "models.yaml")

    # Per-role packet caps parsed from config/models.yaml
    assert router.roles["stage3b_micro_extract"].packet_cap_bytes == 4096
    assert router.roles["stage5b_channel_c"].packet_cap_bytes == 10240

    # Adapter YAML settings forwarded into constructed adapters
    custom_router = ModelRouter(
        config={
            "on_quota_exhausted": "no_downgrade_pause",
            "adapters": {
                "agy_cli": {"binary": "/custom/agy", "subprocess_timeout_grace_sec": 55},
                "kimi_code_cli": {"binary": "/custom/kimi", "thinking_effort": "max", "max_concurrency": 1},
                "kimi_platform_api": {"base_url": "https://api.moonshot.ai/v1", "reasoning_effort": "low"},
            },
        },
        repo_root=repo_root,
    )
    agy_ad = custom_router.get_adapter("agy_cli")
    kimi_ad = custom_router.get_adapter("kimi_code_cli")
    plat_ad = custom_router.get_adapter("kimi_platform_api")
    assert getattr(agy_ad, "agy_bin") == "/custom/agy"
    assert getattr(agy_ad, "timeout_pad_s") == 55.0
    assert getattr(kimi_ad, "kimi_bin") == "/custom/kimi"
    assert getattr(kimi_ad, "default_thinking_effort") == "max"
    assert getattr(plat_ad, "default_reasoning_effort") == "low"

    # Forwarding invalid max_concurrency=2 from YAML enforces Kimi ToS fail-closed guard
    bad_conc_router = ModelRouter(
        config={
            "on_quota_exhausted": "no_downgrade_pause",
            "adapters": {"kimi_code_cli": {"max_concurrency": 2}},
        },
        repo_root=repo_root,
    )
    with pytest.raises(FailClosedAdapterError) as ei_conc:
        bad_conc_router.get_adapter("kimi_code_cli")
    assert ei_conc.value.reason_code == "tos_concurrency_violation"

    # Coordinated #13 item 1: non-agy Stage 6C critic gets >= 120,000 byte prompt cap
    recorded: list[ModelRequest] = []

    class _Recorder:
        adapter_name = "recorder"
        supported_families = (ModelFamily.GEMINI, ModelFamily.KIMI, ModelFamily.CLAUDE)

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.KIMI if "kimi" in model_slug else ModelFamily.CLAUDE

        def invoke(self, request: ModelRequest) -> ModelResponse:
            recorded.append(request)
            return ModelResponse(
                text='{"verdict": "PASS"}',
                model_family=self.infer_family(request.model_slug),
                model_slug=request.model_slug,
                adapter="recorder",
            )

    rec = _Recorder()
    r_test = ModelRouter.from_yaml(
        repo_root / "config" / "models.yaml",
        adapters={"agy_cli": rec, "kimi_code_cli": rec, "kimi_platform_api": rec},
    )
    kimi_binding = RoleBinding(
        adapter="kimi_code_cli",
        model_slug="kimi-code/k3.1-pro",
        family=ModelFamily.KIMI,
        profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
        stage="stage6c",
    )
    r_test.run_stage6c_blind_critic(
        prompt="x" * 50_000,
        proposing_families=[ModelFamily.KIMI],
        scoped_ro_files=[Path("/tmp/a.md")],
        allow_same_family=True,
        single_model_binding=kimi_binding,
    )
    assert recorded[-1].profile == AdapterProfile.PURE_TEXT_ZERO_TOOL
    assert recorded[-1].scoped_ro_files == []
    assert recorded[-1].enforce_packet_cap_bytes is not None
    assert recorded[-1].enforce_packet_cap_bytes >= 120_000

    # agy_cli critic keeps scoped RO tool behavior & 20 KB cap
    r_test.run_stage6c_blind_critic(
        prompt="audit files",
        proposing_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        scoped_ro_files=[Path("/tmp/a.md")],
    )
    assert recorded[-1].profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
    assert recorded[-1].scoped_ro_files == [Path("/tmp/a.md")]
    assert recorded[-1].enforce_packet_cap_bytes == 20_480


def test_p2_23_alphagenome_preserves_host_not_allowed_error() -> None:
    restricted = BioApiClient(allowed_hosts=frozenset({"api.fda.gov"}), offline_only=True)
    ag = AlphaGenomeClient(bio_client=restricted, prefer_sdk=False)
    with pytest.raises(HostNotAllowedError):
        ag.score_variant("chr1:100:A>G")


def test_p2_24_gtex_nan_and_gene_symbol_resolution() -> None:
    tissues = GtexClient._extract_tissues(
        {
            "data": [
                {"tissueSiteDetailId": "Whole_Blood", "median": "NA"},
                {"tissueSiteDetailId": "Brain_Cortex", "median": float("nan")},
                {"tissueSiteDetailId": "Liver", "median": "12.5"},
            ]
        }
    )
    assert tissues == {"Liver": 12.5}

    client = BioApiClient(offline_only=True)
    client.register_fixture(
        "https://gtexportal.org/api/v2/reference/gene",
        {"data": [{"geneSymbol": "DLL3", "gencodeId": "ENSG00000090932.11"}]},
        params={"geneId": "DLL3", "gencodeVersion": "v39"},
    )
    client.register_fixture(
        "https://gtexportal.org/api/v2/reference/gene",
        {"data": [{"geneSymbol": "DLL3", "gencodeId": "ENSG00000090932.9"}]},
        params={"geneId": "DLL3", "gencodeVersion": "v26"},
    )
    client.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {"data": [{"tissueSiteDetailId": "Whole_Blood", "median": 0.1}, {"tissueSiteDetailId": "Brain_Cortex", "median": 8.4}]},
        params={"gencodeId": "ENSG00000090932.11", "datasetId": "gtex_v10"},
    )
    client.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {"data": [{"tissueSiteDetailId": "Whole_Blood", "median": 0.05}]},
        params={"gencodeId": "ENSG00000090932.9", "datasetId": "gtex_v8"},
    )
    rec = GtexClient(client).fetch_blood_and_lcl_tpm("DLL3")
    assert rec.gene_symbol == "DLL3"
    assert rec.normal_brain_max_tpm == pytest.approx(8.4)


def test_p2_25_openfda_warnings_and_cautions_fallback_and_lucene_escape() -> None:
    client = BioApiClient(offline_only=True)
    client.register_fixture(
        "https://api.fda.gov/drug/label.json",
        {
            "results": [
                {
                    "openfda": {"generic_name": ['test"drug'], "brand_name": ["TEST"]},
                    "warnings_and_cautions": ["5.1 Hepatotoxicity warning text."],
                }
            ]
        },
        params={"search": 'openfda.generic_name:"test\\"drug"', "limit": 1},
    )
    res = OpenFdaClient(client).fetch_openfda_label('test"drug')
    assert res["warnings_and_precautions"] == ["5.1 Hepatotoxicity warning text."]


def test_p2_26_live_fetcher_dx_doi_routing_and_uniprot_6char_fallback(tmp_path: Path) -> None:
    # 1. https://dx.doi.org/ routes to DOI mode
    client = BioApiClient(offline_only=True)
    client.register_fixture(
        "https://api.openalex.org/works/doi:10.1056/NEJMoa2304194",
        {"id": "https://openalex.org/W1", "title": "INDIGO Trial", "doi": "https://doi.org/10.1056/NEJMoa2304194"},
    )
    fetcher = LiveBioEvidenceFetcher(cache_dir=tmp_path / "bio", client=client)
    res_doi = fetcher.query("openalex", "https://dx.doi.org/10.1056/NEJMoa2304194")
    assert res_doi["mode"] == "doi"
    assert res_doi["works"][0]["title"] == "INDIGO Trial"

    # 2. 6-char HGNC symbol P2RY12 falls back to search_proteins on HTTP 404
    def _uniprot_handler(request: httpx.Request) -> httpx.Response:
        if "/uniprotkb/P2RY12.json" in str(request.url):
            return httpx.Response(404, text="not found")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "primaryAccession": "Q9H244",
                        "genes": [{"geneName": {"value": "P2RY12"}}],
                        "sequence": {"value": "MQAVDNLTSAPG"},
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_uniprot_handler)) as hc:
        live_client = BioApiClient(offline_only=False, http_client=hc, max_retries=0, sleeper=lambda _: None)
        live_fetcher = LiveBioEvidenceFetcher(cache_dir=tmp_path / "bio2", client=live_client)
        res_uni = live_fetcher.query("uniprot", "P2RY12")
        assert res_uni["mode"] == "search"
        assert res_uni["records"][0]["accession"] == "Q9H244"


# ---------------------------------------------------------------------------
# P3 fixes (#27 - #33)
# ---------------------------------------------------------------------------


def test_p3_27_summarize_openfda_label_respects_tight_budget_and_keeps_section_keys() -> None:
    huge = {
        "drug_name": "vorasidenib",
        "generic_names": ["VORASIDENIB"] * 4,
        "brand_names": ["VORANIGO"] * 4,
        "cached_full_path": "/some/very/long/path/" + ("x" * 200),
        "dosage_and_administration": ["D" * 1000],
        "warnings_and_precautions": ["W" * 1000],
        "drug_interactions": ["I" * 1000],
        "clinical_pharmacology": ["C" * 1000],
        "ddi_separation": {
            "drug_name": "vorasidenib",
            "tested_negative_substrates": [f"sub_{i}" for i in range(20)],
            "in_vitro_enzymes_flagged": [f"CYP{i}" for i in range(20)],
            "clinical_pk_and_tested_negative_ddis": ["text " * 50] * 4,
            "in_vitro_enzyme_induction": ["text " * 50] * 4,
        },
    }
    summary = summarize_openfda_label(huge, max_bytes=300)
    raw_len = len(json.dumps(summary, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert raw_len <= 300
    for key in (
        "section_2_dosage",
        "section_5_warnings",
        "section_7_drug_interactions",
        "section_12_clinical_pharmacology",
    ):
        assert key in summary


def test_p3_28_graphql_readonly_blocks_comments_and_fragment_bypasses() -> None:
    assert _is_readonly_graphql_query({"query": "# harmless\nmutation { deleteAll }"}) is False
    assert _is_readonly_graphql_query({"query": "fragment F on X { id } mutation { deleteAll }"}) is False
    assert _is_readonly_graphql_query({"query": "# note\nsubscription { events }"}) is False
    assert _is_readonly_graphql_query({"query": "{ variant(id: \"1\") { mutation } }"}) is True
    assert _is_readonly_graphql_query({"query": "fragment F on X { id } query { variant { ...F } }"}) is True


def test_p3_29_alphagenome_v2_lcl_gating_and_bare_str_ontology() -> None:
    df = pd.DataFrame(
        [
            {"biosample_curie": "UBERON:0000955", "output_type": "RNA_SEQ", "raw_score": 0.4},
            {"biosample_curie": "EFO:0002784", "output_type": "RNA_SEQ", "raw_score": 0.8},
        ]
    )
    res_no_lcl = _extract_v2_tidy_scores(df, include_lcl_proxy=False)
    assert res_no_lcl["ag2_lcl_scores"] == {}
    assert "UBERON:0000955:rna_seq" in res_no_lcl["ag2_tissue_scores"]

    res_with_lcl = _extract_v2_tidy_scores(df, include_lcl_proxy=True)
    assert "EFO:0002784:rna_seq" in res_with_lcl["ag2_lcl_scores"]

    # Bare string ontology_terms must not iterate characters
    client = BioApiClient(offline_only=True)
    client.register_fixture(
        "https://api.alphagenome.google/v1/atlas/variants/chr1-100-A-G",
        {"ag2_tissue_scores": {"UBERON:0000955:rna_seq": 0.3}},
        params={"assembly": "GRCh38", "ontology_terms": "UBERON:0000955"},
    )
    ag = AlphaGenomeClient(bio_client=client, prefer_sdk=False)
    scored = ag.score_variant("chr1:100:A>G", ontology_terms="UBERON:0000955", include_lcl_proxy=False)
    assert scored.raw_metadata["ontology_terms"] == ["UBERON:0000955"]


def test_p3_30_cache_filename_sanitization_and_pmcid_validation(tmp_path: Path) -> None:
    client = BioApiClient(offline_only=True)
    pm = PubMedEuropePmcClient(client)
    with pytest.raises(ValueError):
        pm.fetch_fulltext_xml("PMC123/../../evil")

    fetcher = LiveBioEvidenceFetcher(cache_dir=tmp_path / "cache", client=client)
    written = fetcher._write_evidence_cache("pubmed", "../../escape.json", {"ok": True})
    assert written is not None
    assert written.resolve().is_relative_to((tmp_path / "cache" / "pubmed").resolve())


def test_p3_31c_tool_assisted_kimi_fails_closed_on_malformed_tool_calls(tmp_path: Path) -> None:
    agent_md = tmp_path / "agent.md"
    agent_md.write_text("# Tool agent\n", encoding="utf-8")
    adapter = ToolAssistedKimiCliAdapter(agent_file=agent_md, harness_bin="/usr/bin/harness", kimi_bin="kimi")

    malformed_stream = "\n".join(
        [
            json.dumps({"role": "assistant", "tool_calls": [{"function": {}}]}),
            json.dumps({"role": "assistant", "content": "done"}),
        ]
    )
    proc = subprocess.CompletedProcess(args=["kimi"], returncode=0, stdout=malformed_stream, stderr="")
    with patch("patient_harness.models.tool_assisted_cli.subprocess.run", return_value=proc):
        with pytest.raises(FailClosedAdapterError) as ei:
            adapter.invoke(
                ModelRequest(
                    prompt="Inspect",
                    model_slug="kimi-code/k3.1-pro",
                    profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                )
            )
    assert ei.value.reason_code == "disallowed_tool_call"

    tool_use_stream = "\n".join(
        [
            json.dumps({"role": "assistant", "content": [{"type": "tool_use", "name": "Write"}]}),
            json.dumps({"role": "assistant", "content": "done"}),
        ]
    )
    proc2 = subprocess.CompletedProcess(args=["kimi"], returncode=0, stdout=tool_use_stream, stderr="")
    with patch("patient_harness.models.tool_assisted_cli.subprocess.run", return_value=proc2):
        with pytest.raises(FailClosedAdapterError) as ei2:
            adapter.invoke(
                ModelRequest(
                    prompt="Inspect",
                    model_slug="kimi-code/k3.1-pro",
                    profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                )
            )
    assert ei2.value.reason_code == "disallowed_tool_call"


def test_p3_32_remaining_int_pct_and_kimi_classifier_after_retry() -> None:
    assert _extract_group_remaining_pct({"remaining": 1}) == 1.0
    assert _extract_group_remaining_pct({"remaining": 0}) == 0.0
    assert _extract_group_remaining_pct({"remaining": 0.5}) == 50.0
    assert _extract_group_remaining_pct({"remaining": 1.0}) == 100.0

    clf = KimiCodeQuotaClassifier()
    err = clf.classify(
        1,
        "Fatal internal parser crash",
        stdout_events=[
            {"role": "meta", "type": "turn.step.retrying", "delay_ms": 1000, "status_code": 429},
            {"role": "assistant", "content": "working"},
            {"type": "error", "message": "Fatal internal parser crash"},
        ],
    )
    assert isinstance(err, FailClosedAdapterError)
    assert err.reason_code == "kimi_exit_1"


def test_p3_33_rate_limiter_per_host_locks_do_not_block_other_hosts() -> None:
    host_a_in_sleep = threading.Event()
    release_host_a = threading.Event()

    def _custom_sleeper(wait_s: float) -> None:
        if wait_s > 0:
            host_a_in_sleep.set()
            release_host_a.wait(timeout=3.0)

    clock_val = [0.0]
    rl = TokenBucketRateLimiter(
        host_rates={"api.fda.gov": 1.0, "api.openalex.org": 10.0},
        burst_capacity=1.0,
        clock=lambda: clock_val[0],
        sleeper=_custom_sleeper,
    )
    # Drain host A bucket
    assert rl.acquire("api.fda.gov") == 0.0

    # Second acquire on host A enters sleeper
    t = threading.Thread(target=lambda: rl.acquire("api.fda.gov"))
    t.start()
    assert host_a_in_sleep.wait(timeout=2.0)

    # Host B must acquire immediately without waiting for Host A's sleep!
    t0 = time.monotonic()
    assert rl.acquire("api.openalex.org") == 0.0
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5

    release_host_a.set()
    t.join(timeout=2.0)
