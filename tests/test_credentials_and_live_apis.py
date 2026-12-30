"""Offline mocked pytest suite for CredentialStore, log_redactor hardening, BioApiClient auth,
OpenAlex/AlphaGenome clients, LiveBioEvidenceFetcher, and `harness keys` / `harness bio-query` CLI.

SECURITY NOTE: Uses strictly synthetic fake keys — NEVER reads or embeds real credentials.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import stat
import sys
import types
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from patient_harness.bio_apis import (
    ALLOWED_BIO_API_HOSTS,
    ALPHAGENOME_API_HOSTS,
    ALPHAGENOME_LCL_ONTOLOGY_ID,
    ALPHAGENOME_TERMS_URL,
    AlphaGenomeClient,
    BioApiClient,
    BioApiError,
    ClinVarGnomadClient,
    DEFAULT_ALLOWED_BIO_API_HOSTS,
    HostNotAllowedError,
    LIVE_BIO_SOURCES,
    LiveBioEvidenceFetcher,
    OpenAlexClient,
    OpenFdaClient,
    PubMedEuropePmcClient,
    build_cache_key,
    reconstruct_abstract_from_inverted_index,
    sanitize_url_and_params,
)
from patient_harness.cli import build_parser, main as cli_main
from patient_harness.core.credentials import (
    DEFAULT_VAULT_PATH,
    KNOWN_CREDENTIALS,
    CredentialStore,
    default_user_vault_path,
    init_vault,
    legacy_user_vault_path,
    set_key,
)
from patient_harness.core.log_redactor import (
    RedactingLogFilter,
    clear_runtime_secrets,
    redact_obj,
    redact_text,
    register_loaded_credentials,
    register_runtime_secret,
    scan_text_for_leaks,
    scan_workspace_for_leaks,
)


@pytest.fixture(autouse=True)
def _clean_runtime_secrets_fixture() -> Any:
    """Keep runtime secret registry isolated per test."""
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
    )


# ---------------------------------------------------------------------------
# 1. Layered CredentialStore Precedence, chmod 0600, Zero-Leak KeyStatus
# ---------------------------------------------------------------------------
def test_credential_store_layered_precedence_and_empty_fallthrough(tmp_path: Path) -> None:
    store = _make_isolated_store(
        tmp_path,
        env={"FDA_API_KEY": "FAKE_TEST_ENV_FDA_0001"},
        project_env_text=(
            "FDA_API_KEY=FAKE_TEST_PROJ_FDA_0001\n"
            "NCBI_API_KEY=\"FAKE_TEST_PROJ_NCBI_0002\"\n"
            "OPENALEX_API_KEY=\n"  # empty placeholder must fall through!
        ),
        vault_text=(
            "export NCBI_API_KEY='FAKE_TEST_VAULT_NCBI_0002'\n"
            "OPENALEX_API_KEY=FAKE_TEST_VAULT_OA_0003 # trailing comment\n"
        ),
        home_env_text=(
            "OPENALEX_API_KEY=FAKE_TEST_HOME_OA_0003\n"
            "ALPHAGENOME_API_KEY=FAKE_TEST_HOME_AG_0004\n"
        ),
    )

    # Layer 1: os.environ wins over project .env
    assert store.get_key("FDA_API_KEY") == "FAKE_TEST_ENV_FDA_0001"
    # Layer 2: project .env wins over vault
    assert store.get_key("NCBI_API_KEY") == "FAKE_TEST_PROJ_NCBI_0002"
    # Layer 3: vault wins over ~/.env (and ignores empty project .env placeholder)
    assert store.get_key("OPENALEX_API_KEY") == "FAKE_TEST_VAULT_OA_0003"
    # Layer 4: ~/.env fallback works
    assert store.get_key("ALPHAGENOME_API_KEY") == "FAKE_TEST_HOME_AG_0004"
    # Missing optional key returns None
    assert store.get_key("TRIANGLE_API_KEY") is None

    # KeyStatus NEVER exposes raw key values anywhere
    statuses = store.key_status()
    by_name = {s.name: s for s in statuses}
    assert set(KNOWN_CREDENTIALS.keys()).issubset(by_name.keys())
    assert by_name["FDA_API_KEY"].present is True
    assert by_name["FDA_API_KEY"].source == "os.environ"
    assert by_name["TRIANGLE_API_KEY"].present is False
    assert by_name["TRIANGLE_API_KEY"].source == "missing"

    serialized_status = json.dumps([s.to_safe_dict() for s in statuses]) + repr(statuses)
    for secret in (
        "FAKE_TEST_ENV_FDA_0001",
        "FAKE_TEST_PROJ_NCBI_0002",
        "FAKE_TEST_VAULT_OA_0003",
        "FAKE_TEST_HOME_AG_0004",
    ):
        assert secret not in serialized_status

    # get_all_loaded_secret_values collects active keys for internal redactor registration
    loaded = store.get_all_loaded_secret_values()
    assert "FAKE_TEST_ENV_FDA_0001" in loaded
    assert "FAKE_TEST_VAULT_OA_0003" in loaded
    assert "FAKE_TEST_HOME_AG_0004" in loaded


def test_init_vault_and_set_key_permissions_idempotence_and_dedup(tmp_path: Path) -> None:
    vault = tmp_path / "cfg" / "second-look" / "credentials.env"

    created = init_vault(vault)
    assert created == vault
    assert vault.is_file()
    assert stat.S_IMODE(vault.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(vault.stat().st_mode) == 0o600

    # Store first key, then call init_vault again — must NOT overwrite existing keys!
    set_key("FDA_API_KEY", "FAKE_TEST_FDA_KEY_0001", path=vault)
    set_key("NCBI_API_KEY", "FAKE_TEST_NCBI_KEY_0002", path=vault)
    init_vault(vault)

    # Inject duplicate line manually, then update via set_key -> deduplicates cleanly & keeps 0600
    vault.write_text(
        vault.read_text(encoding="utf-8") + "FDA_API_KEY=OLD_DUP_VAL\n",
        encoding="utf-8",
    )
    os.chmod(vault, 0o644)  # intentionally loose before set_key
    set_key("FDA_API_KEY", "FAKE_TEST_FDA_KEY_UPDATED", path=vault)

    assert stat.S_IMODE(vault.stat().st_mode) == 0o600
    lines = [ln for ln in vault.read_text(encoding="utf-8").splitlines() if ln.startswith("FDA_API_KEY=")]
    assert lines == ["FDA_API_KEY=FAKE_TEST_FDA_KEY_UPDATED"]
    assert "NCBI_API_KEY=FAKE_TEST_NCBI_KEY_0002" in vault.read_text(encoding="utf-8")

    # Reject invalid key names and multi-line values
    with pytest.raises(ValueError):
        set_key("lowercase_bad", "FAKE_VALUE_12345", path=vault)
    with pytest.raises(ValueError):
        set_key("FDA_API_KEY", "line1\nline2", path=vault)


def test_legacy_vault_fallback_precedence_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ~/.config/second-look/credentials.env is primary and legacy vault falls back before ~/.env."""
    assert DEFAULT_VAULT_PATH.as_posix().endswith("/.config/second-look/credentials.env")

    monkeypatch.setenv("HOME", str(tmp_path))
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work_dir)
    for k in KNOWN_CREDENTIALS:
        monkeypatch.delenv(k, raising=False)

    primary_vault = default_user_vault_path()
    legacy_vault = legacy_user_vault_path()
    home_env = tmp_path / ".env"
    assert primary_vault == tmp_path / ".config" / "second-look" / "credentials.env"
    assert legacy_vault == tmp_path / ".config" / "patient-frontier-harness" / "credentials.env"

    # Populate legacy vault and ~/.env first (no primary vault yet)
    legacy_vault.parent.mkdir(parents=True, exist_ok=True)
    legacy_vault.write_text(
        "FDA_API_KEY=FAKE_LEGACY_FDA_1001\nNCBI_API_KEY=FAKE_LEGACY_NCBI_1002\n",
        encoding="utf-8",
    )
    os.chmod(legacy_vault, 0o600)
    home_env.write_text(
        "NCBI_API_KEY=FAKE_HOME_NCBI_1002\nOPENALEX_API_KEY=FAKE_HOME_OA_1003\n",
        encoding="utf-8",
    )
    os.chmod(home_env, 0o600)

    store = CredentialStore()
    # Legacy vault is automatically read and takes precedence over ~/.env
    assert store.get_key("FDA_API_KEY") == "FAKE_LEGACY_FDA_1001"
    assert store.get_key("NCBI_API_KEY") == "FAKE_LEGACY_NCBI_1002"
    assert store.get_key("OPENALEX_API_KEY") == "FAKE_HOME_OA_1003"
    # Legacy secret is automatically registered with the global redactor
    assert "FAKE_LEGACY_FDA_1001" not in redact_text("leaked=FAKE_LEGACY_FDA_1001")

    # CLI `keys status --json` surfaces the legacy fallback source without leaking raw values
    rc = cli_main(["keys", "status", "--json"])
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "FAKE_LEGACY_FDA_1001" not in raw_out
    rows = {r["name"]: r for r in json.loads(raw_out)}
    assert rows["FDA_API_KEY"]["present"] is True
    assert rows["FDA_API_KEY"]["source"] == "~/.config/patient-frontier-harness/credentials.env"
    assert rows["OPENALEX_API_KEY"]["source"] == "~/.env"

    # Saving a key via set_key() writes to the primary second-look vault and overrides legacy
    set_key("FDA_API_KEY", "FAKE_PRIMARY_FDA_2001")
    assert primary_vault.is_file()
    assert store.get_key("FDA_API_KEY") == "FAKE_PRIMARY_FDA_2001"
    # Unmigrated key in legacy vault still resolves seamlessly
    assert store.get_key("NCBI_API_KEY") == "FAKE_LEGACY_NCBI_1002"
    rows_after = {s.name: s for s in store.key_status()}
    assert rows_after["FDA_API_KEY"].source == "~/.config/second-look/credentials.env"
    assert rows_after["NCBI_API_KEY"].source == "~/.config/patient-frontier-harness/credentials.env"

    # Even when invoked directly from $HOME, ~/.env must not shadow either user vault
    monkeypatch.chdir(tmp_path)
    home_cwd_store = CredentialStore()
    assert home_cwd_store.get_key("FDA_API_KEY") == "FAKE_PRIMARY_FDA_2001"
    assert home_cwd_store.get_key("NCBI_API_KEY") == "FAKE_LEGACY_NCBI_1002"
    assert home_cwd_store.get_key("OPENALEX_API_KEY") == "FAKE_HOME_OA_1003"


# ---------------------------------------------------------------------------
# 2. Log Redactor Hardening (AIza..., api_key=..., env assignments, runtime registry)
# ---------------------------------------------------------------------------
def test_log_redactor_hardening_and_dynamic_secret_registration(tmp_path: Path) -> None:
    syn_google = "AIza" + "SyntheticGoogleKey1234567890abcd"
    syn_fda = "FAKE_TEST_FDA_KEY_0001"
    syn_oa = "FAKE_TEST_OPENALEX_SECRET_9999"

    text = (
        f"url=https://api.fda.gov/drug/label.json?api_key={syn_fda}&limit=1 "
        f"alt=https://eutils.ncbi.nlm.nih.gov/x?apikey=SyntheticNcbi999&db=pubmed "
        f"google={syn_google} "
        f"FDA_API_KEY={syn_fda} "
        f"ALPHAGENOME_API_KEY={syn_google} "
        f"NCBI_API_KEY=SyntheticNcbi999 "
        f"OPENALEX_API_KEY={syn_oa}"
    )
    cleaned = redact_text(text)
    assert syn_google not in cleaned
    assert syn_fda not in cleaned
    assert "SyntheticNcbi999" not in cleaned
    assert syn_oa not in cleaned
    assert "api_key=[REDACTED]" in cleaned
    assert "apikey=[REDACTED]" in cleaned
    # Idempotence: already-redacted text has ZERO leak findings!
    assert scan_text_for_leaks(cleaned) == []

    # Dynamic secret registration scrubs opaque secrets lacking recognizable prefixes!
    opaque_secret = "opaque_custom_token_778899"
    store = _make_isolated_store(tmp_path, vault_text=f"OPENALEX_API_KEY={opaque_secret}\n")
    count = register_loaded_credentials(store)
    assert count >= 1

    redacted_msg = redact_text(f"Leaked raw value: {opaque_secret}")
    assert opaque_secret not in redacted_msg
    assert "[REDACTED_SECRET]" in redacted_msg

    redacted_nested = redact_obj({"nested": [{"val": opaque_secret}]})
    assert opaque_secret not in json.dumps(redacted_nested)

    # Logging filter automatically scrubs registered runtime secrets
    logger = logging.getLogger("test_dynamic_secret_logger")
    logger.setLevel(logging.INFO)
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    handler = _Capture()
    handler.addFilter(RedactingLogFilter())
    logger.addHandler(handler)
    try:
        logger.info("Debug payload %s", opaque_secret)
    finally:
        logger.removeHandler(handler)
    assert len(captured) == 1
    assert opaque_secret not in captured[0]

    # scan_workspace_for_leaks detects registered runtime secrets inside workspace files!
    ws = tmp_path / "ws_scan"
    ws.mkdir()
    (ws / "accident.txt").write_text(f"oops {opaque_secret}\n", encoding="utf-8")
    findings = scan_workspace_for_leaks(ws, check_paths=False)
    assert any(f.pattern_name == "registered_runtime_secret" for f in findings)
    assert all(opaque_secret not in f.masked_excerpt for f in findings)

    # Direct register_runtime_secret API
    assert register_runtime_secret("short") is False
    assert register_runtime_secret("CUSTOM_SYNTHETIC_SECRET_42") is True
    assert "CUSTOM_SYNTHETIC_SECRET_42" not in redact_text("token=CUSTOM_SYNTHETIC_SECRET_42")


# ---------------------------------------------------------------------------
# 3. BioApiClient Auth Injection, Rate Bumps, Allowlist & Sanitized Cache Keys
# ---------------------------------------------------------------------------
def test_bio_api_client_auth_rate_bumps_allowlist_and_sanitized_cache(tmp_path: Path) -> None:
    # Core 11-host constant preserved; AlphaGenome hosts (including official gRPC host) in default allowlist
    assert len(ALLOWED_BIO_API_HOSTS) == 11
    for ag_host in (
        "gdmscience.googleapis.com",
        "deepmind.google.com",
        "alphagenome.google",
        "api.alphagenome.google",
        "alphagenome.googleapis.com",
        "www.alphagenome.google",
    ):
        assert ag_host in ALPHAGENOME_API_HOSTS
        assert ag_host in DEFAULT_ALLOWED_BIO_API_HOSTS

    fda_key = "FAKE_TEST_FDA_KEY_0001"
    ncbi_key = "FAKE_TEST_NCBI_KEY_0002"
    oa_key = "FAKE_TEST_OPENALEX_KEY_0003"
    ag_key = "FAKE_TEST_AG_KEY_0004"

    store = _make_isolated_store(
        tmp_path,
        vault_text=(
            f"FDA_API_KEY={fda_key}\n"
            f"NCBI_API_KEY={ncbi_key}\n"
            f"OPENALEX_API_KEY={oa_key}\n"
            f"ALPHAGENOME_API_KEY={ag_key}\n"
        ),
    )

    observed_requests: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_requests.append((str(request.url), {k.lower(): v for k, v in request.headers.items()}))
        if request.url.host == "api.fda.gov" and "trigger_error" in str(request.url):
            # Echo back secret in error body to verify BioApiClient redacts errors too!
            return httpx.Response(403, text=f"API_KEY_INVALID for api_key={fda_key}")
        return httpx.Response(200, json={"ok": True, "host": request.url.host})

    cache_dir = tmp_path / "bio_cache"
    client = BioApiClient(
        cache_dir=cache_dir,
        credential_store=store,
        offline_only=False,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    # Verify authenticated rate bumps
    assert client.effective_host_rate("api.fda.gov") == 4.0
    assert client.effective_host_rate("eutils.ncbi.nlm.nih.gov") == 10.0
    assert client.effective_host_rate("api.openalex.org") == 10.0

    # Verify unkeyed store keeps conservative defaults
    empty_client = BioApiClient(credential_store=_make_isolated_store(tmp_path / "empty"), offline_only=True)
    assert empty_client.effective_host_rate("api.fda.gov") == 3.0
    assert empty_client.effective_host_rate("eutils.ncbi.nlm.nih.gov") == 2.5
    assert empty_client.effective_host_rate("api.openalex.org") == 5.0

    # 1. openFDA request injects api_key query param live, NEVER in cache key / file / response URL
    resp_fda = client.get("https://api.fda.gov/drug/label.json", params={"limit": 1})
    assert resp_fda.status_code == 200
    assert fda_key in observed_requests[-1][0]
    assert fda_key not in resp_fda.url
    assert "api_key=" not in resp_fda.url

    # 2. NCBI request injects api_key query param live
    resp_ncbi = client.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "pubmed", "id": "37272516", "retmode": "json"},
    )
    assert ncbi_key in observed_requests[-1][0]
    assert ncbi_key not in resp_ncbi.url

    # 3. OpenAlex request injects Authorization: Bearer header live (keeps URL clean!)
    resp_oa = client.get("https://api.openalex.org/works", params={"search": "vorasidenib", "per-page": 1})
    assert observed_requests[-1][1].get("authorization") == f"Bearer {oa_key}"
    assert oa_key not in resp_oa.url

    # 4. AlphaGenome host allowlisted read-only (GET injects x-goog-api-key; POST forbidden!)
    resp_ag = client.get("https://api.alphagenome.google/v1/atlas/variants/chr17-7674220-C-T")
    assert observed_requests[-1][1].get("x-goog-api-key") == ag_key
    assert ag_key not in resp_ag.url
    with pytest.raises(PermissionError):
        client.request("POST", "https://api.alphagenome.google/v1/atlas/variants/chr17-7674220-C-T", json_body={"query": "{}"})
    with pytest.raises(HostNotAllowedError):
        client.get("https://untrusted.example.org/data")

    # 5. Cache keys are 100% invariant to api_key presence & ZERO secrets exist in cache dir!
    k1 = build_cache_key("GET", "https://api.fda.gov/drug/label.json", params={"limit": 1})
    k2 = build_cache_key("GET", f"https://api.fda.gov/drug/label.json?api_key={fda_key}", params={"limit": 1, "api_key": fda_key})
    assert k1 == k2
    clean_u, clean_p = sanitize_url_and_params(
        f"https://api.fda.gov/drug/label.json?api_key={fda_key}&limit=1",
        {"apikey": fda_key, "search": "vorasidenib"},
    )
    assert fda_key not in clean_u
    assert "api_key" not in clean_p and "apikey" not in clean_p

    for cache_file in cache_dir.rglob("*"):
        if cache_file.is_file():
            content = cache_file.read_text(encoding="utf-8")
            for secret in (fda_key, ncbi_key, oa_key, ag_key):
                assert secret not in cache_file.name
                assert secret not in content
                assert "api_key=" not in content

    # 6. Error messages NEVER leak API keys even when upstream error text echoes them
    with pytest.raises(BioApiError) as exc_info:
        client.get("https://api.fda.gov/drug/label.json", params={"search": "trigger_error"}, use_cache=False)
    err_str = str(exc_info.value)
    assert fda_key not in err_str
    assert "api_key=FAKE" not in err_str


# ---------------------------------------------------------------------------
# 4. NCBI PubMed/ClinVar + openFDA Convenience Live Search Methods
# ---------------------------------------------------------------------------
def test_pubmed_clinvar_and_openfda_live_methods_offline(tmp_path: Path) -> None:
    bio = BioApiClient(credential_store=_make_isolated_store(tmp_path), offline_only=True)

    # PubMed esearch + efetch XML
    bio.register_fixture(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"esearchresult": {"count": "1", "idlist": ["37272516"]}},
        params={"db": "pubmed", "term": "vorasidenib INDIGO", "retmax": 5, "retmode": "json", "sort": "relevance"},
    )
    pubmed_xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>37272516</PMID>
          <Article>
            <Journal>
              <ISOAbbreviation>N Engl J Med</ISOAbbreviation>
              <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
            </Journal>
            <ArticleTitle>Vorasidenib in IDH1- or IDH2-Mutant Low-Grade Glioma.</ArticleTitle>
            <Abstract>
              <AbstractText Label="RESULTS">Progression-free survival was significantly improved with vorasidenib.</AbstractText>
            </Abstract>
            <AuthorList>
              <Author><LastName>Mellinghoff</LastName><Initials>IK</Initials></Author>
            </AuthorList>
            <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1056/NEJMoa2304194</ArticleId>
            <ArticleId IdType="pmc">PMC10567890</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""
    bio.register_fixture(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        pubmed_xml,
        params={"db": "pubmed", "id": "37272516", "retmode": "xml"},
    )

    pm_client = PubMedEuropePmcClient(bio)
    search_res = pm_client.search_pubmed("vorasidenib INDIGO", retmax=5)
    assert search_res["pmids"] == ["37272516"]
    articles = pm_client.fetch_pubmed_abstracts(search_res["pmids"])
    assert len(articles) == 1
    assert articles[0]["pmid"] == "37272516"
    assert articles[0]["year"] == 2023
    assert articles[0]["doi"] == "10.1056/NEJMoa2304194"
    assert "significantly improved with vorasidenib" in articles[0]["abstract"]

    # ClinVar search_clinvar_variant
    bio.register_fixture(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"esearchresult": {"count": "1", "idlist": ["123456"]}},
        params={"db": "clinvar", "term": "TP53 c.685T>C", "retmax": 5, "retmode": "json"},
    )
    bio.register_fixture(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        {
            "result": {
                "uids": ["123456"],
                "123456": {
                    "title": "NM_000546.6(TP53):c.685T>C (p.Cys229Arg)",
                    "germline_classification": {
                        "description": "Pathogenic",
                        "review_status": "reviewed by expert panel",
                    },
                    "genes": [{"symbol": "TP53"}],
                },
            }
        },
        params={"db": "clinvar", "id": "123456", "retmode": "json"},
    )
    cv_client = ClinVarGnomadClient(bio)
    cv_res = cv_client.search_clinvar_variant("TP53 c.685T>C", retmax=5)
    assert cv_res["variation_ids"] == ["123456"]
    assert cv_res["records"][0]["review_stars"] == 3
    assert cv_res["records"][0]["genes"] == ["TP53"]

    # openFDA label + FAERS
    bio.register_fixture(
        "https://api.fda.gov/drug/label.json",
        {
            "results": [
                {
                    "openfda": {"generic_name": ["VORASIDENIB"], "brand_name": ["VORANIGO"]},
                    "indications_and_usage": ["Treatment of Grade 2 astrocytoma or oligodendroglioma with IDH1/2 mutation."],
                    "clinical_pharmacology": [
                        "In vitro, vorasidenib induced CYP2B6 and UGT1A4 in cultured human hepatocytes.",
                        "In a clinical study, co-administration did not significantly alter omeprazole AUC.",
                    ],
                }
            ]
        },
        params={"search": 'openfda.generic_name:"vorasidenib"', "limit": 1},
    )
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {
            "results": [
                {"term": "ALANINE AMINOTRANSFERASE INCREASED", "count": 42},
                {"term": "SEIZURE", "count": 19},
            ]
        },
        params={
            "search": 'patient.drug.medicinalproduct:"VORASIDENIB"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 10,
        },
    )
    fda_client = OpenFdaClient(bio)
    label = fda_client.fetch_openfda_label("vorasidenib")
    assert "VORANIGO" in label["brand_names"]
    assert "UGT1A4" in label["ddi_separation"]["in_vitro_enzymes_flagged"]
    assert "omeprazole" in label["ddi_separation"]["tested_negative_substrates"]

    faers = fda_client.fetch_openfda_faers("vorasidenib", reactions=["seizure", "alanine aminotransferase"], limit=10)
    assert faers["requested_reactions"]["seizure"] == 19
    assert faers["requested_reactions"]["alanine aminotransferase"] == 42


# ---------------------------------------------------------------------------
# 5. OpenAlexClient & Inverted-Index Abstract Reconstruction
# ---------------------------------------------------------------------------
def test_openalex_client_and_inverted_index_reconstruction(tmp_path: Path) -> None:
    inv = {
        "Vorasidenib": [0],
        "improved": [1],
        "progression-free": [2],
        "survival": [3, 8],
        "and": [4],
        "delayed": [5],
        "time": [6],
        "to": [7],
        "intervention.": [9],
    }
    abstract = reconstruct_abstract_from_inverted_index(inv)
    assert abstract == "Vorasidenib improved progression-free survival and delayed time to survival intervention."
    assert reconstruct_abstract_from_inverted_index(None) == ""
    assert reconstruct_abstract_from_inverted_index({}) == ""

    raw_work = {
        "id": "https://openalex.org/W4380123456",
        "display_name": "Vorasidenib in IDH1- or IDH2-Mutant Low-Grade Glioma",
        "publication_year": 2023,
        "doi": "https://doi.org/10.1056/NEJMoa2304194",
        "ids": {
            "doi": "https://doi.org/10.1056/NEJMoa2304194",
            "pmid": "https://pubmed.ncbi.nlm.nih.gov/37272516",
        },
        "authorships": [
            {"author": {"display_name": "Ingo K. Mellinghoff"}},
            {"author": {"display_name": "Martin J. van den Bent"}},
        ],
        "primary_location": {"source": {"display_name": "New England Journal of Medicine"}},
        "cited_by_count": 512,
        "open_access": {"oa_url": "https://www.nejm.org/doi/full/10.1056/NEJMoa2304194"},
        "abstract_inverted_index": inv,
    }

    bio = BioApiClient(credential_store=_make_isolated_store(tmp_path), offline_only=True)
    bio.register_fixture(
        "https://api.openalex.org/works",
        {"results": [raw_work]},
        params={"search": "vorasidenib glioma", "per-page": 5},
    )
    bio.register_fixture("https://api.openalex.org/works/doi:10.1056/NEJMoa2304194", raw_work)
    bio.register_fixture("https://api.openalex.org/works/pmid:37272516", raw_work)

    oa = OpenAlexClient(bio)
    works = oa.search_works("vorasidenib glioma", per_page=5)
    assert len(works) == 1
    w = works[0]
    assert w.title.startswith("Vorasidenib")
    assert w.authors == ["Ingo K. Mellinghoff", "Martin J. van den Bent"]
    assert w.year == 2023
    assert w.doi == "10.1056/NEJMoa2304194"
    assert w.pmid == "37272516"
    assert w.venue == "New England Journal of Medicine"
    assert w.cited_by_count == 512
    assert w.open_access_url == "https://www.nejm.org/doi/full/10.1056/NEJMoa2304194"
    assert w.abstract == abstract

    by_doi = oa.fetch_work_by_doi("https://doi.org/10.1056/NEJMoa2304194")
    assert by_doi.pmid == "37272516"
    by_pmid = oa.fetch_work_by_pmid("PMID:37272516")
    assert by_pmid.doi == "10.1056/NEJMoa2304194"


# ---------------------------------------------------------------------------
# 6. AlphaGenomeClient Offline Scoring, GRCh38, LCL Separation, Banned Tracks & Terms
# ---------------------------------------------------------------------------
def test_alphagenome_client_invariants_offline_and_mocked_sdk(tmp_path: Path) -> None:
    ag_key = "FAKE_TEST_AG_KEY_0004"
    store = _make_isolated_store(tmp_path, vault_text=f"ALPHAGENOME_API_KEY={ag_key}\n")
    bio = BioApiClient(credential_store=store, offline_only=True)

    atlas_url = "https://api.alphagenome.google/v1/atlas/variants/chr17-7674220-C-T"
    bio.register_fixture(
        atlas_url,
        {
            "model_version": "AlphaGenome-v1",
            "tracks": [
                {"ontology_term": "UBERON:0000955", "track_type": "rna_seq", "score": -0.42},
                {"ontology_term": "EFO:0002784", "track_type": "rna_seq", "score": -0.18},
                {"ontology_term": "UBERON:0000955", "track_type": "splice_sites", "score": 0.91},
            ],
        },
        params={"assembly": "GRCh38", "ontology_terms": "UBERON:0000955,EFO:0002784"},
    )

    ag = AlphaGenomeClient(bio_client=bio, credential_store=store, prefer_sdk=False)
    res = ag.score_variant("chr17:7674220:C>T", ontology_terms=["UBERON:0000955"])
    assert res.assembly == "GRCh38"
    assert res.backend == "offline_replay"
    assert res.terms_url == ALPHAGENOME_TERMS_URL
    assert res.provenance_attribution["license_or_terms_url"] == ALPHAGENOME_TERMS_URL
    # Strict tissue vs proxy-LCL (EFO:0002784) separation
    assert "UBERON:0000955:rna_seq" in res.ag2_tissue_scores
    assert all("EFO:0002784" not in k for k in res.ag2_tissue_scores)
    assert f"{ALPHAGENOME_LCL_ONTOLOGY_ID}:rna_seq" in res.ag2_lcl_scores
    assert res.splice_scores["UBERON:0000955:splice_sites"] == pytest.approx(0.91)
    assert ag_key not in json.dumps(res.model_dump(mode="json"))

    # Reject GRCh37 / hg19 assembly (both assembly arg and coordinate prefix)
    with pytest.raises(ValueError, match="GRCh38"):
        ag.score_variant("chr17:7674220:C>T", assembly="GRCh37")
    with pytest.raises(ValueError, match="GRCh38"):
        ag.score_variant("GRCh37:chr17:7674220:C>T")
    with pytest.raises(ValueError, match="GRCh38"):
        ag.score_variant("hg19:17:7674220:C>T")

    # Colon-separated and slash-separated GRCh38 variants canonicalize to chr:pos:ref>alt
    res_colon = ag.score_variant("chr17:7674220:C:T", ontology_terms=["UBERON:0000955"])
    assert res_colon.variant_grch38 == "chr17:7674220:C>T"
    assert res_colon.atlas_url == (
        "https://deepmind.google.com/science/alphagenome/atlas?q=chr17%3A7674220%3AC%3ET&m=variant"
    )

    # Reject malformed coordinates
    with pytest.raises(ValueError):
        ag.score_variant("not_a_variant")

    # Reject imputed_exploratory in request track_types OR response payload
    with pytest.raises(ValueError, match="imputed_exploratory"):
        ag.score_variant("chr17:7674220:C>T", track_types=["imputed_exploratory_brain"])

    bio.register_fixture(
        "https://api.alphagenome.google/v1/atlas/variants/chr2-208248388-C-T",
        {
            "tracks": [
                {"ontology_term": "UBERON:0000955", "track_type": "imputed_exploratory", "score": 0.5}
            ]
        },
        params={"assembly": "GRCh38", "ontology_terms": "EFO:0002784"},
    )
    with pytest.raises(ValueError, match="imputed_exploratory"):
        ag.score_variant("chr2:208248388:C>T")

    # Mocked official SDK path (`alphagenome.models.dna_client`)
    class _FakeInterval:
        def resize(self, length: int) -> tuple[str, int]:
            return ("interval", length)

    class _FakeVariant:
        def __init__(self, chromosome: str, position: int, reference_bases: str, alternate_bases: str) -> None:
            self.reference_interval = _FakeInterval()

    class _FakeSdkClient:
        def score_variant(self, *, interval: Any, variant: Any) -> dict[str, Any]:
            return {
                "ag2_tissue_scores": {"UBERON:0000955:rna_seq": -0.55},
                "ag2_lcl_scores": {"EFO:0002784:rna_seq": -0.12},
            }

    fake_dna_mod = types.SimpleNamespace(
        __name__="alphagenome.models.dna_client",
        SEQUENCE_LENGTH_1MB=1_048_576,
        create=lambda key: _FakeSdkClient(),
    )
    fake_genome_mod = types.SimpleNamespace(Variant=_FakeVariant)

    live_bio = BioApiClient(credential_store=store, offline_only=False)
    ag_sdk = AlphaGenomeClient(bio_client=live_bio, credential_store=store, prefer_sdk=True)
    with patch(
        "patient_harness.bio_apis.openalex_and_alphagenome._load_alphagenome_sdk",
        return_value=(fake_dna_mod, fake_genome_mod),
    ):
        sdk_res = ag_sdk.score_variant("chr17:7674220:C>T", ontology_terms=["UBERON:0000955"])
    assert sdk_res.backend == "sdk"
    assert sdk_res.ag2_tissue_scores["UBERON:0000955:rna_seq"] == pytest.approx(-0.55)
    assert sdk_res.ag2_lcl_scores["EFO:0002784:rna_seq"] == pytest.approx(-0.12)
    assert sdk_res.terms_url == ALPHAGENOME_TERMS_URL


def test_alphagenome_v2_sdk_and_atlas_grpc_mocked_schema(tmp_path: Path) -> None:
    """Offline mocked test matching exact live AlphaGenome v2.1.0 SDK & Atlas gRPC AnnData/DataFrame schemas."""
    import numpy as np
    import pandas as pd

    ag_key = "FAKE_TEST_AG_V2_SECRET_8899"
    store = _make_isolated_store(tmp_path, vault_text=f"ALPHAGENOME_API_KEY={ag_key}\n")
    cache_dir = tmp_path / "ag_cache"
    live_bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=False)

    class _MockAnnData:
        def __init__(
            self,
            x: np.ndarray,
            *,
            obs: pd.DataFrame | None = None,
            var: pd.DataFrame | None = None,
            layers: dict[str, np.ndarray] | None = None,
        ) -> None:
            self.X = np.asarray(x, dtype=float)
            self.obs = obs if obs is not None else pd.DataFrame()
            self.var = var if var is not None else pd.DataFrame()
            self.layers = dict(layers or {})

    class _FakeInterval:
        def __init__(self, chromosome: str, start: int, end: int) -> None:
            self.chromosome = chromosome
            self.start = start
            self.end = end

        def resize(self, width: int) -> "_FakeInterval":
            center = (self.start + self.end) // 2
            half = width // 2
            return _FakeInterval(self.chromosome, center - half, center - half + width)

    class _FakeVariant:
        def __init__(self, chromosome: str, position: int, reference_bases: str, alternate_bases: str) -> None:
            self.chromosome = chromosome
            self.position = position
            self.reference_bases = reference_bases
            self.alternate_bases = alternate_bases
            self.reference_interval = _FakeInterval(chromosome, position - 1, position)

    call_log: dict[str, list[Any]] = {"v2_conditions": [], "v2_intervals": [], "atlas_calls": []}

    class _FakeV2Client:
        def supported_conditions(self) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"condition": "UBERON:0001870", "biosample_name": "frontal cortex", "rna_seq": "observed"},
                    {"condition": "UBERON:0000955", "biosample_name": "brain", "rna_seq": "observed"},
                    {"condition": "EFO:0002784", "biosample_name": "GM12878", "rna_seq": "observed"},
                ]
            )

        def score_variant(
            self,
            *,
            interval: Any,
            variant: Any,
            condition: Any = None,
            variant_scorers: Any = (),
        ) -> list[dict[str, Any]]:
            call_log["v2_conditions"].append(condition)
            call_log["v2_intervals"].append((interval.chromosome, interval.start, interval.end))
            return [{"condition": condition, "variant": f"{variant.chromosome}:{variant.position}:{variant.reference_bases}>{variant.alternate_bases}"}]

    def _fake_tidy_scores(scores: list[dict[str, Any]], *, stringify_objects: bool = True) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for item in scores:
            cond = item["condition"]
            if cond == "EFO:0002784":
                rows.extend(
                    [
                        {
                            "gene_name": "TP53",
                            "output_type": "RNA_SEQ",
                            "biosample_curie": "EFO:0002784",
                            "biosample_name": "GM12878",
                            "track_name": "EFO:0002784_total RNA-seq-encode",
                            "imputation_mode": "observed",
                            "raw_score": -0.0054,
                        },
                        {
                            "gene_name": "TP53",
                            "output_type": "RNA_SEQ",
                            "biosample_curie": "EFO:0002784",
                            "biosample_name": "GM12878",
                            "track_name": "EFO:0002784_polyA-gtex",
                            "imputation_mode": "imputed_supported",
                            "raw_score": -0.9999,  # Must lose to observed track!
                        },
                        {
                            "gene_name": "TP53",
                            "output_type": "SPLICE_JUNCTIONS",
                            "biosample_curie": "EFO:0002784",
                            "biosample_name": "GM12878",
                            "track_name": "EFO:0002784_gtex",
                            "imputation_mode": "imputed_exploratory",  # MUST BE DROPPED!
                            "raw_score": 0.95,
                        },
                        {
                            "gene_name": "TP53",
                            "output_type": "SPLICE_JUNCTIONS",
                            "biosample_curie": "EFO:0002784",
                            "biosample_name": "GM12878",
                            "track_name": "EFO:0002784_encode",
                            "imputation_mode": "observed",
                            "raw_score": 0.273,
                        },
                    ]
                )
            else:
                rows.extend(
                    [
                        {
                            "gene_name": "TP53",
                            "output_type": "RNA_SEQ",
                            "biosample_curie": cond,
                            "biosample_name": "frontal cortex" if cond == "UBERON:0001870" else "brain",
                            "track_name": f"{cond}_encode",
                            "imputation_mode": "observed",
                            "raw_score": -0.0099,
                        },
                        {
                            "gene_name": "TP53",
                            "output_type": "SPLICE_SITES",
                            "biosample_curie": cond,
                            "biosample_name": "frontal cortex" if cond == "UBERON:0001870" else "brain",
                            "track_name": f"{cond}_donor",
                            "imputation_mode": "observed",
                            "raw_score": 0.014,
                        },
                        {
                            "gene_name": "TP53",
                            "output_type": "SPLICE_SITE_USAGE",
                            "biosample_curie": cond,
                            "biosample_name": "frontal cortex" if cond == "UBERON:0001870" else "brain",
                            "track_name": f"{cond}_exploratory",
                            "imputation_mode": "imputed_exploratory",  # MUST BE DROPPED!
                            "raw_score": 0.88,
                        },
                    ]
                )
        return pd.DataFrame(rows)

    class _FakeAtlasClient:
        def query_variant(
            self,
            variant: Any,
            *,
            requested_scorers: Any,
            ontology_terms: Any = None,
        ) -> dict[str, Any]:
            call_log["atlas_calls"].append((variant.chromosome, variant.position, ontology_terms))
            return {
                "AVI_SCORE": _MockAnnData(
                    [[1.4954]],
                    layers={"quantiles": np.asarray([[0.998702]])},
                ),
                "AVI_SCORE_FEATURE_IMPORTANCE": _MockAnnData(
                    [[0.8332, 0.4255, 0.0193]],
                    var=pd.DataFrame({"name": ["ALPHAMISSENSE", "CACTUS_241_WAY", "MERGED_SPLICING"]}),
                ),
                "RNA_SEQ": _MockAnnData(
                    [[-0.0101, -0.0029]],
                    obs=pd.DataFrame({"gene_name": ["TP53"]}),
                    var=pd.DataFrame(
                        {
                            "ontology_curie": ["UBERON:0001870", "EFO:0002784"],
                            "biosample_name": ["frontal cortex", "GM12878"],
                            "name": ["UBERON:0001870 total RNA-seq", "EFO:0002784 total RNA-seq"],
                        }
                    ),
                ),
                "SPLICE_SITES": _MockAnnData(
                    [[0.0137, 0.0041]],
                    obs=pd.DataFrame({"gene_name": ["TP53"]}),
                    var=pd.DataFrame({"name": ["donor", "acceptor"]}),
                ),
            }

    fake_v2_mod = types.SimpleNamespace(
        __name__="alphagenome.models.v2.dna_client",
        SEQUENCE_LENGTH_1MB=1_048_576,
        create=lambda api_key, timeout=30.0: _FakeV2Client(),
    )
    fake_genome_mod = types.SimpleNamespace(Variant=_FakeVariant, Interval=_FakeInterval)
    fake_v2_scorers_mod = types.SimpleNamespace(
        RECOMMENDED_VARIANT_SCORERS={
            "RNA_SEQ": "S_RNA",
            "SPLICE_SITES": "S_SS",
            "SPLICE_SITE_USAGE": "S_SSU",
            "SPLICE_JUNCTIONS": "S_SJ",
        },
        tidy_scores=_fake_tidy_scores,
    )
    fake_atlas_mod = types.SimpleNamespace(
        __name__="alphagenome.atlas.atlas",
        create=lambda api_key, timeout=30.0: _FakeAtlasClient(),
    )

    with (
        patch(
            "patient_harness.bio_apis.openalex_and_alphagenome._load_alphagenome_sdk",
            return_value=(fake_v2_mod, fake_genome_mod),
        ),
        patch(
            "patient_harness.bio_apis.openalex_and_alphagenome._load_alphagenome_v2_scorers",
            return_value=fake_v2_scorers_mod,
        ),
        patch(
            "patient_harness.bio_apis.openalex_and_alphagenome._load_alphagenome_atlas_sdk",
            return_value=fake_atlas_mod,
        ),
    ):
        # 1. Combined live v2 SDK + Atlas AVI enrichment (auto-discovers top Atlas tissue + EFO:0002784)
        ag_v2 = AlphaGenomeClient(bio_client=live_bio, credential_store=store, prefer_sdk=True)
        res1 = ag_v2.score_variant("chr17:7674220:C>T")
        assert res1.backend == "sdk"
        assert res1.variant_grch38 == "chr17:7674220:C>T"
        assert res1.terms_url == ALPHAGENOME_TERMS_URL
        assert res1.atlas_url == (
            "https://deepmind.google.com/science/alphagenome/atlas?q=chr17%3A7674220%3AC%3ET&m=variant"
        )
        # Observed track won over imputed_supported (-0.0054 vs -0.9999) and imputed_exploratory was dropped!
        assert res1.ag2_tissue_scores["UBERON:0001870:rna_seq"] == pytest.approx(-0.0099)
        assert res1.ag2_lcl_scores["EFO:0002784:rna_seq"] == pytest.approx(-0.0054)
        assert res1.ag2_lcl_scores["EFO:0002784:splice_junctions"] == pytest.approx(0.273)
        assert all("EFO:0002784" not in k and "gm12878" not in k.lower() for k in res1.ag2_tissue_scores)
        assert res1.raw_metadata["excluded_exploratory_track_count"] == 2
        assert "imputed_exploratory" not in json.dumps(res1.model_dump(mode="json")).lower()
        assert res1.avi_scores["top_modality"] == "AlphaMissense"
        assert res1.avi_scores["avi_phred"] == pytest.approx(28.8672, abs=1e-3)
        assert ag_key not in json.dumps(res1.model_dump(mode="json"))

        # 2. Second query with colon format hits sanitized disk cache with ZERO extra RPCs and ZERO key leaks!
        prev_v2_count = len(call_log["v2_conditions"])
        prev_atlas_count = len(call_log["atlas_calls"])
        res_cached = ag_v2.score_variant("chr17:7674220:C:T")
        assert res_cached.raw_metadata.get("from_cache") is True
        assert len(call_log["v2_conditions"]) == prev_v2_count
        assert len(call_log["atlas_calls"]) == prev_atlas_count
        for fpath in cache_dir.rglob("*"):
            if fpath.is_file():
                assert ag_key not in fpath.name
                assert ag_key not in fpath.read_text(encoding="utf-8")

        # 3. Standalone Atlas SDK path (prefer_sdk=False)
        ag_atlas = AlphaGenomeClient(bio_client=live_bio, credential_store=store, prefer_sdk=False)
        res_atlas = ag_atlas.score_variant("chr17:7674220:C>T", use_cache=False)
        assert res_atlas.backend == "atlas_sdk"
        assert res_atlas.avi_scores["top_modality"] == "AlphaMissense"
        assert "UBERON:0001870:rna_seq" in res_atlas.ag2_tissue_scores
        assert "EFO:0002784:rna_seq" in res_atlas.ag2_lcl_scores
        assert "consensus:splice_sites" in res_atlas.splice_scores

        # 4. Indel skips SNV-only Atlas cleanly and scores via v2 SDK; telomere clamps start >= 0
        res_indel = ag_v2.score_variant("chr1:100:CA>C", ontology_terms=["UBERON:0000955"], use_cache=False)
        assert res_indel.backend == "sdk"
        assert res_indel.raw_metadata["atlas_note"] == "atlas_snv_only_indel"
        assert call_log["v2_intervals"][-1][1] == 0  # clamped telomere start >= 0

        # 5. LiveBioEvidenceFetcher normalizes colon variant + comma-separated ontology_terms cleanly
        fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=live_bio, credential_store=store)
        fetched = fetcher.query("alphagenome", "chr17:7674220:C:T", ontology_terms="UBERON:0000955")
        assert fetched["source"] == "alphagenome"
        assert fetched["canonical_variant"] == "chr17:7674220:C>T"
        assert fetched["backend"] == "sdk"
        assert fetched["terms_url"] == ALPHAGENOME_TERMS_URL
        assert ag_key not in json.dumps(fetched)

        # 6. SDK error messages scrub ALPHAGENOME_API_KEY completely
        class _BoomClient:
            def score_variant(self, **kwargs: Any) -> Any:
                raise RuntimeError(f"gRPC failed for x-goog-api-key={ag_key}")

        fake_boom_mod = types.SimpleNamespace(
            __name__="alphagenome.models.v2.dna_client",
            SEQUENCE_LENGTH_1MB=1_048_576,
            create=lambda api_key, timeout=30.0: _BoomClient(),
        )
        with patch(
            "patient_harness.bio_apis.openalex_and_alphagenome._load_alphagenome_sdk",
            return_value=(fake_boom_mod, fake_genome_mod),
        ):
            with pytest.raises(BioApiError) as exc_info:
                ag_v2.score_variant("chr17:7674220:C>T", use_cache=False)
        assert ag_key not in str(exc_info.value)

    # 7. Missing key in live mode raises actionable BioApiError (never 404 to dead REST URL)
    empty_store = _make_isolated_store(tmp_path / "empty_ag")
    empty_live_bio = BioApiClient(credential_store=empty_store, offline_only=False)
    ag_missing = AlphaGenomeClient(bio_client=empty_live_bio, credential_store=empty_store, prefer_sdk=True)
    with pytest.raises(BioApiError, match="ALPHAGENOME_API_KEY"):
        ag_missing.score_variant("chr17:7674220:C>T")


# ---------------------------------------------------------------------------
# 7. LiveBioEvidenceFetcher + CLI (`harness keys`, `harness bio-query`, `harness bench run` flags)
# ---------------------------------------------------------------------------
def test_live_bio_evidence_fetcher_and_cli_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Isolate HOME so CLI commands use tmp vault instead of real host vault!
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NO_NETWORK", "1")
    for k in KNOWN_CREDENTIALS:
        monkeypatch.delenv(k, raising=False)

    # 1. `harness keys init` + `harness keys set` + `harness keys status` (zero raw key leaks!)
    rc_init = cli_main(["keys", "init"])
    assert rc_init == 0
    out_init = capsys.readouterr().out
    assert "credentials.env" in out_init

    syn_fda = "FAKE_TEST_CLI_FDA_0001"
    with patch("patient_harness.cli.getpass.getpass", return_value=syn_fda):
        rc_set = cli_main(["keys", "set", "FDA_API_KEY"])
    assert rc_set == 0
    out_set = capsys.readouterr().out
    assert "Saved FDA_API_KEY to ~/.config/second-look/credentials.env (chmod 0600)." in out_set
    assert syn_fda not in out_set

    rc_status = cli_main(["keys", "status"])
    assert rc_status == 0
    out_status = capsys.readouterr().out
    assert "FDA_API_KEY" in out_status
    assert "FOUND" in out_status
    assert "~/.config/second-look/credentials.env" in out_status
    assert syn_fda not in out_status

    rc_status_json = cli_main(["keys", "status", "--json"])
    assert rc_status_json == 0
    status_json_text = capsys.readouterr().out
    assert syn_fda not in status_json_text
    status_rows = json.loads(status_json_text)
    fda_row = next(r for r in status_rows if r["name"] == "FDA_API_KEY")
    assert fda_row["present"] is True
    assert fda_row["source"] == "~/.config/second-look/credentials.env"

    # 2. `harness keys test` under NO_NETWORK=1 skips cleanly with exit code 0
    rc_test = cli_main(["keys", "test", "--json"])
    assert rc_test == 0
    test_rows = json.loads(capsys.readouterr().out)
    assert all(r["status"] == "SKIPPED_OFFLINE" for r in test_rows)

    # 3. Unified LiveBioEvidenceFetcher dispatches and writes redacted bio_cache files
    cache_dir = tmp_path / "evidence_cache"
    store = CredentialStore()
    bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=True)
    bio.register_fixture(
        "https://clinicaltrials.gov/api/v2/studies/NCT06776250",
        {
            "protocolSection": {
                "identificationModule": {"nctId": "NCT06776250", "briefTitle": "Study of Vorasidenib"},
                "statusModule": {"overallStatus": "RECRUITING"},
                "eligibilityModule": {"eligibilityCriteria": "Inclusion Criteria:\n- IDH1 mutant glioma"},
            }
        },
    )
    bio.register_fixture(
        "https://api.openalex.org/works/doi:10.1056/NEJMoa2304194",
        {
            "id": "https://openalex.org/W4380123456",
            "display_name": "Vorasidenib in IDH1- or IDH2-Mutant Low-Grade Glioma",
            "publication_year": 2023,
            "doi": "https://doi.org/10.1056/NEJMoa2304194",
            "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/37272516"},
            "abstract_inverted_index": {"Vorasidenib": [0], "improved": [1], "PFS.": [2]},
        },
    )

    fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=bio, credential_store=store)
    ct_res = fetcher.query("ctgov", "NCT06776250")
    assert ct_res["nct_id"] == "NCT06776250"
    assert (cache_dir / "trials" / "NCT06776250.json").is_file()

    oa_res = fetcher.query("openalex", "10.1056/NEJMoa2304194")
    assert oa_res["works"][0]["abstract"] == "Vorasidenib improved PFS."
    assert syn_fda not in json.dumps(oa_res)

    # 4. `harness bio-query` CLI prints clean redacted JSON without requiring keys in env
    def _mock_fetcher_query(self: Any, source: str, query: str, *, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        return {
            "source": source,
            "query": query,
            "limit": limit,
            "leaked_probe": f"should scrub {syn_fda}",
        }

    with patch.object(LiveBioEvidenceFetcher, "query", _mock_fetcher_query):
        rc_bq = cli_main(
            [
                "bio-query",
                "--source",
                "ncbi_pubmed",
                "--query",
                "vorasidenib IDH1",
                "--cache-dir",
                str(cache_dir),
                "--limit",
                "3",
            ]
        )
    assert rc_bq == 0
    bq_out = capsys.readouterr().out
    assert syn_fda not in bq_out
    bq_json = json.loads(bq_out)
    assert bq_json["source"] == "ncbi_pubmed"
    assert bq_json["limit"] == 3
    assert "[REDACTED_SECRET]" in bq_json["leaked_probe"]

    # 5. Verify `harness bench run` defaults to all-tools (`tool_assisted=True`, `live_bio_pull=True`)
    #    with `--bare` / `--no-tools` and `--no-live-bio-pull` opt-outs + backward-compatible explicit flags.
    parser = build_parser()
    parsed_default = parser.parse_args(
        ["bench", "run", "--arm", "a1", "--adapter", "offline_replay", "--model", "gemini-4-neon-xhigh"]
    )
    assert parsed_default.live_bio_pull is True
    assert parsed_default.tool_assisted is True

    parsed_bare = parser.parse_args(
        [
            "bench",
            "run",
            "--arm",
            "a1-bare",
            "--adapter",
            "agy",
            "--model",
            "gemini-4-neon-xhigh",
            "--bare",
            "--no-live-bio-pull",
        ]
    )
    assert parsed_bare.tool_assisted is False
    assert parsed_bare.live_bio_pull is False

    parsed_no_tools = parser.parse_args(
        [
            "bench",
            "run",
            "--arm",
            "a1-notools",
            "--adapter",
            "kimi",
            "--model",
            "kimi-code/k3.1-pro",
            "--no-tools",
        ]
    )
    assert parsed_no_tools.tool_assisted is False
    assert parsed_no_tools.live_bio_pull is True

    parsed_live = parser.parse_args(
        [
            "bench",
            "run",
            "--arm",
            "a2",
            "--adapter",
            "agy",
            "--model",
            "gemini-4-neon-xhigh",
            "--live-bio-pull",
            "--tool-assisted",
        ]
    )
    assert parsed_live.live_bio_pull is True
    assert parsed_live.tool_assisted is True

    # Verify all 19 advertised bio-query sources are supported (11 core in original order + 8 Wave 2)
    assert LIVE_BIO_SOURCES[:11] == (
        "ncbi_pubmed",
        "ncbi_clinvar",
        "openfda_label",
        "openfda_faers",
        "openalex",
        "ctgov",
        "alphagenome",
        "gnomad",
        "uniprot",
        "gtex",
        "europepmc",
    )
    assert set(LIVE_BIO_SOURCES) == {
        "ncbi_pubmed",
        "ncbi_clinvar",
        "openfda_label",
        "openfda_faers",
        "openalex",
        "ctgov",
        "alphagenome",
        "gnomad",
        "uniprot",
        "gtex",
        "europepmc",
        "civic",
        "cpic",
        "clinpgx",
        "ensembl_vep",
        "cbioportal",
        "dailymed",
        "nci_trials",
        "oncokb",
    }


def test_live_fetcher_openfda_faers_real_denominators_and_offline_graceful_fallback(tmp_path: Path) -> None:
    """Verify `_query_openfda_faers` fetches real disjoint 2x2 denominators and degrades cleanly on cache miss."""
    from patient_harness.bio_apis import audit_faers_panel

    cache_dir = tmp_path / "faers_cache"
    store = _make_isolated_store(tmp_path)
    bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=True)

    # 1. Full denominator fixtures registered -> exact disjoint 2x2 contingency_rows & real PRR
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {
            "results": [
                {"term": "FATIGUE", "count": 38},
                {"term": "ALANINE AMINOTRANSFERASE INCREASED", "count": 49},
            ]
        },
        params={
            "search": 'patient.drug.medicinalproduct:"VORASIDENIB"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 2,
        },
    )
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {"meta": {"results": {"total": 390}}, "results": [{"safetyreportid": "1"}]},
        params={
            "search": 'patient.drug.medicinalproduct:"VORASIDENIB"',
            "limit": 1,
        },
    )
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {"meta": {"results": {"total": 21_054_159}}, "results": [{"safetyreportid": "1"}]},
        params={"limit": 1},
    )
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {"meta": {"results": {"total": 779_365}}, "results": [{"safetyreportid": "1"}]},
        params={
            "search": 'patient.reaction.reactionmeddrapt.exact:"FATIGUE"',
            "limit": 1,
        },
    )
    bio.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {"meta": {"results": {"total": 61_456}}, "results": [{"safetyreportid": "1"}]},
        params={
            "search": 'patient.reaction.reactionmeddrapt.exact:"ALANINE AMINOTRANSFERASE INCREASED"',
            "limit": 1,
        },
    )

    fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=bio, credential_store=store)
    out = fetcher.query("openfda_faers", "vorasidenib", limit=2)

    assert out["total_drug_reports"] == 390
    assert out["background_total_reports"] == 21_054_159
    assert len(out["contingency_rows"]) == 2

    by_pt = {row["preferred_term"]: row for row in out["contingency_rows"]}
    fatigue_row = by_pt["FATIGUE"]
    assert fatigue_row == {
        "preferred_term": "FATIGUE",
        "a_drug_event": 38,
        "b_drug_other": 352,
        "c_other_event": 779_327,
        "d_other_other": 20_274_442,
    }
    # Disjoint partition sums exactly to background_total_reports!
    assert (
        fatigue_row["a_drug_event"]
        + fatigue_row["b_drug_other"]
        + fatigue_row["c_other_event"]
        + fatigue_row["d_other_other"]
        == 21_054_159
    )

    alt_row = by_pt["ALANINE AMINOTRANSFERASE INCREASED"]
    assert alt_row == {
        "preferred_term": "ALANINE AMINOTRANSFERASE INCREASED",
        "a_drug_event": 49,
        "b_drug_other": 341,
        "c_other_event": 61_407,
        "d_other_other": 20_992_362,
    }

    # Per-term background_count also attached on top_reactions
    top_by_term = {r["term"]: r for r in out["top_reactions"]}
    assert top_by_term["FATIGUE"]["background_count"] == 779_365
    assert top_by_term["ALANINE AMINOTRANSFERASE INCREASED"]["background_count"] == 61_456

    # Feeds directly into audit_faers_panel yielding true PRR (~2.63 for FATIGUE, ~43.0 for ALT)
    audited = {r.preferred_term: r for r in audit_faers_panel(out["contingency_rows"])}
    assert audited["FATIGUE"].prr == pytest.approx(2.6336, abs=0.05)
    assert audited["ALANINE AMINOTRANSFERASE INCREASED"].prr == pytest.approx(43.0772, abs=0.1)

    # 2. Offline mode without denominator fixtures degrades gracefully (no crash, no fake counts)
    bio_minimal = BioApiClient(credential_store=store, offline_only=True)
    bio_minimal.register_fixture(
        "https://api.fda.gov/drug/event.json",
        {"results": [{"term": "NAUSEA", "count": 12}]},
        params={
            "search": 'patient.drug.medicinalproduct:"TEMOZOLOMIDE"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 1,
        },
    )
    fetcher_min = LiveBioEvidenceFetcher(client=bio_minimal, credential_store=store)
    out_min = fetcher_min.query("openfda_faers", "temozolomide", limit=1)
    assert out_min["top_reactions"] == [
        {"term": "NAUSEA", "count": 12, "is_indication_or_admin_confounder": False}
    ]
    assert "total_drug_reports" not in out_min
    assert "background_total_reports" not in out_min
    assert "contingency_rows" not in out_min


def test_new_bio_query_sources_gnomad_uniprot_gtex_europepmc_and_no_network_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gnomad, uniprot, gtex, and europepmc in LiveBioEvidenceFetcher + NO_NETWORK=1 guard across all 11."""
    from patient_harness.bio_apis.rate_limiter import OfflineCacheMissError

    cache_dir = tmp_path / "all11_cache"
    secret_probe = "FAKE_TEST_ALL11_SECRET_887766"
    store = _make_isolated_store(tmp_path, vault_text=f"FDA_API_KEY={secret_probe}\n")
    register_loaded_credentials(store)

    bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=True)

    # 1. gnomAD v4 (colon chr17:7674220:C>T normalized to 17-7674220-C-T; hgdp:/1kg: micro-cohorts excluded!)
    gnomad_gql = (
        "query VariantAF($variantId: String!, $datasetId: DatasetId!) { "
        "variant(variantId: $variantId, dataset: $datasetId) { "
        "variant_id exome { ac an homozygote_count populations { id ac an } } "
        "genome { ac an homozygote_count populations { id ac an } } } }"
    )
    bio.register_fixture(
        "https://gnomad.broadinstitute.org/api",
        {
            "data": {
                "variant": {
                    "variant_id": "17-7674220-C-T",
                    "exome": {
                        "ac": 100000,
                        "an": 1461800,
                        "homozygote_count": 4145,
                        "populations": [
                            {"id": "nfe", "ac": 80000, "an": 1100000},
                            {"id": "afr", "ac": 5000, "an": 100000},
                            {"id": "nfe_xx", "ac": 40000, "an": 550000},
                        ],
                    },
                    "genome": {
                        "ac": 10,
                        "an": 200,
                        "homozygote_count": 0,
                        "populations": [
                            {"id": "hgdp:papuanhighlands", "ac": 5, "an": 10},
                            {"id": "1kg:gih", "ac": 4, "an": 10},
                        ],
                    },
                }
            }
        },
        method="POST",
        json_body={"query": gnomad_gql, "variables": {"variantId": "17-7674220-C-T", "datasetId": "gnomad_r4"}},
    )

    # 2. UniProtKB (accession O75874 + gene symbol search IDH1)
    bio.register_fixture(
        "https://rest.uniprot.org/uniprotkb/O75874.json",
        {
            "primaryAccession": "O75874",
            "organism": {"scientificName": "Homo sapiens"},
            "genes": [{"geneName": {"value": "IDH1"}}],
            "proteinDescription": {"recommendedName": {"fullName": {"value": "Isocitrate dehydrogenase [NADP] cytoplasmic"}}},
            "sequence": {"value": "MSKKISGGSVVEMQGDEMTRIIWELIKEKLIFPYVELDLHSYDLGIENRDATNDQVTKDAAEAIKKHNVGVKCATITPDEKRVEEFKLKQMWKSPNGTIRNILGGTVFREAIICKNIPRLVSGWVKPIIIGRHAYGDQYR"},
        },
    )
    bio.register_fixture(
        "https://rest.uniprot.org/uniprotkb/search",
        {
            "results": [
                {
                    "primaryAccession": "O75874",
                    "organism": {"scientificName": "Homo sapiens"},
                    "genes": [{"geneName": {"value": "IDH1"}}],
                    "proteinDescription": {"recommendedName": {"fullName": {"value": "IDH1"}}},
                    "sequence": {"value": "MSKKISGGSV"},
                }
            ]
        },
        params={"query": "(gene_exact:IDH1) AND (organism_id:9606) AND (reviewed:true)", "format": "json", "size": 3},
    )

    # 3. GTEx v10 (v39) + v8 (v26) version-split resolution for gene symbol DLL3
    bio.register_fixture(
        "https://gtexportal.org/api/v2/reference/gene",
        {"data": [{"geneSymbol": "DLL3", "gencodeId": "ENSG00000090932.11"}]},
        params={"geneId": "DLL3", "gencodeVersion": "v39"},
    )
    bio.register_fixture(
        "https://gtexportal.org/api/v2/reference/gene",
        {"data": [{"geneSymbol": "DLL3", "gencodeId": "ENSG00000090932.10"}]},
        params={"geneId": "DLL3", "gencodeVersion": "v26"},
    )
    bio.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {
            "data": [
                {"tissueSiteDetailId": "Brain_Frontal_Cortex_BA9", "median": 6.56575},
                {"tissueSiteDetailId": "Whole_Blood", "median": 0.041275},
                {"tissueSiteDetailId": "Cells_EBV-transformed_lymphocytes", "median": 0.670415},
            ]
        },
        params={"gencodeId": "ENSG00000090932.11", "datasetId": "gtex_v10"},
    )
    bio.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {
            "data": [
                {"tissueSiteDetailId": "Brain_Frontal_Cortex_BA9", "median": 5.9},
                {"tissueSiteDetailId": "Whole_Blood", "median": 0.03},
                {"tissueSiteDetailId": "Cells_EBV-transformed_lymphocytes", "median": 0.55},
            ]
        },
        params={"gencodeId": "ENSG00000090932.10", "datasetId": "gtex_v8"},
    )
    # Also test graceful unversioned reference/gene + t8 fallback when v10 returns empty data
    bio.register_fixture(
        "https://gtexportal.org/api/v2/reference/gene",
        {"data": [{"geneSymbol": "FALLBACKGENE", "gencodeId": "ENSG00000999999.1"}]},
        params={"geneId": "FALLBACKGENE"},
    )
    bio.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {"data": []},
        params={"gencodeId": "ENSG00000999999.1", "datasetId": "gtex_v10"},
    )
    bio.register_fixture(
        "https://gtexportal.org/api/v2/expression/medianGeneExpression",
        {"data": [{"tissueSiteDetailId": "Brain_Cortex", "median": 2.4}]},
        params={"gencodeId": "ENSG00000999999.1", "datasetId": "gtex_v8"},
    )

    # 4. Europe PMC (search + PMCID fullTextXML)
    bio.register_fixture(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        {
            "hitCount": 1,
            "resultList": {
                "result": [
                    {
                        "pmid": "41571842",
                        "pmcid": "PMC9991111",
                        "doi": "10.1000/epmc.test",
                        "title": "Baseline FET-PET Sensitivity in IDH-Mutant Astrocytoma",
                        "abstractText": f"44.3% baseline FET-negative rate; probe {secret_probe}",
                        "journalTitle": "Neuro-Oncology",
                        "pubYear": "2026",
                        "authorString": "Doe J, Smith A.",
                        "isOpenAccess": "Y",
                        "citedByCount": 5,
                        "source": "MED",
                    }
                ]
            },
        },
        params={"query": "FET-PET astrocytoma", "format": "json", "resultType": "core", "pageSize": 5},
    )
    bio.register_fixture(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9991111/fullTextXML",
        "<article><body><p>Full text verbatim excerpt from Europe PMC.</p></body></article>",
    )

    fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=bio, credential_store=store)

    gn_out = fetcher.query("gnomad", "chr17:7674220:C>T")
    assert gn_out["normalized_variant_id"] == "17-7674220-C-T"
    assert gn_out["record"]["hom_count"] == 4145
    assert gn_out["record"]["max_pop_ancestry"] == "nfe"
    assert gn_out["record"]["max_pop_af"] == pytest.approx(80000 / 1100000, rel=1e-4)
    assert all(":" not in k and "_" not in k for k in gn_out["record"]["subpop_afs"])

    up_acc = fetcher.query("uniprot", "O75874")
    assert up_acc["mode"] == "accession"
    assert "WVKPIIIGRHAYGDQYR" in up_acc["sequence"]

    up_gene = fetcher.query("uniprot", "IDH1", limit=3)
    assert up_gene["mode"] == "search"
    assert up_gene["records"][0]["accession"] == "O75874"

    gt_out = fetcher.query("gtex", "DLL3")
    assert gt_out["gencode_id"] == "ENSG00000090932.11"
    assert gt_out["gencode_id_v10"] == "ENSG00000090932.11"
    assert gt_out["gencode_id_v8"] == "ENSG00000090932.10"
    assert gt_out["tissues_v10_count"] == 3
    assert gt_out["tissues_v8_count"] == 3
    assert gt_out["brain_tissues_v10"]["Brain_Frontal_Cortex_BA9"] == pytest.approx(6.56575)
    assert gt_out["record"]["v10_whole_blood_tpm"] == pytest.approx(0.041275)
    assert gt_out["record"]["v10_lcl_tpm"] == pytest.approx(0.670415)
    assert gt_out["record"]["v8_whole_blood_tpm"] == pytest.approx(0.03)
    assert gt_out["record"]["normal_brain_max_tpm"] == pytest.approx(6.56575)

    gt_fallback = fetcher.query("gtex", "FALLBACKGENE")
    assert gt_fallback["tissues_v10_count"] == 0
    assert gt_fallback["tissues_v8_count"] == 1
    assert gt_fallback["brain_tissues"]["Brain_Cortex"] == pytest.approx(2.4)

    ep_search = fetcher.query("europepmc", "FET-PET astrocytoma", limit=5)
    assert ep_search["hit_count"] == 1
    assert ep_search["articles"][0]["pmid"] == "41571842"
    assert secret_probe not in json.dumps(ep_search)

    ep_ft = fetcher.query("europepmc", "PMC9991111")
    assert ep_ft["mode"] == "fulltext"
    assert "Full text verbatim excerpt from Europe PMC." in ep_ft["fulltext_excerpt"]

    # Zero secret leaks in any written cache file
    for fp in cache_dir.rglob("*.json"):
        assert secret_probe not in fp.read_text(encoding="utf-8")

    # NO_NETWORK=1 guard across EVERY ONE of the 19 sources (uncached queries make zero sockets!)
    monkeypatch.setenv("NO_NETWORK", "1")
    offline_fetcher = LiveBioEvidenceFetcher(cache_dir=tmp_path / "empty_offline", credential_store=store)
    sample_queries = {
        "ncbi_pubmed": "37272516",
        "ncbi_clinvar": "93279",
        "openfda_label": "vorasidenib",
        "openfda_faers": "vorasidenib",
        "openalex": "vorasidenib",
        "ctgov": "NCT06776250",
        "alphagenome": "chr17:7674220:C>T",
        "gnomad": "19-38492539-G-T",
        "uniprot": "O75874",
        "gtex": "DLL3",
        "europepmc": "vorasidenib",
        "civic": "BRAF V600E",
        "cpic": "DPYD fluorouracil",
        "clinpgx": "UGT1A1 irinotecan",
        "ensembl_vep": "NM_004333.6:c.1799T>A",
        "cbioportal": "KRAS G12C",
        "dailymed": "dasatinib",
        "nci_trials": "NCT05564377",
        "oncokb": "BRAF V600E",
    }
    assert set(sample_queries.keys()) == set(LIVE_BIO_SOURCES)
    for src, q in sample_queries.items():
        if src in {"cpic", "clinpgx"}:
            fb_res = offline_fetcher.query(src, q, limit=1)
            assert fb_res["status"] == "OFFLINE_FALLBACK"
            assert fb_res["fallback_used"] is True
            with pytest.raises((OfflineCacheMissError, BioApiError)):
                offline_fetcher.query(src, q, limit=1, fallback_on_error=False)
        elif src == "oncokb":
            skipped = offline_fetcher.query(src, q, limit=1)
            assert skipped["status"] == "SKIPPED_NO_KEY"
            assert skipped["enabled"] is False
        else:
            with pytest.raises((OfflineCacheMissError, BioApiError)):
                offline_fetcher.query(src, q, limit=1)
    assert offline_fetcher.client.network_calls_made == 0
    assert all(c.network_calls_made == 0 for c in offline_fetcher._precision_clients)


def test_bio_api_disk_cache_ttl_expires_stale_trial_status(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone
    from patient_harness.bio_apis.precision_oncology import NciTrialsClient
    from patient_harness.bio_apis.rate_limiter import BioApiResponse, build_cache_key

    cache_dir = tmp_path / "http_cache"
    store = _make_isolated_store(tmp_path / "empty_store")
    ct_url = "https://clinicaltrials.gov/api/v2/studies/NCT05564377"
    ct_key = build_cache_key("GET", ct_url)
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=8)).isoformat()
    stale_resp = BioApiResponse(
        url=ct_url,
        status_code=200,
        headers={"content-type": "application/json"},
        text='{"protocolSection":{"statusModule":{"overallStatus":"RECRUITING"}}}',
        json_data={"protocolSection": {"statusModule": {"overallStatus": "RECRUITING"}}},
        cache_key=ct_key,
        fetched_at_utc=old_ts,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{ct_key}.json").write_text(stale_resp.model_dump_json(), encoding="utf-8")

    # 1. Online client MUST expire stale clinicaltrials.gov entry (>6h) and re-fetch fresh status
    live_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal live_calls
        live_calls += 1
        return httpx.Response(
            200, json={"protocolSection": {"statusModule": {"overallStatus": "TERMINATED"}}}
        )

    online = BioApiClient(
        cache_dir=cache_dir,
        credential_store=store,
        offline_only=False,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    refreshed = online.get(ct_url)
    assert live_calls == 1
    assert refreshed.from_cache is False
    assert refreshed.cache_stale is False
    assert refreshed.json_data["protocolSection"]["statusModule"]["overallStatus"] == "TERMINATED"

    # Subsequent call within TTL hits cache cleanly without hitting network
    cached_fresh = online.get(ct_url)
    assert live_calls == 1
    assert cached_fresh.from_cache is True
    assert cached_fresh.cache_stale is False

    # 2. Offline mode keeps expired fixture usable for reproducibility, flagged cache_stale=True
    offline_cache = tmp_path / "offline_cache"
    offline_cache.mkdir()
    (offline_cache / f"{ct_key}.json").write_text(stale_resp.model_dump_json(), encoding="utf-8")
    offline = BioApiClient(cache_dir=offline_cache, credential_store=store, offline_only=True)
    offline_resp = offline.get(ct_url)
    assert offline_resp.from_cache is True
    assert offline_resp.cache_stale is True

    # 3. NciTrialsClient (precision_oncology.py) also expires stale clinicaltrialsapi.cancer.gov entries
    nci_url = "https://clinicaltrialsapi.cancer.gov/api/v2/trials/NCT05564377"
    nci_key = build_cache_key("GET", nci_url)
    nci_cache = tmp_path / "nci_cache"
    nci_cache.mkdir()
    nci_stale = BioApiResponse(
        url=nci_url,
        status_code=200,
        headers={"content-type": "application/json"},
        text='{"current_trial_status":"Active"}',
        json_data={"current_trial_status": "Active"},
        cache_key=nci_key,
        fetched_at_utc=old_ts,
    )
    (nci_cache / f"nci_trials_{nci_key}.json").write_text(nci_stale.model_dump_json(), encoding="utf-8")
    nci_calls = 0

    def nci_handler(request: httpx.Request) -> httpx.Response:
        nonlocal nci_calls
        nci_calls += 1
        return httpx.Response(200, json={"current_trial_status": "Closed to Accrual"})

    nci_client = NciTrialsClient(
        cache_dir=nci_cache,
        credential_store=store,
        offline_only=False,
        transport=httpx.MockTransport(nci_handler),
    )
    nci_data, nci_from_cache = nci_client._get_json(nci_url)
    assert nci_calls == 1
    assert nci_from_cache is False
    assert nci_data["current_trial_status"] == "Closed to Accrual"
    nci_client.close()
    online.close()
    offline.close()

