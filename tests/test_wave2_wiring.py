"""Offline Wave 2B integration tests for precision-oncology wiring across the harness.

100% offline (zero live network calls, zero real secrets, zero local paths).
Exercises:
  1. `rate_limiter.py`: `PRECISION_ONCOLOGY_ALLOWED_HOSTS`, `PRECISION_ONCOLOGY_GRAPHQL_HOSTS`,
     `DEFAULT_ALLOWED_BIO_API_HOSTS`, `READONLY_GRAPHQL_HOSTS`, rate limits & auth specs
     (preserving `len(ALLOWED_BIO_API_HOSTS) == 11`).
  2. `LiveBioEvidenceFetcher`: dispatch across ALL 8 new Wave 2 sources (`civic`, `cpic`,
     `clinpgx`, `ensembl_vep` VEP + `assembly_map`, `cbioportal`, `dailymed` drug + setid,
     `nci_trials` search + single trial, `oncokb` skipped when unset + enabled mutation/CNA/SV),
     honoring injectable `transport`, `cache_dir` disk caching, `NO_NETWORK=1`, `CredentialStore`,
     and zero-leak secret scrubbing.
  3. `compact_response_payload`: all 8 Wave 2 sources strictly `<= max_bytes` (including tight
     budgets and mandatory OncoKB `terms_url` / `non_commercial_only` preservation).
  4. `cli.py`: `bio-query --help` & `--source` acceptance for all 19 sources, `bio-query` Wave 2
     dispatch, and `keys test` (`SKIPPED_OFFLINE` under `NO_NETWORK=1`, `SKIPPED_OPTIONAL` when
     unset, `"OK"` when mocked with synthetic keys, zero raw key printing on stdout/stderr).
  5. `pipeline.py`:
     - Stage 2B optional Ensembl GRCh37->GRCh38 liftover fallback for out-of-cache loci when
       `live_bio_pull=True`, while staying 100% fail-closed & zero-network offline.
     - Stage 3A/3B precision-oncology live grounding across all 8 Wave 2 sources, fault isolation
       on individual source errors, clean OncoKB skip when unset, and full OncoKB attribution
       propagation (`CaseLedger.oncokb_enabled`, `oncokb_terms_url`, `oncokb_attribution_banner`,
       `ProvenanceAttribution`) passing `render_draft_deliverables` + Stage 6A Preflight Check `(e2)`.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from patient_harness.bio_apis.live_fetcher import (
    LIVE_BIO_SOURCES,
    LiveBioEvidenceFetcher,
    compact_response_payload,
)
from patient_harness.bio_apis.precision_oncology import (
    CIVIC_LICENSE,
    PRECISION_ONCOLOGY_ALLOWED_HOSTS as PO_MODULE_HOSTS,
    PRECISION_ONCOLOGY_GRAPHQL_HOSTS as PO_MODULE_GQL_HOSTS,
    PRECISION_ONCOLOGY_SOURCES,
)
from patient_harness.bio_apis.rate_limiter import (
    ALLOWED_BIO_API_HOSTS,
    ALPHAGENOME_API_HOSTS,
    AUTHENTICATED_HOST_RATES_PER_SEC,
    DEFAULT_ALLOWED_BIO_API_HOSTS,
    DEFAULT_HOST_RATES_PER_SEC,
    HOST_AUTH_SPECS,
    PRECISION_ONCOLOGY_ALLOWED_HOSTS,
    PRECISION_ONCOLOGY_GRAPHQL_HOSTS,
    READONLY_GRAPHQL_HOSTS,
    BioApiClient,
    BioApiError,
    BioApiResponse,
    HostNotAllowedError,
    OfflineCacheMissError,
    validate_bio_api_url,
)
from patient_harness.builders.render_deliverables import render_draft_deliverables
from patient_harness.cli import _smoke_test_bio_keys, build_parser, main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import (
    clear_runtime_secrets,
    register_loaded_credentials,
    scan_text_for_leaks,
)
from patient_harness.pipeline import (
    _PipelineRuntimeContext,
    _run_default_stage2b_omics_forensics,
    _run_default_stage3a_grounding,
    _run_default_stage3b_trials_and_bib,
    _write_live_bio_grounding_summary,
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
    MedicationTimelineEntry,
    ModelFamily,
    PatientSafetyProfile,
    SentenceRef,
    VerifiedVariant,
)
from patient_harness.verifiers.preflight_gate import run_preflight_gate, stage6a_passed


@pytest.fixture(autouse=True)
def _isolate_runtime_secrets() -> Any:
    clear_runtime_secrets()
    yield
    clear_runtime_secrets()


def _utf8_json_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _make_store(
    tmp_path: Path,
    *,
    env: dict[str, str] | None = None,
    vault_text: str | None = None,
) -> CredentialStore:
    vault_path = tmp_path / "vault" / "credentials.env"
    if vault_text is not None:
        vault_path.parent.mkdir(parents=True, exist_ok=True)
        vault_path.write_text(vault_text, encoding="utf-8")
        os.chmod(vault_path, 0o600)
    return CredentialStore(
        project_env_path=tmp_path / "project.env",
        vault_path=vault_path,
        home_env_path=tmp_path / "home.env",
        environ=dict(env or {}),
    )


_SAMPLE_SPL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <setId root="11111111-2222-3333-4444-555555555555"/>
  <title>DASATINIB TABLETS</title>
  <component>
    <structuredBody>
      <component>
        <section>
          <code code="34066-1" codeSystem="2.16.840.1.113883.6.1" displayName="BOXED WARNING SECTION"/>
          <title>WARNING: MYELOSUPPRESSION</title>
          <text><paragraph>Severe thrombocytopenia, neutropenia, and anemia may occur during dasatinib therapy.</paragraph></text>
        </section>
      </component>
      <component>
        <section>
          <code code="34070-3" codeSystem="2.16.840.1.113883.6.1" displayName="CONTRAINDICATIONS SECTION"/>
          <title>4 CONTRAINDICATIONS</title>
          <text><paragraph>Known severe hypersensitivity to dasatinib or excipients.</paragraph></text>
        </section>
      </component>
      <component>
        <section>
          <code code="34068-7" codeSystem="2.16.840.1.113883.6.1" displayName="DOSAGE &amp; ADMINISTRATION SECTION"/>
          <title>2 DOSAGE AND ADMINISTRATION</title>
          <text><paragraph>Recommended starting dosage is 100 mg orally once daily.</paragraph></text>
        </section>
      </component>
      <component>
        <section>
          <code code="34073-7" codeSystem="2.16.840.1.113883.6.1" displayName="DRUG INTERACTIONS SECTION"/>
          <title>7 DRUG INTERACTIONS</title>
          <text>
            <paragraph>Avoid concomitant use with proton pump inhibitors (PPIs) such as omeprazole because elevated gastric pH reduces dasatinib AUC by 43%.</paragraph>
            <paragraph>In vitro studies in cultured human hepatocytes indicated CYP2C8 inhibition.</paragraph>
          </text>
        </section>
      </component>
    </structuredBody>
  </component>
</document>
"""


def _build_unified_wave2_transport(
    *,
    request_log: list[dict[str, Any]],
    fail_hosts: set[str] | None = None,
    secret_echo_probe: str | None = None,
) -> httpx.MockTransport:
    """Deterministic MockTransport covering ALL 8 Wave 2 precision-oncology hosts + core fallbacks."""
    fail_hosts = fail_hosts or set()

    combomatch_trial = {
        "nct_id": "NCT05564377",
        "nci_id": "NCI-2022-07741",
        "protocol_id": "EAY191",
        "brief_title": "ComboMATCH Screening Trial for Biomarker-Matched Solid Tumors",
        "acronym": "ComboMATCH",
        "current_trial_status": "Active",
        "phase": {"phase": "II"},
        "lead_org": "ECOG-ACRIN Cancer Research Group",
        "biomarkers": [{"name": "BRAF V600E", "assay_purpose": "Eligibility Criterion"}],
        "arms": [
            {
                "arm_name": "Arm A: Targeted Combination",
                "interventions": [
                    {"intervention_name": "Dabrafenib", "intervention_type": "Drug"},
                    {"intervention_name": "Trametinib", "intervention_type": "Drug"},
                ],
            }
        ],
        "eligibility": {
            "structured": {"gender": "BOTH", "min_age_number": 18, "min_age_unit": "Years"},
            "unstructured": [
                {"description": "ECOG performance status 0-1.", "inclusion_indicator": True},
                {"description": "BRAF V600E mutated solid tumor.", "inclusion_indicator": True},
            ],
        },
        "sites": [
            {
                "org_name": "Dana-Farber Cancer Institute",
                "org_city": "Boston",
                "org_state_or_province": "MA",
                "org_country": "United States",
                "recruitment_status": "ACTIVE",
            }
        ],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        host = req.url.host.lower()
        path = req.url.path
        request_log.append(
            {
                "method": req.method,
                "host": host,
                "path": path,
                "params": dict(req.url.params),
                "headers": {k.lower(): v for k, v in req.headers.items()},
            }
        )
        if host in fail_hosts:
            return httpx.Response(503, json={"error": f"Simulated upstream error on {host}"})

        # 1. CIViC GraphQL
        if host == "civicdb.org":
            extra_note = f" {secret_echo_probe}" if secret_echo_probe else ""
            return httpx.Response(
                200,
                json={
                    "data": {
                        "evidenceItems": {
                            "totalCount": 2,
                            "nodes": [
                                {
                                    "id": 101,
                                    "name": "EID101",
                                    "status": "ACCEPTED",
                                    "evidenceType": "PREDICTIVE",
                                    "evidenceDirection": "SUPPORTS",
                                    "significance": "SENSITIVITYRESPONSE",
                                    "evidenceLevel": "A",
                                    "evidenceRating": 5,
                                    "description": f"BRAF V600E melanoma responds to dabrafenib plus trametinib.{extra_note}",
                                    "molecularProfile": {"id": 12, "name": "BRAF V600E"},
                                    "disease": {"id": 206, "name": "Melanoma", "doid": "1909"},
                                    "therapies": [
                                        {"id": 1, "name": "Dabrafenib", "ncitId": "C82406"},
                                        {"id": 2, "name": "Trametinib", "ncitId": "C77908"},
                                    ],
                                    "therapyInteractionType": "COMBINATION",
                                    "source": {
                                        "id": 9,
                                        "citationId": "25399551",
                                        "sourceType": "PUBMED",
                                        "pmid": "25399551",
                                    },
                                },
                                {
                                    "id": 102,
                                    "name": "EID102",
                                    "status": "ACCEPTED",
                                    "evidenceType": "PREDICTIVE",
                                    "evidenceDirection": "SUPPORTS",
                                    "significance": "RESISTANCE",
                                    "evidenceLevel": "B",
                                    "evidenceRating": 4,
                                    "description": "BRAF V600E colorectal cancer confers resistance to single-agent cetuximab.",
                                    "molecularProfile": {"id": 12, "name": "BRAF V600E"},
                                    "disease": {"id": 11, "name": "Colorectal Cancer", "doid": "9256"},
                                    "therapies": [{"id": 3, "name": "Cetuximab", "ncitId": "C1723"}],
                                    "therapyInteractionType": None,
                                    "source": {"id": 10, "sourceType": "PUBMED", "pmid": "20619739"},
                                },
                            ],
                        },
                        "assertions": {
                            "totalCount": 1,
                            "nodes": [
                                {
                                    "id": 7,
                                    "name": "AID7",
                                    "status": "ACCEPTED",
                                    "assertionType": "PREDICTIVE",
                                    "assertionDirection": "SUPPORTS",
                                    "significance": "SENSITIVITYRESPONSE",
                                    "ampLevel": "TIER_I_LEVEL_A",
                                    "summary": "FDA-approved BRAF+MEK targeted combination for BRAF V600E melanoma.",
                                    "molecularProfile": {"id": 12, "name": "BRAF V600E"},
                                    "disease": {"id": 206, "name": "Melanoma", "doid": "1909"},
                                    "therapies": [{"id": 1, "name": "Dabrafenib"}, {"id": 2, "name": "Trametinib"}],
                                }
                            ],
                        },
                    }
                },
            )

        # 2. CPIC REST v1
        if host == "api.cpicpgx.org":
            if path.endswith("/pair"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "pairid": 12,
                            "genesymbol": "DPYD",
                            "drugid": "RxNorm:4492",
                            "drugname": "fluorouracil",
                            "cpiclevel": "A",
                            "cpicstatus": "Final",
                            "guidelineid": 100422,
                            "usedforrecommendation": True,
                        }
                    ],
                )
            if path.endswith("/allele"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "genesymbol": "DPYD",
                            "name": "c.1905+1G>A (*2A)",
                            "clinicalfunctionalstatus": "No function",
                            "activityvalue": "0.0",
                            "strength": "Strong",
                        }
                    ],
                )
            if path.endswith("/guideline"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 100422,
                            "name": "CPIC Guideline for Fluoropyrimidines and DPYD",
                            "url": "https://cpicpgx.org/guidelines/guideline-for-fluoropyrimidines-and-dpyd/",
                            "pmid": "29152729",
                            "genes": ["DPYD"],
                        }
                    ],
                )
            if path.endswith("/recommendation"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 501,
                            "guidelineid": 100422,
                            "drugid": "RxNorm:4492",
                            "classification": "Strong",
                            "phenotypes": {"DPYD": "Poor Metabolizer"},
                            "activityscore": {"DPYD": "0"},
                            "implications": {"DPYD": "Complete DPD deficiency"},
                            "drugrecommendation": "Select an alternative non-fluoropyrimidine agent per CPIC Level A guidance.",
                        }
                    ],
                )

        # 3. ClinPGx REST v1
        if host == "api.clinpgx.org":
            if path.endswith("/clinicalAnnotation"):
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": [
                            {
                                "id": "CA1447954390",
                                "location": {"displayName": "UGT1A1*28", "genes": [{"symbol": "UGT1A1"}]},
                                "relatedChemicals": [{"name": "irinotecan"}],
                                "levelOfEvidence": {"term": "1A"},
                                "score": 215.5,
                                "types": [{"term": "Toxicity"}],
                                "summary": "UGT1A1*28/*28 homozygotes have elevated risk of severe neutropenia with irinotecan.",
                            }
                        ],
                    },
                )
            if path.endswith("/guideline"):
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": [
                            {
                                "id": "PA166104951",
                                "name": "DPWG Guideline for Irinotecan and UGT1A1",
                                "source": "DPWG",
                                "dosingInformation": True,
                                "recommendation": True,
                                "relatedGenes": [{"symbol": "UGT1A1"}],
                                "relatedChemicals": [{"name": "irinotecan"}],
                            }
                        ],
                    },
                )
            if path.endswith("/label"):
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": [
                            {
                                "id": "PA166104850",
                                "name": "FDA Label for Irinotecan and UGT1A1",
                                "source": "FDA",
                                "testingLevel": "Actionable PGx",
                                "dosingInformation": True,
                                "relatedGenes": [{"symbol": "UGT1A1"}],
                                "relatedChemicals": [{"name": "irinotecan"}],
                            }
                        ],
                    },
                )

        # 4. Ensembl REST (VEP & /map assembly liftover)
        if host == "rest.ensembl.org":
            if path.startswith("/vep/human/"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "input": "NM_004333.6:c.1799T>A",
                            "assembly_name": "GRCh38",
                            "seq_region_name": "7",
                            "start": 140753336,
                            "end": 140753336,
                            "strand": 1,
                            "allele_string": "A/T",
                            "most_severe_consequence": "missense_variant",
                            "colocated_variants": [{"id": "rs113488022", "clin_sig": ["pathogenic"]}],
                            "transcript_consequences": [
                                {
                                    "transcript_id": "ENST00000646891",
                                    "gene_symbol": "BRAF",
                                    "gene_id": "ENSG00000157764",
                                    "biotype": "protein_coding",
                                    "canonical": 1,
                                    "mane_select": "NM_004333.6",
                                    "consequence_terms": ["missense_variant"],
                                    "impact": "MODERATE",
                                    "hgvsc": "ENST00000646891.2:c.1799T>A",
                                    "hgvsp": "ENSP00000493543.1:p.Val600Glu",
                                    "sift_prediction": "deleterious",
                                    "sift_score": 0.0,
                                    "polyphen_prediction": "probably_damaging",
                                    "polyphen_score": 0.998,
                                }
                            ],
                        }
                    ],
                )
            if path == "/map/human/GRCh37/7:140453136..140453136:1/GRCh38":
                return httpx.Response(
                    200,
                    json={
                        "mappings": [
                            {
                                "mapped": {
                                    "coord_system": "chromosome",
                                    "seq_region_name": "7",
                                    "start": 140753336,
                                    "end": 140753336,
                                    "strand": 1,
                                    "assembly": "GRCh38",
                                }
                            }
                        ]
                    },
                )
            if path.startswith("/sequence/region/human/7:140753336..140753336"):
                return httpx.Response(200, json={"seq": "A", "id": "chromosome:GRCh38:7:140753336:140753336:1"})
            return httpx.Response(200, json={"mappings": []})

        # 5. cBioPortal REST
        if host == "www.cbioportal.org":
            if path == "/api/genes/KRAS":
                return httpx.Response(200, json={"entrezGeneId": 3845, "hugoGeneSymbol": "KRAS", "type": "protein-coding"})
            if path == "/api/genes/BRAF":
                return httpx.Response(200, json={"entrezGeneId": 673, "hugoGeneSymbol": "BRAF", "type": "protein-coding"})
            if path == "/api/genes/TP53":
                return httpx.Response(200, json={"entrezGeneId": 7157, "hugoGeneSymbol": "TP53", "type": "protein-coding"})
            if path.endswith("/molecular-profiles"):
                sid = path.split("/studies/", 1)[1].split("/", 1)[0]
                return httpx.Response(
                    200,
                    json=[{"molecularProfileId": f"{sid}_mutations", "molecularAlterationType": "MUTATION_EXTENDED"}],
                )
            if path.endswith("/sample-lists"):
                sid = path.split("/studies/", 1)[1].split("/", 1)[0]
                return httpx.Response(
                    200,
                    json=[
                        {
                            "sampleListId": f"{sid}_sequenced",
                            "category": "all_cases_with_mutation_data",
                            "sampleCount": 100,
                        }
                    ],
                )
            if path.endswith("/mutations"):
                eid = req.url.params.get("entrezGeneId")
                if eid == "3845":
                    return httpx.Response(
                        200,
                        json=[
                            {"sampleId": "S1", "proteinChange": "G12C", "mutationType": "Missense_Mutation"},
                            {"sampleId": "S2", "proteinChange": "G12C", "mutationType": "Missense_Mutation"},
                            {"sampleId": "S3", "proteinChange": "G12D", "mutationType": "Missense_Mutation"},
                        ],
                    )
                if eid == "673":
                    return httpx.Response(
                        200,
                        json=[
                            {"sampleId": "S1", "proteinChange": "V600E", "mutationType": "Missense_Mutation"},
                            {"sampleId": "S4", "proteinChange": "V600E", "mutationType": "Missense_Mutation"},
                        ],
                    )
                if eid == "7157":
                    return httpx.Response(
                        200,
                        json=[
                            {"sampleId": "S1", "proteinChange": "R175H", "mutationType": "Missense_Mutation"},
                            {"sampleId": "S9", "proteinChange": "R273H", "mutationType": "Missense_Mutation"},
                        ],
                    )
                return httpx.Response(200, json=[])

        # 6. NLM DailyMed SPL v2
        if host == "dailymed.nlm.nih.gov":
            if path.endswith("/spls.json"):
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "setid": "11111111-2222-3333-4444-555555555555",
                                "title": "DASATINIB (dasatinib) tablet",
                                "published_date": "Dec 15, 2025",
                                "spl_version": 14,
                            }
                        ]
                    },
                )
            if path.endswith("/11111111-2222-3333-4444-555555555555.xml"):
                return httpx.Response(200, text=_SAMPLE_SPL_XML, headers={"Content-Type": "application/xml"})

        # 7. NCI Clinical Trials Search API v2
        if host == "clinicaltrialsapi.cancer.gov":
            if path.endswith("/NCT05564377"):
                return httpx.Response(200, json=combomatch_trial)
            return httpx.Response(200, json={"total": 1, "data": [combomatch_trial]})

        # 8. MSKCC OncoKB API v1
        if host == "www.oncokb.org":
            auth_hdr = req.headers.get("authorization", "")
            if not auth_hdr.startswith("Bearer "):
                return httpx.Response(401, json={"error": "Unauthorized"})
            if path.endswith("/annotate/copyNumberAlterations"):
                return httpx.Response(
                    200,
                    json={
                        "dataVersion": "v4.19",
                        "geneExist": True,
                        "variantExist": True,
                        "oncogenic": "Oncogenic",
                        "highestSensitiveLevel": "LEVEL_1",
                        "treatments": [
                            {
                                "level": "LEVEL_1",
                                "drugs": [{"drugName": "Trastuzumab deruxtecan"}],
                                "pmids": ["34974682"],
                            }
                        ],
                    },
                )
            if path.endswith("/annotate/structuralVariants"):
                return httpx.Response(
                    200,
                    json={
                        "dataVersion": "v4.19",
                        "geneExist": True,
                        "variantExist": True,
                        "oncogenic": "Oncogenic",
                        "highestSensitiveLevel": "LEVEL_1",
                        "treatments": [
                            {
                                "level": "LEVEL_1",
                                "drugs": [{"drugName": "Alectinib"}],
                                "pmids": ["28586279"],
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "dataVersion": "v4.19",
                    "geneExist": True,
                    "variantExist": True,
                    "oncogenic": "Oncogenic",
                    "mutationEffect": {"knownEffect": "Gain-of-function"},
                    "highestSensitiveLevel": "LEVEL_1",
                    "highestResistanceLevel": "LEVEL_R1",
                    "treatments": [
                        {
                            "level": "LEVEL_1",
                            "drugs": [{"drugName": "Dabrafenib"}, {"drugName": "Trametinib"}],
                            "pmids": ["25399551"],
                            "description": "FDA-approved combination in BRAF V600E solid tumors.",
                        }
                    ],
                },
            )

        # Core bio-API empty-safe defaults for pipeline end-to-end integration tests
        if host == "api.fda.gov":
            return httpx.Response(200, json={"results": []})
        if host == "eutils.ncbi.nlm.nih.gov":
            if "esearch" in path:
                return httpx.Response(200, json={"esearchresult": {"count": "0", "idlist": []}})
            return httpx.Response(200, json={"result": {"uids": []}})
        if host == "api.openalex.org":
            return httpx.Response(200, json={"results": []})
        if host == "clinicaltrials.gov":
            return httpx.Response(200, json={"studies": []})

        return httpx.Response(404, json={"error": f"Unhandled mock path {host}{path}"})

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# 1. rate_limiter.py Wave 2 Allowlists, GraphQL Hosts, Rates & Auth Specs
# ---------------------------------------------------------------------------


def test_rate_limiter_precision_oncology_hosts_rates_and_auth_specs() -> None:
    # Backward-compatibility invariant: core ALLOWED_BIO_API_HOSTS stays at exact length 11
    assert len(ALLOWED_BIO_API_HOSTS) == 11
    assert PRECISION_ONCOLOGY_ALLOWED_HOSTS == PO_MODULE_HOSTS
    assert len(PRECISION_ONCOLOGY_ALLOWED_HOSTS) == 8
    assert PRECISION_ONCOLOGY_GRAPHQL_HOSTS == PO_MODULE_GQL_HOSTS == frozenset({"civicdb.org"})
    assert DEFAULT_ALLOWED_BIO_API_HOSTS == (
        ALLOWED_BIO_API_HOSTS | ALPHAGENOME_API_HOSTS | PRECISION_ONCOLOGY_ALLOWED_HOSTS
    )
    assert "civicdb.org" in READONLY_GRAPHQL_HOSTS
    assert "gnomad.broadinstitute.org" in READONLY_GRAPHQL_HOSTS

    for host in PRECISION_ONCOLOGY_ALLOWED_HOSTS:
        assert host in DEFAULT_HOST_RATES_PER_SEC
        assert DEFAULT_HOST_RATES_PER_SEC[host] > 0.0
        assert validate_bio_api_url(f"https://{host}/api/test") == host

    assert AUTHENTICATED_HOST_RATES_PER_SEC["clinicaltrialsapi.cancer.gov"] == ("NCI_TRIALS_API_KEY", 5.0)
    assert HOST_AUTH_SPECS["clinicaltrialsapi.cancer.gov"] == ("NCI_TRIALS_API_KEY", "header", "x-api-key")
    assert HOST_AUTH_SPECS["www.oncokb.org"] == ("ONCOKB_API_KEY", "bearer_header", "Authorization")

    with pytest.raises(HostNotAllowedError):
        validate_bio_api_url("https://untrusted.example.com/api/test")


# ---------------------------------------------------------------------------
# 2. LiveBioEvidenceFetcher across all 8 Wave 2 sources + compact_response_payload
# ---------------------------------------------------------------------------


def test_live_fetcher_all_eight_wave2_sources_transport_cache_and_compact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep NO_NETWORK=1 active to prove injectable MockTransport works 100% offline!
    monkeypatch.setenv("NO_NETWORK", "1")
    assert len(LIVE_BIO_SOURCES) == 19
    assert LIVE_BIO_SOURCES[11:] == PRECISION_ONCOLOGY_SOURCES

    syn_oncokb = "SYNTHETIC_W2_ONCOKB_KEY_991122"
    syn_nci = "SYNTHETIC_W2_NCI_KEY_773311"
    store = _make_store(
        tmp_path,
        vault_text=f"ONCOKB_API_KEY={syn_oncokb}\nNCI_TRIALS_API_KEY={syn_nci}\n",
    )
    register_loaded_credentials(store)

    req_log: list[dict[str, Any]] = []
    transport = _build_unified_wave2_transport(
        request_log=req_log,
        secret_echo_probe=syn_oncokb,
    )
    cache_dir = tmp_path / "bio_cache"

    with LiveBioEvidenceFetcher(
        cache_dir=cache_dir,
        credential_store=store,
        transport=transport,
    ) as fetcher:
        # 1. CIViC (pipe-separated disease filter + secret redaction + CC0-1.0)
        civic_out = fetcher.query("civic", "BRAF V600E|Melanoma", limit=5)
        assert civic_out["source"] == "civic"
        assert civic_out["license"] == CIVIC_LICENSE == "CC0-1.0"
        assert len(civic_out["sensitivity_evidence"]) == 1
        assert len(civic_out["resistance_evidence"]) == 1
        assert len(civic_out["assertions"]) == 1
        assert syn_oncokb not in json.dumps(civic_out)
        assert Path(civic_out["cached_full_path"]).is_file()

        # Repeat identical CIViC query hits HTTP cache -> zero extra transport requests
        calls_before = len(req_log)
        civic_repeat = fetcher.query("civic", "BRAF V600E|Melanoma", limit=5)
        assert civic_repeat["from_cache"] is True
        assert len(req_log) == calls_before

        # 2. CPIC
        cpic_out = fetcher.query("cpic", "DPYD fluorouracil", limit=5)
        assert cpic_out["source"] == "cpic"
        assert cpic_out["status"] == "OK"
        assert cpic_out["pairs"][0]["cpic_level"] == "A"
        assert Path(cpic_out["cached_full_path"]).is_file()

        # 3. ClinPGx
        clinpgx_out = fetcher.query("clinpgx", "UGT1A1 irinotecan", limit=5)
        assert clinpgx_out["source"] == "clinpgx"
        assert clinpgx_out["status"] == "OK"
        assert clinpgx_out["clinical_annotations"][0]["level_of_evidence"] == "1A"
        assert Path(clinpgx_out["cached_full_path"]).is_file()

        # 4. Ensembl REST VEP & assembly_map mode
        vep_out = fetcher.query("ensembl_vep", "NM_004333.6:c.1799T>A")
        assert vep_out["source"] == "ensembl_vep"
        assert vep_out["mane_select"] == "NM_004333.6"
        assert vep_out["canonical_consequence"] == "missense_variant"

        map_out = fetcher.query("ensembl_vep", "chr7:140453136", mode="assembly_map")
        assert map_out["source"] == "ensembl_vep"
        assert map_out["mapped"] is True
        assert map_out["target_chrom"] == "chr7"
        assert map_out["target_pos"] == 140753336

        # 5. cBioPortal
        cbio_out = fetcher.query(
            "cbioportal",
            "KRAS G12C",
            study_ids="msk_impact_2017",
            co_mutation_genes="TP53",
            limit=2,
        )
        assert cbio_out["source"] == "cbioportal"
        assert cbio_out["gene"] == "KRAS"
        assert cbio_out["cohorts"][0]["mutated_samples"] == 3
        assert cbio_out["cohorts"][0]["variant_matched_samples"] == 2
        assert cbio_out["cohorts"][0]["co_mutations"][0]["gene"] == "TP53"

        # 6. DailyMed (drug search + direct UUID setid)
        dm_out = fetcher.query("dailymed", "dasatinib", limit=2)
        assert dm_out["source"] == "dailymed"
        assert dm_out["status"] == "OK"
        assert "MYELOSUPPRESSION" in dm_out["boxed_warning"]
        assert dm_out["ddi_separation"]["has_gastric_ph_interaction"] is True

        dm_uuid = fetcher.query("dailymed", "11111111-2222-3333-4444-555555555555")
        assert dm_uuid["status"] == "OK"
        assert dm_uuid["setid"] == "11111111-2222-3333-4444-555555555555"

        # 7. NCI Trials (search + single NCT + optional x-api-key header)
        nci_search = fetcher.query("nci_trials", "BRAF V600E", limit=3)
        assert nci_search["source"] == "nci_trials"
        assert nci_search["count"] == 1
        assert nci_search["trial_cards"][0]["nct_id"] == "NCT05564377"

        nci_single = fetcher.query("nci_trials", "NCT05564377")
        assert nci_single["trial_card"]["nct_id"] == "NCT05564377"
        nci_reqs = [r for r in req_log if r["host"] == "clinicaltrialsapi.cancer.gov"]
        assert nci_reqs and all(r["headers"].get("x-api-key") == syn_nci for r in nci_reqs)

        # 8. OncoKB (mutation, CNA, and SV/fusion routing + Bearer auth + terms_url)
        okb_mut = fetcher.query("oncokb", "BRAF V600E|Melanoma")
        assert okb_mut["source"] == "oncokb"
        assert okb_mut["enabled"] is True
        assert okb_mut["status"] == "OK"
        assert okb_mut["highest_sensitive_level"] == "LEVEL_1"
        assert okb_mut["terms_url"] == ONCOKB_TERMS_URL
        assert okb_mut["non_commercial_only"] is True

        okb_cna = fetcher.query("oncokb", "ERBB2 AMPLIFICATION")
        assert okb_cna["enabled"] is True
        assert any(r["path"].endswith("/annotate/copyNumberAlterations") for r in req_log)

        okb_sv = fetcher.query("oncokb", "EML4-ALK FUSION")
        assert okb_sv["enabled"] is True
        assert any(r["path"].endswith("/annotate/structuralVariants") for r in req_log)

        okb_reqs = [r for r in req_log if r["host"] == "www.oncokb.org"]
        assert okb_reqs and all(r["headers"].get("authorization") == f"Bearer {syn_oncokb}" for r in okb_reqs)

        # Compact payload verification across ALL 8 Wave 2 sources (standard & tight budgets)
        full_payloads = {
            "civic": civic_out,
            "cpic": cpic_out,
            "clinpgx": clinpgx_out,
            "ensembl_vep": vep_out,
            "cbioportal": cbio_out,
            "dailymed": dm_out,
            "nci_trials": nci_search,
            "oncokb": okb_mut,
        }
        assert tuple(full_payloads.keys()) == PRECISION_ONCOLOGY_SOURCES

        for src, full_payload in full_payloads.items():
            for budget in (4096, 700):
                comp = compact_response_payload(full_payload, max_bytes=budget)
                assert comp["source"] == src
                assert _utf8_json_len(comp) <= budget, f"{src} exceeded budget {budget}"
                if src == "oncokb":
                    assert comp["terms_url"] == ONCOKB_TERMS_URL
                    assert comp["non_commercial_only"] is True
                if src == "civic":
                    assert comp["license"] == "CC0-1.0"
                if src == "dailymed":
                    for sec in ("boxed_warning", "contraindications", "dosage_and_administration", "drug_interactions"):
                        assert sec in comp

        # Also verify `fetcher.query(..., compact=True, max_bytes=900)` path directly
        compact_oncokb = fetcher.query("oncokb", "BRAF V600E|Melanoma", compact=True, max_bytes=900)
        assert _utf8_json_len(compact_oncokb) <= 900
        assert compact_oncokb["terms_url"] == ONCOKB_TERMS_URL

    # Zero raw secret leakage anywhere on disk under cache_dir
    cached_files = list(cache_dir.rglob("*.json"))
    assert len(cached_files) >= 8
    for fp in cached_files:
        txt = fp.read_text(encoding="utf-8")
        assert syn_oncokb not in txt, f"OncoKB secret leaked into {fp}"
        assert syn_nci not in txt, f"NCI secret leaked into {fp}"
        assert scan_text_for_leaks(txt, source=str(fp), check_paths=False) == []


def test_live_fetcher_oncokb_skipped_when_unset_and_offline_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_store = _make_store(tmp_path)
    req_log: list[dict[str, Any]] = []
    transport = _build_unified_wave2_transport(request_log=req_log)

    # 1. With transport but NO ONCOKB_API_KEY -> cleanly SKIPPED_NO_KEY with ZERO transport hits!
    with LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "no_key_cache",
        credential_store=empty_store,
        transport=transport,
    ) as fetcher:
        res = fetcher.query("oncokb", "BRAF V600E")
        assert res["status"] == "SKIPPED_NO_KEY"
        assert res["enabled"] is False
        assert res["terms_url"] == ONCOKB_TERMS_URL
        assert req_log == []

    # 2. Under NO_NETWORK=1 without transport -> keyed OncoKB fails closed with OfflineCacheMissError (0 sockets)
    monkeypatch.setenv("NO_NETWORK", "1")
    keyed_store = _make_store(tmp_path / "keyed", env={"ONCOKB_API_KEY": "SYNTHETIC_OFFLINE_ONCOKB_554433"})
    with LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "offline_keyed",
        credential_store=keyed_store,
    ) as offline_fetcher:
        with pytest.raises((OfflineCacheMissError, BioApiError)):
            offline_fetcher.query("oncokb", "BRAF V600E")
        assert offline_fetcher.oncokb.network_calls_made == 0


# ---------------------------------------------------------------------------
# 3. CLI bio-query --help, source dispatch, and keys test
# ---------------------------------------------------------------------------


def test_cli_bio_query_help_and_keys_test_wave2_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. bio-query --help exposes all 19 allowlisted sources (including all 8 Wave 2 sources)
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["bio-query", "--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "19" in help_text
    for src in PRECISION_ONCOLOGY_SOURCES:
        assert src in help_text, f"Missing {src} in bio-query --help"

    # Every one of the 19 sources parses cleanly via --source
    for src in LIVE_BIO_SOURCES:
        ns = parser.parse_args(["bio-query", "--source", src, "--query", "BRAF"])
        assert ns.source == src

    # 2. `keys test --json` under NO_NETWORK=1 returns SKIPPED_OFFLINE for ONCOKB_API_KEY & NCI_TRIALS_API_KEY
    monkeypatch.setenv("NO_NETWORK", "1")
    rc = cli_main(["keys", "test", "--json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    by_key = {row["key_name"]: row for row in out_json}
    assert by_key["ONCOKB_API_KEY"]["status"] == "SKIPPED_OFFLINE"
    assert by_key["NCI_TRIALS_API_KEY"]["status"] == "SKIPPED_OFFLINE"

    # 3. `_smoke_test_bio_keys` live-mocked: unset optional keys -> SKIPPED_OPTIONAL; set keys -> OK & zero secret echo
    monkeypatch.delenv("NO_NETWORK", raising=False)
    empty_store = _make_store(tmp_path / "keys_empty")
    seen_urls: list[str] = []

    def _fake_bio_get(self: BioApiClient, url: str, **kwargs: Any) -> BioApiResponse:
        seen_urls.append(url)
        if "esummary.fcgi" in url:
            body = json.dumps({"result": {"uids": ["11287972"]}})
        else:
            body = json.dumps({"ok": True})
        return BioApiResponse(url=url, status_code=200, text=body, from_cache=False)

    with patch.object(BioApiClient, "get", _fake_bio_get):
        res_unset = _smoke_test_bio_keys(empty_store)
    by_unset = {r["key_name"]: r for r in res_unset}
    assert by_unset["ONCOKB_API_KEY"]["status"] == "SKIPPED_OPTIONAL"
    assert by_unset["NCI_TRIALS_API_KEY"]["status"] == "SKIPPED_OPTIONAL"
    assert not any("oncokb.org" in u for u in seen_urls)
    assert not any("clinicaltrialsapi.cancer.gov" in u for u in seen_urls)

    # Now with synthetic ONCOKB_API_KEY and NCI_TRIALS_API_KEY (and simulate secret-echoing error on OncoKB)
    syn_okb = "SYNTHETIC_CLI_ONCOKB_SECRET_112233"
    syn_nci = "SYNTHETIC_CLI_NCI_SECRET_445566"
    keyed_store = _make_store(
        tmp_path / "keys_set",
        vault_text=f"ONCOKB_API_KEY={syn_okb}\nNCI_TRIALS_API_KEY={syn_nci}\n",
    )

    def _fake_bio_get_keyed(self: BioApiClient, url: str, **kwargs: Any) -> BioApiResponse:
        if "www.oncokb.org" in url:
            raise BioApiError(f"HTTP 401 unauthorized token={syn_okb}")
        if "esummary.fcgi" in url:
            body = json.dumps({"result": {"uids": ["11287972"]}})
        else:
            body = json.dumps({"total": 1, "data": []})
        return BioApiResponse(url=url, status_code=200, text=body, from_cache=False)

    with patch.object(BioApiClient, "get", _fake_bio_get_keyed):
        res_keyed = _smoke_test_bio_keys(keyed_store)
    by_keyed = {r["key_name"]: r for r in res_keyed}
    assert by_keyed["NCI_TRIALS_API_KEY"]["status"] == "OK"
    assert by_keyed["ONCOKB_API_KEY"]["status"] == "ERROR"
    # Raw secrets MUST NEVER leak into any detail string!
    serialized = json.dumps(res_keyed)
    assert syn_okb not in serialized
    assert syn_nci not in serialized


# ---------------------------------------------------------------------------
# 4. Pipeline Stage 2B Optional Ensembl Liftover Fallback
# ---------------------------------------------------------------------------


def _make_base_ledger(case_id: str = "wave2-wiring-case") -> CaseLedger:
    ref_clin = SentenceRef(
        doc_id="clin_note_01",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Tumor profiling identified somatic BRAF V600E mutation and progressive solid tumor.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H1_SOC",
        lane="LANE1_SOC_AUDIT",
        title="Multidisciplinary review of BRAF V600E targeted options",
        summary="Tumor profiling identified somatic BRAF V600E mutation with FDA-approved targeted regimens.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.CLAUDE],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        caveat_number_one="Discuss biomarker-matched therapy and clinical trials with the oncology team.",
        sentence_refs=[ref_clin],
    )
    return CaseLedger(
        case_id=case_id,
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="What precision-oncology options and trials apply to BRAF V600E?",
        coverage_manifest=CoverageManifest(
            case_id=case_id,
            captured_at_utc=datetime(2026, 12, 29, 6, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50 to 59"),
        medications=[
            MedicationTimelineEntry(
                canonical_name="dasatinib",
                status="ACTIVE",
                dose_and_schedule="100 mg PO daily",
            ),
            MedicationTimelineEntry(
                canonical_name="fluorouracil",
                status="ACTIVE",
                dose_and_schedule="infusional regimen",
            ),
        ],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="PATH_01",
                category="PATHOLOGY",
                event_date=date(2026, 12, 1),
                summary="Metastatic melanoma with somatic BRAF V600E mutation.",
                sentence_refs=[ref_clin],
            )
        ],
        verified_variants=[
            VerifiedVariant(
                gene="BRAF",
                hgvs_c="c.1799T>A",
                hgvs_p="p.Val600Glu",
                grch38_coord="chr7:140753336:A>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                verdict="VERIFIED_ACTIONABLE",
            )
        ],
        actionable_hypotheses=[hyp],
    )


def test_pipeline_stage2b_ensembl_liftover_fallback_live_vs_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Out-of-cache GRCh37 locus (BRAF V600E chr7:140453136 A>T is NOT in the 10-locus offline cache)
    grch37_vcf = (
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh37\n"
        "##INFO=<ID=GENE,Number=1,Type=String,Description=\"Gene\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n"
        "##FORMAT=<ID=AF,Number=A,Type=Float,Description=\"VAF\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "7\t140453136\t.\tA\tT\t99\tPASS\tGENE=BRAF;HGVS_C=c.1799T>A;HGVS_P=p.Val600Glu\tGT:DP:AF\t0/1:240:0.42\n"
    )
    base_ledger = _make_base_ledger("stage2b-liftover").model_copy(update={"verified_variants": []})

    # 1. Offline (`live_bio_pull=False`): strictly fail-closed UNLIFTED_GRCh37, zero network
    ctx_off = _PipelineRuntimeContext(live_bio_pull=False)
    out_off = _run_default_stage2b_omics_forensics(
        base_ledger,
        {"vcf_text": grch37_vcf},
        ctx_off,
        run_dir=tmp_path / "run_off",
    )
    assert len(out_off.verified_variants) == 1
    assert out_off.verified_variants[0].grch38_coord == "UNLIFTED_GRCh37:7:140453136:A>T"
    assert out_off.verified_variants[0].ref_base_verified is False

    # 2. `live_bio_pull=True` under `NO_NETWORK=1` without injected fetcher: still zero network & fail-closed
    monkeypatch.setenv("NO_NETWORK", "1")
    ctx_no_net = _PipelineRuntimeContext(live_bio_pull=True)
    out_no_net = _run_default_stage2b_omics_forensics(
        base_ledger,
        {"vcf_text": grch37_vcf},
        ctx_no_net,
        run_dir=tmp_path / "run_no_net",
    )
    assert out_no_net.verified_variants[0].grch38_coord == "UNLIFTED_GRCh37:7:140453136:A>T"

    # 3. `live_bio_pull=True` with injected `LiveBioEvidenceFetcher` (MockTransport): lifts via Ensembl REST!
    req_log: list[dict[str, Any]] = []
    fetcher = LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "ens_cache",
        credential_store=_make_store(tmp_path / "ens_store"),
        transport=_build_unified_wave2_transport(request_log=req_log),
    )
    try:
        ctx_live = _PipelineRuntimeContext(live_bio_pull=True, live_fetcher=fetcher)
        out_live = _run_default_stage2b_omics_forensics(
            base_ledger,
            {"vcf_text": grch37_vcf},
            ctx_live,
            run_dir=tmp_path / "run_live",
        )
        assert len(out_live.verified_variants) == 1
        assert out_live.verified_variants[0].grch38_coord == "chr7:140753336:A>T"
        assert out_live.verified_variants[0].ref_base_verified is True
        assert ctx_live.live_bio_audit["liftover_ensembl_mapped"] == [
            {"source": "7:140453136:A>T", "target": "chr7:140753336:A>T", "ref_base_verified": True}
        ]
        assert any(r["host"] == "rest.ensembl.org" and "/map/human/GRCh37/" in r["path"] for r in req_log)
    finally:
        fetcher.close()


# ---------------------------------------------------------------------------
# 5. Pipeline Stage 3A/3B Precision-Oncology Grounding & OncoKB Preflight (e2)
# ---------------------------------------------------------------------------


def test_pipeline_stage3a_3b_precision_grounding_without_oncokb_and_fault_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    monkeypatch.delenv("ONCOKB_API_KEY", raising=False)

    req_log: list[dict[str, Any]] = []
    # Simulate cBioPortal upstream 503 failure to verify zero-crash fault isolation
    transport = _build_unified_wave2_transport(
        request_log=req_log,
        fail_hosts={"www.cbioportal.org"},
    )
    store = _make_store(tmp_path / "no_oncokb_store")

    with LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "stage3_no_okb_cache",
        credential_store=store,
        transport=transport,
    ) as fetcher:
        ledger = _make_base_ledger("stage3-no-oncokb")
        ctx = _PipelineRuntimeContext(
            live_bio_pull=True,
            live_fetcher=fetcher,
            primary_condition="Metastatic melanoma",
            clinical_docs=[
                (
                    "clin_note_01",
                    "Tumor profiling identified somatic BRAF V600E mutation and progressive solid tumor.",
                    "CLINICAL_RECORD",
                )
            ],
        )
        bundle: dict[str, Any] = {"pgx_genes": ["DPYD", "UGT1A1"]}

        ledger_3a = _run_default_stage3a_grounding(ledger, bundle, ctx, run_dir=tmp_path / "run_no_okb")
        ledger_3b = _run_default_stage3b_trials_and_bib(ledger_3a, bundle, ctx, run_dir=tmp_path / "run_no_okb")

        # OncoKB MUST be skipped cleanly when ONCOKB_API_KEY is unset
        assert ctx.live_bio_audit.get("oncokb_skipped_no_key") is True
        assert ledger_3b.oncokb_enabled is False
        assert ledger_3b.oncokb_terms_url is None
        assert not any(r["host"] == "www.oncokb.org" for r in req_log)

        # All other Wave 2 sources queried & indexed cleanly without crashing on cBioPortal 503
        invoked = set(ctx.live_bio_audit.get("sources_invoked") or [])
        for expected_src in ("dailymed", "cpic", "clinpgx", "ensembl_vep", "civic", "cbioportal", "nci_trials"):
            assert expected_src in invoked, f"Expected {expected_src} in sources_invoked={invoked}"
        assert "oncokb" not in invoked
        assert any(err.get("source") == "cbioportal" for err in ctx.live_bio_audit.get("errors") or [])

        # Ensembl VEP enriched VerifiedVariant.mane_transcript cleanly
        assert ledger_3b.verified_variants[0].mane_transcript == "NM_004333.6"

        # Indexed BIO_API_GROUNDED docs for Wave 2 sources
        doc_ids = set(ctx.sentence_index.export_source_sentences_map().keys())
        assert any(d.startswith("dailymed:") for d in doc_ids)
        assert any(d.startswith("cpic:") for d in doc_ids)
        assert any(d.startswith("clinpgx:") for d in doc_ids)
        assert any(d.startswith("ensembl_vep:") for d in doc_ids)
        assert any(d.startswith("civic:") for d in doc_ids)

        # Stage 3B merged NCI Trials card & synced its SentenceRefs into SentenceIndex
        assert any(tc.nct_id == "NCT05564377" for tc in ledger_3b.trial_cards)
        assert "nci_trials:NCT05564377" in doc_ids


def test_pipeline_stage3a_3b_oncokb_enabled_propagates_through_render_and_stage6a_e2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    syn_oncokb = "SYNTHETIC_PIPE_ONCOKB_TOKEN_889900"
    store = _make_store(
        tmp_path / "with_oncokb_store",
        vault_text=f"ONCOKB_API_KEY={syn_oncokb}\n",
    )
    register_loaded_credentials(store)

    req_log: list[dict[str, Any]] = []
    transport = _build_unified_wave2_transport(request_log=req_log)
    run_dir = tmp_path / "run_with_oncokb"

    with LiveBioEvidenceFetcher(
        cache_dir=tmp_path / "stage3_okb_cache",
        credential_store=store,
        transport=transport,
    ) as fetcher:
        ledger = _make_base_ledger("stage3-precision-melanoma")
        ctx = _PipelineRuntimeContext(
            live_bio_pull=True,
            live_fetcher=fetcher,
            primary_condition="Metastatic melanoma",
            clinical_docs=[
                (
                    "clin_note_01",
                    "Tumor profiling identified somatic BRAF V600E mutation and progressive solid tumor.",
                    "CLINICAL_RECORD",
                )
            ],
        )
        bundle: dict[str, Any] = {"pgx_genes": ["DPYD"]}

        ledger_3a = _run_default_stage3a_grounding(ledger, bundle, ctx, run_dir=run_dir)
        ledger_3b = _run_default_stage3b_trials_and_bib(ledger_3a, bundle, ctx, run_dir=run_dir)
        summary_path = _write_live_bio_grounding_summary(run_dir, ledger_3b, ctx)

        # Verify CaseLedger OncoKB fields & ProvenanceAttribution populated cleanly
        assert ledger_3b.oncokb_enabled is True
        assert ledger_3b.oncokb_terms_url == ONCOKB_TERMS_URL
        assert ledger_3b.oncokb_attribution_banner == ONCOKB_ATTRIBUTION_BANNER
        assert any(
            p.database_name == "MSKCC OncoKB" and ONCOKB_TERMS_URL in p.license_or_terms_url
            for p in ledger_3b.provenance_attributions
        )
        assert ctx.live_bio_audit.get("oncokb_enabled") is True
        assert "BRAF V600E" in (ctx.live_bio_audit.get("oncokb_variants_annotated") or [])

        # Verify indexed OncoKB sentence contains mandatory terms URL
        okb_docs = [
            d for d in ctx.sentence_index.export_source_sentences_map().keys() if d.startswith("oncokb:")
        ]
        assert okb_docs
        okb_recs = ctx.sentence_index.get_records(okb_docs[0])
        assert any(ONCOKB_TERMS_URL in r.text for r in okb_recs)

        # Render Channels A/B/C (MD + PDFs) and run Stage 6A Preflight Gate (verifying Check (e2)!)
        draft = render_draft_deliverables(ledger_3b, run_dir, figure_dpi=100)
        ch_a = draft.channel_texts["A"]
        ch_b = draft.channel_texts["B"]
        ch_c = draft.channel_texts["C"]
        assert ONCOKB_TERMS_URL in ch_b

        report = run_preflight_gate(
            ledger_3b,
            draft.channel_texts,
            pdf_paths=draft.pdf_paths,
            run_id="wave2_oncokb_e2e_run",
            source_sentences=ctx.sentence_index.export_source_sentences_map(),
        )
        assert report.oncokb_terms_compliant is True
        assert report.oncokb_terms_attributed is True
        assert report.quote_checks_passed is True
        assert report.zero_leak_secret_passed is True
        assert stage6a_passed(report) is True, f"Stage 6A failed: {report.hard_fails}"

        # Zero secret leaks in rendered deliverables, ledger JSON, or live grounding summary
        assert summary_path.is_file()
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary_data["oncokb_enabled"] is True
        for text_blob in (
            ch_a,
            ch_b,
            ch_c,
            ledger_3b.model_dump_json(),
            summary_path.read_text(encoding="utf-8"),
        ):
            assert syn_oncokb not in text_blob
            assert scan_text_for_leaks(text_blob, check_paths=False) == []
