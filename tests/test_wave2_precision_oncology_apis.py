"""Comprehensive 100% offline unit tests for Wave 2A precision-oncology API clients & Ensembl liftover.

Uses `httpx.MockTransport` exclusively (ZERO live network calls) and verifies:
  1. All 8 precision-oncology read-only clients:
     - `CivicClient` (GraphQL sensitivity + resistance + AMP/ASCO/CAP assertions, CC0-1.0, mutation blocked)
     - `CpicClient` (live `/pair`, `/allele`, `/guideline`, `/recommendation` + CPIC Level A offline fallback)
     - `ClinPgxClient` (clinical annotations, dosing guidelines, drug labels + graceful offline/empty fallback)
     - `EnsemblRestClient` (VEP `/hgvs`, `/region`, `/id` with MANE Select + SIFT/PolyPhen + `/map` liftover)
     - `CBioPortalClient` (multi-cohort prevalence, hotspot breakdown, variant match & co-mutation overlap)
     - `DailyMedClient` (SPL search + XML LOINC 34066-1 / 34070-3 / 34068-7 / 34073-7 parsing, size & DTD guards)
     - `NciTrialsClient` (ComboMATCH / MyeloMATCH / TAPUR per-site recruiting & quantitative `TrialEligibilityCard`)
     - `OncoKbClient` (clean `SKIPPED_NO_KEY` when unset, Bearer auth + levels 1-4 / R1-R2 + mandatory `terms_url`)
  2. Strict `NO_NETWORK=1` fail-closed guards on all 8 clients when no injectable `transport` is provided.
  3. Disk caching (`cache_dir`) with zero repeat transport hits and zero raw secrets on disk.
  4. Zero-leak secret scrubbing on OncoKB HTTP 401/error echoes, redirect blocking, and `repr()`.
  5. All 8 compact summarizers (`summarize_*_payload`) strictly respecting `max_bytes` budgets.
  6. `liftover_coordinate(..., assembly_mapper=...)` precedence (same build -> offline 10-locus cache ->
     live Ensembl genome-wide mapper -> fail-closed) and strict target coordinate validation.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from patient_harness.bio_apis.clinical_trials import PatientTrialContext
from patient_harness.bio_apis.precision_oncology import (
    CIVIC_GRAPHQL_URL,
    CIVIC_LICENSE,
    CPIC_BASE_URL,
    CPIC_LEVEL_A_FALLBACK_TABLE,
    ONCOKB_TERMS_URL,
    CBioPortalClient,
    CivicClient,
    ClinPgxClient,
    CpicClient,
    DailyMedClient,
    EnsemblRestClient,
    NciTrialsClient,
    OncoKbClient,
    lookup_cpic_fallback,
    make_ensembl_assembly_mapper,
    nci_trial_to_eligibility_card,
    parse_dailymed_spl_xml,
    summarize_cbioportal_payload,
    summarize_civic_payload,
    summarize_clinpgx_payload,
    summarize_cpic_payload,
    summarize_dailymed_payload,
    summarize_ensembl_vep_payload,
    summarize_nci_trials_payload,
    summarize_oncokb_payload,
    summarize_precision_oncology_payload,
)
from patient_harness.verifiers.preflight_gate import _DIRECTIVE_PATTERNS
from patient_harness.bio_apis.rate_limiter import (
    BioApiError,
    HostNotAllowedError,
    OfflineCacheMissError,
    TokenBucketRateLimiter,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import clear_runtime_secrets, scan_text_for_leaks
from patient_harness.ingest.genomics_archive_adapter import liftover_coordinate
from patient_harness.schemas.contracts import TrialEligibilityCard


def _empty_store(tmp_path: Path, environ: dict[str, str] | None = None) -> CredentialStore:
    return CredentialStore(
        project_env_path=tmp_path / "none.env",
        vault_path=tmp_path / "vault.env",
        home_env_path=tmp_path / "home.env",
        environ=environ if environ is not None else {},
    )


def _json_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# 1. CIViC GraphQL Client
# ---------------------------------------------------------------------------


def test_civic_client_sensitivity_resistance_assertions_cache_and_readonly_guard(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert str(req.url) == CIVIC_GRAPHQL_URL
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "data": {
                    "evidenceItems": {
                        "totalCount": 3,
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
                                "description": "BRAF V600E melanoma demonstrates sensitivity to dabrafenib plus trametinib.",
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
                                    "citation": "Robert et al., 2015, NEJM",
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
                                "source": {
                                    "id": 10,
                                    "citationId": "20619739",
                                    "sourceType": "PUBMED",
                                    "pmid": "20619739",
                                    "citation": "De Roock et al., 2010, Lancet Oncol",
                                },
                            },
                            {
                                "id": 103,
                                "name": "EID103",
                                "status": "ACCEPTED",
                                "evidenceType": "PREDICTIVE",
                                "evidenceDirection": "DOES_NOT_SUPPORT",
                                "significance": "SENSITIVITYRESPONSE",
                                "evidenceLevel": "B",
                                "evidenceRating": 4,
                                "description": "Single-agent vemurafenib lacks clinical response in BRAF V600E colorectal cancer.",
                                "molecularProfile": {"id": 12, "name": "BRAF V600E"},
                                "disease": {"id": 11, "name": "Colorectal Cancer", "doid": "9256"},
                                "therapies": [{"id": 4, "name": "Vemurafenib", "ncitId": "C74060"}],
                                "source": {"id": 11, "sourceType": "PUBMED", "pmid": "26282652"},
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

    transport = httpx.MockTransport(handler)
    with CivicClient(transport=transport, cache_dir=tmp_path / "cache") as client:
        res = client.fetch_variant_evidence("BRAF", variant="V600E", limit=10)
        assert res["source"] == "civic"
        assert res["license"] == CIVIC_LICENSE == "CC0-1.0"
        assert res["counts"] == {"total_evidence": 3, "sensitivity": 1, "resistance": 1, "assertions": 1}
        assert len(res["sensitivity_evidence"]) == 1
        assert res["sensitivity_evidence"][0]["evidence_level"] == "A"
        assert len(res["resistance_evidence"]) == 1
        assert res["resistance_evidence"][0]["disease"] == "Colorectal Cancer"
        # DOES_NOT_SUPPORT item must NOT be misclassified as positive sensitivity
        non_sup = [e for e in res["evidence_items"] if e["name"] == "EID103"][0]
        assert non_sup["response_class"] == "NON_SUPPORTING"
        assert res["assertions"][0]["amp_level"] == "TIER_I_LEVEL_A"
        assert res["pmids"] == ["20619739", "25399551", "26282652"]
        assert res["from_cache"] is False
        assert len(calls) == 1

        # Second identical call hits disk cache with 0 additional transport calls
        cached = client.fetch_variant_evidence("BRAF", variant="V600E", limit=10)
        assert cached["from_cache"] is True
        assert len(calls) == 1

        # GraphQL mutation MUST be rejected (strictly read-only)
        with pytest.raises(PermissionError, match="read-only GraphQL"):
            client._post_graphql(CIVIC_GRAPHQL_URL, "mutation { deleteEvidence(id: 1) { id } }")

        # Summarizer obeys budget and preserves license + sensitivity/resistance
        summary = summarize_civic_payload(res, max_bytes=1200)
        assert _json_len(summary) <= 1200
        assert summary["license"] == "CC0-1.0"
        assert len(summary["sensitivity_evidence"]) == 1
        assert len(summary["resistance_evidence"]) == 1


# ---------------------------------------------------------------------------
# 2. CPIC Client + Built-in CPIC Level A Offline Fallback Table
# ---------------------------------------------------------------------------


def test_cpic_client_live_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify all 9 required CPIC Level A genes exist in built-in fallback table & are non-directive
    required_genes = ("DPYD", "UGT1A1", "TPMT", "NUDT15", "CYP2C19", "CYP2D6", "CYP2B6", "SLCO1B1", "G6PD")
    for gene in required_genes:
        assert gene in CPIC_LEVEL_A_FALLBACK_TABLE
        fb = lookup_cpic_fallback(gene)
        assert fb["found"] is True
        assert fb["cpic_level"] == "A"
        assert len(fb["pairs"]) >= 1
        assert len(fb["key_alleles"]) >= 1
        for rule_name, pat in _DIRECTIVE_PATTERNS:
            assert pat.search(fb["clinical_summary"]) is None, f"Directive leak {rule_name} in {gene} fallback"

    # Drug-filtered fallback lookup
    fb_dpyd_5fu = lookup_cpic_fallback("DPYD", drug="fluorouracil")
    assert fb_dpyd_5fu["found"] is True
    assert [p["drug"] for p in fb_dpyd_5fu["pairs"]] == ["fluorouracil"]
    assert fb_dpyd_5fu["pmid"] == "29152729"

    # Mocked live CPIC API across /pair, /allele, /guideline, /recommendation
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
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
                        "implications": {"DPYD": "Complete DPD deficiency and high risk of severe toxicity"},
                        "drugrecommendation": "Avoid use of 5-fluorouracil or capecitabine; select alternative agent.",
                    }
                ],
            )
        return httpx.Response(404)

    with CpicClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "cpic_cache") as client:
        live = client.fetch_gene_drug_guidance("DPYD", drug="fluorouracil")
        assert live["status"] == "OK"
        assert live["fallback_used"] is False
        assert live["pairs"][0]["cpic_level"] == "A"
        assert live["alleles"][0]["clinical_function"] == "No function"
        assert live["guidelines"][0]["pmid"] == "29152729"
        assert "Avoid use" in live["recommendations"][0]["drug_recommendation"]

        summary = summarize_cpic_payload(live, max_bytes=1024)
        assert _json_len(summary) <= 1024
        assert summary["source"] == "cpic"
        assert summary["pairs"][0]["cpic_level"] == "A"

    # Graceful offline fallback when NO_NETWORK=1 and no transport
    monkeypatch.setenv("NO_NETWORK", "1")
    with CpicClient() as offline_client:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            offline_client.fetch_pairs("DPYD")
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            offline_client.fetch_gene_drug_guidance("DPYD", fallback_on_error=False)

        degraded = offline_client.fetch_gene_drug_guidance("DPYD", drug="capecitabine", fallback_on_error=True)
        assert degraded["status"] == "OFFLINE_FALLBACK"
        assert degraded["fallback_used"] is True
        assert degraded["pairs"][0]["drug"] == "capecitabine"
        assert "NO_NETWORK=1" in degraded["offline_reason"]
        summ_fb = summarize_cpic_payload(degraded, max_bytes=800)
        assert _json_len(summ_fb) <= 800
        assert summ_fb["fallback_used"] is True


# ---------------------------------------------------------------------------
# 3. ClinPGx Client (successor to api.pharmgkb.org)
# ---------------------------------------------------------------------------


def test_clinpgx_client_live_and_graceful_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "api.clinpgx.org"
        if req.url.path.endswith("/clinicalAnnotation"):
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "id": "CA1447954390",
                            "location": {
                                "displayName": "UGT1A1*28",
                                "genes": [{"symbol": "UGT1A1"}],
                            },
                            "relatedChemicals": [{"name": "irinotecan"}],
                            "levelOfEvidence": {"term": "1A"},
                            "score": 215.5,
                            "types": [{"term": "Toxicity"}],
                            "summary": "UGT1A1*28/*28 homozygotes have increased risk of severe neutropenia with irinotecan.",
                        }
                    ],
                },
            )
        if req.url.path.endswith("/guideline"):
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
        if req.url.path.endswith("/label"):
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
        return httpx.Response(404)

    with ClinPgxClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "clinpgx_cache") as client:
        res = client.fetch_gene_drug_evidence(gene="UGT1A1", drug="irinotecan")
        assert res["source"] == "clinpgx"
        assert res["status"] == "OK"
        assert "pharmgkb" in res["successor_notice"].lower()
        assert res["clinical_annotations"][0]["level_of_evidence"] == "1A"
        assert res["dosing_guidelines"][0]["source"] == "DPWG"
        assert res["drug_labels"][0]["testing_level"] == "Actionable PGx"
        assert res["fallback_used"] is False

        summ = summarize_clinpgx_payload(res, max_bytes=1024)
        assert _json_len(summ) <= 1024
        assert summ["clinical_annotations"][0]["level_of_evidence"] == "1A"

    # Empty live response triggers clean fallback metadata for known CPIC gene
    empty_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "success", "data": []}))
    with ClinPgxClient(transport=empty_transport) as empty_client:
        empty_res = empty_client.fetch_gene_drug_evidence(gene="TPMT", drug="mercaptopurine")
        assert empty_res["status"] == "EMPTY_WITH_FALLBACK"
        assert empty_res["fallback_used"] is True
        assert empty_res["fallback"]["gene"] == "TPMT"

    # Offline guard: strict raise when fallback_on_error=False, graceful metadata when True
    monkeypatch.setenv("NO_NETWORK", "1")
    with ClinPgxClient() as off_client:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            off_client.fetch_clinical_annotations(gene="UGT1A1")
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            off_client.fetch_gene_drug_evidence(gene="UGT1A1", fallback_on_error=False)
        off_fb = off_client.fetch_gene_drug_evidence(gene="UGT1A1", drug="irinotecan", fallback_on_error=True)
        assert off_fb["status"] == "OFFLINE_FALLBACK"
        assert off_fb["fallback_used"] is True
        assert off_fb["fallback"]["cpic_level"] == "A"


# ---------------------------------------------------------------------------
# 4. Ensembl REST Client (VEP + MANE Select + Genome-Wide Assembly Liftover)
# ---------------------------------------------------------------------------


def test_ensembl_vep_hgvs_region_id_and_assembly_liftover(tmp_path: Path) -> None:
    seen_paths: list[str] = []

    vep_braf_payload = [
        {
            "input": "NM_004333.6:c.1799T>A",
            "assembly_name": "GRCh38",
            "seq_region_name": "7",
            "start": 140753336,
            "end": 140753336,
            "strand": 1,
            "allele_string": "A/T",
            "most_severe_consequence": "missense_variant",
            "colocated_variants": [{"id": "rs113488022", "allele_string": "A/T", "clin_sig": ["pathogenic"]}],
            "transcript_consequences": [
                {
                    "transcript_id": "ENST00000496384",
                    "gene_symbol": "BRAF",
                    "gene_id": "ENSG00000157764",
                    "biotype": "protein_coding",
                    "canonical": 0,
                    "consequence_terms": ["missense_variant"],
                    "impact": "MODERATE",
                },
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
                },
            ],
        }
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path.startswith("/vep/human/"):
            return httpx.Response(200, json=vep_braf_payload)
        if req.url.path == "/map/human/GRCh37/7:140453136..140453136:1/GRCh38":
            return httpx.Response(
                200,
                json={
                    "mappings": [
                        {
                            "original": {"seq_region_name": "7", "start": 140453136, "end": 140453136, "strand": 1},
                            "mapped": {
                                "coord_system": "chromosome",
                                "seq_region_name": "7",
                                "start": 140753336,
                                "end": 140753336,
                                "strand": 1,
                                "assembly": "GRCh38",
                            },
                        }
                    ]
                },
            )
        if req.url.path == "/map/human/GRCh37/12:25398285..25398285:1/GRCh38":
            return httpx.Response(
                200,
                json={
                    "mappings": [
                        {
                            "mapped": {
                                "coord_system": "chromosome",
                                "seq_region_name": "12",
                                "start": 25245351,
                                "end": 25245351,
                                "strand": -1,
                                "assembly": "GRCh38",
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"mappings": []})

    with EnsemblRestClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "ens_cache") as client:
        # 1. VEP HGVS mode (MANE Select prioritized over non-MANE transcript)
        vep_hgvs = client.fetch_vep_consequence("NM_004333.6:c.1799T>A")
        assert vep_hgvs["query_mode"] == "hgvs"
        assert vep_hgvs["gene_symbol"] == "BRAF"
        assert vep_hgvs["mane_select"] == "NM_004333.6"
        assert vep_hgvs["canonical_consequence"] == "missense_variant"
        assert vep_hgvs["impact"] == "MODERATE"
        assert vep_hgvs["hgvsc"] == "ENST00000646891.2:c.1799T>A"
        assert vep_hgvs["hgvsp"] == "ENSP00000493543.1:p.Val600Glu"
        assert vep_hgvs["sift_prediction"] == "deleterious"
        assert vep_hgvs["polyphen_prediction"] == "probably_damaging"

        # 2. VEP region mode (VCF-style coord auto-converted) & ID mode (rsID)
        vep_reg = client.fetch_vep_consequence("chr7:140753336:A>T")
        assert vep_reg["query_mode"] == "region"
        assert any("/vep/human/region/7:140753336-140753336:1/T" in p for p in seen_paths)

        vep_id = client.fetch_vep_consequence("rs113488022")
        assert vep_id["query_mode"] == "id"
        assert "/vep/human/id/rs113488022" in seen_paths

        # 3. Assembly coordinate map (BRAF V600E GRCh37 -> GRCh38, NOT in 10-locus offline cache!)
        mapped = client.map_assembly_coordinate("7", 140453136, from_build="GRCh37", to_build="GRCh38")
        assert mapped["mapped"] is True
        assert mapped["target_chrom"] == "chr7"
        assert mapped["target_pos"] == 140753336
        assert mapped["strand"] == "+"
        assert mapped["coord_tuple"] == ("chr7", 140753336, "+")

        # 4. Wire into `liftover_coordinate(..., assembly_mapper=make_ensembl_assembly_mapper(client))`
        mapper = make_ensembl_assembly_mapper(client)
        lifted_braf = liftover_coordinate(
            "7",
            140453136,
            "A",
            "T",
            source_build="GRCh37",
            target_build="GRCh38",
            assembly_mapper=mapper,
            reference_windows={"chr7": (140753334, "CCATTGG")},  # pos 140753336 == 'A'
        )
        assert lifted_braf.target_coord == "chr7:140753336:A>T"
        assert lifted_braf.ref_base_verified is True

        # Minus-strand mapping through Ensembl mapper reverses REF/ALT cleanly
        lifted_minus = liftover_coordinate(
            "12",
            25398285,
            "C",
            "A",
            source_build="GRCh37",
            target_build="GRCh38",
            assembly_mapper=mapper,
            reference_windows={"chr12": (25245349, "AAGTT")},  # pos 25245351 == 'G' (revcomp of 'C')
        )
        assert lifted_minus.target_coord == "chr12:25245351:G>T"
        assert lifted_minus.ref_base_verified is True

        # Summarizers (VEP & assembly map) obey budget
        summ_vep = summarize_ensembl_vep_payload(vep_hgvs, max_bytes=900)
        assert _json_len(summ_vep) <= 900
        assert summ_vep["mane_select"] == "NM_004333.6"
        summ_map = summarize_ensembl_vep_payload(mapped, max_bytes=500)
        assert _json_len(summ_map) <= 500
        assert summ_map["target_pos"] == 140753336


def test_liftover_coordinate_precedence_and_validation() -> None:
    """Verify exact precedence: (1) target build -> (2) 10-locus offline cache -> (3) mapper -> (4) fail-closed."""
    # (1) Already target build returns immediately without calling mapper
    called = []
    same = liftover_coordinate(
        "chr7",
        140753336,
        "A",
        "T",
        source_build="GRCh38",
        target_build="GRCh38",
        assembly_mapper=lambda *args: called.append(args),
    )
    assert same.target_coord == "chr7:140753336:A>T"
    assert called == []

    # (2) Known 10-locus offline cache (IDH1 R132C) resolves WITHOUT calling live assembly_mapper!
    idh1 = liftover_coordinate(
        "2",
        209113113,
        "G",
        "A",
        source_build="GRCh37",
        target_build="GRCh38",
        assembly_mapper=lambda *args: called.append(args) or ("chr2", 999, "+"),
    )
    assert idh1.target_coord == "chr2:208248389:G>A"
    assert called == []

    # (3) Unknown locus uses assembly_mapper (supports dict return & 2-tuple & 3-tuple)
    dict_mapped = liftover_coordinate(
        "3",
        178952085,
        "A",
        "G",
        source_build="GRCh37",
        target_build="GRCh38",
        assembly_mapper=lambda c, p, sb, tb: {"target_chrom": "chr3", "target_pos": 179234297, "strand": "+"},
    )
    assert dict_mapped.target_coord == "chr3:179234297:A>G"

    # (4) Invalid mapper outputs fail closed with ValueError
    for bad_result in (
        None,
        {"mapped": False},
        ("", 100, "+"),
        ("chr7", -10, "+"),
        ("chr7", True, "+"),
        ("chr7", 999_999_999, "+"),  # exceeds GRCh38 chr7 length 159,345,973
        ("chr7", 1000, "sideways"),
    ):
        with pytest.raises(ValueError):
            liftover_coordinate(
                "7",
                140453136,
                "A",
                "T",
                source_build="GRCh37",
                target_build="GRCh38",
                assembly_mapper=lambda *_a, _res=bad_result: _res,
            )

    # (4b) No mapper + unknown locus preserves existing fail-closed ValueError
    with pytest.raises(ValueError, match="No local liftover interval"):
        liftover_coordinate("7", 140453136, "A", "T", source_build="GRCh37", target_build="GRCh38")


# ---------------------------------------------------------------------------
# 5. cBioPortal REST Client
# ---------------------------------------------------------------------------


def test_cbioportal_client_prevalence_variant_and_comutations(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/api/genes/KRAS":
            return httpx.Response(200, json={"entrezGeneId": 3845, "hugoGeneSymbol": "KRAS", "type": "protein-coding"})
        if path == "/api/genes/TP53":
            return httpx.Response(200, json={"entrezGeneId": 7157, "hugoGeneSymbol": "TP53", "type": "protein-coding"})
        if path == "/api/studies/msk_impact_2017/molecular-profiles":
            return httpx.Response(
                200,
                json=[{"molecularProfileId": "msk_impact_2017_mutations", "molecularAlterationType": "MUTATION_EXTENDED"}],
            )
        if path == "/api/studies/msk_impact_2017/sample-lists":
            return httpx.Response(
                200,
                json=[
                    {
                        "sampleListId": "msk_impact_2017_sequenced",
                        "category": "all_cases_with_mutation_data",
                        "sampleCount": 100,
                    }
                ],
            )
        if path == "/api/molecular-profiles/msk_impact_2017_mutations/mutations":
            eid = req.url.params.get("entrezGeneId")
            if eid == "3845":
                return httpx.Response(
                    200,
                    json=[
                        {"sampleId": "S1", "proteinChange": "G12C", "mutationType": "Missense_Mutation"},
                        {"sampleId": "S2", "proteinChange": "G12C", "mutationType": "Missense_Mutation"},
                        {"sampleId": "S3", "proteinChange": "G12D", "mutationType": "Missense_Mutation"},
                        {"sampleId": "S4", "proteinChange": "G12V", "mutationType": "Missense_Mutation"},
                    ],
                )
            if eid == "7157":
                return httpx.Response(
                    200,
                    json=[
                        {"sampleId": "S1", "proteinChange": "R175H", "mutationType": "Missense_Mutation"},
                        {"sampleId": "S3", "proteinChange": "R248W", "mutationType": "Missense_Mutation"},
                        {"sampleId": "S9", "proteinChange": "R273H", "mutationType": "Missense_Mutation"},
                    ],
                )
        return httpx.Response(404)

    with CBioPortalClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "cbio_cache") as client:
        res = client.fetch_gene_prevalence(
            "KRAS",
            study_ids=["msk_impact_2017"],
            variant="p.G12C",
            co_mutation_genes=["TP53"],
        )
        assert res["source"] == "cbioportal"
        assert res["gene"] == "KRAS"
        assert res["entrez_gene_id"] == 3845
        cohort = res["cohorts"][0]
        assert cohort["total_samples"] == 100
        assert cohort["mutated_samples"] == 4
        assert cohort["prevalence_pct"] == pytest.approx(4.0)
        assert cohort["variant_matched_samples"] == 2
        assert cohort["variant_prevalence_pct"] == pytest.approx(2.0)
        assert cohort["top_protein_changes"][0] == {"protein_change": "G12C", "count": 2}
        # S1 & S3 overlap with TP53 -> 2 / 4 KRAS mutants = 50%
        assert cohort["co_mutations"] == [
            {
                "gene": "TP53",
                "co_mutated_samples": 2,
                "partner_mutated_samples": 3,
                "co_mutation_pct_of_index": 50.0,
            }
        ]
        summ = summarize_cbioportal_payload(res, max_bytes=1024)
        assert _json_len(summ) <= 1024
        assert summ["aggregate"]["pooled_prevalence_pct"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 6. NLM DailyMed SPL v2 Client & Safe XML LOINC Section Parser
# ---------------------------------------------------------------------------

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
          <text><paragraph>Severe thrombocytopenia, neutropenia, and anemia may occur.</paragraph></text>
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
          <component>
            <section>
              <code code="42229-5"/>
              <title>2.2 Dosage Modifications</title>
              <text><paragraph>Hold for ANC below 500/uL; separate antacids by at least 2 hours before or after dasatinib.</paragraph></text>
            </section>
          </component>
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


def test_dailymed_client_spl_loinc_extraction_and_xml_safety_caps(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/spls.json"):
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
        if req.url.path.endswith("/11111111-2222-3333-4444-555555555555.xml"):
            return httpx.Response(200, text=_SAMPLE_SPL_XML, headers={"Content-Type": "application/xml"})
        return httpx.Response(404)

    with DailyMedClient(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "dm_cache") as client:
        label = client.fetch_drug_label("dasatinib")
        assert label["source"] == "dailymed"
        assert label["status"] == "OK"
        assert label["setid"] == "11111111-2222-3333-4444-555555555555"
        assert set(label["loinc_sections"].keys()) >= {"34066-1", "34070-3", "34068-7", "34073-7"}
        assert "MYELOSUPPRESSION" in label["boxed_warning"]
        assert "hypersensitivity" in label["contraindications"]
        assert "100 mg orally" in label["dosage_and_administration"]
        assert "2.2 Dosage Modifications" in label["dosage_and_administration"]
        assert "proton pump inhibitors" in label["drug_interactions"]
        assert label["ddi_separation"]["has_gastric_ph_interaction"] is True
        assert "CYP2C8" in label["ddi_separation"]["in_vitro_enzymes_flagged"]

        # Summarizer obeys tight budget while preserving all 4 LOINC safety keys
        summ = summarize_dailymed_payload(label, max_bytes=900)
        assert _json_len(summ) <= 900
        for k in ("boxed_warning", "contraindications", "dosage_and_administration", "drug_interactions"):
            assert k in summ

        # Path traversal in setid rejected
        with pytest.raises(ValueError, match="Invalid DailyMed SPL setid"):
            client.fetch_spl_xml("../../etc/passwd")

    # XML DTD / XXE safety rejection
    xxe_xml = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><document>&xxe;</document>'
    with pytest.raises(BioApiError, match="DOCTYPE/ENTITY"):
        parse_dailymed_spl_xml(xxe_xml)

    # Size cap enforcement
    with pytest.raises(BioApiError, match="exceeds safety cap"):
        parse_dailymed_spl_xml("<document>" + ("A" * 2048) + "</document>", max_xml_bytes=512)


# ---------------------------------------------------------------------------
# 7. NCI Clinical Trials Search API v2 -> TrialEligibilityCard Normalization
# ---------------------------------------------------------------------------


def test_nci_trials_client_normalizes_sites_quantitative_eligibility_and_access_cues(
    tmp_path: Path,
) -> None:
    combomatch_trial = {
        "nct_id": "NCT05564377",
        "nci_id": "NCI-2022-07741",
        "protocol_id": "EAY191",
        "brief_title": "ComboMATCH Screening Trial for Biomarker-Matched Solid Tumors",
        "acronym": "ComboMATCH",
        "current_trial_status": "Active",
        "phase": {"phase": "II"},
        "lead_org": "ECOG-ACRIN Cancer Research Group",
        "biomarkers": [{"name": "KRAS G12C", "assay_purpose": "Eligibility Criterion"}],
        "arms": [
            {
                "arm_name": "Arm A: Targeted Combination",
                "interventions": [
                    {"intervention_name": "Sotorasib", "intervention_type": "Drug"},
                    {"intervention_name": "Panitumumab", "intervention_type": "Biological"},
                ],
            }
        ],
        "eligibility": {
            "structured": {"gender": "BOTH", "min_age_number": 18, "min_age_unit": "Years"},
            "unstructured": [
                {"description": "ECOG performance status 0-1.", "inclusion_indicator": True},
                {"description": "Absolute neutrophil count (ANC) >= 1.5 x 10^9/L.", "inclusion_indicator": True},
                {"description": "Platelets >= 100,000/uL.", "inclusion_indicator": True},
                {"description": "Total bilirubin <= 1.5 x ULN.", "inclusion_indicator": True},
                {"description": "Active or untreated CNS metastases.", "inclusion_indicator": False},
            ],
        },
        "sites": [
            {
                "org_name": "Dana-Farber Cancer Institute",
                "org_city": "Boston",
                "org_state_or_province": "MA",
                "org_country": "United States",
                "recruitment_status": "ACTIVE",
            },
            {
                "org_name": "MD Anderson Cancer Center",
                "org_city": "Houston",
                "org_state_or_province": "TX",
                "org_country": "United States",
                "recruitment_status": "CLOSED_TO_ACCRUAL",
            },
            {
                "org_name": "Princess Margaret Cancer Centre",
                "org_city": "Toronto",
                "org_state_or_province": "ON",
                "org_country": "Canada",
                "recruitment_status": "ACTIVE",
            },
        ],
    }

    ex_us_only_trial = {
        "nct_id": "NCT05999001",
        "nci_id": "NCI-2024-00099",
        "brief_title": "MyeloMATCH Cooperative Study With US Sites Temporarily Closed",
        "current_trial_status": "Active",
        "lead_org": "SWOG",
        "arms": [{"interventions": [{"intervention_name": "Targeted Agent Y", "intervention_type": "Drug"}]}],
        "eligibility": {
            "structured": {"gender": "BOTH", "min_age": "18 Years"},
            "unstructured": [{"description": "Adult patients with KRAS G12C solid tumor.", "inclusion_indicator": True}],
        },
        "sites": [
            {
                "org_name": "Fred Hutch",
                "org_city": "Seattle",
                "org_state_or_province": "WA",
                "org_country": "United States",
                "recruitment_status": "TEMPORARILY_CLOSED_TO_ACCRUAL",
            },
            {
                "org_name": "Toronto General",
                "org_city": "Toronto",
                "org_state_or_province": "ON",
                "org_country": "Canada",
                "recruitment_status": "ACTIVE",
            },
        ],
    }

    seen_headers: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append({k.lower(): v for k, v in req.headers.items()})
        if req.url.path.endswith("/NCT05564377"):
            return httpx.Response(200, json=combomatch_trial)
        return httpx.Response(200, json={"total": 2, "data": [combomatch_trial, ex_us_only_trial]})

    # 1. Passing patient profile -> ComboMATCH ELIGIBLE_DISCUSSION, Ex-US trial LIKELY_INELIGIBLE (0 US recruiting)
    pass_ctx = PatientTrialContext(
        diagnosis="metastatic colorectal cancer",
        disease_status="PROGRESSIVE",
        age_years=58,
        sex="FEMALE",
        anc_per_ul=2200.0,
        platelets_per_ul=160_000.0,
        total_bilirubin_uln_ratio=0.8,
        ecog_ps=1,
        has_active_cns_mets=False,
        actionable_biomarkers=["KRAS G12C"],
    )
    with NciTrialsClient(
        api_key="",
        credential_store=_empty_store(tmp_path),
        transport=httpx.MockTransport(handler),
        cache_dir=tmp_path / "nci_cache",
    ) as client:
        res = client.search_trials(biomarker="KRAS G12C", patient_context=pass_ctx, verified_date=date(2026, 12, 29))
        assert res["source"] == "nci_trials"
        assert res["count"] == 2
        assert "x-api-key" not in seen_headers[0]  # Works cleanly unauthenticated!

        cards = [TrialEligibilityCard.model_validate(c) for c in res["trial_cards"]]
        cm_card, ex_card = cards[0], cards[1]

        assert cm_card.nct_id == "NCT05564377"
        assert cm_card.overall_status == "RECRUITING"
        assert cm_card.us_sites_count == 2
        assert cm_card.us_recruiting_sites_count == 1
        assert cm_card.total_recruiting_sites_count == 2
        assert cm_card.global_recruiting_zero_us_sites is False
        assert cm_card.verdict == "ELIGIBLE_DISCUSSION"
        assert cm_card.sentence_refs[0].doc_id == "nci_trials:NCT05564377"
        assert "ComboMATCH" in cm_card.inclusion_gates["nci_metadata"]["cooperative_group_tags"]
        assert "MA" in cm_card.inclusion_gates["nci_metadata"]["us_recruiting_states"]
        by_crit = {c["criterion"]: c["status"] for c in cm_card.quantitative_eligibility_checks}
        assert by_crit["anc_per_ul"] == "PASS"
        assert by_crit["platelets_per_ul"] == "PASS"
        assert by_crit["ecog_ps"] == "PASS"

        assert ex_card.us_sites_count == 1
        assert ex_card.us_recruiting_sites_count == 0
        assert ex_card.total_recruiting_sites_count == 1
        assert ex_card.global_recruiting_zero_us_sites is True
        assert ex_card.verdict == "LIKELY_INELIGIBLE"
        assert any("ZERO_US_RECRUITING_SITES" in c for c in ex_card.exclusion_conflicts_with_patient)

        # Summarizer obeys budget
        summ = summarize_nci_trials_payload(res, max_bytes=1400)
        assert _json_len(summ) <= 1400
        assert summ["trial_cards"][0]["us_recruiting_sites_count"] == 1
        assert summ["trial_cards"][1]["global_recruiting_zero_us_sites"] is True

    # 2. Failing quantitative lab profile (ANC 900 + active CNS mets) -> LIKELY_INELIGIBLE + non_trial_access_cues!
    fail_ctx = PatientTrialContext(
        diagnosis="metastatic NSCLC",
        disease_status="PROGRESSIVE",
        anc_per_ul=900.0,
        ecog_ps=2,
        has_active_cns_mets=True,
        actionable_biomarkers=["KRAS G12C"],
    )
    fail_card = nci_trial_to_eligibility_card(combomatch_trial, fail_ctx, verified_date=date(2026, 12, 29))
    assert fail_card.verdict == "LIKELY_INELIGIBLE"
    fail_by_crit = {c["criterion"]: c["status"] for c in fail_card.quantitative_eligibility_checks}
    assert fail_by_crit["anc_per_ul"] == "FAIL"
    assert fail_by_crit["ecog_ps"] == "FAIL"
    assert fail_by_crit["active_cns_mets"] == "FAIL"
    assert len(fail_card.non_trial_access_cues) == 2
    assert any("21 CFR 312.310" in cue for cue in fail_card.non_trial_access_cues)

    # 3. Single-trial fetch & optional NCI_TRIALS_API_KEY header injection + error scrubbing
    syn_nci_key = "nci_syn_" + "SecretKey445566"
    seen_nci_key_hdrs: list[str] = []

    def auth_nci_handler(req: httpx.Request) -> httpx.Response:
        seen_nci_key_hdrs.append(req.headers.get("x-api-key", ""))
        if req.url.path.endswith("/NCT05564377"):
            return httpx.Response(200, json=combomatch_trial)
        return httpx.Response(401, text=f"Invalid key {syn_nci_key}")

    try:
        with NciTrialsClient(
            credential_store=_empty_store(tmp_path, environ={"NCI_TRIALS_API_KEY": syn_nci_key}),
            transport=httpx.MockTransport(auth_nci_handler),
        ) as auth_nci:
            assert syn_nci_key not in repr(auth_nci)
            single_card = auth_nci.fetch_trial_card("NCT05564377", patient_context=pass_ctx)
            assert single_card.nct_id == "NCT05564377"
            assert seen_nci_key_hdrs[0] == syn_nci_key

            with pytest.raises(BioApiError) as nci_err:
                auth_nci.search_trials(query="ComboMATCH")
            assert syn_nci_key not in str(nci_err.value)
            assert scan_text_for_leaks(str(nci_err.value), check_paths=False) == []
    finally:
        clear_runtime_secrets()


# ---------------------------------------------------------------------------
# 8. MSKCC OncoKB Client (Clean Skip, Bearer Auth, Secret Scrubbing, Terms)
# ---------------------------------------------------------------------------


def test_oncokb_client_clean_skip_when_unset_and_enabled_attribution_and_secret_scrubbing(
    tmp_path: Path,
) -> None:
    clear_runtime_secrets()
    transport_hits = 0

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        nonlocal transport_hits
        transport_hits += 1
        return httpx.Response(500, text="should never be called")

    # 1. Key UNSET -> clean SKIPPED_NO_KEY with ZERO network calls across all 3 methods
    empty_store = _empty_store(tmp_path)
    with OncoKbClient(credential_store=empty_store, transport=httpx.MockTransport(fail_if_called)) as off_kb:
        assert off_kb.is_enabled is False
        skip_mut = off_kb.annotate_mutation("BRAF", "V600E", tumor_type="Melanoma")
        skip_cna = off_kb.annotate_copy_number("ERBB2", "AMPLIFICATION", tumor_type="Breast")
        skip_sv = off_kb.annotate_structural_variant("EML4", "ALK", tumor_type="NSCLC")
        for res in (skip_mut, skip_cna, skip_sv):
            assert res["status"] == "SKIPPED_NO_KEY"
            assert res["enabled"] is False
            assert res["terms_url"] == ONCOKB_TERMS_URL == "https://www.oncokb.org/terms"
            assert res["non_commercial_only"] is True
            assert ONCOKB_TERMS_URL in res["attribution"]
        assert transport_hits == 0

    # 2. Key SET -> Bearer auth, Levels 1-4 & R1/R2 parsing, mandatory terms attribution, zero secret in cache
    syn_key = "oncokb_syn_" + "UltraSecretToken987654"
    seen_auth: list[str] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("Authorization", ""))
        assert req.url.host == "www.oncokb.org"
        return httpx.Response(
            200,
            headers={"Authorization": f"Bearer {syn_key}", "Content-Type": "application/json"},
            json={
                "geneExist": True,
                "variantExist": True,
                "oncogenic": "Oncogenic",
                "highestSensitiveLevel": "LEVEL_1",
                "highestResistanceLevel": "LEVEL_R1",
                "dataVersion": "v4.20",
                "lastUpdate": "2026-01-15",
                "mutationEffect": {
                    "knownEffect": "Gain-of-function",
                    "description": "Activating EGFR exon 19/21 kinase mutation.",
                    "citations": {"pmids": ["29151359"]},
                },
                "treatments": [
                    {
                        "level": "LEVEL_1",
                        "fdaLevel": "LEVEL_Fda2",
                        "drugs": [{"drugName": "Osimertinib"}],
                        "levelAssociatedCancerType": {"name": "Non-Small Cell Lung Cancer", "code": "NSCLC"},
                        "description": "FDA-approved first-line therapy for EGFR-mutant NSCLC.",
                        "pmids": ["29151359"],
                    },
                    {
                        "level": "LEVEL_R1",
                        "drugs": [{"drugName": "Erlotinib"}, {"drugName": "Gefitinib"}],
                        "levelAssociatedCancerType": {"name": "Non-Small Cell Lung Cancer", "code": "NSCLC"},
                        "description": "T790M confers resistance to first-generation EGFR TKIs.",
                        "pmids": ["15737014"],
                    },
                ],
            },
        )

    cache_dir = tmp_path / "oncokb_cache"
    store_with_key = _empty_store(tmp_path, environ={"ONCOKB_API_KEY": syn_key})
    try:
        with OncoKbClient(
            credential_store=store_with_key,
            transport=httpx.MockTransport(ok_handler),
            cache_dir=cache_dir,
        ) as kb:
            assert kb.is_enabled is True
            assert syn_key not in repr(kb)

            res = kb.annotate_mutation("EGFR", "T790M", tumor_type="NSCLC")
            assert seen_auth == [f"Bearer {syn_key}"]
            assert res["status"] == "OK"
            assert res["enabled"] is True
            assert res["oncogenic"] == "Oncogenic"
            assert res["highest_sensitive_level"] == "LEVEL_1"
            assert res["highest_resistance_level"] == "LEVEL_R1"
            assert "1" in res["therapeutic_levels"]
            assert "R1" in res["resistance_levels"]
            assert len(res["sensitivity_treatments"]) == 1
            assert len(res["resistance_treatments"]) == 1
            assert res["pmids"] == ["15737014", "29151359"]
            assert res["terms_url"] == "https://www.oncokb.org/terms"
            assert res["non_commercial_only"] is True
            assert "https://www.oncokb.org/terms" in res["attribution"]
            assert res["provenance_attribution"]["license_or_terms_url"] == "https://www.oncokb.org/terms"

            # Zero raw key anywhere in cached disk files!
            cache_files = list(cache_dir.glob("*.json"))
            assert len(cache_files) == 1
            disk_text = cache_files[0].read_text(encoding="utf-8")
            assert syn_key not in disk_text
            assert scan_text_for_leaks(disk_text, check_paths=False) == []

            # Summarizer preserves terms_url & non_commercial_only even at ultra-tight 256-byte budget!
            for budget in (1200, 256):
                summ = summarize_oncokb_payload(res, max_bytes=budget)
                assert _json_len(summ) <= budget
                assert summ["terms_url"] == "https://www.oncokb.org/terms"
                assert summ["non_commercial_only"] is True

            # Enabled CNA & SV endpoints also return mandatory attribution & Bearer auth
            cna_res = kb.annotate_copy_number("ERBB2", "AMPLIFICATION", tumor_type="Breast")
            sv_res = kb.annotate_structural_variant("EML4", "ALK", tumor_type="NSCLC")
            assert cna_res["status"] == "OK" and cna_res["query_type"] == "copy_number"
            assert sv_res["status"] == "OK" and sv_res["query_type"] == "structural_variant"
            assert cna_res["terms_url"] == ONCOKB_TERMS_URL
            assert sv_res["terms_url"] == ONCOKB_TERMS_URL

        # 3. HTTP 401 echoing raw API key + Bearer header MUST be completely scrubbed from exception!
        def echo_401_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                text=f"Unauthorized: rejected Bearer {syn_key} (raw token={syn_key})",
            )

        with OncoKbClient(api_key=syn_key, transport=httpx.MockTransport(echo_401_handler)) as bad_kb:
            with pytest.raises(BioApiError) as exc_info:
                bad_kb.annotate_mutation("BRAF", "V600E")
            err_msg = str(exc_info.value)
            assert "401" in err_msg
            assert syn_key not in err_msg
            assert scan_text_for_leaks(err_msg, check_paths=False) == []

        # 4. Redirect MUST be blocked (follow_redirects=False — never forward Bearer token!)
        redir_transport = httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"Location": "https://evil.example.org/steal"})
        )
        with OncoKbClient(api_key=syn_key, transport=redir_transport) as redir_kb:
            with pytest.raises(BioApiError, match="Redirect blocked"):
                redir_kb.annotate_mutation("BRAF", "V600E")
    finally:
        clear_runtime_secrets()


# ---------------------------------------------------------------------------
# 9. Universal NO_NETWORK=1 Fail-Closed Guard, Host Allowlist & Rate Limiter
# ---------------------------------------------------------------------------


def test_all_clients_enforce_no_network_guard_host_allowlist_and_rate_limiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")

    with CivicClient() as civic:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            civic.fetch_variant_evidence("BRAF", "V600E")
        with pytest.raises(HostNotAllowedError):
            civic._request("GET", "https://evil.example.org/api")

    with CpicClient() as cpic:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            cpic.fetch_pairs("DPYD")
        with pytest.raises(PermissionError, match="strictly read-only"):
            cpic._request("POST", f"{CPIC_BASE_URL}/pair", json_body={"query": "{ test }"})

    with ClinPgxClient() as cpgx:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            cpgx.fetch_clinical_annotations(gene="DPYD")

    with EnsemblRestClient() as ens:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            ens.fetch_vep_consequence("rs113488022")
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            ens.map_assembly_coordinate("7", 140453136)

    with CBioPortalClient() as cbio:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            cbio.fetch_gene_prevalence("BRAF")

    with DailyMedClient() as dm:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            dm.search_spls("dasatinib")

    with NciTrialsClient(api_key="", credential_store=_empty_store(tmp_path)) as nci:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            nci.search_trials(biomarker="KRAS G12C")

    with OncoKbClient(api_key="oncokb_offline_test_key_12345") as kb:
        with pytest.raises(OfflineCacheMissError, match="NO_NETWORK=1"):
            kb.annotate_mutation("BRAF", "V600E")

    # Deterministic rate limiter enforcement check via injectable clock + sleeper
    now = [100.0]
    waits: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        waits.append(dt)
        now[0] += dt

    limiter = TokenBucketRateLimiter(
        host_rates={"rest.ensembl.org": 2.0},
        burst_capacity=1.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    ens_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"mappings": []}))
    with EnsemblRestClient(transport=ens_transport, rate_limiter=limiter) as ens_rl:
        ens_rl.map_assembly_coordinate("7", 100, use_cache=False)
        ens_rl.map_assembly_coordinate("7", 200, use_cache=False)
    assert len(waits) == 1
    assert waits[0] == pytest.approx(0.5)

    # Generic dispatcher routes every Wave 2A source cleanly within budget
    for src in ("civic", "cpic", "clinpgx", "ensembl_vep", "cbioportal", "dailymed", "nci_trials", "oncokb"):
        comp = summarize_precision_oncology_payload({"source": src, "gene": "BRAF"}, max_bytes=300)
        assert comp["source"] == src
        assert _json_len(comp) <= 300
