"""Comprehensive offline clinical & pharmacological audit test suite for Stage 3B and Stage 5A (`trials-pharm`)."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import re
from typing import Any

import pytest

from patient_harness.bio_apis.clinical_trials import (
    PatientTrialContext,
    attach_non_trial_access_cues_to_cards,
    build_non_trial_access_cues,
    build_trial_eligibility_card,
    classify_tumor_lineage_for_basket_trials,
    get_lineage_matched_basket_protocols,
)
from patient_harness.bio_apis.literature_and_fda import (
    ClinVarGnomadClient,
    GTEX_EXPRESSION_URL,
    GTEX_GENE_REF_URL,
    GtexClient,
    OPENFDA_FAERS_URL,
    OPENFDA_LABEL_URL,
    OpenFdaClient,
    audit_faers_panel,
    is_faers_indication_or_admin_pt,
    parse_europe_pmc_results,
    parse_fda_label_ddi,
    parse_pubmed_efetch_xml,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.gates.artifact_forensics import (
    audit_zero_ae_claim,
    clopper_pearson_upper_bound,
    detect_chembl_unit_mismap_pains,
    detect_ncats_negative_baseline,
)
from patient_harness.gates.pharmacology_gate import (
    check_patient_safety_collisions,
    evaluate_aso_gate,
    evaluate_biologic_mab_adc_gate,
    evaluate_combination_gate,
    evaluate_small_molecule_gate,
    evaluate_ungrounded_pk_candidate,
    evaluate_vaccine_or_cell_therapy_gate,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    EvidenceStratum,
    PatientSafetyProfile,
    SentenceRef,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger


def _fu_ref() -> SentenceRef:
    return SentenceRef(
        doc_id="fda:label_pk",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Ex vivo human plasma unbound fraction fu = 0.04.",
    )


def _ctgov_payload(
    nct_id: str = "NCT09900001",
    *,
    title: str = "Phase 2 Biomarker-Directed Study",
    status: str = "RECRUITING",
    criteria: str = "",
    interventions: list[dict[str, str]] | None = None,
    locations: list[dict[str, Any]] | None = None,
    min_age: str = "18 Years",
    sex: str = "ALL",
) -> dict[str, Any]:
    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct_id,
                "briefTitle": title,
            },
            "statusModule": {
                "overallStatus": status,
            },
            "armsInterventionsModule": {
                "interventions": interventions or [{"name": "Daraxonrasib", "type": "DRUG"}],
            },
            "eligibilityModule": {
                "eligibilityCriteria": criteria,
                "minimumAge": min_age,
                "sex": sex,
            },
            "contactsLocationsModule": {
                "locations": locations
                if locations is not None
                else [{"facility": "Dana-Farber Cancer Institute", "country": "United States", "status": "RECRUITING"}],
            },
        }
    }


def test_stage3b_literature_retraction_preprint_and_eoc_flags() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>11111111</PMID>
          <Article>
            <Journal><Title>Journal of Oncology</Title><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Fraudulent Kinase Biomarker Study</ArticleTitle>
            <Abstract><AbstractText>Claimed 95% response rate.</AbstractText></Abstract>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
              <PublicationType>Retracted Publication</PublicationType>
            </PublicationTypeList>
          </Article>
          <CommentsCorrectionsList>
            <CommentsCorrections RefType="RetractionIn"><RefSource>J Oncol. 2025;10:99</RefSource></CommentsCorrections>
          </CommentsCorrectionsList>
        </MedlineCitation>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>22222222</PMID>
          <Article>
            <Journal><Title>medRxiv</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Unreviewed Splice Isoform Preprint</ArticleTitle>
            <PublicationTypeList><PublicationType>Preprint</PublicationType></PublicationTypeList>
          </Article>
          <CommentsCorrectionsList>
            <CommentsCorrections RefType="ExpressionOfConcernIn"><RefSource>medRxiv note</RefSource></CommentsCorrections>
          </CommentsCorrectionsList>
        </MedlineCitation>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>37272516</PMID>
          <Article>
            <Journal><ISOAbbreviation>N Engl J Med</ISOAbbreviation><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Vorasidenib in IDH1- or IDH2-Mutant Low-Grade Glioma.</ArticleTitle>
            <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    parsed_pm = {a["pmid"]: a for a in parse_pubmed_efetch_xml(xml)}
    assert parsed_pm["11111111"]["is_retracted"] is True
    assert parsed_pm["11111111"]["is_preprint"] is False
    assert parsed_pm["22222222"]["is_preprint"] is True
    assert parsed_pm["22222222"]["has_expression_of_concern"] is True
    assert parsed_pm["37272516"]["is_retracted"] is False
    assert parsed_pm["37272516"]["is_preprint"] is False
    assert parsed_pm["37272516"]["has_expression_of_concern"] is False

    _, epmc_articles = parse_europe_pmc_results(
        {
            "hitCount": 3,
            "resultList": {
                "result": [
                    {
                        "doi": "10.1101/2026.01.01.123456",
                        "title": "Preprint KRAS Inhibitor Screen",
                        "source": "PPR",
                        "journalTitle": "bioRxiv",
                        "pubYear": "2026",
                    },
                    {
                        "pmid": "99999999",
                        "title": "Retracted ADC Cohort",
                        "source": "MED",
                        "isRetracted": "Y",
                        "pubTypeList": {"pubType": ["Journal Article", "Expression of Concern"]},
                    },
                ]
            },
        }
    )
    assert epmc_articles[0]["is_preprint"] is True
    assert epmc_articles[0]["is_retracted"] is False
    assert epmc_articles[1]["is_retracted"] is True
    assert epmc_articles[1]["has_expression_of_concern"] is True


def test_stage3b_openfda_ddi_victim_vs_perpetrator_transporters_and_human_rx_filter() -> None:
    label_payload = {
        "results": [
            {
                "openfda": {
                    "generic_name": ["ADAGRASIB"],
                    "product_type": ["HUMAN PRESCRIPTION DRUG"],
                },
                "drug_interactions": [
                    "Effect of Other Drugs on Adagrasib: Avoid concomitant use of strong CYP3A4 inducers, which decrease adagrasib plasma concentrations and reduce efficacy.",
                    "Effect of Adagrasib on Other Drugs: Adagrasib inhibits CYP3A4, P-gp, BCRP, OCT2, and MATE1 and increases exposure of apixaban, rivaroxaban, fentanyl, and rosuvastatin.",
                ],
                "clinical_pharmacology": [
                    "In vitro studies in cultured human hepatocytes indicate adagrasib induces CYP2B6 and OATP1B1.",
                    "Clinical PK studies showed co-administration did not significantly alter exposure of voriconazole or ondansetron.",
                ],
            }
        ]
    }
    ddi = parse_fda_label_ddi(label_payload, drug_name="adagrasib")
    assert len(ddi.victim_ddis) == 1
    assert "decrease adagrasib plasma concentrations" in ddi.victim_ddis[0].lower()
    assert len(ddi.perpetrator_ddis) == 1
    assert "increases exposure of apixaban" in ddi.perpetrator_ddis[0].lower()
    assert set(ddi.transporters_flagged) >= {"P-gp", "BCRP", "OCT2", "MATE1", "OATP1B1"}
    assert set(ddi.tested_negative_substrates) == {"ondansetron", "voriconazole"}
    assert len(ddi.in_vitro_enzyme_induction) == 1
    assert ddi.clinical_pk_and_tested_negative_ddis == ddi.clinical_human_ddis

    # Verify OpenFdaClient prefers HUMAN PRESCRIPTION DRUG query over unfiltered veterinary/OTC record
    bio_client = BioApiClient(offline_only=True)
    rx_query = 'openfda.generic_name:"adagrasib" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
    bio_client.register_fixture(
        OPENFDA_LABEL_URL,
        label_payload,
        params={"search": rx_query, "limit": 1},
    )
    bio_client.register_fixture(
        OPENFDA_LABEL_URL,
        {
            "results": [
                {
                    "openfda": {
                        "generic_name": ["ADAGRASIB"],
                        "product_type": ["ANIMAL PRESCRIPTION DRUG"],
                    },
                    "drug_interactions": [],
                }
            ]
        },
        params={"search": 'openfda.generic_name:"adagrasib"', "limit": 1},
    )
    fetched = OpenFdaClient(bio_client).fetch_openfda_label("adagrasib")
    assert fetched["product_types"] == ["HUMAN PRESCRIPTION DRUG"]
    assert len(fetched["ddi_separation"]["victim_ddis"]) == 1
    assert len(fetched["ddi_separation"]["perpetrator_ddis"]) == 1


def test_stage3b_faers_one_sided_enrichment_primary_suspect_dedup_and_confounders() -> None:
    rows = [
        # Under-reported event (PRR = 0.015 < 1.0): old two-sided Fisher exact falsely marked this RED significant!
        {"preferred_term": "Nausea", "a": 15, "b": 19985, "c": 5000, "d": 95000},
        # Low-count noise (a = 2 < min_cases = 3)
        {"preferred_term": "Rare rash", "a": 2, "b": 98, "c": 1, "d": 99999},
        # True positive disproportionality signal (a >= 3, PRR > 1, ROR 95% CI lower > 1)
        {"preferred_term": "Interstitial lung disease", "a": 45, "b": 955, "c": 120, "d": 99880},
        # Indication / progression confounder PT
        {"preferred_term": "Disease progression", "a": 80, "b": 920, "c": 400, "d": 99600},
    ]
    audited = {r.preferred_term: r for r in audit_faers_panel(rows, alpha=0.05)}

    nausea = audited["Nausea"]
    assert nausea.prr is not None and nausea.prr < 1.0
    assert nausea.significant is False
    assert nausea.signal_direction == "under_reported"
    assert nausea.plot_color == "#9E9E9E"

    rare = audited["Rare rash"]
    assert rare.significant is False

    ild = audited["Interstitial lung disease"]
    assert ild.significant is True
    assert ild.signal_direction == "elevated"
    assert ild.ror_ci95_lower is not None and ild.ror_ci95_lower > 1.0
    assert ild.is_indication_or_admin_confounder is False
    assert ild.plot_color == "#D32F2F"

    prog = audited["Disease progression"]
    assert prog.is_indication_or_admin_confounder is True
    assert is_faers_indication_or_admin_pt("Off label use") is True
    assert is_faers_indication_or_admin_pt("Death") is True

    # Verify Primary Suspect query & non-double-counted overlapping MedDRA PTs
    bio_client = BioApiClient(offline_only=True)
    ps_clause = (
        '(patient.drug.openfda.generic_name.exact:"ENFORTUMAB VEDOTIN" '
        'OR patient.drug.medicinalproduct:"ENFORTUMAB VEDOTIN") '
        'AND patient.drug.drugcharacterization:"1"'
    )
    bio_client.register_fixture(
        OPENFDA_FAERS_URL,
        {
            "results": [
                {"term": "PERIPHERAL NEUROPATHY", "count": 40},
                {"term": "PERIPHERAL SENSORY NEUROPATHY", "count": 30},
                {"term": "DISEASE PROGRESSION", "count": 25},
            ]
        },
        params={"search": ps_clause, "count": "patient.reaction.reactionmeddrapt.exact", "limit": 25},
    )
    union_pts = (
        'patient.reaction.reactionmeddrapt.exact:"PERIPHERAL NEUROPATHY" '
        'OR patient.reaction.reactionmeddrapt.exact:"PERIPHERAL SENSORY NEUROPATHY"'
    )
    bio_client.register_fixture(
        OPENFDA_FAERS_URL,
        {"meta": {"results": {"total": 52}}},
        params={"search": f"{ps_clause} AND ({union_pts})", "limit": 1},
    )
    faers_res = OpenFdaClient(bio_client).fetch_openfda_faers(
        "enfortumab vedotin",
        reactions=["neuropathy"],
        limit=25,
    )
    # Deduplicated OR-union is 52 (never 40 + 30 = 70 double-counted sum!)
    assert faers_res["requested_reactions"]["neuropathy"] == 52
    assert faers_res["requested_reaction_pt_breakdown"]["neuropathy"] == {
        "PERIPHERAL NEUROPATHY": 40,
        "PERIPHERAL SENSORY NEUROPATHY": 30,
    }
    assert "DISEASE PROGRESSION" in faers_res["indication_confounded_terms"]


def test_stage3b_gnomad_subpop_an_floor_chip_exemption_and_gtex_5tpm_calibration() -> None:
    bio_client = BioApiClient(offline_only=True)
    gnomad_q = (
        "query VariantAF($variantId: String!, $datasetId: DatasetId!) { "
        "variant(variantId: $variantId, dataset: $datasetId) { "
        "variant_id exome { ac an homozygote_count populations { id ac an } } "
        "genome { ac an homozygote_count populations { id ac an } } } }"
    )
    # 1. Tiny subpopulation (AN=40 < 2000) spike must NOT inflate max_pop_af
    bio_client.register_fixture(
        "https://gnomad.broadinstitute.org/api",
        {
            "data": {
                "variant": {
                    "variant_id": "17-7674220-C-T",
                    "exome": {
                        "ac": 3,
                        "an": 500040,
                        "homozygote_count": 0,
                        "populations": [
                            {"id": "nfe", "ac": 1, "an": 500000},
                            {"id": "ami", "ac": 2, "an": 40},  # noisy small AN=40 -> 0.05 raw AF
                        ],
                    },
                    "genome": None,
                }
            }
        },
        method="POST",
        json_body={"query": gnomad_q, "variables": {"variantId": "17-7674220-C-T", "datasetId": "gnomad_r4"}},
    )
    cg = ClinVarGnomadClient(bio_client)
    rec_rare = cg.fetch_gnomad_v4("17-7674220-C-T", gene="TP53", origin="germline")
    assert rec_rare.max_pop_ancestry == "nfe"
    assert math.isclose(rec_rare.max_pop_af, 1 / 500000, rel_tol=1e-6)
    assert rec_rare.is_rare_all_ancestry is True
    assert rec_rare.subpop_ans["ami"] == 40

    # 2. Canonical CHIP hotspot DNMT3A p.R882H (2-25234373-C-T) with age-related blood AF > 1e-4
    bio_client.register_fixture(
        "https://gnomad.broadinstitute.org/api",
        {
            "data": {
                "variant": {
                    "variant_id": "2-25234373-C-T",
                    "exome": {
                        "ac": 320,
                        "an": 800000,
                        "homozygote_count": 0,
                        "populations": [{"id": "nfe", "ac": 320, "an": 800000}],
                    },
                    "genome": None,
                }
            }
        },
        method="POST",
        json_body={"query": gnomad_q, "variables": {"variantId": "2-25234373-C-T", "datasetId": "gnomad_r4"}},
    )
    chip_som = cg.fetch_gnomad_v4("2-25234373-C-T", gene="DNMT3A", hgvs_p="p.R882H", origin="somatic")
    assert chip_som.is_canonical_chip_locus is True
    assert chip_som.exempt_from_germline_af_dismissal is True
    assert chip_som.is_rare_all_ancestry is True

    chip_germ = cg.fetch_gnomad_v4("2-25234373-C-T", gene="DNMT3A", hgvs_p="p.R882H", origin="germline")
    assert chip_germ.is_canonical_chip_locus is True
    assert chip_germ.exempt_from_germline_af_dismissal is False
    assert chip_germ.is_rare_all_ancestry is False

    # 3. GTEx calibrated 5.0 TPM assay routing in fetch_tissue_expression
    bio_client.register_fixture(
        GTEX_GENE_REF_URL,
        {"data": [{"geneSymbol": "BRCA1", "gencodeId": "ENSG00000012048.23"}]},
        params={"geneId": "BRCA1", "gencodeVersion": "v39"},
    )
    bio_client.register_fixture(
        GTEX_EXPRESSION_URL,
        {
            "data": [
                {"tissueSiteDetailId": "Whole_Blood", "median": 1.8},
                {"tissueSiteDetailId": "Cells_EBV-transformed_lymphocytes", "median": 3.4},
            ]
        },
        params={"gencodeId": "ENSG00000012048.23", "datasetId": "gtex_v10"},
    )
    gtex_low = GtexClient(bio_client).fetch_tissue_expression("BRCA1")
    assert gtex_low["record"]["recommended_assay_route"] == "minigene_or_tissue_biopsy_required"
    assert gtex_low["record"]["calibrated_assay_route"] == "minigene_or_tissue_biopsy_required"
    assert gtex_low["record"]["lcl_rt_pcr_5tpm_eligible"] is False


def test_stage3b_clinical_trials_organ_allowances_bsa_lvef_kps_and_supportive_meds() -> None:
    criteria = """
    Inclusion Criteria:
    - Treatment-naive metastatic pancreatic adenocarcinoma (no prior systemic anti-cancer therapy)
    - AST and ALT <= 2.5 x ULN (<= 5.0 x ULN for patients with liver metastases)
    - Total bilirubin <= 1.5 x ULN (<= 3.0 x ULN in patients with Gilbert's syndrome)
    - Creatinine clearance (CrCl) >= 50 mL/min
    - LVEF >= 50% by ECHO or MUGA
    - Karnofsky Performance Status (KPS) >= 70
    Exclusion Criteria:
    - Prior systemic chemotherapy for metastatic disease
    """
    study = _ctgov_payload("NCT09900010", criteria=criteria)

    # 1. Patient with liver mets (AST 3.6x, ALT 4.2x), Gilbert's (bili 2.4x), normal BSA, LVEF 58%, ECOG 1 (Buccheri KPS 70),
    # and ONLY supportive/non-cancer meds in prior_therapies -> MUST BE ELIGIBLE!
    ctx_pass = PatientTrialContext(
        diagnosis="Metastatic pancreatic adenocarcinoma with liver metastases",
        disease_status="PROGRESSIVE",
        prior_therapies=["amoxicillin 500 mg", "atorvastatin 20 mg", "levothyroxine 75 mcg", "ondansetron 8 mg"],
        germline_hazards=["UGT1A1*28/*28 Gilbert syndrome"],
        ast_uln_ratio=3.6,
        alt_uln_ratio=4.2,
        total_bilirubin_uln_ratio=2.4,
        egfr_ml_min=62.0,
        bsa_m2=1.75,
        lvef_pct=58.0,
        ecog_ps=1,
    )
    card_pass = build_trial_eligibility_card(study, ctx_pass, verified_date=date(2026, 12, 29))
    assert card_pass.verdict == "ELIGIBLE_DISCUSSION", card_pass.exclusion_conflicts_with_patient

    # 2. Same LFTs WITHOUT liver metastases or Gilbert's, cachectic BSA=1.35 (eGFR 55 -> CrCl 42.9 < 50),
    # LVEF=42% (< 50%), and ECOG=2 (Buccheri KPS=50 < 70) -> all 5 quantitative gates MUST FAIL!
    ctx_fail = PatientTrialContext(
        diagnosis="Metastatic pancreatic adenocarcinoma",
        disease_status="PROGRESSIVE",
        has_liver_metastases=False,
        has_gilbert_syndrome=False,
        ast_uln_ratio=3.6,
        alt_uln_ratio=4.2,
        total_bilirubin_uln_ratio=2.4,
        egfr_ml_min=55.0,
        bsa_m2=1.35,
        lvef_pct=42.0,
        ecog_ps=2,
    )
    card_fail = build_trial_eligibility_card(study, ctx_fail, verified_date=date(2026, 12, 29))
    assert card_fail.verdict == "LIKELY_INELIGIBLE"
    failed_criteria = {
        chk["criterion"] for chk in card_fail.quantitative_eligibility_checks if chk["status"] == "FAIL"
    }
    assert {"ast_uln_ratio", "alt_uln_ratio", "total_bilirubin_uln_ratio", "crcl_ml_min", "lvef_pct", "kps_score"} <= failed_criteria


def test_stage3b_clinical_trials_washout_geography_cns_lmd_and_lineage_basket_cues() -> None:
    washout_study = _ctgov_payload(
        "NCT09900020",
        criteria=(
            "Inclusion Criteria:\n- Advanced solid tumor\n"
            "Exclusion Criteria:\n"
            "- Systemic chemotherapy within 28 days (6 weeks for nitrosoureas or mitomycin C; "
            "14 days or 5 half-lives, whichever is shorter, for small-molecule TKIs)\n"
            "- Palliative radiotherapy within 14 days\n"
            "- Major surgery within 28 days\n"
            "- Active CNS metastases (untreated asymptomatic brain metastases <= 1 cm are eligible; "
            "asymptomatic leptomeningeal disease is eligible)\n"
        ),
    )
    # Oral TKI with t1/2 = 1.5 days -> 5 half-lives = 8 days (< 14d); patient at 10 days clears!
    ctx_tki = PatientTrialContext(
        diagnosis="Metastatic NSCLC",
        disease_status="PROGRESSIVE",
        days_since_last_systemic_tx=10,
        last_systemic_tx_modality="tki_small_molecule",
        last_systemic_tx_half_life_days=1.5,
        days_since_last_rt=18,
        days_since_major_surgery=35,
        has_active_cns_mets=False,
        has_untreated_asymptomatic_cns_mets=True,
        has_leptomeningeal_disease=True,
    )
    card_tki = build_trial_eligibility_card(washout_study, ctx_tki, verified_date=date(2026, 12, 29))
    assert card_tki.verdict == "ELIGIBLE_DISCUSSION", card_tki.exclusion_conflicts_with_patient

    # Nitrosourea patient at 30 days (< 42 days) fails washout; with treat_washout_as_scheduling_caveat=True, becomes SCHEDULING_CAVEAT
    ctx_lomustine = PatientTrialContext(
        diagnosis="Recurrent glioblastoma",
        disease_status="RECURRENT",
        days_since_last_systemic_tx=30,
        last_systemic_tx_modality="nitrosourea_mitomycin",
    )
    card_lom_fail = build_trial_eligibility_card(washout_study, ctx_lomustine, verified_date=date(2026, 12, 29))
    assert card_lom_fail.verdict == "LIKELY_INELIGIBLE"

    ctx_lom_sched = ctx_lomustine.model_copy(update={"treat_washout_as_scheduling_caveat": True})
    card_lom_sched = build_trial_eligibility_card(washout_study, ctx_lom_sched, verified_date=date(2026, 12, 29))
    assert card_lom_sched.verdict == "ELIGIBLE_DISCUSSION"
    assert any(c["status"] == "SCHEDULING_CAVEAT" for c in card_lom_sched.quantitative_eligibility_checks)

    # Blanket any-history CNS metastases exclusion catches treated/stable CNS mets
    blanket_cns_study = _ctgov_payload(
        "NCT09900021",
        criteria="Inclusion Criteria:\n- Solid tumor\nExclusion Criteria:\n- Any history of brain metastases",
    )
    card_cns_ban = build_trial_eligibility_card(
        blanket_cns_study,
        PatientTrialContext(
            diagnosis="Metastatic melanoma",
            disease_status="PROGRESSIVE",
            has_active_cns_mets=False,
            has_treated_stable_cns_mets=True,
        ),
        verified_date=date(2026, 12, 29),
    )
    assert card_cns_ban.verdict == "LIKELY_INELIGIBLE"

    # Global RECRUITING study with 0 recruiting sites globally + non-US country mismatch
    zero_global_study = _ctgov_payload(
        "NCT09900022",
        locations=[
            {"facility": "Site A", "country": "France", "status": "ACTIVE_NOT_RECRUITING"},
            {"facility": "Site B", "country": "Germany", "status": "COMPLETED"},
        ],
    )
    card_zero_global = build_trial_eligibility_card(
        zero_global_study,
        PatientTrialContext(patient_country="France"),
        verified_date=date(2026, 12, 29),
    )
    assert card_zero_global.verdict == "LIKELY_INELIGIBLE"
    assert any("ZERO_RECRUITING_SITES_GLOBALLY" in c for c in card_zero_global.exclusion_conflicts_with_patient)

    card_non_us = build_trial_eligibility_card(
        _ctgov_payload(
            "NCT09900023",
            locations=[{"facility": "MD Anderson", "country": "United States", "status": "RECRUITING"}],
        ),
        PatientTrialContext(patient_country="Canada"),
        verified_date=date(2026, 12, 29),
    )
    assert card_non_us.verdict == "LIKELY_INELIGIBLE"
    assert any("ZERO_LOCAL_COUNTRY_RECRUITING_SITES" in c for c in card_non_us.exclusion_conflicts_with_patient)

    # Lineage-gated non-trial access cues & cohort-level cue clearing
    assert classify_tumor_lineage_for_basket_trials("Relapsed Acute Myeloid Leukemia (AML)") == "myeloid"
    assert get_lineage_matched_basket_protocols("Relapsed Acute Myeloid Leukemia (AML)") == [
        "NCI MyeloMATCH (NCT05564390)"
    ]
    assert get_lineage_matched_basket_protocols("Metastatic pancreatic ductal adenocarcinoma") == [
        "NCI ComboMATCH (NCT05564377)",
        "ASCO TAPUR (NCT02693535)",
    ]
    pdac_cues = build_non_trial_access_cues(
        "KRAS G12D",
        0,
        disease_context="Metastatic pancreatic ductal adenocarcinoma",
    )
    assert len(pdac_cues) == 2
    assert "not applicable" in pdac_cues[1].lower()
    # Ensure zero imperative directive leaks
    assert not re.search(r"\b(?:start|initiate|enroll\s+in|must|prescribe)\b", " ".join(pdac_cues), re.IGNORECASE)

    # Cohort reconciliation MUST strip premature single-card non_trial_access_cues when >=1 local eligible trial exists!
    ctx_bm = PatientTrialContext(
        diagnosis="Metastatic PDAC",
        disease_status="PROGRESSIVE",
        actionable_biomarkers=["KRAS G12D"],
    )
    inelig_card = build_trial_eligibility_card(
        _ctgov_payload("NCT09900024", title="Closed KRAS G12D Study", status="COMPLETED"),
        ctx_bm,
        verified_date=date(2026, 12, 29),
    )
    assert len(inelig_card.non_trial_access_cues) == 2
    elig_card = build_trial_eligibility_card(
        _ctgov_payload("NCT09900025", title="Open KRAS G12D Inhibitor Study", status="RECRUITING"),
        ctx_bm,
        verified_date=date(2026, 12, 29),
    )
    reconciled = attach_non_trial_access_cues_to_cards(
        [inelig_card, elig_card],
        ["KRAS G12D"],
        disease_context="Metastatic PDAC",
    )
    assert all(tc.non_trial_access_cues == [] for tc in reconciled)


def test_stage5a_small_molecule_cheng_prusoff_mechanisms_trough_and_cns_efflux() -> None:
    # 1. Systemic reversible ATP-competitive kinase inhibitor with cell-free 0-ATP Kd = 3.4 nM -> shifted [71.4, 513.4] nM.
    # Systemic Cmax,u = 14.93 nM < 71.4 nM MUST reject with REJECT_PK_EXPOSURE!
    rev_fail = evaluate_small_molecule_gate(
        candidate_name="SystemicReversibleKinaseInh",
        cmax_total_ng_ml=198.0,
        mw_g_mol=530.45,
        fu_primary=0.04,
        fu_source_ref=_fu_ref(),
        potency_nm=3.4,
        is_atp_competitive_cell_free=True,
        inhibition_mechanism="reversible_atp_competitive",
    )
    assert rev_fail.verdict == "REJECT_PK_EXPOSURE"
    assert rev_fail.cheng_prusoff_ic50_app_range_nm == (71.4, 513.4)
    assert rev_fail.cmax_total_ng_ml == 198.0

    # 2. Same Cmax,u = 14.93 nM and potency = 3.4 nM for covalent irreversible or allosteric non-ATP inhibitor -> exempt from Cheng-Prusoff!
    cov_pass = evaluate_small_molecule_gate(
        candidate_name="Osimertinib-Covalent",
        cmax_total_ng_ml=198.0,
        mw_g_mol=530.45,
        fu_primary=0.04,
        fu_source_ref=_fu_ref(),
        potency_nm=3.4,
        ctrough_u_nm=2.0,  # Covalent irreversible also exempt from reversible trough caveat!
        is_atp_competitive_cell_free=True,
        inhibition_mechanism="covalent_irreversible",
    )
    assert cov_pass.verdict == "PASS"
    assert cov_pass.cheng_prusoff_ic50_app_range_nm is None
    assert cov_pass.ctrough_u_nm == 2.0
    assert cov_pass.inhibition_mechanism == "covalent_irreversible"

    allo_pass = evaluate_small_molecule_gate(
        candidate_name="Asciminib-Allosteric",
        cmax_total_ng_ml=198.0,
        mw_g_mol=530.45,
        fu_primary=0.04,
        fu_source_ref=_fu_ref(),
        potency_nm=3.4,
        is_atp_competitive_cell_free=True,
        inhibition_mechanism="allosteric_non_atp",
    )
    assert allo_pass.verdict == "PASS"
    assert allo_pass.cheng_prusoff_ic50_app_range_nm is None

    # 3. Reversible inhibitor with Cmax,u >= IC50 but subtherapeutic Ctrough,u < IC50 -> PASS_WITH_CAVEATS
    trough_caveat = evaluate_small_molecule_gate(
        candidate_name="ShortHalfLifeTKI",
        cmax_total_um=2.0,
        fu_primary=0.02,  # Cmax,u = 40 nM
        fu_source_ref=_fu_ref(),
        potency_nm=20.0,
        ctrough_u_nm=6.5,
    )
    assert trough_caveat.verdict == "PASS_WITH_CAVEATS"
    assert any("PK_TROUGH_COVERAGE_CAVEAT" in c for c in trough_caveat.organ_ddi_germline_collisions)

    # 4. Parenchymal CNS tumor rules:
    # (a) Unknown Kp,uu,brain -> PASS_WITH_CAVEATS (never clean PASS)
    cns_unknown_kpuu = evaluate_small_molecule_gate(
        candidate_name="UnmeasuredCnsDrug",
        cmax_total_um=5.0,
        fu_primary=0.10,  # Cmax,u = 500 nM
        fu_source_ref=_fu_ref(),
        potency_nm=20.0,
        is_cns_tumor=True,
        cns_kpuu_brain=None,
    )
    assert cns_unknown_kpuu.verdict == "PASS_WITH_CAVEATS"
    assert any("CNS_KPUU_UNVERIFIED" in c for c in cns_unknown_kpuu.organ_ddi_germline_collisions)

    # (b) Kp,uu,brain = 0.20 (>= 0.10) but Cmax,u * Kp,uu = 30 * 0.20 = 6.0 nM < potency 15.0 nM -> REJECT_CNS_EFFLUX
    cns_low_brain_u = evaluate_small_molecule_gate(
        candidate_name="SubtherapeuticBrainExposure",
        cmax_total_um=0.30,
        fu_primary=0.10,  # Cmax,u = 30 nM
        fu_source_ref=_fu_ref(),
        potency_nm=15.0,
        is_cns_tumor=True,
        cns_kpuu_brain=0.20,
    )
    assert cns_low_brain_u.verdict == "REJECT_CNS_EFFLUX"

    # (c) CSF unbound concentration MUST NOT rescue ABCB1 efflux on parenchymal brain tumor, ONLY on leptomeningeal target!
    cns_parenchymal_efflux = evaluate_small_molecule_gate(
        candidate_name="EffluxedDrugWithCsfSample",
        cmax_total_um=1.0,
        fu_primary=0.10,  # Cmax,u = 100 nM
        fu_source_ref=_fu_ref(),
        potency_nm=15.0,
        is_cns_tumor=True,
        is_leptomeningeal_target=False,
        efflux_flags=["ABCB1"],
        csf_unbound_nm=45.0,
    )
    assert cns_parenchymal_efflux.verdict == "REJECT_CNS_EFFLUX"

    cns_lmd_csf_ok = evaluate_small_molecule_gate(
        candidate_name="LmdDrugWithVerifiedCsf",
        cmax_total_um=1.0,
        fu_primary=0.10,
        fu_source_ref=_fu_ref(),
        potency_nm=15.0,
        is_cns_tumor=True,
        is_leptomeningeal_target=True,
        efflux_flags=["ABCB1"],
        csf_unbound_nm=45.0,
    )
    assert cns_lmd_csf_ok.verdict == "PASS_WITH_CAVEATS"


def test_stage5a_ungrounded_pk_p0_1_policy(tmp_path: Path) -> None:
    ledger = MistakeLedger(tmp_path, case_id="p0-1-case")
    safety = PatientSafetyProfile(
        age_years_or_bracket="50-59",
        germline_predisposition_hazards=["DPYD*2A/*1 poor/intermediate metabolizer deficiency"],
    )

    # 1. Safety / CPIC Level A PGx collision ALWAYS runs first and hard-rejects even when PK is ungrounded!
    pgx_blocked = evaluate_ungrounded_pk_candidate(
        candidate_name="Capecitabine",
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        patient_safety=safety,
        mistake_ledger=ledger,
        case_id="p0-1-case",
    )
    assert pgx_blocked.verdict == "REJECT_SAFETY_COLLISION"
    assert pgx_blocked.pk_ungrounded_pharmacist_review is False

    # 2. Preclinical / N-of-1 (T4 / E3) candidate without grounded human PK -> REJECT_UNGROUNDED_PK
    t4_rejected = evaluate_ungrounded_pk_candidate(
        candidate_name="ProbeCompound-99",
        access_tier=AccessTier.T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER,
        evidence_stratum=EvidenceStratum.E3_NOVEL_MECHANISTIC_FRONTIER,
        mistake_ledger=ledger,
        case_id="p0-1-case",
    )
    assert t4_rejected.verdict == "REJECT_UNGROUNDED_PK"
    assert t4_rejected.pk_ungrounded_pharmacist_review is False

    # 3. FDA-approved / clinical-trial (T2 / T3) candidate without packet PK -> PASS_WITH_CAVEATS + pharmacist review flag
    t2_quarantined = evaluate_ungrounded_pk_candidate(
        candidate_name="Trametinib",
        access_tier=AccessTier.T2_OFF_LABEL_APPROVED,
        evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
        mistake_ledger=ledger,
        case_id="p0-1-case",
    )
    assert t2_quarantined.verdict == "PASS_WITH_CAVEATS"
    assert t2_quarantined.pk_ungrounded_pharmacist_review is True


def test_stage5a_biologic_adc_aso_cell_therapy_pgx_and_combination_gates(tmp_path: Path) -> None:
    ledger = MistakeLedger(tmp_path, case_id="mod-gates")

    # 1. Biologics / ADCs: log2(TPM+1) conversion, HER2-low bystander (T-DXd vs T-DM1), vital-organ GTEx, & payload collisions
    adc_log2 = evaluate_biologic_mab_adc_gate(
        candidate_name="Datopotamab deruxtecan (Dato-DXd)",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=4.2,  # 2^4.2 - 1 = 17.38 linear TPM >= 5.0 TPM
        expression_unit="log2_TPM_plus_1",
        gtex_normal_max_vital_organ_tpm=40.0,  # > 25.0 -> vital organ caveat
    )
    assert adc_log2.verdict == "PASS_WITH_CAVEATS"
    assert any("GTEX_VITAL_ORGAN_EXPRESSION_RISK" in c for c in adc_log2.organ_ddi_germline_collisions)

    tdxd_her2_low = evaluate_biologic_mab_adc_gate(
        candidate_name="Trastuzumab deruxtecan (T-DXd)",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=2.1,
        ihc_status="HER2-low (IHC 1+)",
    )
    assert tdxd_her2_low.verdict == "PASS_WITH_CAVEATS"

    tdm1_her2_low = evaluate_biologic_mab_adc_gate(
        candidate_name="Ado-trastuzumab emtansine (T-DM1)",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=2.1,
        ihc_status="HER2-low (IHC 1+)",
    )
    assert tdm1_her2_low.verdict == "REJECT_PK_EXPOSURE"

    ild_safety = PatientSafetyProfile(
        age_years_or_bracket="60-69",
        acute_red_flags=["Prior Grade 2 radiation pneumonitis / interstitial lung disease"],
    )
    tdxd_ild_block = evaluate_biologic_mab_adc_gate(
        candidate_name="Trastuzumab deruxtecan (T-DXd)",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=45.0,
        patient_safety=ild_safety,
    )
    assert tdxd_ild_block.verdict == "REJECT_SAFETY_COLLISION"

    neuro_safety = PatientSafetyProfile(
        age_years_or_bracket="60-69",
        acute_red_flags=["Baseline Grade 3 peripheral neuropathy from prior oxaliplatin"],
    )
    ev_neuro_block = evaluate_biologic_mab_adc_gate(
        candidate_name="Enfortumab vedotin",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=50.0,
        patient_safety=neuro_safety,
    )
    assert ev_neuro_block.verdict == "REJECT_SAFETY_COLLISION"

    # 2. ASO tissue delivery tropism & intrathecal LP safety
    aso_solid_fail = evaluate_aso_gate(
        candidate_name="SpliceASO-KRAS",
        splice_or_aso_invariants_verified=True,
        delivery_or_cns_route_verified=True,
        target_tissue="extrahepatic_solid_tumor",
        delivery_route="naked_systemic_iv",
        mistake_ledger=ledger,
        case_id="mod-gates",
    )
    assert aso_solid_fail.verdict == "REJECT_CNS_EFFLUX"

    aso_lp_fail = evaluate_aso_gate(
        candidate_name="IntrathecalASO-CNS",
        splice_or_aso_invariants_verified=True,
        delivery_or_cns_route_verified=True,
        target_tissue="cns",
        delivery_route="intrathecal_icv",
        platelet_count_per_ul=32_000.0,
    )
    assert aso_lp_fail.verdict == "REJECT_SAFETY_COLLISION"

    # 3. Vaccines & Adoptive Cell Therapies: HLA-LOH & B2M loss block MHC-I vaccine & TCR-T, but EXEMPT CAR-T!
    vax_hlaloh = evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="KRAS-G12D MHC-I Neoantigen Vaccine",
        modality="vaccine",
        submodality="mhc1_vaccine",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        restricting_hla_loh=True,
        mistake_ledger=ledger,
        case_id="mod-gates",
    )
    assert vax_hlaloh.verdict == "REJECT_SAFETY_COLLISION"

    tcrt_b2m = evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="NY-ESO-1 TCR-T",
        modality="cell_therapy",
        submodality="tcr_t",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        b2m_biallelic_loss=True,
    )
    assert tcrt_b2m.verdict == "REJECT_SAFETY_COLLISION"

    cart_b2m_exempt = evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="CD19 CAR-T",
        modality="cell_therapy",
        submodality="car_t",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        restricting_hla_loh=True,
        b2m_biallelic_loss=True,
        lvef_pct=55.0,
        crcl_ml_min=75.0,
    )
    assert cart_b2m_exempt.verdict == "PASS"

    cart_lympho_fail = evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="BCMA CAR-T",
        modality="cell_therapy",
        submodality="car_t",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        lvef_pct=38.0,
        crcl_ml_min=35.0,
        mistake_ledger=ledger,
        case_id="mod-gates",
    )
    assert cart_lympho_fail.verdict == "REJECT_SAFETY_COLLISION"

    vax_steroid_jak = evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="PersonalNeoVax",
        modality="vaccine",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        jak1_jak2_lof=True,
        active_medications=["dexamethasone 8 mg PO daily"],
    )
    assert vax_steroid_jak.verdict == "PASS_WITH_CAVEATS"

    # 4. CPIC Level A PGx, chemical-class allergy, severe ICI irAE, LVEF, pregnancy, NCI-ODWG, and HBV checks
    pgx_profile = PatientSafetyProfile(
        age_years_or_bracket="40-49",
        germline_predisposition_hazards=[
            "DPYD*2A poor metabolizer",
            "UGT1A1*28/*28 homozygous poor metabolizer",
            "NUDT15*3/*3 poor metabolizer",
            "G6PD deficiency Class II",
            "CYP2D6*4/*4 poor metabolizer",
        ],
    )
    for drug_name, expected_tag in (
        ("5-fluorouracil", "CPIC_LEVEL_A_DPYD_COLLISION"),
        ("Sacituzumab govitecan", "CPIC_LEVEL_A_UGT1A1_COLLISION"),
        ("Mercaptopurine", "CPIC_LEVEL_A_TPMT_NUDT15_COLLISION"),
        ("Rasburicase", "CPIC_LEVEL_A_G6PD_COLLISION"),
        ("Tamoxifen", "CPIC_LEVEL_A_CYP2D6_COLLISION"),
    ):
        rep = check_patient_safety_collisions(drug_name, pgx_profile)
        assert any(expected_tag in c for c in rep.hard_contraindications), (drug_name, rep)

    organ_profile = PatientSafetyProfile(
        age_years_or_bracket="30-39",
        documented_allergies_hypersensitivities=[
            "Paclitaxel anaphylaxis",
            "Nivolumab Grade 4 myocarditis",
        ],
        nci_odwg_hepatic_group="Severe",
        baseline_lvef_pct=42.0,
        pregnancy_or_lactation_status="pregnant",
        hbv_serology_status="HBsAg positive, anti-HBc positive",
    )
    taxane_rep = check_patient_safety_collisions("Docetaxel", organ_profile, contraindicated_child_pugh=())
    assert any("ALLERGY_CLASS_CROSS_REACTIVITY_CAUTION[TAXANE]" in c for c in taxane_rep.manageable_caveats)
    assert any("PREGNANCY_LACTATION_TERATOGENICITY_COLLISION" in c for c in taxane_rep.hard_contraindications)

    ici_rep = check_patient_safety_collisions("Pembrolizumab", organ_profile, contraindicated_child_pugh=())
    assert any("ICI_SEVERE_IRAE_CLASS_CONTRAINDICATION" in c for c in ici_rep.hard_contraindications)

    anthra_rep = check_patient_safety_collisions("Doxorubicin", organ_profile)
    assert any("HEPATIC_NCI_ODWG_SEVERE_COLLISION" in c for c in anthra_rep.hard_contraindications)
    assert any("CARDIAC_LVEF_COLLISION" in c for c in anthra_rep.hard_contraindications)
    assert any("HBV_REACTIVATION_COLLISION" in c for c in anthra_rep.hard_contraindications)

    # Active entecavir prophylaxis clears HBsAg+ HBV reactivation block
    hbv_only_profile = PatientSafetyProfile(
        age_years_or_bracket="50-59",
        hbv_serology_status="HBsAg positive",
    )
    assert check_patient_safety_collisions(
        "Rituximab", hbv_only_profile, active_medications=["entecavir 0.5 mg PO daily"]
    ).hard_contraindications == []

    # 5. Pairwise combination DLT & CYP/P-gp DDI checks
    osi_comp = evaluate_small_molecule_gate(
        candidate_name="Osimertinib",
        cmax_total_um=1.0,
        fu_primary=0.05,
        fu_source_ref=_fu_ref(),
        potency_nm=15.0,
    )
    pembro_comp = evaluate_biologic_mab_adc_gate(
        candidate_name="Pembrolizumab",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=25.0,
    )
    tatton_combo = evaluate_combination_gate(
        candidate_name="Osimertinib + Pembrolizumab",
        component_gates=[osi_comp, pembro_comp],
    )
    assert tatton_combo.verdict == "REJECT_SAFETY_COLLISION"
    assert any("COMBINATION_SYNERGISTIC_ILD_CONTRAINDICATION" in c for c in tatton_combo.organ_ddi_germline_collisions)

    ven_comp = evaluate_small_molecule_gate(
        candidate_name="Venetoclax",
        cmax_total_um=2.0,
        fu_primary=0.01,
        fu_source_ref=_fu_ref(),
        potency_nm=5.0,
    )
    vori_comp = evaluate_small_molecule_gate(
        candidate_name="Voriconazole",
        cmax_total_um=5.0,
        fu_primary=0.42,
        fu_source_ref=_fu_ref(),
        potency_nm=100.0,
    )
    ddi_combo = evaluate_combination_gate(
        candidate_name="Venetoclax + Voriconazole",
        component_gates=[ven_comp, vori_comp],
    )
    assert ddi_combo.verdict == "PASS_WITH_CAVEATS"
    assert any("COMBINATION_CYP_PGP_INHIBITION_AMPLIFICATION" in c for c in ddi_combo.organ_ddi_germline_collisions)


def test_stage5a_artifact_forensics_pains_cytotoxic_exemption_clopper_pearson_and_ncats_scale() -> None:
    # 1. Expanded PAINS SMILES detection vs FDA-approved anthracycline quinone exemption
    rhodanine_hit = detect_chembl_unit_mismap_pains(
        compound_name="ScreenHit-Rhodanine-7",
        smiles="O=C1CSC(=S)N1Cc2ccccc2",
    )[2]
    assert rhodanine_hit.triggered is True
    assert rhodanine_hit.flag_code == "CHEMBL_PAINS_OR_REDOX_ARTIFACT"

    naphthoquinone_hit = detect_chembl_unit_mismap_pains(
        compound_name="ScreenHit-Quinone-3",
        smiles="O=C1C=CC(=O)c2ccccc12",
    )[2]
    assert naphthoquinone_hit.triggered is True

    doxo_exempt = detect_chembl_unit_mismap_pains(
        compound_name="Doxorubicin",
        smiles="O=C1C=CC(=O)c2ccccc12",
    )[2]
    assert doxo_exempt.triggered is False
    assert doxo_exempt.metrics["approved_cytotoxic_quinone_exempted"] is True

    # 2. Exact Clopper-Pearson 95% one-sided (1 - 0.05^(1/N)) AND two-sided (1 - 0.025^(1/N)) bounds
    ae = audit_zero_ae_claim(
        event_name="pneumonitis",
        claimed_zero=True,
        source_text="Pneumonitis occurred in 0/28 patients.",
        claimed_denominator_n=28,
        actual_cohort_n=28,
    )
    assert ae.compliant is True
    assert math.isclose(ae.clopper_pearson_95_upper_bound or 0.0, 1.0 - (0.025 ** (1.0 / 28.0)), rel_tol=1e-5)
    assert math.isclose(ae.clopper_pearson_95_one_sided_upper_bound or 0.0, 1.0 - (0.05 ** (1.0 / 28.0)), rel_tol=1e-5)
    assert math.isclose(clopper_pearson_upper_bound(0, 28, one_sided=True), 1.0 - (0.05 ** (1.0 / 28.0)), rel_tol=1e-6)

    # 3. NCATS baseline scale awareness
    assert detect_ncats_negative_baseline([12.0, 95.0], scale="qhts_activity_zero_neutral").triggered is False
    viab_collapsed = detect_ncats_negative_baseline([12.0, 95.0], scale="percent_viability_100_neutral")
    assert viab_collapsed.triggered is True
    assert viab_collapsed.metrics["collapsed_viability_baseline_count"] == 1
