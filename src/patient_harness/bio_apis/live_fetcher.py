"""Unified `LiveBioEvidenceFetcher` dispatching read-only queries across all bio-APIs with safe caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional

import httpx

from patient_harness.bio_apis.clinical_trials import (
    ClinicalTrialsClient,
    _NEGATED_PROGRESSION_RE,
    _analyze_trial_locations,
    build_trial_eligibility_card,
    classify_ctgov_status,
    parse_eligibility_criteria,
)
from patient_harness.bio_apis.literature_and_fda import (
    ClinVarGnomadClient,
    GtexClient,
    OpenFdaClient,
    PubMedEuropePmcClient,
    UniProtClient,
    parse_europe_pmc_results,
    parse_fda_label_ddi,
    strip_xml_tags,
)
from patient_harness.bio_apis.openalex_and_alphagenome import (
    AlphaGenomeClient,
    OpenAlexClient,
)
from patient_harness.bio_apis.precision_oncology import (
    CBioPortalClient,
    CivicClient,
    ClinPgxClient,
    CpicClient,
    DailyMedClient,
    EnsemblRestClient,
    NciTrialsClient,
    OncoKbClient,
    PRECISION_ONCOLOGY_SOURCES,
    summarize_precision_oncology_payload,
)
from patient_harness.bio_apis.rate_limiter import (
    BioApiClient,
    BioApiError,
    OfflineCacheMissError,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj, register_loaded_credentials
from patient_harness.grounding.ontology_tables import resolve_hgnc_symbol

CTGOV_V2_SEARCH_URL = "https://clinicaltrials.gov/api/v2/studies"
OPENFDA_FAERS_EVENT_URL = "https://api.fda.gov/drug/event.json"

LIVE_BIO_SOURCES: tuple[str, ...] = (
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
)

ALL_LIVE_BIO_SOURCES: tuple[str, ...] = LIVE_BIO_SOURCES

_PMID_LIST_RE = re.compile(r"^(?:PMID:\s*)?\d{5,10}(?:\s*[,;\s]\s*(?:PMID:\s*)?\d{5,10})*$", re.IGNORECASE)
_NCT_ID_RE = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
_NCI_ID_RE = re.compile(r"^NCI-\d{4}-\d{4,6}$", re.IGNORECASE)
_UUID_SETID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_CLINVAR_VID_RE = re.compile(r"^(?:ClinVar:|VCV0*)?(\d{1,12})$", re.IGNORECASE)
_PMCID_RE = re.compile(r"^PMC\d+$", re.IGNORECASE)
_RSID_RE = re.compile(r"^rs\d+$", re.IGNORECASE)
_GNOMAD_COORD_RE = re.compile(
    r"^(?:chr)?([1-9]|1\d|2[0-2]|X|Y|M|MT)[:\-](\d+)[:\-]([ACGTacgt]+)[:\->/]([ACGTacgt]+)$",
    re.IGNORECASE,
)
_UNIPROT_ACC_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$",
    re.IGNORECASE,
)
_ONCOKB_CNA_TYPES: frozenset[str] = frozenset({"AMPLIFICATION", "DELETION", "GAIN", "LOSS"})
_ONCOKB_SV_TYPES: frozenset[str] = frozenset({"FUSION", "DELETION", "DUPLICATION", "INVERSION", "TRANSLOCATION"})
_GENE_SYMBOL_CAND_RE = re.compile(r"^[A-Z][A-Z0-9-]{1,12}$")

DEFAULT_COMPACT_MAX_BYTES: int = 4096

_REQ_PRIOR_CHEMO_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:chemotherap\w*|temozolomide|\btmz\b|alkylat\w*|systemic\s+therap\w*|chemoradiat\w*|lomustine|\bccnu\b)\b",
    re.IGNORECASE,
)
_REQ_ENHANCING_PD_RE = re.compile(
    r"\b(?:contrast[- ]?enhanc\w*|measurable\s+enhancing|enhancing\s+(?:disease|lesion|tumor|progression)|"
    r"progressive\s+disease|radiographic\s+progression|recurrent|relapsed)\b",
    re.IGNORECASE,
)
_EXCL_PRIOR_INVEST_OR_VAX_RE = re.compile(
    r"\b(?:prior|previous|history\s+of|received|any|concurrent)\b.{0,120}\b"
    r"(?:vaccine|vaccination|vaccines|peptide\s+vaccine|neoantigen|investigational\s+(?:agent|drug|therapy|product|treatment)|"
    r"idh1?/?2?\s*inhibitor|vorasidenib|ivosidenib|olutasidenib)\b",
    re.IGNORECASE,
)
_CONCURRENT_ALKYLATOR_RE = re.compile(
    r"\b(?:temozolomide|\btmz\b|lomustine|\bccnu\b|carmustine|\bbcnu\b|procarbazine|cyclophosphamide|alkylating\s+agent)\b",
    re.IGNORECASE,
)
_PERMISSIVE_PRIOR_RE = re.compile(
    r"\b(?:could\s+have\s+received|may\s+have\s+received|allowed\s+to\s+have\s+received|"
    r"up\s+to\s+\d+\s+(?:prior\s+)?(?:lines?|regimens?)|optional(?:ly)?\s+prior)\b",
    re.IGNORECASE,
)
_NO_PRIOR_RT_GUARD_RE = re.compile(r"\bno\s+prior\s+(?:radiation|radiotherapy|chemotherap\w*|temozolomide|tmz)\b", re.IGNORECASE)


def _utf8_json_len(obj: Any, *, indent: Optional[int] = None) -> int:
    if indent is None:
        s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        s = json.dumps(obj, ensure_ascii=False, indent=indent)
    return len(s.encode("utf-8"))


def _truncate_str(text: str, max_chars: int) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_ctgov_study(
    study: Mapping[str, Any],
    *,
    brief_summary_max_chars: int = 400,
) -> dict[str, Any]:
    """Parse a raw ClinicalTrials.gov v2 study through `clinical_trials.py` into a compact structured card."""
    protocol = study.get("protocolSection") if isinstance(study.get("protocolSection"), Mapping) else {}
    ident = (protocol or {}).get("identificationModule") or {}
    status_mod = (protocol or {}).get("statusModule") or {}
    design_mod = (protocol or {}).get("designModule") or {}
    desc_mod = (protocol or {}).get("descriptionModule") or {}
    elig_mod = (protocol or {}).get("eligibilityModule") or {}
    arms_mod = (protocol or {}).get("armsInterventionsModule") or {}

    try:
        card = build_trial_eligibility_card(study)
        nct_id = card.nct_id
        title = card.title
        overall_status = card.overall_status
        interventions = list(card.interventions)
        us_sites = int(card.us_sites_count)
        us_recruiting_sites = int(card.us_recruiting_sites_count)
        total_recruiting_sites = int(card.total_recruiting_sites_count)
        global_recruiting_zero_us = bool(card.global_recruiting_zero_us_sites)
        countries = list(card.countries)
        inclusions = [str(x) for x in (card.inclusion_gates.get("all_inclusion_bullets") or [])]
        exclusions = list(card.all_exclusion_bullets)
        requires_prior_rt = bool(card.inclusion_gates.get("requires_prior_rt", False))
        requires_prior_tmz = bool(card.inclusion_gates.get("requires_prior_tmz", False))
        requires_prog = bool(card.inclusion_gates.get("requires_progression", False))
    except Exception:
        nct_id = str(ident.get("nctId") or study.get("nct_id") or "").strip().upper()
        title = str(ident.get("briefTitle") or ident.get("officialTitle") or study.get("title") or "").strip()
        overall_status = str(status_mod.get("overallStatus") or study.get("overall_status") or "UNKNOWN").strip().upper()
        raw_int = arms_mod.get("interventions") or []
        interventions = [
            f"{str(it.get('name')).strip()} ({str(it.get('type')).strip()})"
            if it.get("type")
            else str(it.get("name")).strip()
            for it in raw_int
            if isinstance(it, Mapping) and it.get("name")
        ]
        loc_mod = (protocol or {}).get("contactsLocationsModule") or {}
        locs = loc_mod.get("locations") or []
        loc_audit = _analyze_trial_locations(locs, overall_status)
        us_sites = int(loc_audit["us_sites_count"])
        us_recruiting_sites = int(loc_audit["us_recruiting_sites_count"])
        total_recruiting_sites = int(loc_audit["total_recruiting_sites_count"])
        global_recruiting_zero_us = bool(loc_audit["global_recruiting_zero_us_sites"])
        countries = list(loc_audit["countries"])
        criteria_text = str(elig_mod.get("eligibilityCriteria") or study.get("eligibility_criteria") or "")
        inclusions, exclusions = parse_eligibility_criteria(criteria_text)
        requires_prior_rt = any(
            not _NO_PRIOR_RT_GUARD_RE.search(b)
            and re.search(r"\b(?:prior|previous|completed|received|after|following)\b.{0,80}\b(?:radiation|radiotherapy|chemoradiat\w*|\brt\b)\b", b, re.IGNORECASE)
            for b in inclusions
        )
        requires_prior_tmz = False
        requires_prog = any(
            _REQ_ENHANCING_PD_RE.search(_NEGATED_PROGRESSION_RE.sub("", b)) for b in inclusions
        ) or bool(_REQ_ENHANCING_PD_RE.search(_NEGATED_PROGRESSION_RE.sub("", title)))

    phases_raw = design_mod.get("phases") if isinstance(design_mod, Mapping) else None
    if isinstance(phases_raw, list) and phases_raw:
        phase = "/".join(str(p).strip() for p in phases_raw if str(p).strip())
    elif isinstance(phases_raw, str) and phases_raw.strip():
        phase = phases_raw.strip()
    else:
        phase = "UNSPECIFIED"

    requires_prior_chemo = requires_prior_tmz or any(
        (not _NO_PRIOR_RT_GUARD_RE.search(b))
        and (not _PERMISSIVE_PRIOR_RE.search(b))
        and bool(_REQ_PRIOR_CHEMO_RE.search(b))
        for b in inclusions
    )
    requires_enhancing_pd = requires_prog or any(
        bool(_REQ_ENHANCING_PD_RE.search(_NEGATED_PROGRESSION_RE.sub("", b))) for b in inclusions
    )
    excludes_prior_investigational_or_vaccine = any(
        bool(_EXCL_PRIOR_INVEST_OR_VAX_RE.search(b)) for b in exclusions
    )

    arm_texts: list[str] = list(interventions)
    arm_labels: list[str] = []
    for arm in (arms_mod.get("armGroups") or []) if isinstance(arms_mod, Mapping) else []:
        if isinstance(arm, Mapping):
            lbl = str(arm.get("label") or "").strip()
            if lbl:
                arm_labels.append(_truncate_str(lbl, 90))
            arm_texts.append(lbl)
            arm_texts.append(str(arm.get("description") or ""))
    brief_raw = str((desc_mod.get("briefSummary") if isinstance(desc_mod, Mapping) else "") or "")
    arm_blob = " ".join([*arm_texts, title, brief_raw[:400]])
    concurrent_alkylator = bool(_CONCURRENT_ALKYLATOR_RE.search(arm_blob))

    # Universal oncology disease-setting & status flags aligned with `clinical_trials.classify_ctgov_status`
    is_actively_recruiting, status_alert = classify_ctgov_status(overall_status)
    inc_blob = " ".join(inclusions)
    exc_blob = " ".join(exclusions)
    setting_blob = " ".join([title, brief_raw[:500], " ".join(arm_labels), inc_blob[:2000]])
    disease_setting_flags: list[str] = []
    if re.search(r"\b(?:neoadjuvant|upfront[\s-]?resectable|pre[\s-]?operative)\b", setting_blob, re.IGNORECASE):
        disease_setting_flags.append("neoadjuvant_or_resectable")
    if re.search(r"\b(?:adjuvant|post[\s-]?resection|curative[\s-]?intent\s+resect\w*|resected\s+(?:stage|disease|tumor|cancer))\b", setting_blob, re.IGNORECASE):
        disease_setting_flags.append("adjuvant_or_resected")
    if re.search(
        r"\b(?:first[\s-]?line|1l[\s-]?only|treatment[\s-]?naive|no\s+prior\s+(?:systemic\s+)?(?:therap\w*|treatment\w*)\s+for\s+(?:unresectable|metastatic|advanced))\b",
        f"{setting_blob} {exc_blob[:1500]}",
        re.IGNORECASE,
    ):
        disease_setting_flags.append("first_line_or_treatment_naive_cohort")
    if re.search(r"\b(?:metastatic|unresectable|locally\s+advanced|recurrent|stage\s+iv)\b", setting_blob, re.IGNORECASE):
        disease_setting_flags.append("metastatic_or_unresectable")
    if requires_prior_rt:
        disease_setting_flags.append("requires_prior_radiotherapy")
    if requires_prior_chemo:
        disease_setting_flags.append("requires_prior_systemic_therapy")

    _KEY_EXCL_RE = re.compile(
        r"\b(?:prior\s+(?:systemic|therap\w*|treatment|radiation|radiotherap\w*|chemotherap\w*|immunotherap\w*|parp|tki|inhibitor|vaccine|investigational)|"
        r"no\s+prior|treatment[\s-]?naive|resectable|adjuvant|neoadjuvant|metastatic|"
        r"dpd|dpyd|ugt1a1|g6pd|qtc|lvef|brain\s+metastas\w*|cns\s+metastas\w*|leptomeningeal|autoimmune|interstitial\s+lung|ild|pneumonitis)\b",
        re.IGNORECASE,
    )
    key_exclusion_highlights: list[str] = []
    for bullet in exclusions:
        b_clean = " ".join(str(bullet).split()).strip()
        if b_clean and _KEY_EXCL_RE.search(b_clean):
            key_exclusion_highlights.append(_truncate_str(b_clean, 140))
            if len(key_exclusion_highlights) >= 6:
                break

    acronym = str(ident.get("acronym") or study.get("acronym") or "").strip()
    card_dict: dict[str, Any] = {
        "nct_id": nct_id,
        "title": _truncate_str(title, 220),
        "overall_status": overall_status,
        "is_actively_recruiting": is_actively_recruiting,
        "phase": phase,
        "interventions": interventions[:12],
        "requires_prior_rt": bool(requires_prior_rt),
        "requires_prior_chemo": bool(requires_prior_chemo),
        "requires_enhancing_pd": bool(requires_enhancing_pd),
        "excludes_prior_investigational_or_vaccine": bool(excludes_prior_investigational_or_vaccine),
        "concurrent_alkylator": bool(concurrent_alkylator),
        "us_sites": us_sites,
        "us_recruiting_sites_count": us_recruiting_sites,
        "total_recruiting_sites_count": total_recruiting_sites,
        "global_recruiting_zero_us_sites": global_recruiting_zero_us,
        "countries": countries[:20],
        "brief_summary": _truncate_str(brief_raw, min(400, max(0, int(brief_summary_max_chars)))),
    }
    if status_alert:
        card_dict["status_alert"] = status_alert
    if disease_setting_flags:
        card_dict["disease_setting_flags"] = disease_setting_flags
    if arm_labels:
        card_dict["arm_labels"] = arm_labels[:6]
    if key_exclusion_highlights:
        card_dict["key_exclusion_highlights"] = key_exclusion_highlights
    if acronym:
        card_dict["acronym"] = acronym
    return card_dict


def _join_label_section(val: Any) -> str:
    if isinstance(val, list):
        return " ".join(" ".join(str(x).split()) for x in val if x).strip()
    if isinstance(val, str):
        return " ".join(val.split()).strip()
    return ""


def summarize_openfda_label(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact an openFDA drug label payload cleanly to Boxed Warning + Sections 1/2/4/5/7/8/12 + `ddi_separation` (<= max_bytes).

    Truncation priority preserves safety-critical sections first:
    `boxed_warning`, `section_4_contraindications`, `ddi_separation`, `section_1_indications`,
    `section_2_dosage`, `section_5_warnings`, then `section_7_drug_interactions`,
    `section_8_specific_populations`, and `section_12_clinical_pharmacology`.
    """
    raw_first: Mapping[str, Any] = {}
    raw_results = payload.get("results")
    if isinstance(raw_results, list) and raw_results and isinstance(raw_results[0], Mapping):
        raw_first = raw_results[0]

    def _pick_section(*keys: str) -> str:
        for k in keys:
            val = payload.get(k)
            joined = _join_label_section(val)
            if joined:
                return joined
        for k in keys:
            val = raw_first.get(k)
            joined = _join_label_section(val)
            if joined:
                return joined
        return ""

    boxed = _pick_section("boxed_warning")
    sec1 = _pick_section("indications_and_usage", "section_1_indications")
    sec2 = _pick_section("dosage_and_administration", "section_2_dosage")
    sec4 = _pick_section("contraindications", "section_4_contraindications")
    sec5 = _pick_section("warnings_and_precautions", "warnings_and_cautions", "section_5_warnings")
    sec7 = _pick_section("drug_interactions", "section_7_drug_interactions")
    sec8 = _pick_section("use_in_specific_populations", "section_8_specific_populations")
    sec12 = _pick_section("clinical_pharmacology", "section_12_clinical_pharmacology")

    ddi_raw: Mapping[str, Any]
    if isinstance(payload.get("ddi_separation"), Mapping):
        ddi_raw = payload["ddi_separation"]
    elif any((sec7, sec12, sec2, raw_first)):
        ddi_raw = parse_fda_label_ddi(
            payload,
            drug_name=str(payload.get("drug_name") or payload.get("query") or "") or None,
        ).model_dump(mode="json")
    else:
        ddi_raw = {}

    ddi_compact: dict[str, Any] = {
        "drug_name": ddi_raw.get("drug_name") or payload.get("drug_name") or payload.get("query") or "",
        "tested_negative_substrates": list(ddi_raw.get("tested_negative_substrates") or []),
        "in_vitro_enzymes_flagged": list(ddi_raw.get("in_vitro_enzymes_flagged") or []),
        "has_gastric_ph_interaction": bool(ddi_raw.get("has_gastric_ph_interaction", False)),
        "gastric_ph_acid_reducing_interactions": [
            _truncate_str(str(s), 220)
            for s in (ddi_raw.get("gastric_ph_acid_reducing_interactions") or [])[:4]
        ],
        "clinical_pk_and_tested_negative_ddis": [
            _truncate_str(str(s), 220)
            for s in (ddi_raw.get("clinical_pk_and_tested_negative_ddis") or [])[:4]
        ],
        "in_vitro_enzyme_induction": [
            _truncate_str(str(s), 220)
            for s in (ddi_raw.get("in_vitro_enzyme_induction") or [])[:4]
        ],
    }
    if ddi_raw.get("transporters_flagged"):
        ddi_compact["transporters_flagged"] = list(ddi_raw.get("transporters_flagged") or [])[:8]
    if ddi_raw.get("victim_ddis"):
        ddi_compact["victim_ddis"] = [_truncate_str(str(s), 180) for s in (ddi_raw.get("victim_ddis") or [])[:3]]
    if ddi_raw.get("perpetrator_ddis"):
        ddi_compact["perpetrator_ddis"] = [_truncate_str(str(s), 180) for s in (ddi_raw.get("perpetrator_ddis") or [])[:3]]

    base: dict[str, Any] = {
        "source": "openfda_label",
        "query": payload.get("query") or payload.get("drug_name") or "",
        "drug_name": payload.get("drug_name") or payload.get("query") or "",
        "generic_names": list(payload.get("generic_names") or [])[:4],
        "brand_names": list(payload.get("brand_names") or [])[:4],
        "ddi_separation": ddi_compact,
    }
    if payload.get("cached_full_path"):
        base["cached_full_path"] = payload["cached_full_path"]

    def _with_sections(
        target: dict[str, Any],
        caps: tuple[int, int, int, int, int, int, int, int],
    ) -> dict[str, Any]:
        c_box, c_s4, c_s1, c_s2, c_s5, c_s7, c_s8, c_s12 = caps
        cand = dict(target)
        cand["boxed_warning"] = _truncate_str(boxed, c_box)
        cand["section_1_indications"] = _truncate_str(sec1, c_s1)
        cand["section_2_dosage"] = _truncate_str(sec2, c_s2)
        cand["section_4_contraindications"] = _truncate_str(sec4, c_s4)
        cand["section_5_warnings"] = _truncate_str(sec5, c_s5)
        cand["section_7_drug_interactions"] = _truncate_str(sec7, c_s7)
        cand["section_8_specific_populations"] = _truncate_str(sec8, c_s8)
        cand["section_12_clinical_pharmacology"] = _truncate_str(sec12, c_s12)
        return cand

    # Priority-weighted sizing tiers: (boxed, sec4_contra, sec1_ind, sec2_dose, sec5_warn, sec7_ddi, sec8_pop, sec12_pk)
    priority_tiers: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
        (600, 480, 460, 420, 420, 360, 320, 320),
        (520, 400, 360, 320, 320, 260, 220, 220),
        (440, 340, 300, 250, 250, 200, 170, 160),
        (360, 280, 240, 190, 190, 150, 120, 110),
        (280, 220, 180, 140, 140, 100, 80, 70),
        (200, 160, 130, 95, 95, 65, 50, 40),
        (140, 110, 85, 60, 60, 40, 25, 20),
    )
    for caps in priority_tiers:
        candidate = _with_sections(base, caps)
        if _utf8_json_len(candidate) <= max_bytes:
            return candidate

    # Tight budget tier: shrink DDI prose arrays while keeping boxed/contraindications/ddi_separation flags
    base["ddi_separation"] = {
        "drug_name": ddi_compact["drug_name"],
        "tested_negative_substrates": ddi_compact["tested_negative_substrates"][:8],
        "in_vitro_enzymes_flagged": ddi_compact["in_vitro_enzymes_flagged"][:8],
        "has_gastric_ph_interaction": ddi_compact["has_gastric_ph_interaction"],
        "gastric_ph_acid_reducing_interactions": [
            _truncate_str(s, 120) for s in ddi_compact["gastric_ph_acid_reducing_interactions"][:2]
        ],
        "clinical_pk_and_tested_negative_ddis": [
            _truncate_str(s, 120) for s in ddi_compact["clinical_pk_and_tested_negative_ddis"][:2]
        ],
        "in_vitro_enzyme_induction": [
            _truncate_str(s, 120) for s in ddi_compact["in_vitro_enzyme_induction"][:2]
        ],
    }
    tight_tiers: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
        (160, 120, 90, 70, 70, 45, 30, 25),
        (100, 80, 60, 40, 40, 25, 0, 0),
        (60, 45, 30, 20, 20, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, 0),
    )
    for caps in tight_tiers:
        candidate = _with_sections(base, caps)
        if _utf8_json_len(candidate) <= max_bytes:
            return candidate

    # Ultra-tight budget fallback: preserve all section keys while respecting max_bytes
    fallback = _with_sections(base, (0, 0, 0, 0, 0, 0, 0, 0))
    fallback["ddi_separation"] = {
        "drug_name": _truncate_str(str(ddi_compact.get("drug_name") or ""), 40),
        "tested_negative_substrates": ddi_compact["tested_negative_substrates"][:2],
        "in_vitro_enzymes_flagged": ddi_compact["in_vitro_enzymes_flagged"][:2],
        "has_gastric_ph_interaction": ddi_compact["has_gastric_ph_interaction"],
        "gastric_ph_acid_reducing_interactions": [],
        "clinical_pk_and_tested_negative_ddis": [],
        "in_vitro_enzyme_induction": [],
    }
    if _utf8_json_len(fallback) <= max_bytes:
        return fallback

    fallback.pop("cached_full_path", None)
    fallback["generic_names"] = []
    fallback["brand_names"] = []
    fallback["ddi_separation"] = {}
    fallback["query"] = _truncate_str(str(fallback.get("query") or ""), 32)
    fallback["drug_name"] = _truncate_str(str(fallback.get("drug_name") or ""), 32)
    if _utf8_json_len(fallback) <= max_bytes:
        return fallback

    minimal_all: dict[str, Any] = {
        "source": "openfda_label",
        "drug_name": _truncate_str(str(fallback.get("drug_name") or ""), 16),
        "boxed_warning": "",
        "section_1_indications": "",
        "section_2_dosage": "",
        "section_4_contraindications": "",
        "section_5_warnings": "",
        "section_7_drug_interactions": "",
        "section_8_specific_populations": "",
        "section_12_clinical_pharmacology": "",
    }
    if _utf8_json_len(minimal_all) <= max_bytes:
        return minimal_all

    minimal_no_name = {k: v for k, v in minimal_all.items() if k != "drug_name"}
    if _utf8_json_len(minimal_no_name) <= max_bytes:
        return minimal_no_name

    return {
        "source": "openfda_label",
        "section_2_dosage": "",
        "section_5_warnings": "",
        "section_7_drug_interactions": "",
        "section_12_clinical_pharmacology": "",
    }


def _shrink_obj_strings(obj: Any, max_str_len: int, max_list_len: int) -> Any:
    if isinstance(obj, str):
        return _truncate_str(obj, max_str_len)
    if isinstance(obj, list):
        return [_shrink_obj_strings(item, max_str_len, max_list_len) for item in obj[:max_list_len]]
    if isinstance(obj, Mapping):
        return {
            str(k): _shrink_obj_strings(v, max_str_len, max_list_len)
            for k, v in obj.items()
            if str(k) not in {"raw", "raw_esearch", "abstract_inverted_index", "study"}
        }
    return obj


def compact_response_payload(
    payload: Mapping[str, Any],
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact any `bio-query` or `case-query` JSON payload cleanly to `<= max_bytes` UTF-8 bytes.

    Source-aware compaction:
      - `ctgov`: structured `TrialEligibilityCard` summary + cleanly trimmed `eligibility_criteria`
        in `study` mode (dropping 30-40 KB raw `study` JSON while staying `<= max_bytes`).
      - `openfda_label`: compact Sections 2/5/7/12 + `ddi_separation` (dropping raw SPL HTML/tables).
      - All other sources: drops redundant raw blobs and trims long prose/lists cleanly while
        preserving top-level metadata and structured identifiers.
    """
    budget = max(256, int(max_bytes))
    src = str(payload.get("source") or "").strip().lower()

    if src == "openfda_label":
        return summarize_openfda_label(payload, max_bytes=budget)

    if src in PRECISION_ONCOLOGY_SOURCES:
        compacted = summarize_precision_oncology_payload(payload, max_bytes=budget)
        if payload.get("cached_full_path") and "cached_full_path" not in compacted:
            cand = {**compacted, "cached_full_path": payload["cached_full_path"]}
            if _utf8_json_len(cand) <= budget:
                compacted = cand
        return compacted

    if src == "ctgov":
        mode = str(payload.get("mode") or "").strip().lower()
        if mode == "study":
            raw_study = payload.get("study")
            if isinstance(raw_study, Mapping):
                card = summarize_ctgov_study(raw_study)
            elif isinstance(payload.get("trial_card_summary"), Mapping):
                card = dict(payload["trial_card_summary"])
            else:
                card = {
                    k: payload[k]
                    for k in (
                        "nct_id",
                        "title",
                        "overall_status",
                        "is_actively_recruiting",
                        "status_alert",
                        "disease_setting_flags",
                        "arm_labels",
                        "key_exclusion_highlights",
                        "phase",
                        "interventions",
                        "requires_prior_rt",
                        "requires_prior_chemo",
                        "requires_enhancing_pd",
                        "excludes_prior_investigational_or_vaccine",
                        "concurrent_alkylator",
                        "us_sites",
                        "us_recruiting_sites_count",
                        "total_recruiting_sites_count",
                        "global_recruiting_zero_us_sites",
                        "countries",
                        "brief_summary",
                        "acronym",
                    )
                    if k in payload
                }

            raw_elig = str(payload.get("eligibility_criteria") or "")
            if not raw_elig and isinstance(raw_study, Mapping):
                prot = raw_study.get("protocolSection")
                if isinstance(prot, Mapping):
                    elig_mod = prot.get("eligibilityModule")
                    if isinstance(elig_mod, Mapping):
                        raw_elig = str(elig_mod.get("eligibilityCriteria") or "")
            cleaned_elig = " ".join(raw_elig.split()).strip()
            prior_truncated = bool(payload.get("eligibility_criteria_truncated"))

            out: dict[str, Any] = {
                "source": "ctgov",
                "query": payload.get("query") or card.get("nct_id") or "",
                "mode": "study",
                **card,
            }
            if payload.get("cached_full_path"):
                out["cached_full_path"] = payload["cached_full_path"]

            # Reserve 2 bytes so CLI stdout (`print(compact_str)` + `\n`) stays strictly <= budget.
            target_bytes = max(256, budget - 2) if budget > 258 else budget

            if _utf8_json_len(out) > target_bytes:
                for bcap in (260, 160, 80, 0):
                    out["brief_summary"] = _truncate_str(str(out.get("brief_summary") or ""), bcap)
                    if _utf8_json_len(out) <= target_bytes:
                        break
            if _utf8_json_len(out) > target_bytes and "key_exclusion_highlights" in out:
                out["key_exclusion_highlights"] = list(out["key_exclusion_highlights"])[:3]
            if _utf8_json_len(out) > target_bytes and "arm_labels" in out:
                out["arm_labels"] = list(out["arm_labels"])[:3]
            if _utf8_json_len(out) > target_bytes:
                out["interventions"] = list(out.get("interventions") or [])[:5]
                out["countries"] = list(out.get("countries") or [])[:8]

            if cleaned_elig:
                full_cand = dict(out)
                full_cand["eligibility_criteria"] = cleaned_elig
                if prior_truncated:
                    full_cand["eligibility_criteria_truncated"] = True
                if _utf8_json_len(full_cand) <= target_bytes:
                    return full_cand

                # When eligibility_criteria exceeds target_bytes, preserve BOTH the head (Inclusion Criteria)
                # AND the Exclusion Criteria section so models never lose exclusion gates on compact calls.
                excl_match = re.search(r"\bexclusion\s+criteria\b", cleaned_elig, re.IGNORECASE)
                excl_pos = excl_match.start() if excl_match else -1

                def _slice_elig(total_chars: int) -> str:
                    if total_chars >= len(cleaned_elig):
                        return cleaned_elig
                    if excl_pos > 0 and excl_pos > int(total_chars * 0.55):
                        sep = " ... [EXCLUSION SECTION] "
                        avail = max(40, total_chars - len(sep))
                        head_cap = int(avail * 0.58)
                        tail_cap = max(20, avail - head_cap)
                        head_part = cleaned_elig[:head_cap].rstrip()
                        tail_part = _truncate_str(cleaned_elig[excl_pos:], tail_cap)
                        return f"{head_part}{sep}{tail_part}"
                    return _truncate_str(cleaned_elig, total_chars)

                lo, hi = 0, len(cleaned_elig)
                best_cand: Optional[dict[str, Any]] = None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    cand = dict(out)
                    cand["eligibility_criteria"] = _slice_elig(mid)
                    cand["eligibility_criteria_truncated"] = True
                    if _utf8_json_len(cand) <= target_bytes:
                        best_cand = cand
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best_cand is not None and best_cand.get("eligibility_criteria"):
                    return best_cand
            return out

        # Search mode
        studies_in = list(payload.get("studies") or [])
        cards = [
            summarize_ctgov_study(s) if isinstance(s, Mapping) and "protocolSection" in s else dict(s)
            for s in studies_in
            if isinstance(s, Mapping)
        ]
        out_search: dict[str, Any] = {
            "source": "ctgov",
            "query": payload.get("query") or "",
            "mode": "search",
            "count": int(payload.get("count", len(cards))),
            "studies": cards,
        }
        if payload.get("cached_full_path"):
            out_search["cached_full_path"] = payload["cached_full_path"]
        if _utf8_json_len(out_search) <= budget:
            return out_search
        for bcap in (240, 120, 60, 0):
            trimmed = []
            for c in cards:
                c2 = dict(c)
                if "brief_summary" in c2:
                    c2["brief_summary"] = _truncate_str(str(c2["brief_summary"] or ""), bcap)
                trimmed.append(c2)
            out_search["studies"] = trimmed
            if _utf8_json_len(out_search) <= budget:
                return out_search
        while len(out_search["studies"]) > 1 and _utf8_json_len(out_search) > budget:
            out_search["studies"] = out_search["studies"][:-1]
            out_search["truncated_studies"] = True
        if _utf8_json_len(out_search) > budget and out_search["studies"]:
            sole = dict(out_search["studies"][0])
            for key in ("key_exclusion_highlights", "arm_labels", "countries", "interventions"):
                if key in sole and _utf8_json_len(out_search) > budget:
                    sole[key] = list(sole[key])[:2]
                    out_search["studies"] = [sole]
            if _utf8_json_len(out_search) > budget and "title" in sole:
                sole["title"] = _truncate_str(str(sole["title"] or ""), 80)
                out_search["studies"] = [sole]
            if _utf8_json_len(out_search) > budget:
                out_search["studies"] = []
                out_search["truncated_studies"] = True
        return out_search

    # Generic payload: drop bulky raw keys first; if already within budget, return untouched!
    cleaned: dict[str, Any] = {
        str(k): v
        for k, v in payload.items()
        if str(k) not in {"raw", "raw_esearch", "abstract_inverted_index"}
    }
    if _utf8_json_len(cleaned) <= budget:
        return cleaned

    for max_s, max_l in (
        (600, 12),
        (360, 8),
        (220, 6),
        (140, 4),
        (90, 3),
        (60, 2),
        (40, 1),
    ):
        cand = _shrink_obj_strings(cleaned, max_str_len=max_s, max_list_len=max_l)
        if isinstance(cand, dict):
            cand["compact_truncated"] = True
            if _utf8_json_len(cand) <= budget:
                return cand

    # Guaranteed fallback <= budget
    minimal: dict[str, Any] = {}
    for k in ("source", "action", "query", "mode", "count", "nct_id", "cached_full_path"):
        if k in cleaned:
            val = cleaned[k]
            minimal[k] = _truncate_str(val, 60) if isinstance(val, str) else val
    minimal["compact_truncated"] = True
    if _utf8_json_len(minimal) > budget:
        for k in reversed(list(minimal.keys())):
            if k in {"source", "compact_truncated"}:
                continue
            minimal.pop(k, None)
            if _utf8_json_len(minimal) <= budget:
                break
    return minimal


def _extract_openfda_meta_total(payload: Any) -> Optional[int]:
    """Extract non-negative `meta.results.total` integer from an openFDA JSON envelope."""
    if not isinstance(payload, Mapping):
        return None
    meta = payload.get("meta")
    if not isinstance(meta, Mapping):
        return None
    results_meta = meta.get("results")
    if not isinstance(results_meta, Mapping):
        return None
    total_raw = results_meta.get("total")
    if total_raw is None:
        return None
    try:
        val = int(total_raw)
    except (TypeError, ValueError):
        return None
    return val if val >= 0 else None


def _safe_slug(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._-")
    if not cleaned:
        cleaned = "query"
    digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:10]
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    return f"{cleaned}_{digest}"


def _safe_id_token(raw_id: Any, *, max_len: int = 64) -> str:
    """Preserve clean alphanumeric IDs (PMID/NCT) while neutralizing path traversal characters."""
    text = str(raw_id or "").strip()
    if text and len(text) <= max_len and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", text):
        return text
    return _safe_slug(text or "unknown", max_len=min(48, max_len))


class LiveBioEvidenceFetcher:
    """Unified read-only biomedical evidence fetcher with safe credential vaulting and redacted caching.

    Wraps all 19 allowlisted read-only biomedical sources:
      - Core 11: NCBI E-utilities (PubMed + ClinVar), openFDA (Drug Label + FAERS), OpenAlex,
        ClinicalTrials.gov v2, Google DeepMind AlphaGenome, gnomAD v4, UniProtKB, GTEx v10/v8,
        and Europe PMC
      - Wave 2 precision-oncology 8: CIViC (CC0-1.0), CPIC, ClinPGx, Ensembl REST VEP &
        assembly map, cBioPortal, NLM DailyMed SPL, NCI Clinical Trials Search API v2, and
        opt-in non-commercial MSKCC OncoKB
    """

    def __init__(
        self,
        *,
        cache_dir: Optional[str | Path] = None,
        bio_cache_dir: Optional[str | Path] = None,
        cache_ttl_seconds: Optional[float] = None,
        host_cache_ttl_seconds: Optional[Mapping[str, Optional[float]]] = None,
        client: Optional[BioApiClient] = None,
        credential_store: Optional[CredentialStore] = None,
        offline_only: Optional[bool] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        resolved_cache = cache_dir if cache_dir is not None else bio_cache_dir
        self.cache_dir: Optional[Path] = Path(resolved_cache) if resolved_cache is not None else None
        self.credential_store = credential_store or (
            client.credential_store if client is not None else CredentialStore()
        )
        register_loaded_credentials(self.credential_store)

        http_cache_dir = (self.cache_dir / "http_cache") if self.cache_dir is not None else None
        if client is not None:
            self.client = client
            if http_cache_dir is None:
                http_cache_dir = client.cache_dir
        else:
            client_kwargs: dict[str, Any] = {
                "cache_dir": http_cache_dir,
                "credential_store": self.credential_store,
                "offline_only": offline_only if offline_only is not None else (False if transport is not None else None),
            }
            if cache_ttl_seconds is not None:
                client_kwargs["cache_ttl_seconds"] = cache_ttl_seconds
            if host_cache_ttl_seconds is not None:
                client_kwargs["host_cache_ttl_seconds"] = host_cache_ttl_seconds
            if transport is not None:
                client_kwargs["http_client"] = httpx.Client(transport=transport, follow_redirects=False)
            self.client = BioApiClient(**client_kwargs)

        po_offline_only: Optional[bool]
        if offline_only is not None:
            po_offline_only = bool(offline_only)
        elif transport is not None:
            po_offline_only = None
        elif client is not None:
            po_offline_only = client.offline_only
        else:
            po_offline_only = None

        po_common_kwargs: dict[str, Any] = {
            "transport": transport,
            "cache_dir": http_cache_dir,
            "cache_ttl_seconds": self.client.cache_ttl_seconds,
            "host_cache_ttl_seconds": self.client.host_cache_ttl_seconds,
            "rate_limiter": self.client.rate_limiter,
            "offline_only": po_offline_only,
        }

        self.pubmed = PubMedEuropePmcClient(self.client)
        self.clinvar_gnomad = ClinVarGnomadClient(self.client)
        self.openfda = OpenFdaClient(self.client)
        self.openalex = OpenAlexClient(self.client)
        self.ctgov = ClinicalTrialsClient(self.client)
        self.uniprot = UniProtClient(self.client)
        self.gtex = GtexClient(self.client)
        self.alphagenome = AlphaGenomeClient(
            bio_client=self.client,
            credential_store=self.credential_store,
        )
        self.civic = CivicClient(**po_common_kwargs)
        self.cpic = CpicClient(**po_common_kwargs)
        self.clinpgx = ClinPgxClient(**po_common_kwargs)
        self.ensembl = EnsemblRestClient(**po_common_kwargs)
        self.ensembl_vep = self.ensembl
        self.cbioportal = CBioPortalClient(**po_common_kwargs)
        self.dailymed = DailyMedClient(**po_common_kwargs)
        self.nci_trials = NciTrialsClient(
            credential_store=self.credential_store,
            **po_common_kwargs,
        )
        self.oncokb = OncoKbClient(
            credential_store=self.credential_store,
            **po_common_kwargs,
        )
        self._precision_clients: tuple[Any, ...] = (
            self.civic,
            self.cpic,
            self.clinpgx,
            self.ensembl,
            self.cbioportal,
            self.dailymed,
            self.nci_trials,
            self.oncokb,
        )

    def close(self) -> None:
        """Close the underlying `BioApiClient` and precision-oncology HTTP resources, if any."""
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            close_fn()
        for sub_client in self._precision_clients:
            sub_close = getattr(sub_client, "close", None)
            if callable(sub_close):
                sub_close()

    def __enter__(self) -> "LiveBioEvidenceFetcher":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _write_evidence_cache(self, subdir: str, filename: str, payload: Any) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_subdir = _safe_id_token(subdir)
        raw_name = Path(filename).name
        if (
            not raw_name
            or raw_name != filename
            or raw_name in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raw_name = f"{_safe_slug(filename)}.json"
        target_dir = (self.cache_dir / safe_subdir).resolve()
        out_path = (target_dir / raw_name).resolve()
        if not out_path.is_relative_to(target_dir):
            raise ValueError(f"Refusing evidence cache write outside {target_dir}: {filename!r}")
        safe_payload = redact_obj(payload)
        atomic_write_json(out_path, safe_payload)
        return out_path

    def query(
        self,
        source: str,
        query: str,
        *,
        limit: int = 5,
        compact: bool = False,
        max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Dispatch a read-only biomedical query, write redacted evidence cache, and return clean JSON."""
        src = source.strip().lower()
        q = query.strip()
        if not q:
            raise ValueError("Bio-API query must be a non-empty string")
        lim = max(1, int(limit))

        if src == "ncbi_pubmed":
            result = self._query_ncbi_pubmed(q, limit=lim, **kwargs)
        elif src == "ncbi_clinvar":
            result = self._query_ncbi_clinvar(q, limit=lim)
        elif src == "openfda_label":
            result = self._query_openfda_label(q, limit=lim)
        elif src == "openfda_faers":
            result = self._query_openfda_faers(q, limit=lim, **kwargs)
        elif src == "openalex":
            result = self._query_openalex(q, limit=lim, **kwargs)
        elif src == "ctgov":
            result = self._query_ctgov(q, limit=lim)
        elif src == "alphagenome":
            result = self._query_alphagenome(q, **kwargs)
        elif src == "gnomad":
            result = self._query_gnomad(q, limit=lim, **kwargs)
        elif src == "uniprot":
            result = self._query_uniprot(q, limit=lim)
        elif src == "gtex":
            result = self._query_gtex(q, limit=lim)
        elif src == "europepmc":
            result = self._query_europepmc(q, limit=lim, **kwargs)
        elif src == "civic":
            result = self._query_civic(q, limit=lim, **kwargs)
        elif src == "cpic":
            result = self._query_cpic(q, limit=lim, **kwargs)
        elif src == "clinpgx":
            result = self._query_clinpgx(q, limit=lim, **kwargs)
        elif src == "ensembl_vep":
            result = self._query_ensembl_vep(q, **kwargs)
        elif src == "cbioportal":
            result = self._query_cbioportal(q, limit=lim, **kwargs)
        elif src == "dailymed":
            result = self._query_dailymed(q, limit=lim, **kwargs)
        elif src == "nci_trials":
            result = self._query_nci_trials(q, limit=lim, **kwargs)
        elif src == "oncokb":
            result = self._query_oncokb(q, **kwargs)
        else:
            raise ValueError(
                f"Unsupported bio-query source {source!r}; expected one of {list(LIVE_BIO_SOURCES)}"
            )

        redacted = redact_obj(result)
        if compact:
            return compact_response_payload(redacted, max_bytes=max_bytes)
        return redacted

    @staticmethod
    def _tag_and_quarantine_literature_items(
        items: Sequence[Mapping[str, Any]],
        *,
        filter_retracted: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
        """Annotate retraction/preprint/expression-of-concern warnings and quarantine retracted search hits."""
        kept: list[dict[str, Any]] = []
        retracted_quarantined: list[dict[str, Any]] = []
        preprint_count = 0
        eoc_count = 0
        for raw_item in items:
            item = dict(raw_item)
            warnings: list[str] = []
            is_ret = bool(item.get("is_retracted", False))
            is_prep = bool(item.get("is_preprint", False))
            has_eoc = bool(item.get("has_expression_of_concern", False))
            if is_ret:
                item["quarantined_retracted"] = True
                warnings.append("RETRACTED_PUBLICATION_DO_NOT_CITE")
            if has_eoc:
                eoc_count += 1
                warnings.append("EXPRESSION_OF_CONCERN")
            if is_prep:
                preprint_count += 1
                warnings.append("UNPEER_REVIEWED_PREPRINT")
            if warnings:
                item["evidence_warning"] = ";".join(warnings)
            if is_ret and filter_retracted:
                retracted_quarantined.append(item)
            else:
                kept.append(item)
        return kept, retracted_quarantined, preprint_count, eoc_count

    def _query_ncbi_pubmed(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        fetch_abstracts = bool(kwargs.get("fetch_abstracts", True))
        include_retracted = bool(kwargs.get("include_retracted", False))
        if _PMID_LIST_RE.fullmatch(q):
            raw_articles = self.pubmed.fetch_pubmed_abstracts(q)
            articles, quarantined, preprints, eocs = self._tag_and_quarantine_literature_items(
                raw_articles,
                filter_retracted=False,
            )
            pmids = [a["pmid"] for a in articles if a.get("pmid") and not a.get("is_retracted")]
            retracted_pmids = [a["pmid"] for a in articles if a.get("pmid") and a.get("is_retracted")]
            payload: dict[str, Any] = {
                "source": "ncbi_pubmed",
                "query": q,
                "mode": "pmid_lookup",
                "count": len(articles),
                "pmids": pmids,
                "articles": articles,
                "retracted_count": len(retracted_pmids),
                "preprint_count": preprints,
            }
            if retracted_pmids:
                payload["retracted_pmids"] = retracted_pmids
            if eocs:
                payload["expression_of_concern_count"] = eocs
            for art in articles:
                if art.get("pmid"):
                    self._write_evidence_cache("pubmed", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
            return payload

        search_res = self.pubmed.search_pubmed(q, retmax=limit)
        pmids = list(search_res["pmids"][:limit])
        articles = []
        quarantined_articles: list[dict[str, Any]] = []
        preprints = 0
        eocs = 0
        if fetch_abstracts and pmids:
            fetched = self.pubmed.fetch_pubmed_abstracts(pmids)
            articles, quarantined_articles, preprints, eocs = self._tag_and_quarantine_literature_items(
                fetched,
                filter_retracted=not include_retracted,
            )
            retracted_pmid_set = {str(a.get("pmid")) for a in quarantined_articles if a.get("pmid")}
            if retracted_pmid_set and not include_retracted:
                pmids = [p for p in pmids if str(p) not in retracted_pmid_set]
            for art in [*articles, *quarantined_articles]:
                if art.get("pmid"):
                    self._write_evidence_cache("pubmed", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
        payload = {
            "source": "ncbi_pubmed",
            "query": q,
            "mode": "search",
            "count": search_res["count"],
            "pmids": pmids,
            "articles": articles,
            "retracted_count": len(quarantined_articles),
            "preprint_count": preprints,
        }
        if quarantined_articles:
            payload["retracted_quarantined"] = quarantined_articles
        if eocs:
            payload["expression_of_concern_count"] = eocs
        self._write_evidence_cache("pubmed", f"search_{_safe_slug(q)}.json", payload)
        return payload

    def _query_ncbi_clinvar(self, q: str, *, limit: int) -> dict[str, Any]:
        vid_match = _CLINVAR_VID_RE.fullmatch(q)
        if vid_match:
            vid = vid_match.group(1)
            rec = self.clinvar_gnomad.fetch_clinvar_variant(vid)
            payload = {
                "source": "ncbi_clinvar",
                "query": q,
                "mode": "variation_id",
                "variation_ids": [vid],
                "records": [rec.model_dump(mode="json")],
            }
            self._write_evidence_cache("clinvar", f"clinvar_{vid}.json", payload)
            return payload

        res = self.clinvar_gnomad.search_clinvar_variant(q, retmax=limit)
        payload = {
            "source": "ncbi_clinvar",
            "query": q,
            "mode": "search",
            "count": res["count"],
            "variation_ids": res["variation_ids"],
            "records": res["records"],
        }
        self._write_evidence_cache("clinvar", f"search_{_safe_slug(q)}.json", payload)
        return payload

    def _query_openfda_label(self, q: str, *, limit: int) -> dict[str, Any]:
        res = self.openfda.fetch_openfda_label(q, limit=limit)
        raw_envelope = res.get("raw") if isinstance(res, Mapping) else None
        raw_first: Mapping[str, Any] = {}
        if isinstance(raw_envelope, Mapping):
            raw_results = raw_envelope.get("results")
            if isinstance(raw_results, list) and raw_results and isinstance(raw_results[0], Mapping):
                raw_first = raw_results[0]

        def _extract_raw_list(field_key: str) -> list[str]:
            val = raw_first.get(field_key)
            if isinstance(val, list):
                return [str(x) for x in val if x]
            if isinstance(val, str) and val.strip():
                return [val]
            return []

        payload: dict[str, Any] = {
            "source": "openfda_label",
            "query": q,
            **{k: v for k, v in res.items() if k != "raw"},
        }
        # Ensure safety-critical sections are populated from raw SPL JSON when omitted in pre-extracted summary
        if not payload.get("warnings_and_precautions"):
            w_caut = _extract_raw_list("warnings_and_cautions")
            if w_caut:
                payload["warnings_and_precautions"] = w_caut
        for extra_key in (
            "boxed_warning",
            "indications_and_usage",
            "contraindications",
            "use_in_specific_populations",
        ):
            if not payload.get(extra_key):
                extracted = _extract_raw_list(extra_key)
                if extracted:
                    payload[extra_key] = extracted

        # Always cache FULL raw openFDA JSON on disk so verbatim quotes verify 100%
        cache_record = dict(payload)
        if raw_envelope is not None:
            cache_record["raw"] = raw_envelope
        cached_path = self._write_evidence_cache("openfda", f"label_{_safe_slug(q.lower())}.json", cache_record)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_openfda_faers(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        res = self.openfda.fetch_openfda_faers(q, reactions=kwargs.get("reactions"), limit=limit)
        payload = {"source": "openfda_faers", "query": q, **{k: v for k, v in res.items() if k != "raw"}}

        drug_upper = OpenFdaClient._escape_lucene(q.strip().upper())
        total_drug_reports: Optional[int] = None
        background_total_reports: Optional[int] = None
        primary_suspect_filtered = False

        ps_search = f'patient.drug.medicinalproduct:"{drug_upper}" AND patient.drug.drugcharacterization:"1"'
        legacy_search = f'patient.drug.medicinalproduct:"{drug_upper}"'
        try:
            drug_meta = self.client.get_json(
                OPENFDA_FAERS_EVENT_URL,
                params={
                    "search": ps_search,
                    "limit": 1,
                },
            )
            total_drug_reports = _extract_openfda_meta_total(drug_meta)
            primary_suspect_filtered = True
        except OfflineCacheMissError:
            try:
                drug_meta = self.client.get_json(
                    OPENFDA_FAERS_EVENT_URL,
                    params={
                        "search": legacy_search,
                        "limit": 1,
                    },
                )
                total_drug_reports = _extract_openfda_meta_total(drug_meta)
            except (OfflineCacheMissError, BioApiError):
                total_drug_reports = None
        except BioApiError:
            total_drug_reports = None
        payload["primary_suspect_drugcharacterization_1"] = primary_suspect_filtered

        try:
            bg_meta = self.client.get_json(
                OPENFDA_FAERS_EVENT_URL,
                params={"limit": 1},
            )
            background_total_reports = _extract_openfda_meta_total(bg_meta)
        except (OfflineCacheMissError, BioApiError):
            background_total_reports = None

        raw_top = payload.get("top_reactions")
        enriched_top: list[dict[str, Any]] = []
        contingency_rows: list[dict[str, Any]] = []

        if isinstance(raw_top, list):
            for item in raw_top:
                if not isinstance(item, Mapping):
                    continue
                entry = dict(item)
                term = str(entry.get("term") or "").strip()
                try:
                    a_val = max(0, int(entry.get("count") or 0))
                except (TypeError, ValueError):
                    a_val = 0

                if (
                    term
                    and total_drug_reports is not None
                    and background_total_reports is not None
                ):
                    term_escaped = OpenFdaClient._escape_lucene(term)
                    try:
                        term_meta = self.client.get_json(
                            OPENFDA_FAERS_EVENT_URL,
                            params={
                                "search": f'patient.reaction.reactionmeddrapt.exact:"{term_escaped}"',
                                "limit": 1,
                            },
                        )
                        bg_count = _extract_openfda_meta_total(term_meta)
                    except (OfflineCacheMissError, BioApiError):
                        bg_count = None

                    if bg_count is not None:
                        entry["background_count"] = bg_count
                        b_val = max(0, total_drug_reports - a_val)
                        c_val = max(0, bg_count - a_val)
                        d_val = max(0, background_total_reports - total_drug_reports - c_val)
                        contingency_rows.append(
                            {
                                "preferred_term": term,
                                "a_drug_event": a_val,
                                "b_drug_other": b_val,
                                "c_other_event": c_val,
                                "d_other_other": d_val,
                            }
                        )
                enriched_top.append(entry)

            payload["top_reactions"] = enriched_top

        if total_drug_reports is not None:
            payload["total_drug_reports"] = total_drug_reports
        if background_total_reports is not None:
            payload["background_total_reports"] = background_total_reports
        if contingency_rows:
            payload["contingency_rows"] = contingency_rows

        self._write_evidence_cache("openfda", f"faers_{_safe_slug(q.lower())}.json", payload)
        return payload

    def _query_openalex(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        include_retracted = bool(kwargs.get("include_retracted", False))
        q_low = q.lower()
        if q_low.startswith(
            ("10.", "doi:", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/")
        ):
            work = self.openalex.fetch_work_by_doi(q)
            tagged, _, preprints, _ = self._tag_and_quarantine_literature_items(
                [work.model_dump(mode="json")],
                filter_retracted=False,
            )
            work_dict = tagged[0]
            payload: dict[str, Any] = {
                "source": "openalex",
                "query": q,
                "mode": "doi",
                "works": [work_dict],
                "retracted_count": 1 if work_dict.get("is_retracted") else 0,
                "preprint_count": preprints,
            }
            self._write_evidence_cache("openalex", f"doi_{_safe_slug(work.doi or q)}.json", work_dict)
            return payload
        pubmed_url_m = re.match(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?$", q_low)
        if q_low.startswith("pmid:") or pubmed_url_m:
            pmid_q = f"PMID:{pubmed_url_m.group(1)}" if pubmed_url_m else q
            work = self.openalex.fetch_work_by_pmid(pmid_q)
            tagged, _, preprints, _ = self._tag_and_quarantine_literature_items(
                [work.model_dump(mode="json")],
                filter_retracted=False,
            )
            work_dict = tagged[0]
            payload = {
                "source": "openalex",
                "query": q,
                "mode": "pmid",
                "works": [work_dict],
                "retracted_count": 1 if work_dict.get("is_retracted") else 0,
                "preprint_count": preprints,
            }
            pmid_tok = _safe_id_token(work.pmid) if work.pmid else _safe_slug(q)
            self._write_evidence_cache("openalex", f"pmid_{pmid_tok}.json", work_dict)
            return payload

        works = self.openalex.search_works(q, per_page=limit, sort=kwargs.get("sort"))
        work_dicts, quarantined_works, preprints, _ = self._tag_and_quarantine_literature_items(
            [w.model_dump(mode="json") for w in works],
            filter_retracted=not include_retracted,
        )
        payload = {
            "source": "openalex",
            "query": q,
            "mode": "search",
            "count": len(work_dicts),
            "works": work_dicts,
            "retracted_count": len(quarantined_works),
            "preprint_count": preprints,
        }
        if quarantined_works:
            payload["retracted_quarantined"] = quarantined_works
        self._write_evidence_cache("openalex", f"search_{_safe_slug(q)}.json", payload)
        for wd in [*work_dicts, *quarantined_works]:
            if wd.get("pmid"):
                self._write_evidence_cache("openalex", f"pmid_{_safe_id_token(wd['pmid'])}.json", wd)
        return payload

    def _query_ctgov(self, q: str, *, limit: int) -> dict[str, Any]:
        if _NCT_ID_RE.fullmatch(q):
            nct_id = q.upper()
            study = self.ctgov.fetch_study(nct_id)
            cached_path = self._write_evidence_cache("trials", f"{nct_id}.json", study)
            protocol = study.get("protocolSection") if isinstance(study, Mapping) else {}
            elig_mod = (protocol or {}).get("eligibilityModule") or {}
            card_summary = summarize_ctgov_study(study if isinstance(study, Mapping) else {})
            out: dict[str, Any] = {
                "source": "ctgov",
                "query": nct_id,
                "mode": "study",
                **card_summary,
                "trial_card_summary": card_summary,
                "eligibility_criteria": elig_mod.get("eligibilityCriteria") or "",
                "study": study,
            }
            if cached_path is not None:
                out["cached_full_path"] = str(cached_path)
            return out

        raw = self.client.get_json(
            CTGOV_V2_SEARCH_URL,
            params={"query.term": q, "pageSize": limit},
        )
        studies_raw = raw.get("studies") if isinstance(raw, Mapping) else []
        summaries: list[dict[str, Any]] = []
        for study in studies_raw or []:
            if not isinstance(study, Mapping):
                continue
            protocol = study.get("protocolSection") if isinstance(study.get("protocolSection"), Mapping) else {}
            ident = (protocol or {}).get("identificationModule") or {}
            nct = str(ident.get("nctId") or "").strip().upper()
            if nct:
                self._write_evidence_cache("trials", f"{_safe_id_token(nct)}.json", study)
            summaries.append(summarize_ctgov_study(study))
        payload: dict[str, Any] = {
            "source": "ctgov",
            "query": q,
            "mode": "search",
            "count": len(summaries),
            "studies": summaries,
        }
        cached_path = self._write_evidence_cache("trials", f"search_{_safe_slug(q)}.json", raw if isinstance(raw, Mapping) else payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_alphagenome(self, q: str, **kwargs: Any) -> dict[str, Any]:
        ontology_terms = kwargs.get("ontology_terms")
        if isinstance(ontology_terms, str):
            ontology_terms = [t.strip() for t in ontology_terms.split(",") if t.strip()]
        track_types = kwargs.get("track_types")
        if isinstance(track_types, str):
            track_types = [t.strip() for t in track_types.split(",") if t.strip()]
        res = self.alphagenome.score_variant(
            q,
            assembly=str(kwargs.get("assembly", "GRCh38")),
            ontology_terms=ontology_terms,
            include_lcl_proxy=bool(kwargs.get("include_lcl_proxy", True)),
            track_types=track_types,
            include_atlas_avi=bool(kwargs.get("include_atlas_avi", True)),
        )
        payload = {
            "source": "alphagenome",
            "query": q,
            "canonical_variant": res.variant_grch38,
            **res.model_dump(mode="json"),
        }
        self._write_evidence_cache("alphagenome", f"{_safe_slug(res.variant_grch38)}.json", payload)
        return payload

    def _query_gnomad(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        dataset = str(kwargs.get("dataset", "gnomad_r4"))
        if _RSID_RE.fullmatch(q):
            hits = self.clinvar_gnomad.search_gnomad_variant(q, dataset=dataset)
            variant_ids = [str(h["variant_id"]) for h in hits[:limit] if h.get("variant_id")]
            records: list[dict[str, Any]] = []
            for vid in variant_ids:
                rec = self.clinvar_gnomad.fetch_gnomad_v4(vid, dataset=dataset)
                records.append(rec.model_dump(mode="json"))
            payload: dict[str, Any] = {
                "source": "gnomad",
                "query": q,
                "mode": "rsid_search",
                "dataset": dataset,
                "variant_ids": variant_ids,
                "records": records,
            }
            if records:
                payload["record"] = records[0]
            self._write_evidence_cache("gnomad", f"rsid_{_safe_slug(q)}.json", payload)
            return payload

        norm_id = q
        m_coord = _GNOMAD_COORD_RE.fullmatch(q)
        if m_coord:
            chrom, pos, ref, alt = m_coord.groups()
            norm_id = f"{chrom.upper()}-{pos}-{ref.upper()}-{alt.upper()}"
        rec = self.clinvar_gnomad.fetch_gnomad_v4(norm_id, dataset=dataset)
        payload = {
            "source": "gnomad",
            "query": q,
            "mode": "variant",
            "normalized_variant_id": norm_id,
            "record": rec.model_dump(mode="json"),
        }
        self._write_evidence_cache("gnomad", f"{_safe_slug(norm_id)}.json", payload)
        return payload

    def _query_uniprot(self, q: str, *, limit: int) -> dict[str, Any]:
        if _UNIPROT_ACC_RE.fullmatch(q):
            acc = q.upper()
            entry: Optional[dict[str, Any]] = None
            try:
                entry = self.uniprot.fetch_protein_entry(acc)
            except BioApiError as exc:
                if isinstance(exc, OfflineCacheMissError) or (
                    "HTTP 400" not in str(exc) and "HTTP 404" not in str(exc)
                ):
                    raise
            if entry is not None:
                payload = {
                    "source": "uniprot",
                    "query": acc,
                    "mode": "accession",
                    **entry,
                }
                self._write_evidence_cache("uniprot", f"{_safe_slug(acc)}.json", payload)
                return payload

        records = self.uniprot.search_proteins(q, limit=limit)
        payload = {
            "source": "uniprot",
            "query": q,
            "mode": "search",
            "count": len(records),
            "records": records,
        }
        self._write_evidence_cache("uniprot", f"search_{_safe_slug(q)}.json", payload)
        return payload

    def _query_gtex(self, q: str, *, limit: int) -> dict[str, Any]:
        data = self.gtex.fetch_tissue_expression(q, top_n=max(5, limit))
        payload = {
            "source": "gtex",
            "query": q,
            **data,
        }
        self._write_evidence_cache("gtex", f"{_safe_slug(q)}.json", payload)
        return payload

    def _query_europepmc(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        include_retracted = bool(kwargs.get("include_retracted", False))
        if _PMCID_RE.fullmatch(q):
            pmcid = q.upper()
            xml_text = self.pubmed.fetch_fulltext_xml(pmcid)
            plain = strip_xml_tags(xml_text)
            payload: dict[str, Any] = {
                "source": "europepmc",
                "query": pmcid,
                "mode": "fulltext",
                "pmcid": pmcid,
                "fulltext_length": len(plain),
                "fulltext_excerpt": plain[:20_000],
            }
            self._write_evidence_cache("europepmc", f"{_safe_slug(pmcid)}_fulltext.json", payload)
            return payload

        raw = self.pubmed.search_europe_pmc(q, page_size=limit)
        hit_count, raw_articles = parse_europe_pmc_results(raw if isinstance(raw, Mapping) else {})
        articles, quarantined_articles, preprints, eocs = self._tag_and_quarantine_literature_items(
            raw_articles,
            filter_retracted=not include_retracted,
        )
        payload = {
            "source": "europepmc",
            "query": q,
            "mode": "search",
            "hit_count": hit_count,
            "count": len(articles),
            "articles": articles,
            "retracted_count": len(quarantined_articles),
            "preprint_count": preprints,
        }
        if quarantined_articles:
            payload["retracted_quarantined"] = quarantined_articles
        if eocs:
            payload["expression_of_concern_count"] = eocs
        self._write_evidence_cache("europepmc", f"search_{_safe_slug(q)}.json", payload)
        for art in [*articles, *quarantined_articles]:
            if art.get("pmid") and art.get("abstract"):
                self._write_evidence_cache("europepmc", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
        return payload

    @staticmethod
    def _split_gene_and_tail(raw_query: str) -> tuple[str, Optional[str]]:
        cleaned = raw_query.strip()
        for sep in (",", ":"):
            if sep in cleaned and " " not in cleaned.split(sep, 1)[0]:
                left, right = cleaned.split(sep, 1)
                if left.strip():
                    return left.strip(), right.strip() or None
        parts = cleaned.split(None, 1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip() or None
        return cleaned, None

    def _query_civic(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        disease = kwargs.get("disease")
        core_q = q
        if "|" in q:
            left, right = q.split("|", 1)
            core_q = left.strip()
            if not disease and right.strip():
                disease = right.strip()
        gene = str(kwargs.get("gene") or "").strip()
        variant = kwargs.get("variant")
        if not gene:
            gene, parsed_var = self._split_gene_and_tail(core_q)
            if variant is None:
                variant = parsed_var
        data = self.civic.fetch_variant_evidence(
            gene,
            variant=str(variant).strip() if variant else None,
            disease=str(disease).strip() if disease else None,
            limit=limit,
        )
        payload = {"source": "civic", "query": q, **data}
        cached_path = self._write_evidence_cache("civic", f"{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_cpic(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        gene = str(kwargs.get("gene") or "").strip()
        drug = kwargs.get("drug")
        if not gene:
            gene, parsed_drug = self._split_gene_and_tail(q)
            if drug is None:
                drug = parsed_drug
        data = self.cpic.fetch_gene_drug_guidance(
            gene,
            drug=str(drug).strip() if drug else None,
            limit=limit,
            fallback_on_error=bool(kwargs.get("fallback_on_error", True)),
        )
        payload = {"source": "cpic", "query": q, **data}
        cached_path = self._write_evidence_cache("cpic", f"{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_clinpgx(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        gene = kwargs.get("gene")
        drug = kwargs.get("drug")
        variant = kwargs.get("variant")
        if not any((gene, drug, variant)):
            if _RSID_RE.fullmatch(q):
                variant = q
            else:
                first_tok, tail_tok = self._split_gene_and_tail(q)
                if tail_tok is not None:
                    gene = first_tok
                    drug = tail_tok
                elif resolve_hgnc_symbol(first_tok) is not None or _GENE_SYMBOL_CAND_RE.fullmatch(first_tok):
                    gene = first_tok
                else:
                    drug = first_tok
        data = self.clinpgx.fetch_gene_drug_evidence(
            gene=str(gene).strip() if gene else None,
            drug=str(drug).strip() if drug else None,
            variant=str(variant).strip() if variant else None,
            limit=limit,
            fallback_on_error=bool(kwargs.get("fallback_on_error", True)),
        )
        payload = {"source": "clinpgx", "query": q, **data}
        cached_path = self._write_evidence_cache("clinpgx", f"{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_ensembl_vep(self, q: str, **kwargs: Any) -> dict[str, Any]:
        if str(kwargs.get("mode") or "").strip().lower() == "assembly_map" or kwargs.get("from_build"):
            chrom = str(kwargs.get("chrom") or "").strip()
            pos = kwargs.get("pos")
            if not chrom or pos is None:
                m_map = re.match(r"^(?:chr)?([1-9]|1\d|2[0-2]|X|Y|M|MT)[:\-](\d+)", q, re.IGNORECASE)
                if not m_map:
                    raise ValueError(f"Invalid coordinate for Ensembl assembly_map query: {q!r}")
                chrom = m_map.group(1)
                pos = int(m_map.group(2))
            data = self.ensembl.map_assembly_coordinate(
                chrom,
                int(pos),
                from_build=str(kwargs.get("from_build", "GRCh37")),
                to_build=str(kwargs.get("to_build", "GRCh38")),
                species=str(kwargs.get("species", "human")),
                end_pos=kwargs.get("end_pos"),
                strand=int(kwargs.get("strand", 1)),
            )
            payload = {"source": "ensembl_vep", "query": q, **data}
        else:
            data = self.ensembl.fetch_vep_consequence(
                q,
                species=str(kwargs.get("species", "human")),
                mane=bool(kwargs.get("mane", True)),
                hgvs=bool(kwargs.get("hgvs", True)),
                canonical=bool(kwargs.get("canonical", True)),
            )
            payload = {"source": "ensembl_vep", "query": q, **data}
        cached_path = self._write_evidence_cache("ensembl_vep", f"{_safe_slug(q)}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_cbioportal(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        gene = str(kwargs.get("gene") or "").strip()
        variant = kwargs.get("variant")
        if not gene:
            gene, parsed_var = self._split_gene_and_tail(q)
            if variant is None:
                variant = parsed_var
        study_ids = kwargs.get("study_ids")
        if isinstance(study_ids, str):
            study_ids = [s.strip() for s in study_ids.split(",") if s.strip()]
        co_muts = kwargs.get("co_mutation_genes")
        if isinstance(co_muts, str):
            co_muts = [g.strip() for g in co_muts.split(",") if g.strip()]
        data = self.cbioportal.fetch_gene_prevalence(
            gene,
            study_ids=study_ids,
            variant=str(variant).strip() if variant else None,
            co_mutation_genes=co_muts,
            limit=limit,
        )
        payload = {"source": "cbioportal", "query": q, **data}
        cached_path = self._write_evidence_cache("cbioportal", f"{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_dailymed(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        explicit_setid = str(kwargs.get("setid") or "").strip() or None
        if explicit_setid is None and _UUID_SETID_RE.fullmatch(q):
            explicit_setid = q
        data = self.dailymed.fetch_drug_label(
            "" if (explicit_setid and explicit_setid == q) else q,
            setid=explicit_setid,
            limit=limit,
        )
        payload = {"source": "dailymed", "query": q, **data}
        cached_path = self._write_evidence_cache("dailymed", f"spl_{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_nci_trials(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        if _NCT_ID_RE.fullmatch(q) or _NCI_ID_RE.fullmatch(q):
            tid = q.upper()
            data = self.nci_trials.fetch_trial(
                tid,
                patient_context=kwargs.get("patient_context"),
                verified_date=kwargs.get("verified_date"),
            )
            payload = {"source": "nci_trials", "query": tid, **data}
            cached_path = self._write_evidence_cache("nci_trials", f"{_safe_id_token(tid)}.json", payload)
            if cached_path is not None:
                payload["cached_full_path"] = str(cached_path)
            return payload

        data = self.nci_trials.search_trials(
            q,
            biomarker=kwargs.get("biomarker"),
            disease=kwargs.get("disease"),
            drug=kwargs.get("drug"),
            lead_org=kwargs.get("lead_org"),
            active_only=bool(kwargs.get("active_only", True)),
            limit=limit,
            patient_context=kwargs.get("patient_context"),
            verified_date=kwargs.get("verified_date"),
        )
        payload = {"source": "nci_trials", "query": q, **data}
        cached_path = self._write_evidence_cache("nci_trials", f"search_{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload

    def _query_oncokb(self, q: str, **kwargs: Any) -> dict[str, Any]:
        tumor_type = kwargs.get("tumor_type")
        core_q = q
        if "|" in q:
            left, right = q.split("|", 1)
            core_q = left.strip()
            if not tumor_type and right.strip():
                tumor_type = right.strip()

        ref_genome = str(kwargs.get("reference_genome") or kwargs.get("assembly") or "GRCh38")
        query_type = str(kwargs.get("query_type") or "").strip().lower()
        gene = str(kwargs.get("gene") or "").strip()
        alteration = str(kwargs.get("alteration") or "").strip()

        if not gene:
            gene, parsed_alt = self._split_gene_and_tail(core_q)
            if not alteration and parsed_alt:
                alteration = parsed_alt

        alt_up = alteration.upper()
        if query_type == "copy_number" or alt_up in _ONCOKB_CNA_TYPES:
            data = self.oncokb.annotate_copy_number(
                gene,
                alt_up or "AMPLIFICATION",
                tumor_type=str(tumor_type).strip() if tumor_type else None,
                reference_genome=ref_genome,
            )
        elif query_type == "structural_variant" or (
            alt_up in _ONCOKB_SV_TYPES and ("-" in gene or kwargs.get("gene_b"))
        ) or ("FUSION" in alt_up):
            gene_a = str(kwargs.get("gene_a") or gene).strip()
            gene_b = kwargs.get("gene_b")
            if not gene_b and "-" in gene_a:
                ga, gb = gene_a.split("-", 1)
                gene_a, gene_b = ga.strip(), gb.strip()
            sv_type = str(kwargs.get("structural_variant_type") or (alt_up if alt_up in _ONCOKB_SV_TYPES else "FUSION"))
            data = self.oncokb.annotate_structural_variant(
                gene_a,
                str(gene_b).strip() if gene_b else None,
                structural_variant_type=sv_type,
                is_functional_fusion=bool(kwargs.get("is_functional_fusion", True)),
                tumor_type=str(tumor_type).strip() if tumor_type else None,
                reference_genome=ref_genome,
            )
        elif not alteration:
            clean_g = gene.strip().upper()
            clean_t = str(tumor_type).strip() if tumor_type else None
            data = {
                "source": "oncokb",
                "status": "SKIPPED_BARE_GENE_NO_ALTERATION",
                "enabled": bool(getattr(self.oncokb, "_api_key", None)),
                "query_type": "bare_gene_skipped",
                "gene": clean_g,
                "alteration": None,
                "tumor_type": clean_t,
                "oncogenic": None,
                "highest_sensitive_level": None,
                "highest_resistance_level": None,
                "therapeutic_levels": [],
                "resistance_levels": [],
                "treatments": [],
                "sensitivity_treatments": [],
                "resistance_treatments": [],
                "pmids": [],
                "non_commercial_only": True,
                "terms_url": self.oncokb.TERMS_URL if hasattr(self.oncokb, "TERMS_URL") else "https://www.oncokb.org/terms",
                "attribution": "OncoKB (MSKCC) — non-commercial research use only; see https://www.oncokb.org/terms",
                "message": (
                    f"Skipped bare-gene OncoKB query for {clean_g} without a specific protein alteration, "
                    "copy-number call, or fusion partner (avoids fabricating generic 'Oncogenic Mutations' hits)."
                ),
                "from_cache": False,
            }
        else:
            data = self.oncokb.annotate_mutation(
                gene,
                alteration,
                tumor_type=str(tumor_type).strip() if tumor_type else None,
                reference_genome=ref_genome,
                consequence=kwargs.get("consequence"),
            )

        payload = {"source": "oncokb", "query": q, **data}
        cached_path = self._write_evidence_cache("oncokb", f"{_safe_slug(q.lower())}.json", payload)
        if cached_path is not None:
            payload["cached_full_path"] = str(cached_path)
        return payload


__all__ = [
    "ALL_LIVE_BIO_SOURCES",
    "CTGOV_V2_SEARCH_URL",
    "DEFAULT_COMPACT_MAX_BYTES",
    "LIVE_BIO_SOURCES",
    "LiveBioEvidenceFetcher",
    "compact_response_payload",
    "summarize_ctgov_study",
    "summarize_openfda_label",
]
