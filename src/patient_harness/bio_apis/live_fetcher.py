"""Unified `LiveBioEvidenceFetcher` dispatching read-only queries across all bio-APIs with safe caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional

from patient_harness.bio_apis.clinical_trials import (
    ClinicalTrialsClient,
    build_trial_eligibility_card,
    parse_eligibility_criteria,
)
from patient_harness.bio_apis.literature_and_fda import (
    ClinVarGnomadClient,
    GtexClient,
    OpenFdaClient,
    PubMedEuropePmcClient,
    UniProtClient,
    parse_europe_pmc_results,
    strip_xml_tags,
)
from patient_harness.bio_apis.openalex_and_alphagenome import (
    AlphaGenomeClient,
    OpenAlexClient,
)
from patient_harness.bio_apis.rate_limiter import (
    BioApiClient,
    BioApiError,
    OfflineCacheMissError,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj, register_loaded_credentials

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
)

ALL_LIVE_BIO_SOURCES: tuple[str, ...] = LIVE_BIO_SOURCES

_PMID_LIST_RE = re.compile(r"^(?:PMID:\s*)?\d{5,10}(?:\s*[,;\s]\s*(?:PMID:\s*)?\d{5,10})*$", re.IGNORECASE)
_NCT_ID_RE = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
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
        countries_set: set[str] = set()
        us_sites = 0
        for loc in locs:
            if isinstance(loc, Mapping) and loc.get("country"):
                c = str(loc["country"]).strip()
                countries_set.add(c)
                if c.lower() in {"united states", "united states of america", "usa", "us"}:
                    us_sites += 1
        countries = sorted(countries_set)
        criteria_text = str(elig_mod.get("eligibilityCriteria") or study.get("eligibility_criteria") or "")
        inclusions, exclusions = parse_eligibility_criteria(criteria_text)
        requires_prior_rt = any(
            not _NO_PRIOR_RT_GUARD_RE.search(b)
            and re.search(r"\b(?:prior|previous|completed|received|after|following)\b.{0,80}\b(?:radiation|radiotherapy|chemoradiat\w*|\brt\b)\b", b, re.IGNORECASE)
            for b in inclusions
        )
        requires_prior_tmz = False
        requires_prog = any(_REQ_ENHANCING_PD_RE.search(b) for b in inclusions) or bool(_REQ_ENHANCING_PD_RE.search(title))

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
        bool(_REQ_ENHANCING_PD_RE.search(b)) for b in inclusions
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

    # Universal oncology disease-setting & status flags parsed strictly from CT.gov v2 fields
    is_actively_recruiting = overall_status in {
        "RECRUITING",
        "ENROLLING_BY_INVITATION",
        "NOT_YET_RECRUITING",
    }
    status_alert: Optional[str] = (
        f"CLOSED_OR_INACTIVE ({overall_status})"
        if overall_status in {"TERMINATED", "WITHDRAWN", "SUSPENDED", "COMPLETED", "NO_LONGER_AVAILABLE"}
        else None
    )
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
    """Compact an openFDA drug label payload strictly to Sections 2/5/7/12 + `ddi_separation` (<= max_bytes)."""
    sec2 = _join_label_section(payload.get("dosage_and_administration") or payload.get("section_2_dosage"))
    sec5 = _join_label_section(
        payload.get("warnings_and_precautions")
        or payload.get("warnings_and_cautions")
        or payload.get("section_5_warnings")
    )
    sec7 = _join_label_section(payload.get("drug_interactions") or payload.get("section_7_drug_interactions"))
    sec12 = _join_label_section(
        payload.get("clinical_pharmacology") or payload.get("section_12_clinical_pharmacology")
    )

    ddi_raw = payload.get("ddi_separation") if isinstance(payload.get("ddi_separation"), Mapping) else {}
    ddi_compact: dict[str, Any] = {
        "drug_name": ddi_raw.get("drug_name") or payload.get("drug_name") or payload.get("query") or "",
        "tested_negative_substrates": list(ddi_raw.get("tested_negative_substrates") or []),
        "in_vitro_enzymes_flagged": list(ddi_raw.get("in_vitro_enzymes_flagged") or []),
        "clinical_pk_and_tested_negative_ddis": [
            _truncate_str(str(s), 220)
            for s in (ddi_raw.get("clinical_pk_and_tested_negative_ddis") or [])[:4]
        ],
        "in_vitro_enzyme_induction": [
            _truncate_str(str(s), 220)
            for s in (ddi_raw.get("in_vitro_enzyme_induction") or [])[:4]
        ],
    }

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

    # Iteratively size Sections 2, 5, 7, 12 cleanly inside max_bytes
    for char_cap in (650, 500, 380, 280, 180, 110, 60):
        candidate = dict(base)
        candidate["section_2_dosage"] = _truncate_str(sec2, char_cap)
        candidate["section_5_warnings"] = _truncate_str(sec5, char_cap)
        candidate["section_7_drug_interactions"] = _truncate_str(sec7, char_cap)
        candidate["section_12_clinical_pharmacology"] = _truncate_str(sec12, char_cap)
        if _utf8_json_len(candidate) <= max_bytes:
            return candidate

    # Last-resort DDI list shrink if max_bytes is very tight
    base["ddi_separation"] = {
        "drug_name": ddi_compact["drug_name"],
        "tested_negative_substrates": ddi_compact["tested_negative_substrates"][:8],
        "in_vitro_enzymes_flagged": ddi_compact["in_vitro_enzymes_flagged"][:8],
        "clinical_pk_and_tested_negative_ddis": [
            _truncate_str(s, 120) for s in ddi_compact["clinical_pk_and_tested_negative_ddis"][:2]
        ],
        "in_vitro_enzyme_induction": [
            _truncate_str(s, 120) for s in ddi_compact["in_vitro_enzyme_induction"][:2]
        ],
    }
    for char_cap in (120, 60, 24, 0):
        candidate = dict(base)
        candidate["section_2_dosage"] = _truncate_str(sec2, char_cap)
        candidate["section_5_warnings"] = _truncate_str(sec5, char_cap)
        candidate["section_7_drug_interactions"] = _truncate_str(sec7, char_cap)
        candidate["section_12_clinical_pharmacology"] = _truncate_str(sec12, char_cap)
        if _utf8_json_len(candidate) <= max_bytes:
            return candidate

    # Ultra-tight budget fallback: preserve all four section_* keys while respecting max_bytes
    fallback = dict(base)
    fallback["section_2_dosage"] = ""
    fallback["section_5_warnings"] = ""
    fallback["section_7_drug_interactions"] = ""
    fallback["section_12_clinical_pharmacology"] = ""
    fallback["ddi_separation"] = {
        "drug_name": _truncate_str(str(ddi_compact.get("drug_name") or ""), 40),
        "tested_negative_substrates": ddi_compact["tested_negative_substrates"][:2],
        "in_vitro_enzymes_flagged": ddi_compact["in_vitro_enzymes_flagged"][:2],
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

    minimal: dict[str, Any] = {
        "source": "openfda_label",
        "drug_name": _truncate_str(str(fallback.get("drug_name") or ""), 16),
        "section_2_dosage": "",
        "section_5_warnings": "",
        "section_7_drug_interactions": "",
        "section_12_clinical_pharmacology": "",
    }
    if _utf8_json_len(minimal) <= max_bytes:
        return minimal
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
            minimal[k] = cleaned[k]
    minimal["compact_truncated"] = True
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

    Wraps:
      - NCBI E-utilities (PubMed + ClinVar)
      - openFDA (Drug Label + FAERS)
      - OpenAlex (works search, DOI/PMID lookup, inverted-index abstract reconstruction)
      - ClinicalTrials.gov v2 (study record & search)
      - Google DeepMind AlphaGenome (GRCh38, LCL separation, terms attribution)
      - gnomAD v4, UniProtKB, and GTEx v10/v8
    """

    def __init__(
        self,
        *,
        cache_dir: Optional[str | Path] = None,
        bio_cache_dir: Optional[str | Path] = None,
        client: Optional[BioApiClient] = None,
        credential_store: Optional[CredentialStore] = None,
        offline_only: Optional[bool] = None,
    ) -> None:
        resolved_cache = cache_dir if cache_dir is not None else bio_cache_dir
        self.cache_dir: Optional[Path] = Path(resolved_cache) if resolved_cache is not None else None
        self.credential_store = credential_store or (
            client.credential_store if client is not None else CredentialStore()
        )
        register_loaded_credentials(self.credential_store)

        if client is not None:
            self.client = client
        else:
            http_cache_dir = (self.cache_dir / "http_cache") if self.cache_dir is not None else None
            self.client = BioApiClient(
                cache_dir=http_cache_dir,
                credential_store=self.credential_store,
                offline_only=offline_only,
            )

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
            result = self._query_europepmc(q, limit=lim)
        else:
            raise ValueError(
                f"Unsupported bio-query source {source!r}; expected one of {list(LIVE_BIO_SOURCES)}"
            )

        redacted = redact_obj(result)
        if compact:
            return compact_response_payload(redacted, max_bytes=max_bytes)
        return redacted

    def _query_ncbi_pubmed(self, q: str, *, limit: int, **kwargs: Any) -> dict[str, Any]:
        fetch_abstracts = bool(kwargs.get("fetch_abstracts", True))
        if _PMID_LIST_RE.fullmatch(q):
            articles = self.pubmed.fetch_pubmed_abstracts(q)
            pmids = [a["pmid"] for a in articles if a.get("pmid")]
            payload = {
                "source": "ncbi_pubmed",
                "query": q,
                "mode": "pmid_lookup",
                "count": len(articles),
                "pmids": pmids,
                "articles": articles,
            }
            for art in articles:
                if art.get("pmid"):
                    self._write_evidence_cache("pubmed", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
            return payload

        search_res = self.pubmed.search_pubmed(q, retmax=limit)
        pmids = search_res["pmids"][:limit]
        articles: list[dict[str, Any]] = []
        if fetch_abstracts and pmids:
            articles = self.pubmed.fetch_pubmed_abstracts(pmids)
            for art in articles:
                if art.get("pmid"):
                    self._write_evidence_cache("pubmed", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
        payload = {
            "source": "ncbi_pubmed",
            "query": q,
            "mode": "search",
            "count": search_res["count"],
            "pmids": pmids,
            "articles": articles,
        }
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
        # Ensure Section 5 (`warnings_and_cautions` fallback in FDA SPL JSON) is populated
        warnings_list = list(res.get("warnings_and_precautions") or [])
        if not warnings_list and isinstance(raw_envelope, Mapping):
            raw_results = raw_envelope.get("results")
            if isinstance(raw_results, list) and raw_results and isinstance(raw_results[0], Mapping):
                w_caut = raw_results[0].get("warnings_and_cautions")
                if isinstance(w_caut, list):
                    warnings_list = [str(x) for x in w_caut if x]
                elif isinstance(w_caut, str) and w_caut.strip():
                    warnings_list = [w_caut]

        payload: dict[str, Any] = {
            "source": "openfda_label",
            "query": q,
            **{k: v for k, v in res.items() if k != "raw"},
        }
        if warnings_list and not payload.get("warnings_and_precautions"):
            payload["warnings_and_precautions"] = warnings_list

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

        drug_upper = q.strip().upper().replace('"', '\\"')
        total_drug_reports: Optional[int] = None
        background_total_reports: Optional[int] = None

        try:
            drug_meta = self.client.get_json(
                OPENFDA_FAERS_EVENT_URL,
                params={
                    "search": f'patient.drug.medicinalproduct:"{drug_upper}"',
                    "limit": 1,
                },
            )
            total_drug_reports = _extract_openfda_meta_total(drug_meta)
        except (OfflineCacheMissError, BioApiError):
            total_drug_reports = None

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
                    term_escaped = term.replace('"', '\\"')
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
        q_low = q.lower()
        if q_low.startswith(
            ("10.", "doi:", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/")
        ):
            work = self.openalex.fetch_work_by_doi(q)
            work_dict = work.model_dump(mode="json")
            payload = {"source": "openalex", "query": q, "mode": "doi", "works": [work_dict]}
            self._write_evidence_cache("openalex", f"doi_{_safe_slug(work.doi or q)}.json", work_dict)
            return payload
        pubmed_url_m = re.match(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?$", q_low)
        if q_low.startswith("pmid:") or pubmed_url_m:
            pmid_q = f"PMID:{pubmed_url_m.group(1)}" if pubmed_url_m else q
            work = self.openalex.fetch_work_by_pmid(pmid_q)
            work_dict = work.model_dump(mode="json")
            payload = {"source": "openalex", "query": q, "mode": "pmid", "works": [work_dict]}
            pmid_tok = _safe_id_token(work.pmid) if work.pmid else _safe_slug(q)
            self._write_evidence_cache("openalex", f"pmid_{pmid_tok}.json", work_dict)
            return payload

        works = self.openalex.search_works(q, per_page=limit, sort=kwargs.get("sort"))
        work_dicts = [w.model_dump(mode="json") for w in works]
        payload = {
            "source": "openalex",
            "query": q,
            "mode": "search",
            "count": len(work_dicts),
            "works": work_dicts,
        }
        self._write_evidence_cache("openalex", f"search_{_safe_slug(q)}.json", payload)
        for wd in work_dicts:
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

    def _query_europepmc(self, q: str, *, limit: int) -> dict[str, Any]:
        if _PMCID_RE.fullmatch(q):
            pmcid = q.upper()
            xml_text = self.pubmed.fetch_fulltext_xml(pmcid)
            plain = strip_xml_tags(xml_text)
            payload = {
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
        hit_count, articles = parse_europe_pmc_results(raw if isinstance(raw, Mapping) else {})
        payload = {
            "source": "europepmc",
            "query": q,
            "mode": "search",
            "hit_count": hit_count,
            "count": len(articles),
            "articles": articles,
        }
        self._write_evidence_cache("europepmc", f"search_{_safe_slug(q)}.json", payload)
        for art in articles:
            if art.get("pmid") and art.get("abstract"):
                self._write_evidence_cache("europepmc", f"pmid_{_safe_id_token(art['pmid'])}.json", art)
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
