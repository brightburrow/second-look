"""Wave 2A read-only precision-oncology biomedical API clients, CPIC fallbacks, and compact summarizers.

Provides 8 typed, rate-limited, disk-cached, read-only HTTP clients honoring `NO_NETWORK=1`
(unless an injectable `httpx.BaseTransport` is provided for offline unit tests), strict host
allowlists, `follow_redirects=False`, and zero-leak secret scrubbing via `log_redactor`:

  1. `CivicClient`       — CIViC GraphQL API (CC0-1.0 Public Domain, read-only GraphQL POST)
  2. `CpicClient`        — CPIC REST API v1 + built-in CPIC Level A offline fallback table
  3. `ClinPgxClient`     — ClinPGx REST API v1 (successor to retired api.pharmgkb.org)
  4. `EnsemblRestClient` — Ensembl REST VEP (MANE Select) & genome-wide assembly liftover mapper
  5. `CBioPortalClient`  — cBioPortal REST API (TCGA / AACR GENIE / MSK mutation prevalence & co-mutations)
  6. `DailyMedClient`    — NLM DailyMed SPL v2 REST API + safe XML LOINC section parser
  7. `NciTrialsClient`   — NCI Clinical Trials Search API v2 -> normalized `TrialEligibilityCard`
  8. `OncoKbClient`      — Opt-in non-commercial MSKCC OncoKB API v1 with mandatory terms attribution
"""

from __future__ import annotations

from datetime import date
import html
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import quote
import xml.etree.ElementTree as ET

import httpx
from pydantic import ValidationError

from patient_harness.bio_apis.clinical_trials import (
    PatientTrialContext,
    _is_us_country,
    attach_non_trial_access_cues_to_cards,
    build_trial_eligibility_card,
)
from patient_harness.bio_apis.literature_and_fda import parse_fda_label_ddi
from patient_harness.bio_apis.rate_limiter import (
    BioApiError,
    BioApiResponse,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_HOST_CACHE_TTL_SECONDS,
    DEFAULT_USER_AGENT,
    HostNotAllowedError,
    OfflineCacheMissError,
    TokenBucketRateLimiter,
    _is_readonly_graphql_query,
    build_cache_key,
    is_cached_response_stale,
    normalize_url_with_params,
    sanitize_url_and_params,
    strip_sensitive_query_params,
    validate_bio_api_url,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import (
    redact_obj,
    redact_text,
    register_runtime_secret,
)
from patient_harness.grounding.ontology_tables import (
    CPIC_PGX_TABLE,
    lookup_cpic_gene,
    resolve_hgnc_symbol,
    resolve_oncotree_code,
)
from patient_harness.schemas.contracts import SentenceRef, TrialEligibilityCard

# ---------------------------------------------------------------------------
# Endpoint constants, strict host allowlists, and compliance metadata
# ---------------------------------------------------------------------------

CIVIC_GRAPHQL_URL = "https://civicdb.org/api/graphql"
CIVIC_LICENSE = "CC0-1.0"
CIVIC_ATTRIBUTION = (
    "CIViC (Clinical Interpretation of Variants in Cancer, https://civicdb.org) — "
    "CC0 1.0 Universal Public Domain Dedication"
)

CPIC_BASE_URL = "https://api.cpicpgx.org/v1"
CLINPGX_BASE_URL = "https://api.clinpgx.org/v1"
ENSEMBL_REST_BASE_URL = "https://rest.ensembl.org"
CBIOPORTAL_BASE_URL = "https://www.cbioportal.org/api"
DAILYMED_BASE_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
NCI_TRIALS_BASE_URL = "https://clinicaltrialsapi.cancer.gov/api/v2/trials"
ONCOKB_BASE_URL = "https://www.oncokb.org/api/v1"

ONCOKB_TERMS_URL = "https://www.oncokb.org/terms"
ONCOKB_ATTRIBUTION = (
    f"OncoKB (MSKCC) — non-commercial research use only; see {ONCOKB_TERMS_URL}"
)
ONCOKB_PROVENANCE_ATTRIBUTION: dict[str, Any] = {
    "database_name": "MSKCC OncoKB",
    "version_or_snapshot_date": "OncoKB API v1",
    "license_or_terms_url": ONCOKB_TERMS_URL,
    "disclaimer_text": ONCOKB_ATTRIBUTION,
    "non_commercial_only": True,
}

PRECISION_ONCOLOGY_SOURCES: tuple[str, ...] = (
    "civic",
    "cpic",
    "clinpgx",
    "ensembl_vep",
    "cbioportal",
    "dailymed",
    "nci_trials",
    "oncokb",
)

PRECISION_ONCOLOGY_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "civicdb.org",
        "api.cpicpgx.org",
        "api.clinpgx.org",
        "rest.ensembl.org",
        "www.cbioportal.org",
        "dailymed.nlm.nih.gov",
        "clinicaltrialsapi.cancer.gov",
        "www.oncokb.org",
    }
)

PRECISION_ONCOLOGY_GRAPHQL_HOSTS: frozenset[str] = frozenset({"civicdb.org"})

PRECISION_ONCOLOGY_HOST_RATES_PER_SEC: dict[str, float] = {
    "civicdb.org": 3.0,
    "api.cpicpgx.org": 3.0,
    "api.clinpgx.org": 2.0,
    "rest.ensembl.org": 5.0,
    "www.cbioportal.org": 3.0,
    "dailymed.nlm.nih.gov": 3.0,
    "clinicaltrialsapi.cancer.gov": 3.0,
    "www.oncokb.org": 3.0,
}

DEFAULT_CBIOPORTAL_STUDIES: tuple[str, ...] = (
    "msk_impact_2017",
    "tcga_pan_can_atlas_2018",
)

DAILYMED_LOINC_SECTIONS: dict[str, str] = {
    "34066-1": "boxed_warning",
    "34070-3": "contraindications",
    "34068-7": "dosage_and_administration",
    "34073-7": "drug_interactions",
    "34067-9": "indications_and_usage",
    "43685-7": "warnings_and_precautions",
    "43684-0": "use_in_specific_populations",
    "34090-1": "clinical_pharmacology",
}

MAX_SPL_XML_BYTES: int = 5 * 1024 * 1024  # 5 MiB safety cap for DailyMed SPL XML
MAX_SPL_SECTION_CHARS: int = 20_000
DEFAULT_COMPACT_MAX_BYTES: int = 4096

_SENSITIVE_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "set-cookie",
        "cookie",
        "proxy-authorization",
    }
)

_SAFE_SPECIES_RE = re.compile(r"^[a-z][a-z0-9_]{1,60}$")
_SAFE_SETID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
_SAFE_STUDY_ID_RE = re.compile(r"^[A-Za-z0-9._-]{2,120}$")
_SAFE_GENE_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
_SAFE_CHROM_RE = re.compile(r"^(?:chr)?(?:[1-9]|1[0-9]|2[0-2]|X|Y|M|MT)$", re.IGNORECASE)
_NCT_ID_RE = re.compile(r"^NCT\d{8}$", re.IGNORECASE)
_NCI_ID_RE = re.compile(r"^NCI-\d{4}-\d{4,6}$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Built-in CPIC Level A Offline Fallback Table (enriched with ontology_tables)
# ---------------------------------------------------------------------------

CPIC_LEVEL_A_FALLBACK_TABLE: dict[str, dict[str, Any]] = {
    "DPYD": {
        "cpic_level": "A",
        "guideline": "CPIC Guideline for Fluoropyrimidines and DPYD",
        "guideline_url": "https://cpicpgx.org/guidelines/guideline-for-fluoropyrimidines-and-dpyd/",
        "pmid": "29152729",
        "drugs": ["fluorouracil", "capecitabine", "tegafur"],
        "key_alleles": [
            {"allele": "*2A (c.1905+1G>A, rs3918290)", "function": "No function", "activity_value": 0.0},
            {"allele": "*13 (c.1679T>G, rs55886062)", "function": "No function", "activity_value": 0.0},
            {"allele": "c.2846A>T (rs67376798)", "function": "Decreased function", "activity_value": 0.5},
            {"allele": "HapB3 causal intronic (c.1129-5923C>G, rs75017182)", "function": "Decreased function", "activity_value": 0.5},
            {"allele": "HapB3 exonic proxy (c.1236G>A, rs56038477 — incomplete LD with c.1129-5923C>G)", "function": "Decreased function (proxy)", "activity_value": 0.5},
            {"allele": "c.557A>G (p.Tyr186Cys, rs115232898)", "function": "Decreased function", "activity_value": 0.5},
        ],
        "clinical_summary": (
            "DPYD decreased- or no-function variants (activity score 0-1.5) substantially elevate risk "
            "of severe or life-threatening fluoropyrimidine (5-FU, capecitabine) toxicity; CPIC guidelines "
            "describe genotype-guided dose reduction or alternative non-fluoropyrimidine regimens."
        ),
    },
    "UGT1A1": {
        "cpic_level": "A",
        "guideline": "CPIC (Atazanavir) / DPWG & FDA Labeling (Irinotecan, Sacituzumab Govitecan) for UGT1A1",
        "guideline_url": "https://cpicpgx.org/guidelines/guideline-for-atazanavir-and-ugt1a1/",
        "pmid": "26417955",
        "drugs": ["irinotecan", "sacituzumab govitecan", "atazanavir", "belinostat"],
        "key_alleles": [
            {"allele": "*28 (rs8175347, TA7 promoter repeat)", "function": "Decreased function", "activity_value": None},
            {"allele": "*6 (rs4148323, c.211G>A)", "function": "Decreased function", "activity_value": None},
            {"allele": "*80 (rs887829, tag SNP for *28)", "function": "Decreased function", "activity_value": None},
        ],
        "clinical_summary": (
            "UGT1A1 poor metabolizers (*28/*28, *6/*6, *6/*28) exhibit elevated SN-38 exposure and "
            "higher rates of severe neutropenia and diarrhea with irinotecan and sacituzumab govitecan, "
            "as well as hyperbilirubinemia with atazanavir."
        ),
    },
    "TPMT": {
        "cpic_level": "A",
        "guideline": "CPIC Guideline for Thiopurines and TPMT and NUDT15",
        "guideline_url": "https://cpicpgx.org/guidelines/guideline-for-thiopurines-and-tpmt/",
        "pmid": "30447069",
        "drugs": ["mercaptopurine", "thioguanine", "azathioprine"],
        "key_alleles": [
            {"allele": "*2 (rs1800462, c.238G>C)", "function": "No function", "activity_value": 0.0},
            {"allele": "*3A (rs1800460 + rs1142345)", "function": "No function", "activity_value": 0.0},
            {"allele": "*3B (rs1800460, c.460G>A)", "function": "No function", "activity_value": 0.0},
            {"allele": "*3C (rs1142345, c.719A>G)", "function": "No function", "activity_value": 0.0},
        ],
        "clinical_summary": (
            "TPMT intermediate and poor metabolizers accumulate cytotoxic thioguanine nucleotides, "
            "conferring heightened risk of severe myelosuppression on standard thiopurine doses."
        ),
    },
    "NUDT15": {
        "cpic_level": "A",
        "guideline": "CPIC Guideline for Thiopurines and TPMT and NUDT15",
        "guideline_url": "https://cpicpgx.org/guidelines/guideline-for-thiopurines-and-tpmt/",
        "pmid": "30447069",
        "drugs": ["mercaptopurine", "thioguanine", "azathioprine"],
        "key_alleles": [
            {"allele": "*3 (rs116855232, p.Arg139Cys)", "function": "No function", "activity_value": 0.0},
            {"allele": "*2 (c.55_56insGAGTCG + p.Arg139Cys)", "function": "No function", "activity_value": 0.0},
        ],
        "clinical_summary": (
            "NUDT15 intermediate and poor metabolizers experience pronounced thiopurine-induced "
            "leukopenia and myelosuppression; CPIC guidelines pair NUDT15 and TPMT testing prior to thiopurines."
        ),
    },
    "CYP2C19": {
        "cpic_level": "A",
        "guideline": "CPIC Guidelines for CYP2C19 (Clopidogrel, Voriconazole, PPIs, SSRIs)",
        "guideline_url": "https://cpicpgx.org/guidelines/cpic-guideline-for-clopidogrel-and-cyp2c19/",
        "pmid": "35034351",
        "drugs": [
            "clopidogrel",
            "voriconazole",
            "omeprazole",
            "pantoprazole",
            "lansoprazole",
            "escitalopram",
            "sertraline",
            "citalopram",
        ],
        "key_alleles": [
            {"allele": "*2 (rs4244285, c.681G>A)", "function": "No function", "activity_value": 0.0},
            {"allele": "*3 (rs4986893, c.636G>A)", "function": "No function", "activity_value": 0.0},
            {"allele": "*17 (rs12248560, c.-806C>T)", "function": "Increased function", "activity_value": None},
        ],
        "clinical_summary": (
            "CYP2C19 loss-of-function alleles impair clopidogrel bioactivation and elevate voriconazole "
            "and PPI exposure; *17 rapid/ultrarapid metabolizers may have subtherapeutic voriconazole or PPI levels."
        ),
    },
    "CYP2D6": {
        "cpic_level": "A",
        "guideline": "CPIC Guidelines for CYP2D6 (Tamoxifen, Ondansetron, Opioids, Tricyclics)",
        "guideline_url": "https://cpicpgx.org/guidelines/cpic-guideline-for-tamoxifen-based-on-cyp2d6-genotype/",
        "pmid": "29385237",
        "drugs": ["tamoxifen", "ondansetron", "tropisetron", "codeine", "tramadol", "amitriptyline", "atomoxetine"],
        "key_alleles": [
            {"allele": "*4 (rs3892097)", "function": "No function", "activity_value": 0.0},
            {"allele": "*5 (whole-gene deletion)", "function": "No function", "activity_value": 0.0},
            {"allele": "*10 (rs1065852)", "function": "Decreased function", "activity_value": 0.25},
            {"allele": "*41 (rs28371725)", "function": "Decreased function", "activity_value": 0.5},
            {"allele": "*1xN / *2xN (gene duplication)", "function": "Increased function", "activity_value": 2.0},
        ],
        "paralog_warning": "CYP2D7 pseudogene requires structural CNV + hybrid-gene assessment.",
        "clinical_summary": (
            "CYP2D6 poor/intermediate metabolizers generate lower endoxifen concentrations from tamoxifen "
            "and reduced opioid prodrug activation; ultrarapid metabolizers show reduced ondansetron efficacy "
            "and heightened codeine/tramadol toxicity risk."
        ),
    },
    "CYP2B6": {
        "cpic_level": "A",
        "guideline": "CPIC Guidelines for CYP2B6 (Efavirenz, Sertraline)",
        "guideline_url": "https://cpicpgx.org/guidelines/cpic-guideline-for-efavirenz-based-on-cyp2b6-genotype/",
        "pmid": "31006110",
        "drugs": ["efavirenz", "sertraline", "cyclophosphamide", "bupropion", "methadone"],
        "key_alleles": [
            {"allele": "*6 (rs3745274 + rs2279343)", "function": "Decreased function", "activity_value": None},
            {"allele": "*18 (rs28399499)", "function": "No function", "activity_value": 0.0},
        ],
        "paralog_warning": "CYP2B7P pseudogene requires MAPQ >= 60 verification for *6 calls.",
        "clinical_summary": (
            "CYP2B6 poor and intermediate metabolizers have elevated exposure to efavirenz and altered "
            "clearance/activation of CYP2B6 substrates including sertraline and cyclophosphamide."
        ),
    },
    "SLCO1B1": {
        "cpic_level": "A",
        "guideline": "CPIC Guideline for Statins and SLCO1B1, ABCG2 and CYP2C9",
        "guideline_url": "https://cpicpgx.org/guidelines/cpic-guideline-for-statins/",
        "pmid": "35152405",
        "drugs": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin", "pitavastatin", "fluvastatin", "lovastatin"],
        "key_alleles": [
            {"allele": "*5 (rs4149056, c.521T>C)", "function": "Decreased function", "activity_value": None},
            {"allele": "*15 (rs2306283 + rs4149056)", "function": "Decreased function", "activity_value": None},
        ],
        "clinical_summary": (
            "SLCO1B1 decreased-function alleles impair hepatic OATP1B1 uptake, elevating systemic statin "
            "concentrations and statin-associated musculoskeletal symptom risk."
        ),
    },
    "G6PD": {
        "cpic_level": "A",
        "guideline": "CPIC Guideline for Medication Use in the Context of G6PD Genotype",
        "guideline_url": "https://cpicpgx.org/guidelines/cpic-guideline-for-rasburicase-therapy-in-the-context-of-g6pd-genotype/",
        "pmid": "36049896",
        "drugs": ["rasburicase", "dapsone", "primaquine", "tafenoquine", "pegloticase", "methylene blue"],
        "key_alleles": [
            {"allele": "A- (rs1050828 + rs1050829)", "function": "Deficient", "activity_value": None},
            {"allele": "Mediterranean (rs5030868)", "function": "Deficient", "activity_value": None},
            {"allele": "Canton (rs72554665)", "function": "Deficient", "activity_value": None},
            {"allele": "Viangchan (rs137852327)", "function": "Deficient", "activity_value": None},
        ],
        "clinical_summary": (
            "G6PD deficiency confers high risk of severe acute hemolytic anemia and methemoglobinemia "
            "with rasburicase (tumor lysis syndrome), dapsone, primaquine, and methylene blue."
        ),
    },
}


def lookup_cpic_fallback(gene: str, drug: Optional[str] = None) -> dict[str, Any]:
    """Return structured offline CPIC Level A fallback guidance for a PGx gene and optional drug."""
    raw_gene = (gene or "").strip()
    if not raw_gene:
        return {
            "source": "cpic_offline_fallback",
            "gene": "",
            "drug": drug,
            "found": False,
            "fallback_used": True,
            "cpic_level": None,
            "pairs": [],
            "key_alleles": [],
            "notes": ["Empty gene symbol supplied to CPIC offline fallback."],
        }

    resolved = resolve_hgnc_symbol(raw_gene)
    sym = resolved["symbol"] if resolved else raw_gene.upper()
    drug_clean = (drug or "").strip().lower() or None

    rich = CPIC_LEVEL_A_FALLBACK_TABLE.get(sym)
    ont = lookup_cpic_gene(sym) or CPIC_PGX_TABLE.get(sym)

    if rich is None and ont is None:
        return {
            "source": "cpic_offline_fallback",
            "gene": sym,
            "drug": drug_clean,
            "found": False,
            "fallback_used": True,
            "cpic_level": None,
            "pairs": [],
            "key_alleles": [],
            "notes": [f"No built-in CPIC offline fallback entry for gene '{sym}'."],
        }

    if rich is not None:
        all_drugs = list(rich["drugs"])
        matched_drugs = (
            [d for d in all_drugs if drug_clean in d.lower() or d.lower() in drug_clean]
            if drug_clean
            else all_drugs
        )
        pairs = [
            {
                "gene": sym,
                "drug": d,
                "cpic_level": rich["cpic_level"],
                "guideline": rich["guideline"],
                "guideline_url": rich["guideline_url"],
                "pmid": rich["pmid"],
                "clinical_summary": rich["clinical_summary"],
            }
            for d in matched_drugs
        ]
        notes: list[str] = [
            "Served from built-in CPIC Level A offline fallback table (verify against live https://api.cpicpgx.org/v1/ when online)."
        ]
        if drug_clean and not matched_drugs:
            notes.append(
                f"Drug '{drug_clean}' not listed among built-in fallback substrates for {sym} ({', '.join(all_drugs)})."
            )
        out: dict[str, Any] = {
            "source": "cpic_offline_fallback",
            "gene": sym,
            "drug": drug_clean,
            "found": bool(pairs) if drug_clean else True,
            "gene_found": True,
            "fallback_used": True,
            "cpic_level": rich["cpic_level"],
            "guideline": rich["guideline"],
            "guideline_url": rich["guideline_url"],
            "pmid": rich["pmid"],
            "pairs": pairs,
            "all_known_substrates": all_drugs,
            "key_alleles": list(rich["key_alleles"]),
            "clinical_summary": rich["clinical_summary"],
            "notes": notes,
        }
        if rich.get("paralog_warning"):
            out["paralog_warning"] = rich["paralog_warning"]
        return out

    # Secondary fallback via grounding.ontology_tables.CPIC_PGX_TABLE
    assert ont is not None
    all_drugs = [str(d) for d in (ont.get("key_substrates") or [])]
    matched_drugs = (
        [d for d in all_drugs if drug_clean in d.lower() or d.lower() in drug_clean]
        if drug_clean
        else all_drugs
    )
    pairs = [
        {
            "gene": sym,
            "drug": d,
            "cpic_level": "A",
            "guideline": str(ont.get("guideline") or "CPIC"),
            "guideline_url": "https://cpicpgx.org/guidelines/",
            "pmid": None,
            "clinical_summary": f"Offline ontology table lists {sym} with {d} ({ont.get('guideline', 'CPIC')}).",
        }
        for d in matched_drugs
    ]
    out_ont: dict[str, Any] = {
        "source": "cpic_offline_fallback",
        "gene": sym,
        "drug": drug_clean,
        "found": bool(pairs) if drug_clean else True,
        "gene_found": True,
        "fallback_used": True,
        "cpic_level": "A",
        "guideline": str(ont.get("guideline") or "CPIC"),
        "guideline_url": "https://cpicpgx.org/guidelines/",
        "pmid": None,
        "pairs": pairs,
        "all_known_substrates": all_drugs,
        "key_alleles": [
            {"allele": str(loc), "function": "See CPIC allele table", "activity_value": None}
            for loc in (ont.get("fallback_loci") or [])
        ],
        "clinical_summary": f"Offline CPIC/DPWG table entry for {sym} substrates: {', '.join(all_drugs)}.",
        "notes": [
            "Served from built-in ontology_tables.CPIC_PGX_TABLE fallback (verify against live CPIC API when online)."
        ],
    }
    if ont.get("paralog_warning"):
        out_ont["paralog_warning"] = str(ont["paralog_warning"])
    return out_ont


# ---------------------------------------------------------------------------
# Shared compacting helpers
# ---------------------------------------------------------------------------


def _utf8_json_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _truncate_str(text: str, max_chars: int) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def _shrink_generic(obj: Any, max_str: int, max_list: int) -> Any:
    if isinstance(obj, str):
        return _truncate_str(obj, max_str)
    if isinstance(obj, list):
        return [_shrink_generic(item, max_str, max_list) for item in obj[:max_list]]
    if isinstance(obj, Mapping):
        return {
            str(k): _shrink_generic(v, max_str, max_list)
            for k, v in obj.items()
            if str(k) not in {"raw", "raw_xml", "raw_response"}
        }
    return obj


def _normalize_pmid(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = re.sub(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^PMID:\s*", "", s, flags=re.IGNORECASE).strip("/")
    m = re.search(r"\b(\d{5,10})\b", s)
    return m.group(1) if m else None


def _is_no_network_env() -> bool:
    return os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# Shared strictly read-only, rate-limited, disk-cached HTTP base client
# ---------------------------------------------------------------------------


class _PrecisionOncologyHttpBase:
    """Strictly read-only, allowlisted, rate-limited, disk-cached HTTP base client.

    Security & offline invariants:
      - Strict HTTPS + hostname allowlist (`validate_bio_api_url`).
      - Strictly read-only: `GET` only, plus read-only GraphQL `POST` ONLY when
        `ALLOW_READONLY_GRAPHQL = True` and host is in `PRECISION_ONCOLOGY_GRAPHQL_HOSTS`.
      - `follow_redirects=False` always (never forwards credentials across redirects).
      - Strict `NO_NETWORK=1` fail-closed guard unless an injectable `httpx.BaseTransport`
        is provided (and `offline_only` was not explicitly forced True).
      - Disk caching keyed exclusively on sanitized URL/params/body (zero secrets on disk).
      - Zero-leak redaction on all responses, cached artifacts, and error messages.
    """

    SOURCE_ID: str = "precision_oncology"
    ALLOWED_HOSTS: frozenset[str] = PRECISION_ONCOLOGY_ALLOWED_HOSTS
    ALLOW_READONLY_GRAPHQL: bool = False

    def __init__(
        self,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        cache_dir: Optional[Path | str] = None,
        cache_ttl_seconds: Optional[float] = DEFAULT_CACHE_TTL_SECONDS,
        host_cache_ttl_seconds: Optional[Mapping[str, Optional[float]]] = None,
        timeout_s: float = 20.0,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        offline_only: Optional[bool] = None,
        max_retries: int = 2,
        backoff_base_s: Optional[float] = None,
        max_retry_delay_s: float = 30.0,
        user_agent: str = DEFAULT_USER_AGENT,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = transport
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        self.cache_ttl_seconds: Optional[float] = (
            float(cache_ttl_seconds) if cache_ttl_seconds is not None else None
        )
        merged_ttls: dict[str, Optional[float]] = dict(DEFAULT_HOST_CACHE_TTL_SECONDS)
        if host_cache_ttl_seconds:
            for host, ttl_val in host_cache_ttl_seconds.items():
                merged_ttls[str(host).lower()] = float(ttl_val) if ttl_val is not None else None
        self.host_cache_ttl_seconds = merged_ttls
        self.timeout_s = float(timeout_s)
        self._offline_only_override = offline_only
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = (
            float(backoff_base_s)
            if backoff_base_s is not None
            else (0.0 if transport is not None else 0.5)
        )
        self.max_retry_delay_s = max(0.0, float(max_retry_delay_s))
        self.user_agent = user_agent
        self._sleeper = sleeper
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(
            host_rates=PRECISION_ONCOLOGY_HOST_RATES_PER_SEC,
            burst_capacity=5.0,
        )
        self._http_client: Optional[httpx.Client] = None
        self.network_calls_made: int = 0
        self._active_secrets: list[str] = []

    def _register_client_secret(self, secret: Optional[str]) -> Optional[str]:
        if not secret or not isinstance(secret, str):
            return None
        cleaned = secret.strip()
        if not cleaned:
            return None
        register_runtime_secret(cleaned)
        if cleaned not in self._active_secrets:
            self._active_secrets.append(cleaned)
        return cleaned

    def _scrub(self, text: str) -> str:
        return redact_text(text, extra_secrets=tuple(self._active_secrets))

    def _scrub_obj(self, obj: Any) -> Any:
        return redact_obj(obj, extra_secrets=tuple(self._active_secrets))

    def _is_offline_blocked(self) -> bool:
        if self._offline_only_override is not None:
            return bool(self._offline_only_override)
        if self._transport is not None:
            return False
        return _is_no_network_env()

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None:
            kwargs: dict[str, Any] = {
                "timeout": self.timeout_s,
                "follow_redirects": False,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._http_client = httpx.Client(**kwargs)
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _disk_cache_path(self, cache_key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{self.SOURCE_ID}_{cache_key}.json"

    def effective_cache_ttl(self, host: str) -> Optional[float]:
        """Return active disk-cache TTL (seconds) for `host`, or `None` if expiry is disabled."""
        h = host.strip().lower()
        if h in self.host_cache_ttl_seconds:
            return self.host_cache_ttl_seconds[h]
        return self.cache_ttl_seconds

    def _read_disk_cache(
        self,
        cache_key: str,
        *,
        max_age_seconds: Optional[float] = None,
        allow_stale: bool = False,
    ) -> Optional[BioApiResponse]:
        path = self._disk_cache_path(cache_key)
        if path is None or not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            resp = BioApiResponse.model_validate(raw)
        except (OSError, ValueError, TypeError, ValidationError):
            return None
        is_stale = is_cached_response_stale(resp, path, max_age_seconds=max_age_seconds)
        if is_stale and not allow_stale:
            return None
        return resp.model_copy(update={"from_cache": True, "cache_stale": is_stale})

    def _write_disk_cache(self, response: BioApiResponse) -> None:
        path = self._disk_cache_path(response.cache_key)
        if path is None:
            return
        safe_resp = response.model_copy(
            update={
                "url": self._scrub(strip_sensitive_query_params(response.url)),
                "text": self._scrub(response.text),
                "json_data": self._scrub_obj(response.json_data) if response.json_data is not None else None,
                "headers": {
                    k.lower(): self._scrub(v)
                    for k, v in response.headers.items()
                    if k.lower() not in _SENSITIVE_RESPONSE_HEADERS
                },
            }
        )
        atomic_write_json(path, safe_resp)

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        auth_headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
        max_age_seconds: Optional[float] = None,
        expect_json: bool = True,
        max_response_bytes: Optional[int] = None,
    ) -> BioApiResponse:
        verb = method.strip().upper()
        hostname = validate_bio_api_url(url, allowed_hosts=self.ALLOWED_HOSTS)

        if verb == "GET":
            pass
        elif verb == "POST":
            if not (self.ALLOW_READONLY_GRAPHQL and hostname in PRECISION_ONCOLOGY_GRAPHQL_HOSTS):
                raise PermissionError(
                    f"{type(self).__name__} is strictly read-only: POST forbidden on host {hostname!r}"
                )
            if not isinstance(json_body, Mapping) or not _is_readonly_graphql_query(json_body):
                raise PermissionError(
                    f"{type(self).__name__} POST on {hostname!r} permits only read-only GraphQL query payloads"
                )
        else:
            raise PermissionError(
                f"{type(self).__name__} is strictly read-only: HTTP method {verb!r} is forbidden"
            )

        sanitized_url, sanitized_params = sanitize_url_and_params(url, params=params)
        norm_url = normalize_url_with_params(sanitized_url, params=sanitized_params)
        cache_key = build_cache_key(
            verb, sanitized_url, params=sanitized_params, json_body=json_body
        )

        if use_cache:
            ttl = self.effective_cache_ttl(hostname) if max_age_seconds is None else max_age_seconds
            cached = self._read_disk_cache(
                cache_key,
                max_age_seconds=ttl,
                allow_stale=self._is_offline_blocked(),
            )
            if cached is not None:
                return cached

        if self._is_offline_blocked():
            raise OfflineCacheMissError(
                f"Offline guard active (NO_NETWORK=1 or offline_only=True): blocked live {verb} {norm_url}"
            )

        req_headers: dict[str, str] = {"User-Agent": self.user_agent}
        if headers:
            req_headers.update({str(k): str(v) for k, v in headers.items()})
        if auth_headers:
            req_headers.update({str(k): str(v) for k, v in auth_headers.items()})

        client = self._get_http_client()
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            self.rate_limiter.acquire(hostname)
            try:
                self.network_calls_made += 1
                raw_resp = client.request(
                    verb,
                    norm_url,
                    json=dict(json_body) if json_body is not None else None,
                    headers=req_headers,
                    timeout=self.timeout_s,
                    follow_redirects=False,
                )

                if raw_resp.status_code in {301, 302, 303, 307, 308}:
                    location = raw_resp.headers.get("location", "")
                    safe_loc = self._scrub(strip_sensitive_query_params(location)) if location else ""
                    raise BioApiError(
                        f"Redirect blocked ({raw_resp.status_code}) from {norm_url} to {safe_loc!r} "
                        f"(follow_redirects=False)"
                    )

                if raw_resp.status_code == 429 or 500 <= raw_resp.status_code < 600:
                    if attempt < self.max_retries:
                        retry_after = raw_resp.headers.get("Retry-After")
                        delay = min(self.backoff_base_s * (2**attempt), self.max_retry_delay_s)
                        if retry_after:
                            try:
                                ra_val = float(retry_after)
                                if math.isfinite(ra_val) and ra_val >= 0.0:
                                    delay = min(max(delay, ra_val), self.max_retry_delay_s)
                            except ValueError:
                                pass
                        if delay > 0.0:
                            self._sleeper(delay)
                        continue
                    safe_body = self._scrub(raw_resp.text[:300])
                    raise BioApiError(
                        f"{self.SOURCE_ID} HTTP {raw_resp.status_code} for {norm_url} "
                        f"after {self.max_retries + 1} attempts: {safe_body}"
                    )

                if raw_resp.status_code >= 400:
                    safe_body = self._scrub(raw_resp.text[:300])
                    raise BioApiError(
                        f"{self.SOURCE_ID} HTTP {raw_resp.status_code} for {norm_url}: {safe_body}"
                    )

                if max_response_bytes is not None and len(raw_resp.content) > max_response_bytes:
                    raise BioApiError(
                        f"{self.SOURCE_ID} response for {norm_url} exceeded safety cap "
                        f"({len(raw_resp.content)} > {max_response_bytes} bytes)"
                    )

                parsed_json: Optional[Any] = None
                json_valid = False
                try:
                    parsed_json = raw_resp.json()
                    json_valid = True
                except ValueError:
                    parsed_json = None
                    json_valid = False

                if expect_json and not json_valid:
                    safe_body = self._scrub(raw_resp.text[:300])
                    raise BioApiError(
                        f"{self.SOURCE_ID} returned non-JSON HTTP {raw_resp.status_code} for {norm_url}: {safe_body}"
                    )

                safe_headers = {
                    k.lower(): self._scrub(v)
                    for k, v in raw_resp.headers.items()
                    if k.lower() not in _SENSITIVE_RESPONSE_HEADERS
                }
                safe_text = self._scrub(raw_resp.text)
                safe_json = self._scrub_obj(parsed_json) if json_valid else None
                result = BioApiResponse(
                    url=norm_url,
                    method=verb,
                    status_code=raw_resp.status_code,
                    headers=safe_headers,
                    text=safe_text,
                    json_data=safe_json,
                    from_cache=False,
                    cache_key=cache_key,
                )
                if use_cache:
                    self._write_disk_cache(result)
                return result
            except (HostNotAllowedError, PermissionError, OfflineCacheMissError):
                raise
            except (httpx.HTTPError, BioApiError) as exc:
                last_exc = exc
                if attempt < self.max_retries and isinstance(exc, httpx.HTTPError):
                    delay = min(self.backoff_base_s * (2**attempt), self.max_retry_delay_s)
                    if delay > 0.0:
                        self._sleeper(delay)
                    continue
                raise BioApiError(
                    f"{self.SOURCE_ID} request failed for {norm_url}: {self._scrub(str(exc))}"
                ) from None

        safe_last = self._scrub(str(last_exc)) if last_exc is not None else "unknown error"
        raise BioApiError(f"{self.SOURCE_ID} request failed for {norm_url}: {safe_last}")

    def _get_json(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        auth_headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
    ) -> tuple[Any, bool]:
        resp = self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            auth_headers=auth_headers,
            use_cache=use_cache,
            expect_json=True,
        )
        try:
            return resp.json(), resp.from_cache
        except ValueError as exc:
            raise BioApiError(
                f"{self.SOURCE_ID} returned invalid JSON for {resp.url}: {self._scrub(str(exc))}"
            ) from None

    def _get_text(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        auth_headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
        max_response_bytes: Optional[int] = None,
    ) -> tuple[str, bool]:
        resp = self._request(
            "GET",
            url,
            params=params,
            headers=headers,
            auth_headers=auth_headers,
            use_cache=use_cache,
            expect_json=False,
            max_response_bytes=max_response_bytes,
        )
        return resp.text, resp.from_cache

    def _post_graphql(
        self,
        url: str,
        query: str,
        *,
        variables: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: bool = True,
    ) -> tuple[Any, bool]:
        body: dict[str, Any] = {"query": query}
        if variables is not None:
            body["variables"] = dict(variables)
        req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        resp = self._request(
            "POST",
            url,
            json_body=body,
            headers=req_headers,
            use_cache=use_cache,
            expect_json=True,
        )
        try:
            return resp.json(), resp.from_cache
        except ValueError as exc:
            raise BioApiError(
                f"{self.SOURCE_ID} returned invalid JSON for {resp.url}: {self._scrub(str(exc))}"
            ) from None


# ---------------------------------------------------------------------------
# 1. CIViC GraphQL Client (CC0-1.0 Public Domain)
# ---------------------------------------------------------------------------

_CIVIC_EVIDENCE_QUERY = """
query CivicVariantEvidence($molecularProfileName: String!, $diseaseName: String, $first: Int!) {
  evidenceItems(
    first: $first
    status: ACCEPTED
    molecularProfileName: $molecularProfileName
    diseaseName: $diseaseName
  ) {
    totalCount
    nodes {
      id
      name
      status
      evidenceType
      evidenceDirection
      significance
      evidenceLevel
      evidenceRating
      description
      molecularProfile { id name }
      disease { id name doid }
      therapies { id name ncitId }
      therapyInteractionType
      source { id citationId sourceType pmcId citation }
    }
  }
  assertions(
    first: $first
    status: ACCEPTED
    molecularProfileName: $molecularProfileName
    diseaseName: $diseaseName
  ) {
    totalCount
    nodes {
      id
      name
      status
      assertionType
      assertionDirection
      significance
      ampLevel
      summary
      molecularProfile { id name }
      disease { id name doid }
      therapies { id name ncitId }
    }
  }
}
""".strip()


def _classify_civic_response(significance: str, direction: str) -> str:
    sig_u = (significance or "").strip().upper()
    dir_u = (direction or "SUPPORTS").strip().upper()
    if dir_u in {"DOES_NOT_SUPPORT", "DOES NOT SUPPORT"}:
        return "NON_SUPPORTING"
    if any(tok in sig_u for tok in ("RESISTANCE", "REDUCED_SENSITIVITY", "REDUCED SENSITIVITY")):
        return "RESISTANCE"
    if any(tok in sig_u for tok in ("SENSITIVITY", "RESPONSE")):
        return "SENSITIVITY"
    return "OTHER"


def _parse_civic_therapies(raw_node: Mapping[str, Any]) -> list[str]:
    therapies: list[str] = []
    for key in ("therapies", "drugs"):
        vals = raw_node.get(key)
        if not isinstance(vals, list):
            continue
        for item in vals:
            if isinstance(item, Mapping):
                name = str(item.get("name") or "").strip()
            else:
                name = str(item or "").strip()
            if name and name not in therapies:
                therapies.append(name)
    return therapies


class CivicClient(_PrecisionOncologyHttpBase):
    """Read-only CIViC GraphQL API client (CC0-1.0 Public Domain)."""

    SOURCE_ID = "civic"
    ALLOWED_HOSTS = frozenset({"civicdb.org"})
    ALLOW_READONLY_GRAPHQL = True

    def fetch_variant_evidence(
        self,
        gene: str,
        variant: Optional[str] = None,
        disease: Optional[str] = None,
        *,
        limit: int = 10,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch accepted CIViC sensitivity/resistance evidence items and AMP/ASCO/CAP assertions."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for CIViC query: {gene!r}")

        clean_variant = (variant or "").strip() or None
        clean_disease = (disease or "").strip() or None
        first = max(1, min(100, int(limit)))

        mp_query: Optional[str] = None
        if clean_variant:
            mp_query = (
                clean_variant
                if clean_gene.lower() in clean_variant.lower()
                else f"{clean_gene} {clean_variant}"
            )

        variables: dict[str, Any] = {
            "molecularProfileName": mp_query or clean_gene,
            "diseaseName": clean_disease,
            "first": first,
        }
        payload, from_cache = self._post_graphql(
            CIVIC_GRAPHQL_URL,
            _CIVIC_EVIDENCE_QUERY,
            variables=variables,
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping):
            raise BioApiError("CIViC GraphQL returned non-object JSON payload")

        errors = payload.get("errors")
        data = payload.get("data")
        data_map = data if isinstance(data, Mapping) else {}
        has_any_gql_block = any(
            isinstance(data_map.get(k), Mapping)
            for k in ("evidenceItems", "assertions", "molecularProfiles")
        )
        if isinstance(errors, list) and errors and not has_any_gql_block:
            msgs = [
                str(e.get("message") if isinstance(e, Mapping) else e).strip()
                for e in errors
                if e
            ]
            raise BioApiError(f"CIViC GraphQL error: {self._scrub('; '.join(msgs) or 'unknown error')}")

        ev_block = data_map.get("evidenceItems") if isinstance(data_map.get("evidenceItems"), Mapping) else {}
        as_block = data_map.get("assertions") if isinstance(data_map.get("assertions"), Mapping) else {}

        raw_ev_nodes: list[Mapping[str, Any]] = []
        if isinstance(ev_block.get("nodes"), list):
            raw_ev_nodes.extend(n for n in ev_block["nodes"] if isinstance(n, Mapping))
        # Also support nested molecularProfiles.nodes[].evidenceItems.nodes shape
        mp_block = data_map.get("molecularProfiles")
        if isinstance(mp_block, Mapping) and isinstance(mp_block.get("nodes"), list):
            for mp_node in mp_block["nodes"]:
                if not isinstance(mp_node, Mapping):
                    continue
                nested_ev = mp_node.get("evidenceItems")
                if isinstance(nested_ev, Mapping) and isinstance(nested_ev.get("nodes"), list):
                    for ev in nested_ev["nodes"]:
                        if isinstance(ev, Mapping):
                            ev_copy = dict(ev)
                            ev_copy.setdefault("molecularProfile", {"name": mp_node.get("name")})
                            raw_ev_nodes.append(ev_copy)

        raw_as_nodes: list[Mapping[str, Any]] = []
        if isinstance(as_block.get("nodes"), list):
            raw_as_nodes.extend(n for n in as_block["nodes"] if isinstance(n, Mapping))

        evidence_items: list[dict[str, Any]] = []
        sensitivity_evidence: list[dict[str, Any]] = []
        resistance_evidence: list[dict[str, Any]] = []
        pmids_set: set[str] = set()
        therapies_seen: list[str] = []
        diseases_seen: list[str] = []

        for node in raw_ev_nodes[:first]:
            mp_obj = node.get("molecularProfile") if isinstance(node.get("molecularProfile"), Mapping) else {}
            dis_obj = node.get("disease") if isinstance(node.get("disease"), Mapping) else {}
            src_obj = node.get("source") if isinstance(node.get("source"), Mapping) else {}

            sig = str(node.get("significance") or node.get("clinicalSignificance") or "").strip().upper()
            direction = str(node.get("evidenceDirection") or "SUPPORTS").strip().upper()
            ev_level = str(node.get("evidenceLevel") or "").strip().upper()
            ev_type = str(node.get("evidenceType") or "").strip().upper()
            resp_class = _classify_civic_response(sig, direction)

            dis_name = str(dis_obj.get("name") or "").strip() or None
            dis_doid = str(dis_obj.get("doid") or "").strip() or None
            if dis_name and dis_name not in diseases_seen:
                diseases_seen.append(dis_name)

            therapies = _parse_civic_therapies(node)
            for th in therapies:
                if th not in therapies_seen:
                    therapies_seen.append(th)

            pmid = _normalize_pmid(src_obj.get("pmid"))
            if not pmid and str(src_obj.get("sourceType") or "").upper() == "PUBMED":
                pmid = _normalize_pmid(src_obj.get("citationId"))
            if pmid:
                pmids_set.add(pmid)

            item = {
                "id": node.get("id"),
                "name": str(node.get("name") or f"EID{node.get('id', '')}").strip(),
                "status": str(node.get("status") or "ACCEPTED").strip().upper(),
                "molecular_profile": str(mp_obj.get("name") or mp_query or clean_gene).strip(),
                "evidence_type": ev_type,
                "evidence_direction": direction,
                "significance": sig,
                "clinical_significance": sig,
                "evidence_level": ev_level,
                "evidence_rating": node.get("evidenceRating"),
                "response_class": resp_class,
                "disease": dis_name,
                "disease_doid": dis_doid,
                "therapies": therapies,
                "therapy_interaction_type": node.get("therapyInteractionType"),
                "pmid": pmid,
                "citation": str(src_obj.get("citation") or "").strip() or None,
                "description": str(node.get("description") or "").strip(),
            }
            evidence_items.append(item)
            if resp_class == "SENSITIVITY":
                sensitivity_evidence.append(item)
            elif resp_class == "RESISTANCE":
                resistance_evidence.append(item)

        assertions: list[dict[str, Any]] = []
        for node in raw_as_nodes[:first]:
            mp_obj = node.get("molecularProfile") if isinstance(node.get("molecularProfile"), Mapping) else {}
            dis_obj = node.get("disease") if isinstance(node.get("disease"), Mapping) else {}
            dis_name = str(dis_obj.get("name") or "").strip() or None
            if dis_name and dis_name not in diseases_seen:
                diseases_seen.append(dis_name)
            therapies = _parse_civic_therapies(node)
            for th in therapies:
                if th not in therapies_seen:
                    therapies_seen.append(th)
            sig = str(node.get("significance") or node.get("clinicalSignificance") or "").strip().upper()
            assertions.append(
                {
                    "id": node.get("id"),
                    "name": str(node.get("name") or f"AID{node.get('id', '')}").strip(),
                    "status": str(node.get("status") or "ACCEPTED").strip().upper(),
                    "molecular_profile": str(mp_obj.get("name") or mp_query or clean_gene).strip(),
                    "assertion_type": str(node.get("assertionType") or "").strip().upper(),
                    "assertion_direction": str(node.get("assertionDirection") or "").strip().upper(),
                    "significance": sig,
                    "amp_level": str(node.get("ampLevel") or "").strip() or None,
                    "disease": dis_name,
                    "disease_doid": str(dis_obj.get("doid") or "").strip() or None,
                    "therapies": therapies,
                    "summary": str(node.get("summary") or "").strip(),
                }
            )

        return {
            "source": "civic",
            "license": CIVIC_LICENSE,
            "attribution": CIVIC_ATTRIBUTION,
            "gene": clean_gene,
            "variant": clean_variant,
            "disease": clean_disease,
            "evidence_items": evidence_items,
            "sensitivity_evidence": sensitivity_evidence,
            "resistance_evidence": resistance_evidence,
            "assertions": assertions,
            "therapies": therapies_seen,
            "diseases": diseases_seen,
            "pmids": sorted(pmids_set),
            "counts": {
                "total_evidence": len(evidence_items),
                "sensitivity": len(sensitivity_evidence),
                "resistance": len(resistance_evidence),
                "assertions": len(assertions),
            },
            "from_cache": from_cache,
        }


# ---------------------------------------------------------------------------
# 2. CPIC REST API Client (`https://api.cpicpgx.org/v1/`)
# ---------------------------------------------------------------------------


class CpicClient(_PrecisionOncologyHttpBase):
    """Read-only CPIC REST API v1 client with built-in CPIC Level A offline fallback."""

    SOURCE_ID = "cpic"
    ALLOWED_HOSTS = frozenset({"api.cpicpgx.org"})

    @staticmethod
    def lookup_cpic_fallback(gene: str, drug: Optional[str] = None) -> dict[str, Any]:
        return lookup_cpic_fallback(gene, drug=drug)

    def fetch_pairs(
        self,
        gene: str,
        *,
        drug: Optional[str] = None,
        limit: int = 50,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query live CPIC `/pair` endpoint for a gene (optional client-side drug filter)."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for CPIC query: {gene!r}")
        max_results = max(1, min(200, int(limit)))
        drug_low = (drug or "").strip().lower() or None
        params: dict[str, Any] = {
            "genesymbol": f"eq.{clean_gene}",
            "limit": 200 if drug_low else max_results,
        }
        payload, _ = self._get_json(f"{CPIC_BASE_URL}/pair", params=params, use_cache=use_cache)
        rows = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, Mapping) else [])

        pairs: list[dict[str, Any]] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            drug_obj = row.get("drug") if isinstance(row.get("drug"), Mapping) else {}
            drug_name = str(
                row.get("drugname") or row.get("drug_name") or drug_obj.get("name") or row.get("drugid") or ""
            ).strip()
            if drug_low and (
                not drug_name
                or (drug_low not in drug_name.lower() and drug_name.lower() not in drug_low)
            ):
                continue
            pairs.append(
                {
                    "pair_id": row.get("pairid") or row.get("id"),
                    "gene": str(row.get("genesymbol") or clean_gene).strip().upper(),
                    "drug_id": row.get("drugid"),
                    "drug": drug_name,
                    "cpic_level": str(row.get("cpiclevel") or row.get("cpic_level") or "").strip().upper() or None,
                    "cpic_status": str(row.get("cpicstatus") or "").strip() or None,
                    "pgx_testing": str(row.get("pgxtesting") or "").strip() or None,
                    "guideline_id": row.get("guidelineid"),
                    "used_for_recommendation": bool(row.get("usedforrecommendation", False)),
                }
            )
            if len(pairs) >= max_results:
                break
        return pairs

    def fetch_alleles(
        self,
        gene: str,
        *,
        limit: int = 50,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query live CPIC `/allele` endpoint for clinical allele function & activity values."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for CPIC allele query: {gene!r}")
        params = {"genesymbol": f"eq.{clean_gene}", "limit": max(1, min(200, int(limit)))}
        payload, _ = self._get_json(f"{CPIC_BASE_URL}/allele", params=params, use_cache=use_cache)
        rows = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, Mapping) else [])

        alleles: list[dict[str, Any]] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            alleles.append(
                {
                    "gene": str(row.get("genesymbol") or clean_gene).strip().upper(),
                    "allele": str(row.get("name") or row.get("allele") or "").strip(),
                    "clinical_function": str(
                        row.get("clinicalfunctionalstatus") or row.get("functionalstatus") or ""
                    ).strip()
                    or None,
                    "activity_value": row.get("activityvalue"),
                    "strength": str(row.get("strength") or "").strip() or None,
                }
            )
        return alleles

    def fetch_guidelines(
        self,
        *,
        gene: Optional[str] = None,
        guideline_id: Optional[int | str] = None,
        limit: int = 20,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query live CPIC `/guideline` endpoint by guideline ID or gene."""
        params: dict[str, Any] = {"limit": max(1, min(100, int(limit)))}
        if guideline_id is not None:
            params["id"] = f"eq.{guideline_id}"
        elif gene:
            clean_gene = gene.strip().upper()
            if not _SAFE_GENE_RE.fullmatch(clean_gene):
                raise ValueError(f"Invalid gene symbol for CPIC guideline query: {gene!r}")
            params["genes"] = f"cs.{{{clean_gene}}}"
        payload, _ = self._get_json(f"{CPIC_BASE_URL}/guideline", params=params, use_cache=use_cache)
        rows = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, Mapping) else [])

        guidelines: list[dict[str, Any]] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            guidelines.append(
                {
                    "id": row.get("id"),
                    "name": str(row.get("name") or "").strip(),
                    "url": str(row.get("url") or "").strip() or None,
                    "pmid": _normalize_pmid(row.get("pmid")),
                    "genes": list(row.get("genes") or []) if isinstance(row.get("genes"), list) else [],
                }
            )
        return guidelines

    def fetch_recommendations(
        self,
        *,
        guideline_id: Optional[int | str] = None,
        drug_id: Optional[str] = None,
        limit: int = 50,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query live CPIC `/recommendation` endpoint for genotype/phenotype dosing recommendations."""
        params: dict[str, Any] = {"limit": max(1, min(200, int(limit)))}
        if guideline_id is not None:
            params["guidelineid"] = f"eq.{guideline_id}"
        if drug_id:
            params["drugid"] = f"eq.{drug_id.strip()}"
        payload, _ = self._get_json(f"{CPIC_BASE_URL}/recommendation", params=params, use_cache=use_cache)
        rows = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, Mapping) else [])

        recs: list[dict[str, Any]] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            recs.append(
                {
                    "id": row.get("id"),
                    "guideline_id": row.get("guidelineid"),
                    "drug_id": row.get("drugid"),
                    "classification": str(row.get("classification") or "").strip() or None,
                    "phenotypes": row.get("phenotypes") if isinstance(row.get("phenotypes"), Mapping) else {},
                    "activity_score": row.get("activityscore") if isinstance(row.get("activityscore"), Mapping) else {},
                    "implications": row.get("implications") if isinstance(row.get("implications"), Mapping) else {},
                    "drug_recommendation": str(row.get("drugrecommendation") or "").strip(),
                    "comments": str(row.get("comments") or "").strip() or None,
                }
            )
        return recs

    def fetch_gene_drug_guidance(
        self,
        gene: str,
        drug: Optional[str] = None,
        *,
        limit: int = 20,
        fallback_on_error: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch live CPIC pairs, alleles, guidelines & recommendations with graceful offline fallback."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for CPIC query: {gene!r}")
        clean_drug = (drug or "").strip() or None

        try:
            pairs = self.fetch_pairs(clean_gene, drug=clean_drug, limit=limit, use_cache=use_cache)
            alleles = self.fetch_alleles(clean_gene, limit=limit, use_cache=use_cache)

            guideline_ids = list(
                dict.fromkeys(p["guideline_id"] for p in pairs if p.get("guideline_id") is not None)
            )
            guidelines: list[dict[str, Any]] = []
            recommendations: list[dict[str, Any]] = []

            if guideline_ids:
                for gid in guideline_ids[:3]:
                    try:
                        guidelines.extend(
                            self.fetch_guidelines(guideline_id=gid, limit=5, use_cache=use_cache)
                        )
                    except (OfflineCacheMissError, BioApiError):
                        pass
                    try:
                        recommendations.extend(
                            self.fetch_recommendations(guideline_id=gid, limit=limit, use_cache=use_cache)
                        )
                    except (OfflineCacheMissError, BioApiError):
                        pass
            else:
                try:
                    guidelines = self.fetch_guidelines(gene=clean_gene, limit=5, use_cache=use_cache)
                except (OfflineCacheMissError, BioApiError):
                    guidelines = []

            return {
                "source": "cpic",
                "status": "OK",
                "gene": clean_gene,
                "drug": clean_drug,
                "fallback_used": False,
                "pairs": pairs,
                "alleles": alleles,
                "guidelines": guidelines,
                "recommendations": recommendations[:limit],
                "counts": {
                    "pairs": len(pairs),
                    "alleles": len(alleles),
                    "guidelines": len(guidelines),
                    "recommendations": min(len(recommendations), limit),
                },
            }
        except (OfflineCacheMissError, BioApiError) as exc:
            if not fallback_on_error:
                raise
            fb = lookup_cpic_fallback(clean_gene, drug=clean_drug)
            return {
                "source": "cpic",
                "status": "OFFLINE_FALLBACK",
                "gene": clean_gene,
                "drug": clean_drug,
                "fallback_used": True,
                "offline_reason": self._scrub(str(exc)),
                "pairs": fb.get("pairs", []),
                "alleles": fb.get("key_alleles", []),
                "guidelines": (
                    [
                        {
                            "name": fb.get("guideline"),
                            "url": fb.get("guideline_url"),
                            "pmid": fb.get("pmid"),
                        }
                    ]
                    if fb.get("guideline")
                    else []
                ),
                "recommendations": (
                    [{"classification": "Fallback Summary", "drug_recommendation": fb["clinical_summary"]}]
                    if fb.get("clinical_summary")
                    else []
                ),
                "fallback": fb,
                "counts": {
                    "pairs": len(fb.get("pairs", [])),
                    "alleles": len(fb.get("key_alleles", [])),
                    "guidelines": 1 if fb.get("guideline") else 0,
                    "recommendations": 1 if fb.get("clinical_summary") else 0,
                },
            }


# ---------------------------------------------------------------------------
# 2B. Deterministic CPIC PGx Diplotype -> Activity Score / Phenotype & CYP2D6 Phenoconversion
# ---------------------------------------------------------------------------

CYP2D6_STRONG_INHIBITORS: frozenset[str] = frozenset(
    {
        "fluoxetine",
        "paroxetine",
        "bupropion",
        "quinidine",
        "cinacalcet",
        "terbinafine",
    }
)
CYP2D6_MODERATE_INHIBITORS: frozenset[str] = frozenset(
    {
        "duloxetine",
        "sertraline",
        "mirabegron",
        "abiraterone",
        "cimetidine",
        "amiodarone",
        "celecoxib",
    }
)
_CYP2D6_ALLELE_ACTIVITY: dict[str, float] = {
    "*1": 1.0,
    "*2": 1.0,
    "*33": 1.0,
    "*35": 1.0,
    "*9": 0.5,
    "*17": 0.5,
    "*29": 0.5,
    "*41": 0.5,
    "*10": 0.25,
    "*36": 0.0,
    "*3": 0.0,
    "*4": 0.0,
    "*5": 0.0,
    "*6": 0.0,
    "*7": 0.0,
    "*8": 0.0,
    "*11": 0.0,
    "*12": 0.0,
    "*14": 0.0,
    "*15": 0.0,
    "*1xN": 2.0,
    "*2xN": 2.0,
    "*1XN": 2.0,
    "*2XN": 2.0,
    "*1x2": 2.0,
    "*2x2": 2.0,
}


def _cyp2d6_phenotype_from_as(activity_score: float) -> str:
    if activity_score <= 0.0:
        return "Poor Metabolizer"
    if activity_score <= 1.0:
        return "Intermediate Metabolizer"
    if activity_score <= 2.25:
        return "Normal Metabolizer"
    return "Ultrarapid Metabolizer"


def apply_cyp2d6_phenoconversion(
    genotype_activity_score: float,
    concomitant_medications: Sequence[str] = (),
) -> dict[str, Any]:
    """Adjust CYP2D6 genotype Activity Score for strong (0.0x) and moderate (0.5x) CYP2D6 inhibitors."""
    if not math.isfinite(genotype_activity_score) or genotype_activity_score < 0.0:
        raise ValueError(f"Invalid CYP2D6 genotype_activity_score: {genotype_activity_score!r}")
    strong_hits: list[str] = []
    moderate_hits: list[str] = []
    for raw_med in concomitant_medications:
        m_low = str(raw_med or "").strip().lower()
        if not m_low:
            continue
        for inh in CYP2D6_STRONG_INHIBITORS:
            if re.search(rf"\b{re.escape(inh)}\b", m_low) and inh not in strong_hits:
                strong_hits.append(inh)
        for inh in CYP2D6_MODERATE_INHIBITORS:
            if re.search(rf"\b{re.escape(inh)}\b", m_low) and inh not in moderate_hits:
                moderate_hits.append(inh)

    factor = 0.0 if strong_hits else (0.5 if moderate_hits else 1.0)
    eff_as = round(float(genotype_activity_score) * factor, 4)
    geno_pheno = _cyp2d6_phenotype_from_as(float(genotype_activity_score))
    eff_pheno = _cyp2d6_phenotype_from_as(eff_as)
    phenoconverted = geno_pheno != eff_pheno
    note = (
        f"CYP2D6 phenoconversion detected: concomitant inhibitor(s) ({', '.join(strong_hits + moderate_hits)}) "
        f"reduce genotype Activity Score {genotype_activity_score:g} ({geno_pheno}) by {factor:g}x to "
        f"effective Activity Score {eff_as:g} ({eff_pheno}); discuss endoxifen/prodrug bioactivation "
        f"and drug-interaction impact with oncology pharmacy."
        if (strong_hits or moderate_hits)
        else f"No CYP2D6 inhibitor phenoconversion identified (Activity Score {eff_as:g}, {eff_pheno})."
    )
    return {
        "gene": "CYP2D6",
        "genotype_activity_score": round(float(genotype_activity_score), 4),
        "genotype_phenotype": geno_pheno,
        "phenoconversion_factor": factor,
        "effective_activity_score": eff_as,
        "effective_phenotype": eff_pheno,
        "phenoconverted": phenoconverted,
        "strong_inhibitors_active": strong_hits,
        "moderate_inhibitors_active": moderate_hits,
        "clinical_note": note,
    }


def translate_pgx_diplotype_to_phenotype(
    gene: str,
    *,
    diplotype: Optional[str] = None,
    observed_variants: Sequence[str] = (),
    tandem_repeat_alleles: Optional[Mapping[str, int]] = None,
    assay_modality: Optional[str] = None,
    concomitant_medications: Sequence[str] = (),
    variants_phased: bool = False,
) -> dict[str, Any]:
    """Deterministically translate PGx star diplotypes, HGVS/rsID calls, or Stage 2C repeat reads into CPIC phenotypes."""
    clean_gene = gene.strip().upper()
    warnings: list[str] = []
    dip_norm = (diplotype or "").strip()
    obs_list = [str(v).strip() for v in observed_variants if str(v).strip()]
    obs_blob = " ; ".join([dip_norm, *obs_list])
    assay_low = (assay_modality or "").strip().lower()

    if clean_gene == "DPYD":
        is_exome_only = any(tok in assay_low for tok in ("wes", "exome")) and "wgs" not in assay_low
        if is_exome_only:
            warnings.append(
                "DPYD_EXOME_INTRONIC_BLIND_SPOT: Exome-only sequencing does not reliably cover causal "
                "deep-intronic HapB3 variant c.1129-5923C>G (rs75017182); discuss targeted DPYD genotyping."
            )

        has_c1236 = bool(re.search(r"c\.1236G>A|rs56038477|p\.Glu412=", obs_blob, re.IGNORECASE))
        has_c1129 = bool(re.search(r"c\.1129-5923C>G|rs75017182", obs_blob, re.IGNORECASE))
        if has_c1236 and not has_c1129:
            warnings.append(
                "DPYD_HAPB3_PROXY_INCOMPLETE_LD: Exonic proxy c.1236G>A (rs56038477) detected without direct "
                "verification of causal intronic c.1129-5923C>G (rs75017182); incomplete linkage disequilibrium "
                "(r^2 < 1 across ancestries) risks unnecessary fluoropyrimidine dose reduction if c.1129-5923C>G is wild-type."
            )

        defect_activities: list[tuple[str, float]] = []

        def _count_hits(pattern: str) -> int:
            if not re.search(pattern, obs_blob, re.IGNORECASE):
                return 0
            if re.search(rf"(?:{pattern})[^;]*(?:hom|1/1|1\|1|biallelic)", obs_blob, re.IGNORECASE) or (
                dip_norm and len(re.findall(pattern, dip_norm, re.IGNORECASE)) >= 2
            ):
                return 2
            return 1

        for label, pat, act_v in (
            ("*2A (c.1905+1G>A)", r"\*2A|c\.1905\+1G>A|rs3918290", 0.0),
            ("*13 (c.1679T>G)", r"\*13\b|c\.1679T>G|p\.Ile560Ser|rs55886062", 0.0),
            ("c.2846A>T", r"c\.2846A>T|p\.Asp949Val|rs67376798", 0.5),
            ("c.557A>G (p.Tyr186Cys)", r"c\.557A>G|p\.Tyr186Cys|p\.Y186C|rs115232898", 0.5),
        ):
            for _ in range(_count_hits(pat)):
                defect_activities.append((label, act_v))

        hapb3_copies = max(
            _count_hits(r"HapB3|c\.1129-5923C>G|rs75017182"),
            _count_hits(r"c\.1236G>A|rs56038477"),
        )
        for _ in range(hapb3_copies):
            hap_lbl = "HapB3 (c.1129-5923C>G)" if has_c1129 else "HapB3 proxy (c.1236G>A)"
            defect_activities.append((hap_lbl, 0.5))

        selected = defect_activities[:2]
        while len(selected) < 2:
            selected.append(("*1 (Reference)", 1.0))
        total_as = round(selected[0][1] + selected[1][1], 2)
        if total_as >= 2.0:
            pheno = "Normal Metabolizer"
        elif total_as >= 1.0:
            pheno = "Intermediate Metabolizer"
        else:
            pheno = "Poor Metabolizer"

        return {
            "gene": "DPYD",
            "inferred_diplotype": dip_norm or f"{selected[0][0]} / {selected[1][0]}",
            "activity_score": total_as,
            "phenotype": pheno,
            "warnings": warnings,
        }

    if clean_gene == "UGT1A1":
        dec_alleles: list[str] = []
        if isinstance(tandem_repeat_alleles, Mapping) and tandem_repeat_alleles:
            ta6 = int(tandem_repeat_alleles.get("TA6", 0))
            ta7 = int(tandem_repeat_alleles.get("TA7", 0)) + int(tandem_repeat_alleles.get("TA8", 0))
            tot_ta = ta6 + ta7
            if tot_ta >= 10:
                ta7_frac = ta7 / float(tot_ta)
                if ta7_frac >= 0.80:
                    dec_alleles.extend(["*28 (TA7)", "*28 (TA7)"])
                elif ta7_frac >= 0.20:
                    dec_alleles.append("*28 (TA7)")

        if not dec_alleles and dip_norm:
            parts = [p.strip() for p in dip_norm.split("/") if p.strip()]
            for p in parts:
                if any(tok in p.upper() for tok in ("*28", "*6", "*80", "*37", "TA7", "TA8")):
                    dec_alleles.append(p)

        if not dip_norm:
            if not dec_alleles:
                if re.search(r"(?:\*28|rs8175347|TA7)[^;]*(?:hom|1/1|1\|1|TA7/TA7)", obs_blob, re.IGNORECASE):
                    dec_alleles.extend(["*28", "*28"])
                elif re.search(r"\*28|rs8175347|TA7", obs_blob, re.IGNORECASE):
                    dec_alleles.append("*28")
            if re.search(r"(?:\*6\b|c\.211G>A|p\.Gly71Arg|p\.G71R|rs4148323)[^;]*(?:hom|1/1|1\|1)", obs_blob, re.IGNORECASE):
                dec_alleles.extend(["*6", "*6"])
            elif re.search(r"\*6\b|c\.211G>A|p\.Gly71Arg|p\.G71R|rs4148323", obs_blob, re.IGNORECASE):
                dec_alleles.append("*6")

        n_dec = min(2, len(dec_alleles))
        if n_dec == 0:
            pheno = "Normal Metabolizer"
            inf_dip = dip_norm or "*1/*1"
        elif n_dec == 1:
            pheno = "Intermediate Metabolizer"
            inf_dip = dip_norm or f"*1/{dec_alleles[0]}"
        else:
            pheno = "Poor Metabolizer"
            inf_dip = dip_norm or f"{dec_alleles[0]}/{dec_alleles[1]}"
        return {
            "gene": "UGT1A1",
            "inferred_diplotype": inf_dip,
            "decreased_function_allele_count": n_dec,
            "phenotype": pheno,
            "warnings": warnings,
        }

    if clean_gene == "TPMT":
        has_460 = bool(re.search(r"c\.460G>A|p\.Ala154Thr|rs1800460|\*3B", obs_blob, re.IGNORECASE))
        has_719 = bool(re.search(r"c\.719A>G|p\.Tyr240Cys|rs1142345|\*3C", obs_blob, re.IGNORECASE))
        has_238 = bool(re.search(r"c\.238G>C|p\.Ala80Pro|rs1800462|\*2\b", obs_blob, re.IGNORECASE))

        if has_460 and has_719 and not variants_phased and not dip_norm:
            warnings.append(
                "TPMT_CIS_TRANS_PHASING_REQUIRED: Unphased heterozygous c.460G>A (rs1800460) and c.719A>G "
                "(rs1142345) cannot distinguish cis *1/*3A (Intermediate Metabolizer) from trans *3B/*3C "
                "(Poor Metabolizer with ~10-fold thiopurine dose reduction requirement); discuss phenotypic "
                "erythrocyte TPMT enzyme activity or phased PGx testing prior to thiopurine therapy."
            )
            return {
                "gene": "TPMT",
                "inferred_diplotype": "*1/*3A_or_*3B/*3C_unphased",
                "phenotype": "Indeterminate (Cis *1/*3A Intermediate vs Trans *3B/*3C Poor Metabolizer)",
                "phasing_ambiguous": True,
                "warnings": warnings,
            }

        if dip_norm:
            parts = [p.strip().upper() for p in dip_norm.split("/") if p.strip()]
            lof = sum(1 for p in parts if p in {"*2", "*3A", "*3B", "*3C", "*4"})
        else:
            lof = (1 if (has_460 and has_719 and variants_phased) else (int(has_460) + int(has_719))) + int(has_238)
            if re.search(r"hom|1/1|1\|1", obs_blob, re.IGNORECASE) and lof >= 1:
                lof = 2
        lof = min(2, lof)
        pheno = "Normal Metabolizer" if lof == 0 else ("Intermediate Metabolizer" if lof == 1 else "Poor Metabolizer")
        return {
            "gene": "TPMT",
            "inferred_diplotype": dip_norm or ("*1/*1" if lof == 0 else ("*1/*3A" if (has_460 and has_719) else f"*1/LoF({lof})")),
            "no_function_allele_count": lof,
            "phenotype": pheno,
            "phasing_ambiguous": False,
            "warnings": warnings,
        }

    if clean_gene == "NUDT15":
        if dip_norm:
            parts = [p.strip().upper() for p in dip_norm.split("/") if p.strip()]
            lof = sum(1 for p in parts if p in {"*2", "*3", "*4", "*5", "*6", "*9"})
        else:
            has_c415 = bool(re.search(r"\*3\b|\*2\b|c\.415C>T|p\.Arg139Cys|p\.R139C|rs116855232", obs_blob, re.IGNORECASE))
            lof = 2 if (has_c415 and re.search(r"hom|1/1|1\|1", obs_blob, re.IGNORECASE)) else (1 if has_c415 else 0)
        pheno = "Normal Metabolizer" if lof == 0 else ("Intermediate Metabolizer" if lof == 1 else "Poor Metabolizer")
        return {
            "gene": "NUDT15",
            "inferred_diplotype": dip_norm or ("*1/*1" if lof == 0 else ("*1/*3" if lof == 1 else "*3/*3")),
            "no_function_allele_count": lof,
            "phenotype": pheno,
            "warnings": warnings,
        }

    if clean_gene == "CYP2D6":
        parts = [p.strip() for p in (dip_norm or "*1/*1").split("/") if p.strip()]
        if len(parts) == 1:
            parts = [parts[0], "*1"]
        total_geno_as = 0.0
        for al in parts[:2]:
            al_clean = al.upper().replace(" ", "")
            if al_clean in _CYP2D6_ALLELE_ACTIVITY:
                total_geno_as += _CYP2D6_ALLELE_ACTIVITY[al_clean]
            elif re.match(r"^\*[12]X(\d+)$", al_clean):
                copies = int(re.match(r"^\*[12]X(\d+)$", al_clean).group(1))  # type: ignore[union-attr]
                total_geno_as += float(copies)
            else:
                warnings.append(f"CYP2D6_UNKNOWN_ALLELE_DEFAULTED:{al}")
                total_geno_as += 1.0
        pheno_conv = apply_cyp2d6_phenoconversion(total_geno_as, concomitant_medications)
        if pheno_conv["phenoconverted"]:
            warnings.append(pheno_conv["clinical_note"])
        return {
            "gene": "CYP2D6",
            "inferred_diplotype": dip_norm or "*1/*1",
            "genotype_activity_score": pheno_conv["genotype_activity_score"],
            "genotype_phenotype": pheno_conv["genotype_phenotype"],
            "activity_score": pheno_conv["effective_activity_score"],
            "phenotype": pheno_conv["effective_phenotype"],
            "phenoconversion": pheno_conv,
            "warnings": warnings,
        }

    raise ValueError(f"Unsupported PGx gene {gene!r} for deterministic diplotype translation")


# ---------------------------------------------------------------------------
# 3. ClinPGx REST API Client (`https://api.clinpgx.org`, successor to PharmGKB)
# ---------------------------------------------------------------------------


def _extract_clinpgx_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, Mapping)]
    if isinstance(payload, Mapping):
        for key in ("data", "results", "items"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, Mapping)]
            if isinstance(val, Mapping):
                return [val]
    return []


class ClinPgxClient(_PrecisionOncologyHttpBase):
    """Read-only ClinPGx REST API v1 client (official successor to retired api.pharmgkb.org)."""

    SOURCE_ID = "clinpgx"
    ALLOWED_HOSTS = frozenset({"api.clinpgx.org"})

    def fetch_clinical_annotations(
        self,
        *,
        gene: Optional[str] = None,
        drug: Optional[str] = None,
        variant: Optional[str] = None,
        limit: int = 20,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query ClinPGx `/v1/data/clinicalAnnotation` by gene, drug, and/or variant."""
        if not any((gene, drug, variant)):
            raise ValueError("ClinPGx query requires at least one of gene, drug, or variant")
        params: dict[str, Any] = {"view": "base"}
        if gene:
            clean_gene = gene.strip().upper()
            if not _SAFE_GENE_RE.fullmatch(clean_gene):
                raise ValueError(f"Invalid gene symbol for ClinPGx: {gene!r}")
            params["location.genes.symbol"] = clean_gene
        if drug:
            params["relatedChemicals.name"] = drug.strip()
        if variant:
            params["location.fingerprint"] = variant.strip()

        payload, _ = self._get_json(
            f"{CLINPGX_BASE_URL}/data/clinicalAnnotation",
            params=params,
            use_cache=use_cache,
        )
        rows = _extract_clinpgx_rows(payload)
        out: list[dict[str, Any]] = []
        for row in rows[: max(1, int(limit))]:
            loc = row.get("location") if isinstance(row.get("location"), Mapping) else {}
            genes = [
                str(g.get("symbol") or g.get("name") or "").strip().upper()
                for g in (loc.get("genes") or row.get("relatedGenes") or [])
                if isinstance(g, Mapping) and (g.get("symbol") or g.get("name"))
            ]
            chemicals = [
                str(c.get("name") or "").strip()
                for c in (row.get("relatedChemicals") or [])
                if isinstance(c, Mapping) and c.get("name")
            ]
            loe = row.get("levelOfEvidence")
            loe_term = str(loe.get("term") if isinstance(loe, Mapping) else (loe or "")).strip() or None
            phenotypes = [
                str(p.get("term") if isinstance(p, Mapping) else p).strip()
                for p in (row.get("types") or row.get("phenotypeCategories") or [])
                if p
            ]
            out.append(
                {
                    "id": str(row.get("id") or row.get("accessionId") or "").strip(),
                    "genes": list(dict.fromkeys(genes)),
                    "drugs": list(dict.fromkeys(chemicals)),
                    "variant": str(loc.get("displayName") or loc.get("fingerprint") or "").strip() or None,
                    "level_of_evidence": loe_term,
                    "score": row.get("score"),
                    "phenotype_categories": [p for p in phenotypes if p],
                    "summary": str(row.get("summary") or row.get("text") or "").strip(),
                }
            )
        return out

    def fetch_dosing_guidelines(
        self,
        *,
        gene: Optional[str] = None,
        drug: Optional[str] = None,
        limit: int = 20,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query ClinPGx `/v1/data/guideline` for CPIC/DPWG/RNPGx dosing guidelines."""
        if not any((gene, drug)):
            raise ValueError("ClinPGx dosing guideline query requires gene or drug")
        params: dict[str, Any] = {"view": "base"}
        if gene:
            clean_gene = gene.strip().upper()
            if not _SAFE_GENE_RE.fullmatch(clean_gene):
                raise ValueError(f"Invalid gene symbol for ClinPGx: {gene!r}")
            params["relatedGenes.symbol"] = clean_gene
        if drug:
            params["relatedChemicals.name"] = drug.strip()

        payload, _ = self._get_json(
            f"{CLINPGX_BASE_URL}/data/guideline",
            params=params,
            use_cache=use_cache,
        )
        rows = _extract_clinpgx_rows(payload)
        out: list[dict[str, Any]] = []
        for row in rows[: max(1, int(limit))]:
            genes = [
                str(g.get("symbol") or g.get("name") or "").strip().upper()
                for g in (row.get("relatedGenes") or [])
                if isinstance(g, Mapping) and (g.get("symbol") or g.get("name"))
            ]
            chemicals = [
                str(c.get("name") or "").strip()
                for c in (row.get("relatedChemicals") or [])
                if isinstance(c, Mapping) and c.get("name")
            ]
            out.append(
                {
                    "id": str(row.get("id") or "").strip(),
                    "name": str(row.get("name") or "").strip(),
                    "source": str(row.get("source") or "").strip() or None,
                    "dosing_information": bool(row.get("dosingInformation", False)),
                    "recommendation": bool(row.get("recommendation", False)),
                    "genes": list(dict.fromkeys(genes)),
                    "drugs": list(dict.fromkeys(chemicals)),
                    "summary": str(
                        (row["summaryMarkdown"].get("html") or row.get("summary") or "")
                        if isinstance(row.get("summaryMarkdown"), Mapping)
                        else (row.get("summary") or "")
                    ).strip(),
                }
            )
        return out

    def fetch_drug_labels(
        self,
        *,
        gene: Optional[str] = None,
        drug: Optional[str] = None,
        limit: int = 20,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query ClinPGx `/v1/data/label` for FDA/EMA/PMDA PGx drug label annotations."""
        if not any((gene, drug)):
            raise ValueError("ClinPGx drug label query requires gene or drug")
        params: dict[str, Any] = {"view": "base"}
        if gene:
            clean_gene = gene.strip().upper()
            if not _SAFE_GENE_RE.fullmatch(clean_gene):
                raise ValueError(f"Invalid gene symbol for ClinPGx: {gene!r}")
            params["relatedGenes.symbol"] = clean_gene
        if drug:
            params["relatedChemicals.name"] = drug.strip()

        payload, _ = self._get_json(
            f"{CLINPGX_BASE_URL}/data/label",
            params=params,
            use_cache=use_cache,
        )
        rows = _extract_clinpgx_rows(payload)
        out: list[dict[str, Any]] = []
        for row in rows[: max(1, int(limit))]:
            genes = [
                str(g.get("symbol") or g.get("name") or "").strip().upper()
                for g in (row.get("relatedGenes") or [])
                if isinstance(g, Mapping) and (g.get("symbol") or g.get("name"))
            ]
            chemicals = [
                str(c.get("name") or "").strip()
                for c in (row.get("relatedChemicals") or [])
                if isinstance(c, Mapping) and c.get("name")
            ]
            out.append(
                {
                    "id": str(row.get("id") or "").strip(),
                    "name": str(row.get("name") or "").strip(),
                    "source": str(row.get("source") or "").strip() or None,
                    "testing_level": str(row.get("testingLevel") or "").strip() or None,
                    "has_dosing_info": bool(row.get("dosingInformation", False)),
                    "has_alternate_drug": bool(row.get("alternateDrugAvailable", False)),
                    "genes": list(dict.fromkeys(genes)),
                    "drugs": list(dict.fromkeys(chemicals)),
                    "summary": str(
                        (row["summaryMarkdown"].get("html") or row.get("summary") or "")
                        if isinstance(row.get("summaryMarkdown"), Mapping)
                        else (row.get("summary") or "")
                    ).strip(),
                }
            )
        return out

    def fetch_gene_drug_evidence(
        self,
        gene: Optional[str] = None,
        drug: Optional[str] = None,
        variant: Optional[str] = None,
        *,
        limit: int = 10,
        fallback_on_error: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch ClinPGx clinical annotations, dosing guidelines, and drug labels with clean fallback metadata."""
        if not any((gene, drug, variant)):
            raise ValueError("ClinPGx query requires at least one of gene, drug, or variant")
        clean_gene = gene.strip().upper() if gene else None
        clean_drug = drug.strip() if drug else None
        clean_variant = variant.strip() if variant else None
        successor_note = (
            "ClinPGx (https://api.clinpgx.org) is the official successor to the retired PharmGKB REST API."
        )

        try:
            annotations = self.fetch_clinical_annotations(
                gene=clean_gene, drug=clean_drug, variant=clean_variant, limit=limit, use_cache=use_cache
            )
            guidelines: list[dict[str, Any]] = []
            labels: list[dict[str, Any]] = []
            if clean_gene or clean_drug:
                try:
                    guidelines = self.fetch_dosing_guidelines(
                        gene=clean_gene, drug=clean_drug, limit=limit, use_cache=use_cache
                    )
                except (OfflineCacheMissError, BioApiError):
                    guidelines = []
                try:
                    labels = self.fetch_drug_labels(
                        gene=clean_gene, drug=clean_drug, limit=limit, use_cache=use_cache
                    )
                except (OfflineCacheMissError, BioApiError):
                    labels = []

            is_empty = not (annotations or guidelines or labels)
            cpic_fb = lookup_cpic_fallback(clean_gene, drug=clean_drug) if (is_empty and clean_gene) else None
            fallback_used = bool(cpic_fb and cpic_fb.get("gene_found"))
            return {
                "source": "clinpgx",
                "status": "EMPTY_WITH_FALLBACK" if fallback_used else ("EMPTY" if is_empty else "OK"),
                "successor_notice": successor_note,
                "gene": clean_gene,
                "drug": clean_drug,
                "variant": clean_variant,
                "fallback_used": fallback_used,
                "clinical_annotations": annotations,
                "dosing_guidelines": guidelines,
                "drug_labels": labels,
                **({"fallback": cpic_fb} if fallback_used else {}),
                "counts": {
                    "clinical_annotations": len(annotations),
                    "dosing_guidelines": len(guidelines),
                    "drug_labels": len(labels),
                },
            }
        except (OfflineCacheMissError, BioApiError) as exc:
            if not fallback_on_error:
                raise
            cpic_fb = lookup_cpic_fallback(clean_gene, drug=clean_drug) if clean_gene else None
            return {
                "source": "clinpgx",
                "status": "OFFLINE_FALLBACK",
                "successor_notice": successor_note,
                "gene": clean_gene,
                "drug": clean_drug,
                "variant": clean_variant,
                "fallback_used": True,
                "offline_reason": self._scrub(str(exc)),
                "clinical_annotations": [],
                "dosing_guidelines": [],
                "drug_labels": [],
                "fallback": cpic_fb or {"source": "cpic_offline_fallback", "found": False, "pairs": []},
                "counts": {
                    "clinical_annotations": 0,
                    "dosing_guidelines": 0,
                    "drug_labels": 0,
                },
            }


# ---------------------------------------------------------------------------
# 4. Ensembl REST Client (VEP MANE Select + Assembly Coordinate Liftover)
# ---------------------------------------------------------------------------

_VEP_RSID_RE = re.compile(r"^(?:rs\d+|COS[MV]\d+)$", re.IGNORECASE)
_VEP_NATIVE_REGION_RE = re.compile(
    r"^(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT):(\d+)-(\d+)(?::([+-]?1))?/([ACGTN-]+)$",
    re.IGNORECASE,
)
_VEP_COORD_VARIANT_RE = re.compile(
    r"^(?:(?:grch38|hg38|grch37|hg19):)?(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT)[:\-_\s]+(\d+)[:\-_\s]+([ACGTN]+)(?:>|/|[:\-_\s]+)([ACGTN]+)$",
    re.IGNORECASE,
)
_IMPACT_RANK: dict[str, int] = {"HIGH": 4, "MODERATE": 3, "LOW": 2, "MODIFIER": 1}


def _normalize_ensembl_chrom(chrom: str) -> str:
    cleaned = chrom.strip()
    if not _SAFE_CHROM_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid chromosome for Ensembl REST API: {chrom!r}")
    bare = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    if bare.upper() in {"M", "MT"}:
        return "MT"
    return bare.upper() if bare.upper() in {"X", "Y"} else bare


def _normalize_ensembl_build(build: str) -> str:
    low = (build or "").strip().lower()
    if low in {"grch37", "hg19", "b37"}:
        return "GRCh37"
    if low in {"grch38", "hg38", "b38"}:
        return "GRCh38"
    raise ValueError(f"Unsupported genome build for Ensembl assembly map: {build!r}")


def _format_target_chrom(raw_chrom: str, target_build: str) -> str:
    raw = str(raw_chrom).strip()
    bare = raw[3:] if raw.lower().startswith("chr") else raw
    if bare.upper() in {"M", "MT"}:
        return "MT" if target_build == "GRCh37" else "chrM"
    return f"chr{bare}" if target_build == "GRCh38" else bare


def _build_vep_endpoint(query: str, species: str) -> tuple[str, str]:
    """Return `(query_mode, full_url)` for Ensembl VEP `/id`, `/region`, or `/hgvs`."""
    q = query.strip()
    if not q:
        raise ValueError("Ensembl VEP query must be non-empty")

    if _VEP_RSID_RE.fullmatch(q):
        return "id", f"{ENSEMBL_REST_BASE_URL}/vep/{species}/id/{quote(q, safe='')}"

    m_native = _VEP_NATIVE_REGION_RE.fullmatch(q)
    if m_native:
        chrom, start_s, end_s, strand_s, allele = m_native.groups()
        bare_c = _normalize_ensembl_chrom(chrom)
        strand = strand_s or "1"
        region_str = f"{bare_c}:{int(start_s)}-{int(end_s)}:{strand}/{allele.upper()}"
        return "region", f"{ENSEMBL_REST_BASE_URL}/vep/{species}/region/{quote(region_str, safe=':-/')}"

    m_coord = _VEP_COORD_VARIANT_RE.fullmatch(q)
    if m_coord:
        chrom, pos_s, ref_s, alt_s = m_coord.groups()
        bare_c = _normalize_ensembl_chrom(chrom)
        pos = int(pos_s)
        ref = ref_s.upper()
        alt = alt_s.upper()
        # Convert VCF-style alleles to Ensembl region syntax
        if len(ref) == 1 and len(alt) == 1:
            start, end, allele = pos, pos, alt
        elif len(ref) > len(alt) and ref.startswith(alt):
            # Deletion (e.g., AG>A at pos -> delete pos+1..pos+len(ref)-1 with allele '-')
            start = pos + len(alt)
            end = pos + len(ref) - 1
            allele = "-"
        elif len(alt) > len(ref) and alt.startswith(ref):
            # Insertion (Ensembl convention: start = pos + len(ref), end = start - 1)
            start = pos + len(ref)
            end = start - 1
            allele = alt[len(ref) :]
        else:
            start = pos
            end = pos + len(ref) - 1
            allele = alt
        region_str = f"{bare_c}:{start}-{end}:1/{allele}"
        return "region", f"{ENSEMBL_REST_BASE_URL}/vep/{species}/region/{quote(region_str, safe=':-/')}"

    return "hgvs", f"{ENSEMBL_REST_BASE_URL}/vep/{species}/hgvs/{quote(q, safe=':._-')}"


class EnsemblRestClient(_PrecisionOncologyHttpBase):
    """Read-only Ensembl REST API client for VEP (MANE Select) & genome-wide assembly liftover."""

    SOURCE_ID = "ensembl_vep"
    ALLOWED_HOSTS = frozenset({"rest.ensembl.org"})

    def fetch_vep_consequence(
        self,
        query: str,
        *,
        species: str = "human",
        mane: bool = True,
        hgvs: bool = True,
        canonical: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Query Ensembl VEP for canonical consequence, HGVS, impact, MANE Select, and SIFT/PolyPhen."""
        clean_species = species.strip().lower()
        if not _SAFE_SPECIES_RE.fullmatch(clean_species):
            raise ValueError(f"Invalid species for Ensembl VEP: {species!r}")
        mode, url = _build_vep_endpoint(query, clean_species)
        params: dict[str, Any] = {
            "mane": 1 if mane else 0,
            "hgvs": 1 if hgvs else 0,
            "canonical": 1 if canonical else 0,
            "numbers": 1,
            "protein": 1,
        }
        payload, from_cache = self._get_json(
            url,
            params=params,
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        entries = payload if isinstance(payload, list) else ([payload] if isinstance(payload, Mapping) else [])
        primary: Mapping[str, Any] = entries[0] if (entries and isinstance(entries[0], Mapping)) else {}

        raw_tcs = [
            tc for tc in (primary.get("transcript_consequences") or []) if isinstance(tc, Mapping)
        ]

        def _tc_priority(tc: Mapping[str, Any]) -> tuple[int, int, int, int]:
            has_mane = 1 if tc.get("mane_select") else 0
            is_canon = 1 if int(tc.get("canonical") or 0) == 1 else 0
            is_coding = 1 if str(tc.get("biotype") or "").lower() == "protein_coding" else 0
            imp_rank = _IMPACT_RANK.get(str(tc.get("impact") or "").upper(), 0)
            return (has_mane, is_canon, is_coding, imp_rank)

        best_tc: Mapping[str, Any] = max(raw_tcs, key=_tc_priority) if raw_tcs else {}
        mane_tc = next((tc for tc in raw_tcs if tc.get("mane_select")), None)
        canon_tc = next((tc for tc in raw_tcs if int(tc.get("canonical") or 0) == 1), None)

        normalized_tcs: list[dict[str, Any]] = []
        for tc in raw_tcs[:15]:
            terms = [str(t) for t in (tc.get("consequence_terms") or []) if t]
            normalized_tcs.append(
                {
                    "transcript_id": str(tc.get("transcript_id") or "").strip() or None,
                    "gene_symbol": str(tc.get("gene_symbol") or "").strip() or None,
                    "gene_id": str(tc.get("gene_id") or "").strip() or None,
                    "biotype": str(tc.get("biotype") or "").strip() or None,
                    "canonical": bool(int(tc.get("canonical") or 0) == 1),
                    "mane_select": str(tc.get("mane_select") or "").strip() or None,
                    "mane_plus_clinical": str(tc.get("mane_plus_clinical") or "").strip() or None,
                    "consequence_terms": terms,
                    "impact": str(tc.get("impact") or "").strip().upper() or None,
                    "hgvsc": str(tc.get("hgvsc") or "").strip() or None,
                    "hgvsp": str(tc.get("hgvsp") or "").strip() or None,
                    "sift_prediction": str(tc.get("sift_prediction") or "").strip() or None,
                    "sift_score": tc.get("sift_score"),
                    "polyphen_prediction": str(tc.get("polyphen_prediction") or "").strip() or None,
                    "polyphen_score": tc.get("polyphen_score"),
                }
            )

        best_terms = [str(t) for t in (best_tc.get("consequence_terms") or []) if t]
        most_severe = str(primary.get("most_severe_consequence") or (best_terms[0] if best_terms else "")).strip() or None
        canonical_consequence = best_terms[0] if best_terms else most_severe

        colocated = [
            {
                "id": str(cv.get("id") or "").strip(),
                "allele_string": str(cv.get("allele_string") or "").strip() or None,
                "clin_sig": list(cv.get("clin_sig") or []) if isinstance(cv.get("clin_sig"), list) else [],
            }
            for cv in (primary.get("colocated_variants") or [])[:5]
            if isinstance(cv, Mapping) and cv.get("id")
        ]

        return {
            "source": "ensembl_vep",
            "query": query.strip(),
            "query_mode": mode,
            "species": clean_species,
            "input": str(primary.get("input") or query.strip()),
            "assembly_name": str(primary.get("assembly_name") or "GRCh38").strip(),
            "chrom": str(primary.get("seq_region_name") or "").strip() or None,
            "start": primary.get("start"),
            "end": primary.get("end"),
            "strand": primary.get("strand"),
            "allele_string": str(primary.get("allele_string") or "").strip() or None,
            "gene_symbol": str(best_tc.get("gene_symbol") or "").strip() or None,
            "gene_id": str(best_tc.get("gene_id") or "").strip() or None,
            "transcript_id": str(best_tc.get("transcript_id") or "").strip() or None,
            "canonical_transcript": str((canon_tc or best_tc).get("transcript_id") or "").strip() or None,
            "mane_select": str((mane_tc or best_tc).get("mane_select") or "").strip() or None,
            "mane_plus_clinical": str(best_tc.get("mane_plus_clinical") or "").strip() or None,
            "canonical_consequence": canonical_consequence,
            "most_severe_consequence": most_severe,
            "consequence_terms": best_terms,
            "impact": str(best_tc.get("impact") or "").strip().upper() or None,
            "hgvsc": str(best_tc.get("hgvsc") or "").strip() or None,
            "hgvsp": str(best_tc.get("hgvsp") or "").strip() or None,
            "sift_prediction": str(best_tc.get("sift_prediction") or "").strip() or None,
            "sift_score": best_tc.get("sift_score"),
            "polyphen_prediction": str(best_tc.get("polyphen_prediction") or "").strip() or None,
            "polyphen_score": best_tc.get("polyphen_score"),
            "transcript_consequences": normalized_tcs,
            "colocated_variants": colocated,
            "from_cache": from_cache,
        }

    def map_assembly_coordinate(
        self,
        chrom: str,
        pos: int,
        *,
        from_build: str = "GRCh37",
        to_build: str = "GRCh38",
        species: str = "human",
        end_pos: Optional[int] = None,
        strand: int = 1,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Map a 1-based genomic coordinate between GRCh37 and GRCh38 via Ensembl REST `/map`."""
        clean_species = species.strip().lower()
        if not _SAFE_SPECIES_RE.fullmatch(clean_species):
            raise ValueError(f"Invalid species for Ensembl assembly map: {species!r}")
        if isinstance(pos, bool) or int(pos) < 1:
            raise ValueError(f"Coordinate position must be a positive integer >= 1, got {pos!r}")
        pos_i = int(pos)
        end_i = int(end_pos) if end_pos is not None else pos_i
        if end_i < pos_i:
            raise ValueError(f"end_pos ({end_i}) must be >= pos ({pos_i})")
        strand_i = -1 if int(strand) < 0 else 1

        src_build = _normalize_ensembl_build(from_build)
        tgt_build = _normalize_ensembl_build(to_build)
        bare_chrom = _normalize_ensembl_chrom(chrom)

        if src_build == tgt_build:
            tgt_chrom = _format_target_chrom(bare_chrom, tgt_build)
            strand_sym = "-" if strand_i < 0 else "+"
            return {
                "source": "ensembl_vep",
                "mode": "assembly_map",
                "species": clean_species,
                "from_build": src_build,
                "to_build": tgt_build,
                "source_chrom": _format_target_chrom(bare_chrom, src_build),
                "source_pos": pos_i,
                "source_end": end_i,
                "mapped": True,
                "target_chrom": tgt_chrom,
                "raw_target_chrom": bare_chrom,
                "target_pos": pos_i,
                "target_end": end_i,
                "strand": strand_sym,
                "coord_tuple": (tgt_chrom, pos_i, strand_sym),
                "mappings_count": 1,
                "from_cache": True,
            }

        region = f"{bare_chrom}:{pos_i}..{end_i}:{strand_i}"
        url = f"{ENSEMBL_REST_BASE_URL}/map/{clean_species}/{src_build}/{region}/{tgt_build}"
        payload, from_cache = self._get_json(
            url,
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        raw_mappings = payload.get("mappings") if isinstance(payload, Mapping) else []
        candidates: list[Mapping[str, Any]] = []
        for entry in raw_mappings or []:
            if not isinstance(entry, Mapping):
                continue
            mapped = entry.get("mapped")
            if isinstance(mapped, Mapping) and mapped.get("seq_region_name") and mapped.get("start") is not None:
                candidates.append(mapped)

        # Prefer canonical primary chromosome assemblies over patch/alt scaffolds
        def _map_priority(m: Mapping[str, Any]) -> tuple[int, int]:
            is_chr = 1 if str(m.get("coord_system") or "").lower() == "chromosome" else 0
            is_canonical = 1 if _SAFE_CHROM_RE.fullmatch(str(m.get("seq_region_name") or "")) else 0
            return (is_canonical, is_chr)

        selected = max(candidates, key=_map_priority) if candidates else None
        if selected is None:
            return {
                "source": "ensembl_vep",
                "mode": "assembly_map",
                "species": clean_species,
                "from_build": src_build,
                "to_build": tgt_build,
                "source_chrom": _format_target_chrom(bare_chrom, src_build),
                "source_pos": pos_i,
                "source_end": end_i,
                "mapped": False,
                "target_chrom": None,
                "raw_target_chrom": None,
                "target_pos": None,
                "target_end": None,
                "strand": None,
                "coord_tuple": None,
                "mappings_count": 0,
                "from_cache": from_cache,
            }

        raw_tgt_chrom = str(selected["seq_region_name"]).strip()
        tgt_chrom = _format_target_chrom(raw_tgt_chrom, tgt_build)
        tgt_pos = int(selected["start"])
        tgt_end = int(selected.get("end") or tgt_pos)
        raw_strand = selected.get("strand", 1)
        strand_sym = "-" if str(raw_strand).strip() in {"-1", "-"} else "+"
        return {
            "source": "ensembl_vep",
            "mode": "assembly_map",
            "species": clean_species,
            "from_build": src_build,
            "to_build": tgt_build,
            "source_chrom": _format_target_chrom(bare_chrom, src_build),
            "source_pos": pos_i,
            "source_end": end_i,
            "mapped": True,
            "target_chrom": tgt_chrom,
            "raw_target_chrom": raw_tgt_chrom,
            "target_pos": tgt_pos,
            "target_end": tgt_end,
            "strand": strand_sym,
            "coord_tuple": (tgt_chrom, tgt_pos, strand_sym),
            "mappings_count": len(candidates),
            "from_cache": from_cache,
        }

    def fetch_region_sequence(
        self,
        chrom: str,
        start_1b: int,
        end_1b: Optional[int] = None,
        *,
        species: str = "human",
        coord_system_version: str = "GRCh38",
        strand: int = 1,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch 1-based closed genomic reference sequence via Ensembl REST `/sequence/region/{species}/{region}`."""
        clean_species = species.strip().lower()
        if not _SAFE_SPECIES_RE.fullmatch(clean_species):
            raise ValueError(f"Invalid species for Ensembl sequence/region: {species!r}")
        if isinstance(start_1b, bool) or int(start_1b) < 1:
            raise ValueError(f"start_1b must be >= 1, got {start_1b!r}")
        s_i = int(start_1b)
        e_i = int(end_1b) if end_1b is not None else s_i
        if e_i < s_i or (e_i - s_i) > 10_000:
            raise ValueError(f"Invalid sequence span {s_i}..{e_i} (require start <= end and span <= 10,000 bp)")
        bare_chrom = _normalize_ensembl_chrom(chrom)
        build_norm = _normalize_ensembl_build(coord_system_version)
        strand_i = -1 if int(strand) < 0 else 1
        region = f"{bare_chrom}:{s_i}..{e_i}:{strand_i}"
        url = f"{ENSEMBL_REST_BASE_URL}/sequence/region/{clean_species}/{region}"
        payload, from_cache = self._get_json(
            url,
            params={"coord_system_version": build_norm},
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        seq = str(payload.get("seq") or "").strip().upper() if isinstance(payload, Mapping) else ""
        return {
            "source": "ensembl_vep",
            "mode": "sequence_region",
            "species": clean_species,
            "assembly": build_norm,
            "chrom": _format_target_chrom(bare_chrom, build_norm),
            "start_1b": s_i,
            "end_1b": e_i,
            "sequence": seq,
            "from_cache": from_cache,
        }


def make_ensembl_sequence_fetcher(
    client: EnsemblRestClient,
    *,
    species: str = "human",
    coord_system_version: str = "GRCh38",
    use_cache: bool = True,
) -> Callable[[str, int, int], Optional[str]]:
    """Adapt `EnsemblRestClient.fetch_region_sequence` to `liftover_coordinate(..., target_sequence_fetcher=...)`."""

    def _fetcher(chrom: str, start_1b: int, end_1b: int) -> Optional[str]:
        res = client.fetch_region_sequence(
            chrom,
            start_1b,
            end_1b,
            species=species,
            coord_system_version=coord_system_version,
            use_cache=use_cache,
        )
        seq = str(res.get("sequence") or "").strip().upper()
        return seq or None

    return _fetcher


def verify_grch38_liftover_ref_base(
    client: EnsemblRestClient,
    chrom: str,
    pos_1b: int,
    expected_ref: str,
    *,
    species: str = "human",
    use_cache: bool = True,
) -> dict[str, Any]:
    """Verify `observed_ref == expected_ref` on GRCh38 via Ensembl `/sequence/region/human`."""
    exp = expected_ref.strip().upper()
    if not exp or pos_1b < 1:
        raise ValueError("expected_ref must be non-empty and pos_1b >= 1")
    end_1b = pos_1b + len(exp) - 1
    res = client.fetch_region_sequence(
        chrom,
        pos_1b,
        end_1b,
        species=species,
        coord_system_version="GRCh38",
        use_cache=use_cache,
    )
    obs = str(res.get("sequence") or "")
    ok = obs == exp
    return {
        "chrom": res["chrom"],
        "pos_1b": pos_1b,
        "expected_ref": exp,
        "observed_ref": obs or None,
        "ref_base_verified": ok,
        "from_cache": res["from_cache"],
    }


def make_ensembl_assembly_mapper(
    client: EnsemblRestClient,
    *,
    species: str = "human",
    use_cache: bool = True,
) -> Callable[[str, int, str, str], Optional[tuple[str, int, str]]]:
    """Adapt `EnsemblRestClient.map_assembly_coordinate` to `liftover_coordinate(..., assembly_mapper=...)`."""

    def _mapper(
        chrom: str,
        pos_1b: int,
        source_build: str,
        target_build: str,
    ) -> Optional[tuple[str, int, str]]:
        res = client.map_assembly_coordinate(
            chrom,
            pos_1b,
            from_build=source_build,
            to_build=target_build,
            species=species,
            use_cache=use_cache,
        )
        if not res.get("mapped"):
            return None
        tgt_chrom = res.get("target_chrom")
        tgt_pos = res.get("target_pos")
        strand = res.get("strand") or "+"
        if not tgt_chrom or tgt_pos is None:
            return None
        return (str(tgt_chrom), int(tgt_pos), str(strand))

    return _mapper


# ---------------------------------------------------------------------------
# 5. cBioPortal REST API Client (`https://www.cbioportal.org/api`)
# ---------------------------------------------------------------------------


def _normalize_protein_change(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if s.lower().startswith("p."):
        s = s[2:]
    return s.upper()


class CBioPortalClient(_PrecisionOncologyHttpBase):
    """Read-only cBioPortal REST API client for mutation prevalence & co-mutation context."""

    SOURCE_ID = "cbioportal"
    ALLOWED_HOSTS = frozenset({"www.cbioportal.org"})

    def fetch_gene_info(self, gene: str, *, use_cache: bool = True) -> dict[str, Any]:
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for cBioPortal: {gene!r}")
        payload, from_cache = self._get_json(
            f"{CBIOPORTAL_BASE_URL}/genes/{quote(clean_gene, safe='')}",
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping) or payload.get("entrezGeneId") is None:
            raise BioApiError(f"cBioPortal did not return an entrezGeneId for gene {clean_gene!r}")
        return {
            "hugo_gene_symbol": str(payload.get("hugoGeneSymbol") or clean_gene).strip().upper(),
            "entrez_gene_id": int(payload["entrezGeneId"]),
            "type": str(payload.get("type") or "").strip() or None,
            "from_cache": from_cache,
        }

    def _resolve_study_mutation_profile(
        self,
        study_id: str,
        *,
        use_cache: bool = True,
    ) -> tuple[str, str, Optional[int]]:
        """Return `(molecular_profile_id, sample_list_id, sample_count)` for a cBioPortal study."""
        if not _SAFE_STUDY_ID_RE.fullmatch(study_id):
            raise ValueError(f"Invalid cBioPortal study_id: {study_id!r}")

        profiles_payload, _ = self._get_json(
            f"{CBIOPORTAL_BASE_URL}/studies/{quote(study_id, safe='')}/molecular-profiles",
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        profiles = profiles_payload if isinstance(profiles_payload, list) else []
        mut_profile = next(
            (
                p
                for p in profiles
                if isinstance(p, Mapping)
                and str(p.get("molecularAlterationType") or "").upper() == "MUTATION_EXTENDED"
            ),
            None,
        )
        if mut_profile is None and profiles and isinstance(profiles[0], Mapping):
            mut_profile = profiles[0]
        profile_id = str(
            (mut_profile or {}).get("molecularProfileId") or f"{study_id}_mutations"
        ).strip()

        sl_payload, _ = self._get_json(
            f"{CBIOPORTAL_BASE_URL}/studies/{quote(study_id, safe='')}/sample-lists",
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        sample_lists = sl_payload if isinstance(sl_payload, list) else []

        def _sl_priority(sl: Mapping[str, Any]) -> tuple[int, int]:
            cat = str(sl.get("category") or "").lower()
            sid = str(sl.get("sampleListId") or "").lower()
            if cat == "all_cases_with_mutation_data" or sid.endswith("_sequenced"):
                return (3, int(sl.get("sampleCount") or 0))
            if cat == "all_cases_in_study" or sid.endswith("_all"):
                return (2, int(sl.get("sampleCount") or 0))
            return (1, int(sl.get("sampleCount") or 0))

        valid_sls = [sl for sl in sample_lists if isinstance(sl, Mapping) and sl.get("sampleListId")]
        chosen_sl = max(valid_sls, key=_sl_priority) if valid_sls else None
        sample_list_id = str((chosen_sl or {}).get("sampleListId") or f"{study_id}_sequenced").strip()
        raw_count = (chosen_sl or {}).get("sampleCount")
        sample_count: Optional[int] = None
        if raw_count is not None:
            try:
                sample_count = int(raw_count)
            except (TypeError, ValueError):
                sample_count = None
        elif isinstance((chosen_sl or {}).get("sampleIds"), list):
            sample_count = len((chosen_sl or {})["sampleIds"])
        return profile_id, sample_list_id, sample_count

    def fetch_gene_prevalence(
        self,
        gene: str,
        *,
        study_ids: Optional[Sequence[str]] = None,
        variant: Optional[str] = None,
        co_mutation_genes: Optional[Sequence[str]] = None,
        limit: int = 10,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Query mutation prevalence, hotspot breakdown, and optional co-mutation overlap across cohorts."""
        gene_info = self.fetch_gene_info(gene, use_cache=use_cache)
        clean_gene = gene_info["hugo_gene_symbol"]
        entrez_id = gene_info["entrez_gene_id"]
        norm_variant = _normalize_protein_change(variant) if variant else None

        target_studies = [str(s).strip() for s in (study_ids or DEFAULT_CBIOPORTAL_STUDIES) if str(s).strip()]
        target_studies = target_studies[: max(1, int(limit))]

        co_gene_ids: dict[str, int] = {}
        for cg in co_mutation_genes or []:
            cg_clean = str(cg).strip().upper()
            if not cg_clean or cg_clean == clean_gene:
                continue
            try:
                cg_info = self.fetch_gene_info(cg_clean, use_cache=use_cache)
                co_gene_ids[cg_info["hugo_gene_symbol"]] = cg_info["entrez_gene_id"]
            except OfflineCacheMissError:
                raise
            except BioApiError:
                continue

        cohorts: list[dict[str, Any]] = []
        study_errors: list[str] = []
        pooled_samples = 0
        pooled_mutated = 0
        pooled_variant_matched = 0
        global_pc_counts: dict[str, int] = {}
        any_from_cache = bool(gene_info["from_cache"])

        for study_id in target_studies:
            try:
                profile_id, sample_list_id, sample_count = self._resolve_study_mutation_profile(
                    study_id, use_cache=use_cache
                )
                muts_payload, from_cache = self._get_json(
                    f"{CBIOPORTAL_BASE_URL}/molecular-profiles/{quote(profile_id, safe='')}/mutations",
                    params={
                        "sampleListId": sample_list_id,
                        "entrezGeneId": entrez_id,
                        "projection": "SUMMARY",
                    },
                    headers={"Accept": "application/json"},
                    use_cache=use_cache,
                )
                any_from_cache = any_from_cache and from_cache
                muts = muts_payload if isinstance(muts_payload, list) else []

                mutated_samples: set[str] = set()
                variant_samples: set[str] = set()
                pc_counts: dict[str, int] = {}
                mut_type_counts: dict[str, int] = {}

                for m in muts:
                    if not isinstance(m, Mapping):
                        continue
                    sid = str(m.get("sampleId") or m.get("patientId") or "").strip()
                    pc = str(m.get("proteinChange") or "").strip()
                    mtype = str(m.get("mutationType") or "Unknown").strip()
                    if sid:
                        mutated_samples.add(sid)
                    if pc:
                        pc_counts[pc] = pc_counts.get(pc, 0) + 1
                        global_pc_counts[pc] = global_pc_counts.get(pc, 0) + 1
                        if norm_variant and _normalize_protein_change(pc) == norm_variant and sid:
                            variant_samples.add(sid)
                    mut_type_counts[mtype] = mut_type_counts.get(mtype, 0) + 1

                total_n = sample_count if (sample_count is not None and sample_count > 0) else len(mutated_samples)
                mut_n = len(mutated_samples)
                var_n = len(variant_samples)
                prev_pct = round(100.0 * mut_n / total_n, 2) if total_n > 0 else 0.0
                var_pct = round(100.0 * var_n / total_n, 2) if (norm_variant and total_n > 0) else None

                co_mutations: list[dict[str, Any]] = []
                for cg_sym, cg_eid in co_gene_ids.items():
                    try:
                        cg_payload, _ = self._get_json(
                            f"{CBIOPORTAL_BASE_URL}/molecular-profiles/{quote(profile_id, safe='')}/mutations",
                            params={
                                "sampleListId": sample_list_id,
                                "entrezGeneId": cg_eid,
                                "projection": "SUMMARY",
                            },
                            headers={"Accept": "application/json"},
                            use_cache=use_cache,
                        )
                        cg_samples = {
                            str(row.get("sampleId") or row.get("patientId") or "").strip()
                            for row in (cg_payload if isinstance(cg_payload, list) else [])
                            if isinstance(row, Mapping) and (row.get("sampleId") or row.get("patientId"))
                        }
                        overlap = mutated_samples & cg_samples
                        co_pct = round(100.0 * len(overlap) / mut_n, 2) if mut_n > 0 else 0.0
                        co_mutations.append(
                            {
                                "gene": cg_sym,
                                "co_mutated_samples": len(overlap),
                                "partner_mutated_samples": len(cg_samples),
                                "co_mutation_pct_of_index": co_pct,
                            }
                        )
                    except OfflineCacheMissError:
                        raise
                    except BioApiError:
                        continue

                top_pcs = [
                    {"protein_change": pc, "count": cnt}
                    for pc, cnt in sorted(pc_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
                ]
                cohorts.append(
                    {
                        "study_id": study_id,
                        "molecular_profile_id": profile_id,
                        "sample_list_id": sample_list_id,
                        "total_samples": total_n,
                        "mutated_samples": mut_n,
                        "prevalence_pct": prev_pct,
                        "variant_matched_samples": var_n if norm_variant else None,
                        "variant_prevalence_pct": var_pct,
                        "top_protein_changes": top_pcs,
                        "mutation_types": mut_type_counts,
                        "co_mutations": co_mutations,
                    }
                )
                pooled_samples += total_n
                pooled_mutated += mut_n
                pooled_variant_matched += var_n
            except OfflineCacheMissError:
                raise
            except (BioApiError, ValueError) as exc:
                study_errors.append(f"{study_id}: {self._scrub(str(exc))}")

        if not cohorts and study_errors:
            raise BioApiError(f"cBioPortal queries failed for {clean_gene}: {'; '.join(study_errors)}")

        pooled_pct = round(100.0 * pooled_mutated / pooled_samples, 2) if pooled_samples > 0 else 0.0
        pooled_var_pct = (
            round(100.0 * pooled_variant_matched / pooled_samples, 2)
            if (norm_variant and pooled_samples > 0)
            else None
        )
        top_global_pcs = [
            {"protein_change": pc, "count": cnt}
            for pc, cnt in sorted(global_pc_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ]
        return {
            "source": "cbioportal",
            "gene": clean_gene,
            "entrez_gene_id": entrez_id,
            "variant": variant,
            "cohorts": cohorts,
            "aggregate": {
                "studies_queried": len(target_studies),
                "studies_succeeded": len(cohorts),
                "total_samples": pooled_samples,
                "total_mutated_samples": pooled_mutated,
                "pooled_prevalence_pct": pooled_pct,
                "variant_matched_samples": pooled_variant_matched if norm_variant else None,
                "pooled_variant_prevalence_pct": pooled_var_pct,
                "top_protein_changes": top_global_pcs,
            },
            "study_errors": study_errors,
            "from_cache": any_from_cache,
        }


# ---------------------------------------------------------------------------
# 6. NLM DailyMed SPL v2 Client (`https://dailymed.nlm.nih.gov/dailymed/services/v2/`)
# ---------------------------------------------------------------------------

_SPL_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "paragraph",
        "title",
        "caption",
        "item",
        "list",
        "tr",
        "td",
        "th",
        "section",
        "text",
        "br",
        "content",
    }
)
_XML_DANGEROUS_DTD_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _xml_local_tag(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _extract_spl_element_text(elem: ET.Element, *, max_chars: int = MAX_SPL_SECTION_CHARS) -> str:
    parts: list[str] = []
    total_len = 0

    def _walk(node: ET.Element) -> None:
        nonlocal total_len
        if total_len >= max_chars:
            return
        local = _xml_local_tag(node.tag)
        if local in {"code", "id", "effectivetime", "rendermultimedia"}:
            return
        is_block = local in _SPL_BLOCK_TAGS
        if is_block:
            parts.append(" ")
        if node.text:
            chunk = node.text
            parts.append(chunk)
            total_len += len(chunk)
        for child in node:
            _walk(child)
            if total_len >= max_chars:
                return
            if child.tail:
                parts.append(child.tail)
                total_len += len(child.tail)
        if is_block:
            parts.append(" ")

    _walk(elem)
    text = " ".join(html.unescape("".join(parts)).split()).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def parse_dailymed_spl_xml(
    xml_text: str,
    *,
    max_xml_bytes: int = MAX_SPL_XML_BYTES,
    max_section_chars: int = MAX_SPL_SECTION_CHARS,
) -> dict[str, Any]:
    """Safely parse NLM DailyMed SPL v2 XML and extract LOINC clinical sections with strict size caps."""
    if not xml_text or not isinstance(xml_text, str):
        raise ValueError("DailyMed SPL XML input must be a non-empty string")
    raw_bytes = xml_text.encode("utf-8", errors="replace")
    if len(raw_bytes) > max_xml_bytes:
        raise BioApiError(
            f"DailyMed SPL XML size ({len(raw_bytes)} bytes) exceeds safety cap ({max_xml_bytes} bytes)"
        )
    if _XML_DANGEROUS_DTD_RE.search(xml_text):
        raise BioApiError("DailyMed SPL XML containing DOCTYPE/ENTITY declarations is rejected for safety")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise BioApiError(f"Malformed DailyMed SPL XML: {exc}") from None

    doc_title = ""
    set_id = ""
    for child in root:
        ltag = _xml_local_tag(child.tag)
        if ltag == "title" and not doc_title:
            doc_title = _extract_spl_element_text(child, max_chars=500)
        elif ltag == "setid" and not set_id:
            set_id = str(child.attrib.get("root") or "").strip()

    loinc_sections: dict[str, str] = {}
    named_sections: dict[str, str] = {name: "" for name in DAILYMED_LOINC_SECTIONS.values()}

    for elem in root.iter():
        if _xml_local_tag(elem.tag) != "section":
            continue
        code_val = ""
        for child in elem:
            if _xml_local_tag(child.tag) == "code":
                code_val = str(child.attrib.get("code") or "").strip()
                break
        if code_val not in DAILYMED_LOINC_SECTIONS:
            continue
        extracted = _extract_spl_element_text(elem, max_chars=max_section_chars)
        if not extracted:
            continue
        field_name = DAILYMED_LOINC_SECTIONS[code_val]
        if code_val in loinc_sections:
            combined = f"{loinc_sections[code_val]} {extracted}".strip()
            loinc_sections[code_val] = _truncate_str(combined, max_section_chars)
        else:
            loinc_sections[code_val] = extracted
        named_sections[field_name] = loinc_sections[code_val]

    return {
        "title": doc_title,
        "setid": set_id or None,
        "loinc_sections": loinc_sections,
        **named_sections,
    }


class DailyMedClient(_PrecisionOncologyHttpBase):
    """Unauthenticated read-only NLM DailyMed SPL v2 REST API client."""

    SOURCE_ID = "dailymed"
    ALLOWED_HOSTS = frozenset({"dailymed.nlm.nih.gov"})

    def search_spls(
        self,
        drug_name: str,
        *,
        limit: int = 5,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Search NLM DailyMed `/spls.json` by drug name."""
        clean_drug = drug_name.strip()
        if not clean_drug:
            raise ValueError("DailyMed drug_name must be non-empty")
        payload, _ = self._get_json(
            f"{DAILYMED_BASE_URL}/spls.json",
            params={"drug_name": clean_drug, "pagesize": max(1, min(50, int(limit)))},
            headers={"Accept": "application/json"},
            use_cache=use_cache,
        )
        rows = payload.get("data") if isinstance(payload, Mapping) else []
        out: list[dict[str, Any]] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            sid = str(row.get("setid") or "").strip()
            if not sid:
                continue
            out.append(
                {
                    "setid": sid,
                    "title": str(row.get("title") or "").strip(),
                    "published_date": str(row.get("published_date") or "").strip() or None,
                    "spl_version": row.get("spl_version"),
                }
            )
        return out

    def fetch_spl_xml(
        self,
        setid: str,
        *,
        use_cache: bool = True,
    ) -> tuple[str, bool]:
        """Fetch raw DailyMed SPL XML by validated `setid` with strict size cap."""
        clean_sid = setid.strip()
        if not _SAFE_SETID_RE.fullmatch(clean_sid):
            raise ValueError(f"Invalid DailyMed SPL setid: {setid!r}")
        return self._get_text(
            f"{DAILYMED_BASE_URL}/spls/{clean_sid}.xml",
            headers={"Accept": "application/xml, text/xml, */*;q=0.8"},
            use_cache=use_cache,
            max_response_bytes=MAX_SPL_XML_BYTES,
        )

    def fetch_drug_label(
        self,
        drug_name: str,
        *,
        setid: Optional[str] = None,
        limit: int = 5,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Lookup a DailyMed SPL label and extract LOINC clinical safety & dosing sections."""
        clean_drug = drug_name.strip()
        if not clean_drug and not setid:
            raise ValueError("DailyMed fetch_drug_label requires drug_name or setid")

        candidates: list[dict[str, Any]] = []
        selected_meta: dict[str, Any] = {}
        resolved_setid = setid.strip() if setid else ""

        if not resolved_setid:
            candidates = self.search_spls(clean_drug, limit=limit, use_cache=use_cache)
            if not candidates:
                return {
                    "source": "dailymed",
                    "status": "NOT_FOUND",
                    "drug_name": clean_drug,
                    "setid": None,
                    "title": "",
                    "published_date": None,
                    "spl_version": None,
                    "loinc_sections": {},
                    "boxed_warning": "",
                    "contraindications": "",
                    "dosage_and_administration": "",
                    "drug_interactions": "",
                    "indications_and_usage": "",
                    "warnings_and_precautions": "",
                    "use_in_specific_populations": "",
                    "clinical_pharmacology": "",
                    "ddi_separation": {},
                    "candidates": [],
                    "from_cache": False,
                }
            # Prefer SPL whose title directly includes the queried drug name
            drug_up = clean_drug.upper()
            selected_meta = next(
                (c for c in candidates if drug_up in str(c.get("title") or "").upper()),
                candidates[0],
            )
            resolved_setid = str(selected_meta["setid"])

        xml_text, from_cache = self.fetch_spl_xml(resolved_setid, use_cache=use_cache)
        parsed = parse_dailymed_spl_xml(xml_text)

        # Reuse Wave 1 FDA DDI separation (clinical PK vs gastric-pH vs in vitro induction)
        ddi_input = {
            "drug_interactions": [parsed["drug_interactions"]] if parsed.get("drug_interactions") else [],
            "dosage_and_administration": (
                [parsed["dosage_and_administration"]] if parsed.get("dosage_and_administration") else []
            ),
            "clinical_pharmacology": (
                [parsed["clinical_pharmacology"]] if parsed.get("clinical_pharmacology") else []
            ),
        }
        ddi_sep = parse_fda_label_ddi(ddi_input, drug_name=clean_drug or parsed.get("title") or None)

        return {
            "source": "dailymed",
            "status": "OK",
            "drug_name": clean_drug or parsed.get("title") or resolved_setid,
            "setid": resolved_setid,
            "title": str(selected_meta.get("title") or parsed.get("title") or "").strip(),
            "published_date": selected_meta.get("published_date"),
            "spl_version": selected_meta.get("spl_version"),
            "loinc_sections": parsed["loinc_sections"],
            "boxed_warning": parsed["boxed_warning"],
            "contraindications": parsed["contraindications"],
            "dosage_and_administration": parsed["dosage_and_administration"],
            "drug_interactions": parsed["drug_interactions"],
            "indications_and_usage": parsed["indications_and_usage"],
            "warnings_and_precautions": parsed["warnings_and_precautions"],
            "use_in_specific_populations": parsed["use_in_specific_populations"],
            "clinical_pharmacology": parsed["clinical_pharmacology"],
            "ddi_separation": ddi_sep.model_dump(mode="json"),
            "candidates": candidates,
            "from_cache": from_cache,
        }


# ---------------------------------------------------------------------------
# 7. NCI Clinical Trials Search API v2 Client (`TrialEligibilityCard` output)
# ---------------------------------------------------------------------------

_NCI_STATUS_TO_CTGOV: dict[str, str] = {
    "ACTIVE": "RECRUITING",
    "RECRUITING": "RECRUITING",
    "APPROVED": "NOT_YET_RECRUITING",
    "IN REVIEW": "NOT_YET_RECRUITING",
    "IN_REVIEW": "NOT_YET_RECRUITING",
    "NOT YET RECRUITING": "NOT_YET_RECRUITING",
    "NOT_YET_RECRUITING": "NOT_YET_RECRUITING",
    "ENROLLING BY INVITATION": "ENROLLING_BY_INVITATION",
    "ENROLLING_BY_INVITATION": "ENROLLING_BY_INVITATION",
    "TEMPORARILY CLOSED TO ACCRUAL": "SUSPENDED",
    "TEMPORARILY_CLOSED_TO_ACCRUAL": "SUSPENDED",
    "TEMPORARILY CLOSED TO ACCRUAL AND INTERVENTION": "SUSPENDED",
    "TEMPORARILY_CLOSED_TO_ACCRUAL_AND_INTERVENTION": "SUSPENDED",
    "SUSPENDED": "SUSPENDED",
    "CLOSED TO ACCRUAL": "ACTIVE_NOT_RECRUITING",
    "CLOSED_TO_ACCRUAL": "ACTIVE_NOT_RECRUITING",
    "CLOSED TO ACCRUAL AND INTERVENTION": "ACTIVE_NOT_RECRUITING",
    "CLOSED_TO_ACCRUAL_AND_INTERVENTION": "ACTIVE_NOT_RECRUITING",
    "ACTIVE, NOT RECRUITING": "ACTIVE_NOT_RECRUITING",
    "ACTIVE_NOT_RECRUITING": "ACTIVE_NOT_RECRUITING",
    "COMPLETE": "COMPLETED",
    "COMPLETED": "COMPLETED",
    "ADMINISTRATIVELY COMPLETE": "COMPLETED",
    "ADMINISTRATIVELY_COMPLETE": "COMPLETED",
    "WITHDRAWN": "WITHDRAWN",
    "TERMINATED": "TERMINATED",
}

_COOPERATIVE_PROGRAM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ComboMATCH", re.compile(r"\bcombomatch\b", re.IGNORECASE)),
    ("MyeloMATCH", re.compile(r"\bmyelomatch\b", re.IGNORECASE)),
    ("NCI-MATCH", re.compile(r"\bnci[- ]?match\b|\beay131\b", re.IGNORECASE)),
    ("ASCO-TAPUR", re.compile(r"\btapur\b", re.IGNORECASE)),
    ("ECOG-ACRIN", re.compile(r"\becog[- ]?acrin\b", re.IGNORECASE)),
    ("SWOG", re.compile(r"\bswog\b", re.IGNORECASE)),
    ("Alliance", re.compile(r"\balliance\s+for\s+clinical\s+trials\b", re.IGNORECASE)),
    ("NRG-Oncology", re.compile(r"\bnrg\s+oncology\b", re.IGNORECASE)),
    ("COG", re.compile(r"\bchildren'?s\s+oncology\s+group\b", re.IGNORECASE)),
)


def _map_nci_status(raw_status: Optional[str]) -> str:
    norm = " ".join((raw_status or "").strip().upper().split())
    if not norm:
        return "UNKNOWN"
    return _NCI_STATUS_TO_CTGOV.get(norm, norm.replace(" ", "_"))


def _format_nci_age(structured_elig: Mapping[str, Any], prefix: str) -> Optional[str]:
    raw_str = str(structured_elig.get(f"{prefix}_age") or "").strip()
    if raw_str and re.match(r"^\d+(?:\.\d+)?\s*(?:years?|yrs?|months?|mos?|weeks?|wks?|days?)$", raw_str, re.IGNORECASE):
        return raw_str
    num = structured_elig.get(f"{prefix}_age_number")
    unit = str(structured_elig.get(f"{prefix}_age_unit") or "Years").strip()
    if num is not None and not isinstance(num, bool):
        try:
            fnum = float(num)
            if math.isfinite(fnum) and fnum >= 0:
                disp = str(int(fnum)) if fnum.is_integer() else f"{fnum:.2f}".rstrip("0").rstrip(".")
                return f"{disp} {unit}"
        except (TypeError, ValueError):
            pass
    return None


def _normalize_nci_trial_to_ctgov_shape(
    raw_trial: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate an NCI Clinical Trials API v2 trial object into CT.gov v2 protocolSection + NCI metadata."""
    nct_id = str(raw_trial.get("nct_id") or "").strip().upper()
    nci_id = str(raw_trial.get("nci_id") or "").strip().upper()
    protocol_id = str(raw_trial.get("protocol_id") or "").strip()
    resolved_id = nct_id or nci_id or protocol_id
    if not resolved_id:
        raise ValueError("NCI trial payload missing nct_id / nci_id / protocol_id")

    title = str(raw_trial.get("brief_title") or raw_trial.get("official_title") or resolved_id).strip()
    official_title = str(raw_trial.get("official_title") or "").strip()
    acronym = str(raw_trial.get("acronym") or "").strip()
    overall_status = _map_nci_status(str(raw_trial.get("current_trial_status") or ""))
    lead_org = str(raw_trial.get("lead_org") or "").strip()
    brief_summary = str(raw_trial.get("brief_summary") or "").strip()

    phase_raw = raw_trial.get("phase")
    if isinstance(phase_raw, Mapping):
        phase = str(phase_raw.get("phase") or "UNSPECIFIED").strip()
    else:
        phase = str(phase_raw or "UNSPECIFIED").strip()

    # Arms & interventions
    interventions_out: list[dict[str, Any]] = []
    seen_int_keys: set[str] = set()
    arm_groups_out: list[dict[str, Any]] = []
    for arm in raw_trial.get("arms") or []:
        if not isinstance(arm, Mapping):
            continue
        arm_groups_out.append(
            {
                "label": str(arm.get("arm_name") or "").strip(),
                "description": str(arm.get("arm_description") or "").strip(),
            }
        )
        for iv in arm.get("interventions") or []:
            if not isinstance(iv, Mapping):
                continue
            iname = str(iv.get("intervention_name") or iv.get("name") or "").strip()
            itype = str(iv.get("intervention_type") or iv.get("type") or "").strip().upper()
            if iname and iname.lower() not in seen_int_keys:
                seen_int_keys.add(iname.lower())
                interventions_out.append(
                    {
                        "name": iname,
                        "type": itype,
                        "description": str(iv.get("intervention_description") or "").strip(),
                        "otherNames": [str(s) for s in (iv.get("synonyms") or []) if s],
                    }
                )
    for iv in raw_trial.get("interventions") or []:
        if not isinstance(iv, Mapping):
            continue
        iname = str(iv.get("name") or iv.get("intervention_name") or "").strip()
        itype = str(iv.get("type") or iv.get("intervention_type") or "").strip().upper()
        if iname and iname.lower() not in seen_int_keys:
            seen_int_keys.add(iname.lower())
            interventions_out.append({"name": iname, "type": itype})

    # Per-site recruitment normalization (matches clinical_trials._analyze_trial_locations semantics)
    valid_sites = [s for s in (raw_trial.get("sites") or []) if isinstance(s, Mapping)]
    has_explicit_site_status = any(
        bool(str(s.get("recruitment_status") or s.get("status") or "").strip())
        for s in valid_sites
    )
    locations_out: list[dict[str, Any]] = []
    us_recruiting_states: set[str] = set()
    recruiting_sites_meta: list[dict[str, Any]] = []
    for site in valid_sites:
        country = str(site.get("org_country") or site.get("country") or "").strip()
        state = str(site.get("org_state_or_province") or site.get("state") or "").strip()
        city = str(site.get("org_city") or site.get("city") or "").strip()
        org_name = str(site.get("org_name") or site.get("facility") or "").strip()
        raw_site_status = str(site.get("recruitment_status") or site.get("status") or "").strip()
        mapped_site_status = _map_nci_status(raw_site_status) if raw_site_status else ""

        loc_entry: dict[str, Any] = {
            "country": country,
            "state": state,
            "city": city,
            "facility": org_name,
        }
        if mapped_site_status:
            loc_entry["status"] = mapped_site_status
        locations_out.append(loc_entry)

        if has_explicit_site_status:
            eff_site_status = mapped_site_status or "UNKNOWN"
        else:
            eff_site_status = overall_status or "UNKNOWN"

        eff_recruiting = overall_status == "RECRUITING" and eff_site_status == "RECRUITING"
        if eff_recruiting:
            if _is_us_country(country) and state:
                us_recruiting_states.add(state)
            recruiting_sites_meta.append(
                {
                    "org_name": org_name,
                    "city": city,
                    "state": state,
                    "country": country,
                    "recruitment_status": eff_site_status,
                }
            )

    # Eligibility criteria
    elig_obj = raw_trial.get("eligibility") if isinstance(raw_trial.get("eligibility"), Mapping) else {}
    structured = elig_obj.get("structured") if isinstance(elig_obj.get("structured"), Mapping) else {}
    unstructured = elig_obj.get("unstructured")

    inc_bullets: list[str] = []
    exc_bullets: list[str] = []
    criteria_text = ""
    if isinstance(unstructured, list) and unstructured:
        for item in unstructured:
            if not isinstance(item, Mapping):
                continue
            desc = str(item.get("description") or "").strip()
            if not desc:
                continue
            is_inc = item.get("inclusion_indicator")
            if is_inc is False:
                exc_bullets.append(desc)
            else:
                inc_bullets.append(desc)
        parts: list[str] = []
        if inc_bullets:
            parts.append("Inclusion Criteria:\n" + "\n".join(f"- {b}" for b in inc_bullets))
        if exc_bullets:
            parts.append("Exclusion Criteria:\n" + "\n".join(f"- {b}" for b in exc_bullets))
        criteria_text = "\n".join(parts)
    elif isinstance(elig_obj.get("criteria"), str):
        criteria_text = elig_obj["criteria"]

    raw_gender = str(structured.get("gender") or "ALL").strip().upper()
    sex_mapped = "ALL" if raw_gender in {"BOTH", "ALL", ""} else raw_gender
    elig_module: dict[str, Any] = {
        "eligibilityCriteria": criteria_text,
        "sex": sex_mapped,
    }
    min_age = _format_nci_age(structured, "min")
    max_age = _format_nci_age(structured, "max")
    if min_age:
        elig_module["minimumAge"] = min_age
    if max_age:
        elig_module["maximumAge"] = max_age

    # Biomarkers & cooperative group tags
    biomarkers: list[dict[str, Any]] = []
    for bm in raw_trial.get("biomarkers") or []:
        if isinstance(bm, Mapping):
            bname = str(bm.get("name") or "").strip()
            if bname:
                biomarkers.append(
                    {
                        "name": bname,
                        "assay_purpose": str(bm.get("assay_purpose") or "").strip() or None,
                        "eligibility_criterion": str(bm.get("eligibility_criterion") or "").strip() or None,
                    }
                )
        elif isinstance(bm, str) and bm.strip():
            biomarkers.append({"name": bm.strip()})

    tag_blob = " ".join([title, official_title, acronym, lead_org, nci_id, protocol_id])
    coop_tags = [
        label for label, pat in _COOPERATIVE_PROGRAM_PATTERNS if pat.search(tag_blob)
    ]

    ctgov_shaped: dict[str, Any] = {
        "protocolSection": {
            "identificationModule": {
                "nctId": resolved_id,
                "briefTitle": title,
                "officialTitle": official_title or title,
                "acronym": acronym,
            },
            "statusModule": {"overallStatus": overall_status},
            "designModule": {"phases": [phase] if phase else []},
            "descriptionModule": {"briefSummary": brief_summary},
            "armsInterventionsModule": {
                "interventions": interventions_out,
                "armGroups": arm_groups_out,
            },
            "eligibilityModule": elig_module,
            "contactsLocationsModule": {"locations": locations_out},
        }
    }
    nci_meta: dict[str, Any] = {
        "source": "nci_trials",
        "nci_id": nci_id or None,
        "protocol_id": protocol_id or None,
        "lead_org": lead_org or None,
        "phase": phase,
        "cooperative_group_tags": coop_tags,
        "biomarkers": biomarkers,
        "us_recruiting_states": sorted(us_recruiting_states),
        "recruiting_sites": recruiting_sites_meta[:25],
    }
    return ctgov_shaped, nci_meta


def nci_trial_to_eligibility_card(
    raw_trial: Mapping[str, Any],
    patient_context: Optional[PatientTrialContext] = None,
    *,
    verified_date: Optional[date] = None,
    sentence_index: Optional[Any] = None,
) -> TrialEligibilityCard:
    """Normalize an NCI Clinical Trials Search API v2 record into a Wave 1 `TrialEligibilityCard`."""
    ctgov_shaped, nci_meta = _normalize_nci_trial_to_ctgov_shape(raw_trial)
    card = build_trial_eligibility_card(
        ctgov_shaped,
        patient_context=patient_context,
        verified_date=verified_date,
        sentence_index=sentence_index,
    )
    enriched_gates = dict(card.inclusion_gates)
    enriched_gates["nci_metadata"] = nci_meta

    # Tag SentenceRef provenance cleanly as nci_trials:<nct_id>
    updated_refs: list[SentenceRef] = []
    for ref in card.sentence_refs:
        doc_id = f"nci_trials:{card.nct_id}" if ref.doc_id.startswith("ctgov:") else ref.doc_id
        updated_refs.append(ref.model_copy(update={"doc_id": doc_id}))

    return card.model_copy(
        update={
            "inclusion_gates": enriched_gates,
            "sentence_refs": updated_refs or card.sentence_refs,
        }
    )


_NCI_API_KEY_HEADER = "x-api-key"


class NciTrialsClient(_PrecisionOncologyHttpBase):
    """Read-only NCI Clinical Trials Search API v2 client producing normalized `TrialEligibilityCard`s."""

    SOURCE_ID = "nci_trials"
    ALLOWED_HOSTS = frozenset({"clinicaltrialsapi.cancer.gov"})

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        cache_dir: Optional[Path | str] = None,
        cache_ttl_seconds: Optional[float] = DEFAULT_CACHE_TTL_SECONDS,
        host_cache_ttl_seconds: Optional[Mapping[str, Optional[float]]] = None,
        timeout_s: float = 20.0,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        offline_only: Optional[bool] = None,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            transport=transport,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
            host_cache_ttl_seconds=host_cache_ttl_seconds,
            timeout_s=timeout_s,
            rate_limiter=rate_limiter,
            offline_only=offline_only,
            max_retries=max_retries,
        )
        store = credential_store or CredentialStore()
        resolved_key = api_key if api_key is not None else store.get_key("NCI_TRIALS_API_KEY")
        self._api_key = self._register_client_secret(resolved_key)

    def _auth_headers(self) -> Optional[dict[str, str]]:
        if not self._api_key:
            return None
        return {_NCI_API_KEY_HEADER: self._api_key}

    def __repr__(self) -> str:
        return f"NciTrialsClient(authenticated={bool(self._api_key)}, cache_dir={self.cache_dir is not None})"

    def fetch_trial(
        self,
        trial_id: str,
        *,
        patient_context: Optional[PatientTrialContext] = None,
        verified_date: Optional[date] = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch a single NCI trial by NCT ID or NCI ID and return raw + normalized `TrialEligibilityCard`."""
        clean_id = trial_id.strip().upper()
        if not (_NCT_ID_RE.fullmatch(clean_id) or _NCI_ID_RE.fullmatch(clean_id)):
            raise ValueError(f"Invalid NCI/NCT trial identifier: {trial_id!r}")
        try:
            payload, from_cache = self._get_json(
                f"{NCI_TRIALS_BASE_URL}/{clean_id}",
                headers={"Accept": "application/json"},
                auth_headers=self._auth_headers(),
                use_cache=use_cache,
            )
        except BioApiError as exc:
            if not self._api_key and "HTTP 401" in str(exc):
                return {
                    "source": "nci_trials",
                    "mode": "trial",
                    "status": "SKIPPED_NO_KEY",
                    "enabled": False,
                    "query": clean_id,
                    "nct_id": clean_id,
                    "trial_card": None,
                    "from_cache": False,
                    "note": (
                        "NCI Clinical Trials Search API v2 returned HTTP 401 without an API key; "
                        "set NCI_TRIALS_API_KEY via `second-look keys set NCI_TRIALS_API_KEY` to enable live NCI queries."
                    ),
                }
            raise
        if not isinstance(payload, Mapping):
            raise BioApiError(f"NCI Trials API returned non-object payload for {clean_id}")
        card = nci_trial_to_eligibility_card(
            payload,
            patient_context=patient_context,
            verified_date=verified_date,
        )
        return {
            "source": "nci_trials",
            "mode": "trial",
            "query": clean_id,
            "nct_id": card.nct_id,
            "trial_card": card.model_dump(mode="json"),
            "from_cache": from_cache,
        }

    def fetch_trial_card(
        self,
        trial_id: str,
        *,
        patient_context: Optional[PatientTrialContext] = None,
        verified_date: Optional[date] = None,
        use_cache: bool = True,
    ) -> TrialEligibilityCard:
        clean_id = trial_id.strip().upper()
        if not (_NCT_ID_RE.fullmatch(clean_id) or _NCI_ID_RE.fullmatch(clean_id)):
            raise ValueError(f"Invalid NCI/NCT trial identifier: {trial_id!r}")
        payload, _ = self._get_json(
            f"{NCI_TRIALS_BASE_URL}/{clean_id}",
            headers={"Accept": "application/json"},
            auth_headers=self._auth_headers(),
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping):
            raise BioApiError(f"NCI Trials API returned non-object payload for {clean_id}")
        return nci_trial_to_eligibility_card(
            payload,
            patient_context=patient_context,
            verified_date=verified_date,
        )

    def search_trials(
        self,
        query: Optional[str] = None,
        *,
        biomarker: Optional[str] = None,
        disease: Optional[str] = None,
        drug: Optional[str] = None,
        lead_org: Optional[str] = None,
        active_only: bool = True,
        limit: int = 10,
        patient_context: Optional[PatientTrialContext] = None,
        verified_date: Optional[date] = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Search NCI cooperative-group & NCI-CCC biomarker trials and normalize into `TrialEligibilityCard`s."""
        if not any((query, biomarker, disease, drug, lead_org)):
            raise ValueError("NCI trials search requires at least one of query, biomarker, disease, drug, or lead_org")

        params: dict[str, Any] = {"size": max(1, min(50, int(limit)))}
        if active_only:
            params["current_trial_status"] = "Active"
        if query and query.strip():
            params["keyword"] = query.strip()
        if biomarker and biomarker.strip():
            params["biomarkers.name"] = biomarker.strip()
        if disease and disease.strip():
            params["diseases.preferred_name"] = disease.strip()
        if drug and drug.strip():
            params["interventions.name"] = drug.strip()
        if lead_org and lead_org.strip():
            params["lead_org"] = lead_org.strip()

        try:
            payload, from_cache = self._get_json(
                NCI_TRIALS_BASE_URL,
                params=params,
                headers={"Accept": "application/json"},
                auth_headers=self._auth_headers(),
                use_cache=use_cache,
            )
        except BioApiError as exc:
            if not self._api_key and "HTTP 401" in str(exc):
                return {
                    "source": "nci_trials",
                    "mode": "search",
                    "status": "SKIPPED_NO_KEY",
                    "enabled": False,
                    "query": query or biomarker or disease or drug or lead_org or "",
                    "biomarker": biomarker,
                    "disease": disease,
                    "drug": drug,
                    "total": 0,
                    "count": 0,
                    "trial_cards": [],
                    "from_cache": False,
                    "note": (
                        "NCI Clinical Trials Search API v2 returned HTTP 401 without an API key; "
                        "set NCI_TRIALS_API_KEY via `second-look keys set NCI_TRIALS_API_KEY` to enable live NCI queries."
                    ),
                }
            raise
        if not isinstance(payload, Mapping):
            raise BioApiError("NCI Trials API returned non-object search payload")

        raw_list = payload.get("data")
        if not isinstance(raw_list, list):
            raw_list = payload.get("trials") if isinstance(payload.get("trials"), list) else []

        cards: list[TrialEligibilityCard] = []
        for item in raw_list:
            if not isinstance(item, Mapping):
                continue
            try:
                cards.append(
                    nci_trial_to_eligibility_card(
                        item,
                        patient_context=patient_context,
                        verified_date=verified_date,
                    )
                )
            except (ValueError, ValidationError):
                continue

        if patient_context and patient_context.actionable_biomarkers and cards:
            cards = attach_non_trial_access_cues_to_cards(
                cards,
                patient_context.actionable_biomarkers,
                disease_context=patient_context.diagnosis or disease,
                patient_country=patient_context.patient_country or "United States",
            )

        total_raw = payload.get("total", len(cards))
        try:
            total = int(total_raw)
        except (TypeError, ValueError):
            total = len(cards)

        return {
            "source": "nci_trials",
            "mode": "search",
            "query": query or biomarker or disease or drug or lead_org or "",
            "biomarker": biomarker,
            "disease": disease,
            "drug": drug,
            "total": total,
            "count": len(cards),
            "trial_cards": [c.model_dump(mode="json") for c in cards],
            "from_cache": from_cache,
        }

    def search_trial_cards(
        self,
        query: Optional[str] = None,
        *,
        biomarker: Optional[str] = None,
        disease: Optional[str] = None,
        drug: Optional[str] = None,
        lead_org: Optional[str] = None,
        active_only: bool = True,
        limit: int = 10,
        patient_context: Optional[PatientTrialContext] = None,
        verified_date: Optional[date] = None,
        use_cache: bool = True,
    ) -> list[TrialEligibilityCard]:
        """Typed convenience wrapper returning validated `TrialEligibilityCard` objects."""
        res = self.search_trials(
            query,
            biomarker=biomarker,
            disease=disease,
            drug=drug,
            lead_org=lead_org,
            active_only=active_only,
            limit=limit,
            patient_context=patient_context,
            verified_date=verified_date,
            use_cache=use_cache,
        )
        return [TrialEligibilityCard.model_validate(c) for c in res.get("trial_cards", [])]


# ---------------------------------------------------------------------------
# 8. MSKCC OncoKB Opt-In Non-Commercial Client (`https://www.oncokb.org/api/v1/`)
# ---------------------------------------------------------------------------


def _normalize_oncokb_level(raw_level: Optional[str]) -> Optional[str]:
    if not raw_level:
        return None
    s = str(raw_level).strip().upper()
    if s.startswith("LEVEL_"):
        s = s[6:]
    return s or None


def _is_oncokb_resistance_level(norm_level: Optional[str]) -> bool:
    return bool(norm_level and norm_level.upper().startswith("R"))


class OncoKbClient(_PrecisionOncologyHttpBase):
    """Strictly opt-in non-commercial MSKCC OncoKB API v1 client (`ONCOKB_API_KEY`).

    When `ONCOKB_API_KEY` is unset, all annotation methods cleanly return
    `{"status": "SKIPPED_NO_KEY", "enabled": False, "terms_url": "https://www.oncokb.org/terms", ...}`
    with zero network calls and never crash.
    """

    SOURCE_ID = "oncokb"
    ALLOWED_HOSTS = frozenset({"www.oncokb.org"})

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        cache_dir: Optional[Path | str] = None,
        cache_ttl_seconds: Optional[float] = DEFAULT_CACHE_TTL_SECONDS,
        host_cache_ttl_seconds: Optional[Mapping[str, Optional[float]]] = None,
        timeout_s: float = 20.0,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        offline_only: Optional[bool] = None,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            transport=transport,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
            host_cache_ttl_seconds=host_cache_ttl_seconds,
            timeout_s=timeout_s,
            rate_limiter=rate_limiter,
            offline_only=offline_only,
            max_retries=max_retries,
        )
        store = credential_store or CredentialStore()
        resolved_key = api_key if api_key is not None else store.get_key("ONCOKB_API_KEY")
        self._api_key = self._register_client_secret(resolved_key)

    @property
    def is_enabled(self) -> bool:
        return bool(self._api_key)

    def __repr__(self) -> str:
        return (
            f"OncoKbClient(enabled={self.is_enabled}, non_commercial_only=True, "
            f"terms_url={ONCOKB_TERMS_URL!r})"
        )

    def _skipped_envelope(
        self,
        *,
        gene: str,
        alteration: str,
        tumor_type: Optional[str],
        query_type: str,
    ) -> dict[str, Any]:
        return {
            "source": "oncokb",
            "status": "SKIPPED_NO_KEY",
            "enabled": False,
            "query_type": query_type,
            "gene": gene,
            "alteration": alteration,
            "tumor_type": tumor_type,
            "non_commercial_only": True,
            "terms_url": ONCOKB_TERMS_URL,
            "attribution": ONCOKB_ATTRIBUTION,
            "provenance_attribution": dict(ONCOKB_PROVENANCE_ATTRIBUTION),
            "oncogenic": None,
            "highest_sensitive_level": None,
            "highest_resistance_level": None,
            "therapeutic_levels": [],
            "resistance_levels": [],
            "treatments": [],
            "sensitivity_treatments": [],
            "resistance_treatments": [],
            "pmids": [],
            "message": (
                "ONCOKB_API_KEY is unset; skipping opt-in non-commercial MSKCC OncoKB lookup "
                f"(see {ONCOKB_TERMS_URL})."
            ),
            "from_cache": False,
        }

    def _parse_annotation_response(
        self,
        payload: Mapping[str, Any],
        *,
        gene: str,
        alteration: str,
        tumor_type: Optional[str],
        reference_genome: str,
        query_type: str,
        from_cache: bool,
    ) -> dict[str, Any]:
        pmids_set: set[str] = set()

        mut_eff_raw = payload.get("mutationEffect") if isinstance(payload.get("mutationEffect"), Mapping) else {}
        me_pmids: list[str] = []
        citations_obj = mut_eff_raw.get("citations") if isinstance(mut_eff_raw.get("citations"), Mapping) else {}
        for raw_p in (citations_obj.get("pmids") or mut_eff_raw.get("pmids") or []):
            p = _normalize_pmid(raw_p)
            if p:
                me_pmids.append(p)
                pmids_set.add(p)

        treatments: list[dict[str, Any]] = []
        sensitivity_treatments: list[dict[str, Any]] = []
        resistance_treatments: list[dict[str, Any]] = []
        sens_levels: list[str] = []
        res_levels: list[str] = []

        for tr in payload.get("treatments") or []:
            if not isinstance(tr, Mapping):
                continue
            raw_lvl = str(tr.get("level") or "").strip().upper() or None
            norm_lvl = _normalize_oncokb_level(raw_lvl)
            is_res = _is_oncokb_resistance_level(norm_lvl)
            drugs = [
                str(d.get("drugName") or d.get("name") or "").strip()
                for d in (tr.get("drugs") or [])
                if isinstance(d, Mapping) and (d.get("drugName") or d.get("name"))
            ]
            tr_pmids: list[str] = []
            for raw_p in (tr.get("pmids") or []):
                p = _normalize_pmid(raw_p)
                if p:
                    tr_pmids.append(p)
                    pmids_set.add(p)
            lvl_cancer = tr.get("levelAssociatedCancerType") if isinstance(tr.get("levelAssociatedCancerType"), Mapping) else {}
            main_type = lvl_cancer.get("mainType") if isinstance(lvl_cancer.get("mainType"), Mapping) else {}
            cancer_name = str(lvl_cancer.get("name") or main_type.get("name") or "").strip() or None
            cancer_code = str(lvl_cancer.get("code") or "").strip() or None

            entry = {
                "level": raw_lvl,
                "normalized_level": norm_lvl,
                "is_resistance": is_res,
                "drugs": drugs,
                "cancer_type": cancer_name,
                "cancer_type_code": cancer_code,
                "fda_level": str(tr.get("fdaLevel") or "").strip() or None,
                "description": str(tr.get("description") or "").strip(),
                "pmids": tr_pmids,
            }
            treatments.append(entry)
            if is_res:
                resistance_treatments.append(entry)
                if norm_lvl and norm_lvl not in res_levels:
                    res_levels.append(norm_lvl)
            else:
                sensitivity_treatments.append(entry)
                if norm_lvl and norm_lvl not in sens_levels:
                    sens_levels.append(norm_lvl)

        for block_key in ("diagnosticImplications", "prognosticImplications"):
            for imp in payload.get(block_key) or []:
                if isinstance(imp, Mapping):
                    for raw_p in (imp.get("pmids") or []):
                        p = _normalize_pmid(raw_p)
                        if p:
                            pmids_set.add(p)

        hs_raw = str(payload.get("highestSensitiveLevel") or "").strip().upper() or None
        hr_raw = str(payload.get("highestResistanceLevel") or "").strip().upper() or None
        hs_norm = _normalize_oncokb_level(hs_raw)
        hr_norm = _normalize_oncokb_level(hr_raw)
        if hs_norm and hs_norm not in sens_levels:
            sens_levels.insert(0, hs_norm)
        if hr_norm and hr_norm not in res_levels:
            res_levels.insert(0, hr_norm)

        data_version = str(payload.get("dataVersion") or "OncoKB API v1").strip()
        prov = dict(ONCOKB_PROVENANCE_ATTRIBUTION)
        prov["version_or_snapshot_date"] = data_version

        return {
            "source": "oncokb",
            "status": "OK",
            "enabled": True,
            "query_type": query_type,
            "gene": gene,
            "alteration": alteration,
            "tumor_type": tumor_type,
            "reference_genome": reference_genome,
            "gene_exist": bool(payload.get("geneExist", True)),
            "variant_exist": bool(payload.get("variantExist", True)),
            "oncogenic": str(payload.get("oncogenic") or "").strip() or None,
            "mutation_effect": {
                "known_effect": str(mut_eff_raw.get("knownEffect") or "").strip() or None,
                "description": str(mut_eff_raw.get("description") or "").strip(),
                "pmids": me_pmids,
            },
            "highest_sensitive_level": hs_raw,
            "highest_sensitive_level_short": hs_norm,
            "highest_resistance_level": hr_raw,
            "highest_resistance_level_short": hr_norm,
            "highest_diagnostic_implication_level": (
                str(payload.get("highestDiagnosticImplicationLevel") or "").strip() or None
            ),
            "highest_prognostic_implication_level": (
                str(payload.get("highestPrognosticImplicationLevel") or "").strip() or None
            ),
            "therapeutic_levels": sens_levels,
            "resistance_levels": res_levels,
            "treatments": treatments,
            "sensitivity_treatments": sensitivity_treatments,
            "resistance_treatments": resistance_treatments,
            "pmids": sorted(pmids_set),
            "data_version": data_version,
            "last_update": str(payload.get("lastUpdate") or "").strip() or None,
            "non_commercial_only": True,
            "terms_url": ONCOKB_TERMS_URL,
            "attribution": ONCOKB_ATTRIBUTION,
            "provenance_attribution": prov,
            "from_cache": from_cache,
        }

    def annotate_mutation(
        self,
        gene: str,
        alteration: str,
        *,
        tumor_type: Optional[str] = None,
        reference_genome: str = "GRCh38",
        consequence: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Annotate a somatic protein-change mutation via OncoKB `/annotate/mutations/byProteinChange`."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for OncoKB: {gene!r}")
        clean_alt = alteration.strip()
        if not clean_alt:
            raise ValueError("OncoKB alteration must be non-empty")
        clean_tumor_raw = (tumor_type or "").strip() or None
        clean_tumor = resolve_oncotree_code(clean_tumor_raw) or clean_tumor_raw

        if not self._api_key:
            return self._skipped_envelope(
                gene=clean_gene,
                alteration=clean_alt,
                tumor_type=clean_tumor,
                query_type="mutation",
            )

        params: dict[str, Any] = {
            "hugoSymbol": clean_gene,
            "alteration": clean_alt,
            "referenceGenome": reference_genome,
        }
        if clean_tumor:
            params["tumorType"] = clean_tumor
        if consequence:
            params["consequence"] = consequence.strip()

        payload, from_cache = self._get_json(
            f"{ONCOKB_BASE_URL}/annotate/mutations/byProteinChange",
            params=params,
            headers={"Accept": "application/json"},
            auth_headers={"Authorization": f"Bearer {self._api_key}"},
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping):
            raise BioApiError("OncoKB returned non-object annotation payload")
        return self._parse_annotation_response(
            payload,
            gene=clean_gene,
            alteration=clean_alt,
            tumor_type=clean_tumor,
            reference_genome=reference_genome,
            query_type="mutation",
            from_cache=from_cache,
        )

    def annotate_copy_number(
        self,
        gene: str,
        copy_name_alteration_type: str,
        *,
        tumor_type: Optional[str] = None,
        reference_genome: str = "GRCh38",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Annotate a copy number alteration (`AMPLIFICATION` / `DELETION`) via OncoKB."""
        clean_gene = gene.strip().upper()
        if not clean_gene or not _SAFE_GENE_RE.fullmatch(clean_gene):
            raise ValueError(f"Invalid gene symbol for OncoKB CNA: {gene!r}")
        cna_type = copy_name_alteration_type.strip().upper()
        if cna_type not in {"AMPLIFICATION", "DELETION", "GAIN", "LOSS"}:
            raise ValueError(
                f"Invalid OncoKB copyNameAlterationType {copy_name_alteration_type!r}; "
                "expected AMPLIFICATION, DELETION, GAIN, or LOSS"
            )
        clean_tumor_raw = (tumor_type or "").strip() or None
        clean_tumor = resolve_oncotree_code(clean_tumor_raw) or clean_tumor_raw

        if not self._api_key:
            return self._skipped_envelope(
                gene=clean_gene,
                alteration=cna_type,
                tumor_type=clean_tumor,
                query_type="copy_number",
            )

        params: dict[str, Any] = {
            "hugoSymbol": clean_gene,
            "copyNameAlterationType": cna_type,
            "referenceGenome": reference_genome,
        }
        if clean_tumor:
            params["tumorType"] = clean_tumor

        payload, from_cache = self._get_json(
            f"{ONCOKB_BASE_URL}/annotate/copyNumberAlterations",
            params=params,
            headers={"Accept": "application/json"},
            auth_headers={"Authorization": f"Bearer {self._api_key}"},
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping):
            raise BioApiError("OncoKB CNA returned non-object annotation payload")
        return self._parse_annotation_response(
            payload,
            gene=clean_gene,
            alteration=cna_type,
            tumor_type=clean_tumor,
            reference_genome=reference_genome,
            query_type="copy_number",
            from_cache=from_cache,
        )

    def annotate_structural_variant(
        self,
        gene_a: str,
        gene_b: Optional[str] = None,
        *,
        structural_variant_type: str = "FUSION",
        is_functional_fusion: bool = True,
        tumor_type: Optional[str] = None,
        reference_genome: str = "GRCh38",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Annotate a fusion or structural variant via OncoKB `/annotate/structuralVariants`."""
        clean_a = gene_a.strip().upper()
        clean_b = (gene_b or gene_a).strip().upper()
        if not _SAFE_GENE_RE.fullmatch(clean_a) or not _SAFE_GENE_RE.fullmatch(clean_b):
            raise ValueError(f"Invalid gene symbols for OncoKB SV: {gene_a!r}, {gene_b!r}")
        sv_type = structural_variant_type.strip().upper()
        alt_label = f"{clean_a}-{clean_b} {sv_type}" if clean_a != clean_b else f"{clean_a} {sv_type}"
        clean_tumor_raw = (tumor_type or "").strip() or None
        clean_tumor = resolve_oncotree_code(clean_tumor_raw) or clean_tumor_raw

        if not self._api_key:
            return self._skipped_envelope(
                gene=clean_a,
                alteration=alt_label,
                tumor_type=clean_tumor,
                query_type="structural_variant",
            )

        params: dict[str, Any] = {
            "hugoSymbolA": clean_a,
            "hugoSymbolB": clean_b,
            "structuralVariantType": sv_type,
            "isFunctionalFusion": "true" if is_functional_fusion else "false",
            "referenceGenome": reference_genome,
        }
        if clean_tumor:
            params["tumorType"] = clean_tumor

        payload, from_cache = self._get_json(
            f"{ONCOKB_BASE_URL}/annotate/structuralVariants",
            params=params,
            headers={"Accept": "application/json"},
            auth_headers={"Authorization": f"Bearer {self._api_key}"},
            use_cache=use_cache,
        )
        if not isinstance(payload, Mapping):
            raise BioApiError("OncoKB SV returned non-object annotation payload")
        return self._parse_annotation_response(
            payload,
            gene=clean_a,
            alteration=alt_label,
            tumor_type=clean_tumor,
            reference_genome=reference_genome,
            query_type="structural_variant",
            from_cache=from_cache,
        )


# ---------------------------------------------------------------------------
# 9. Compact Budget-Capped Summarizers (Ready for Wave 2B live_fetcher Wiring)
# ---------------------------------------------------------------------------


def _fit_within_budget(
    candidate: dict[str, Any],
    *,
    budget: int,
    minimal_keys: Sequence[str],
    mandatory_fields: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Deterministically trim `candidate` to strictly <= `budget` UTF-8 bytes."""
    clean = redact_obj(candidate)
    if _utf8_json_len(clean) <= budget:
        return clean

    for max_s, max_l in ((400, 8), (240, 6), (150, 4), (90, 3), (50, 2), (30, 1)):
        shrunk = _shrink_generic(clean, max_s, max_l)
        if isinstance(shrunk, dict):
            if mandatory_fields:
                for mk, mv in mandatory_fields.items():
                    shrunk[mk] = mv
            shrunk["compact_truncated"] = True
            if _utf8_json_len(shrunk) <= budget:
                return shrunk

    minimal: dict[str, Any] = {}
    for k in minimal_keys:
        if k in clean:
            val = clean[k]
            minimal[k] = _truncate_str(val, 60) if isinstance(val, str) else val
    if mandatory_fields:
        for mk, mv in mandatory_fields.items():
            minimal[mk] = mv
    minimal["compact_truncated"] = True
    if _utf8_json_len(minimal) > budget:
        mandatory_keys = set(mandatory_fields.keys()) if mandatory_fields else set()
        for k in reversed(list(minimal.keys())):
            if k in mandatory_keys or k == "compact_truncated":
                continue
            minimal.pop(k, None)
            if _utf8_json_len(minimal) <= budget:
                break
    return minimal


def summarize_civic_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact a `CivicClient` payload to <= `max_bytes`, preserving sensitivity, resistance & assertions."""
    budget = max(256, int(max_bytes))

    def _compact_ev(ev: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "name": ev.get("name"),
            "molecular_profile": ev.get("molecular_profile"),
            "level": ev.get("evidence_level") or ev.get("level"),
            "direction": ev.get("evidence_direction") or ev.get("direction"),
            "significance": ev.get("significance") or ev.get("clinical_significance"),
            "response_class": ev.get("response_class"),
            "disease": ev.get("disease"),
            "therapies": list(ev.get("therapies") or [])[:4],
            "pmid": ev.get("pmid"),
            "description": _truncate_str(str(ev.get("description") or ""), 200),
        }

    def _compact_as(a: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "name": a.get("name"),
            "amp_level": a.get("amp_level"),
            "significance": a.get("significance"),
            "disease": a.get("disease"),
            "therapies": list(a.get("therapies") or [])[:4],
            "summary": _truncate_str(str(a.get("summary") or ""), 180),
        }

    out: dict[str, Any] = {
        "source": "civic",
        "license": str(payload.get("license") or CIVIC_LICENSE),
        "gene": payload.get("gene"),
        "variant": payload.get("variant"),
        "disease": payload.get("disease"),
        "counts": dict(payload.get("counts") or {}),
        "sensitivity_evidence": [
            _compact_ev(e) for e in (payload.get("sensitivity_evidence") or [])[:5] if isinstance(e, Mapping)
        ],
        "resistance_evidence": [
            _compact_ev(e) for e in (payload.get("resistance_evidence") or [])[:5] if isinstance(e, Mapping)
        ],
        "assertions": [
            _compact_as(a) for a in (payload.get("assertions") or [])[:4] if isinstance(a, Mapping)
        ],
        "therapies": list(payload.get("therapies") or [])[:10],
        "diseases": list(payload.get("diseases") or [])[:8],
        "pmids": list(payload.get("pmids") or [])[:12],
    }
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=("source", "license", "gene", "variant", "counts", "pmids"),
        mandatory_fields={"source": "civic", "license": CIVIC_LICENSE},
    )


def summarize_cpic_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact a `CpicClient` or `lookup_cpic_fallback` payload to <= `max_bytes`."""
    budget = max(256, int(max_bytes))
    out: dict[str, Any] = {
        "source": "cpic",
        "status": payload.get("status") or ("OFFLINE_FALLBACK" if payload.get("fallback_used") else "OK"),
        "gene": payload.get("gene"),
        "drug": payload.get("drug"),
        "fallback_used": bool(payload.get("fallback_used", False)),
        "pairs": [
            {
                "gene": p.get("gene"),
                "drug": p.get("drug"),
                "cpic_level": p.get("cpic_level"),
                "guideline_id": p.get("guideline_id"),
                "pmid": p.get("pmid"),
            }
            for p in (payload.get("pairs") or [])[:8]
            if isinstance(p, Mapping)
        ],
        "alleles": [
            {
                "allele": a.get("allele"),
                "function": a.get("clinical_function") or a.get("function"),
                "activity_value": a.get("activity_value"),
            }
            for a in (payload.get("alleles") or payload.get("key_alleles") or [])[:8]
            if isinstance(a, Mapping)
        ],
        "guidelines": [
            {
                "name": _truncate_str(str(g.get("name") or ""), 140),
                "url": g.get("url"),
                "pmid": g.get("pmid"),
            }
            for g in (payload.get("guidelines") or [])[:4]
            if isinstance(g, Mapping)
        ],
        "recommendations": [
            {
                "classification": r.get("classification"),
                "drug_recommendation": _truncate_str(str(r.get("drug_recommendation") or ""), 240),
            }
            for r in (payload.get("recommendations") or [])[:4]
            if isinstance(r, Mapping)
        ],
    }
    if payload.get("paralog_warning"):
        out["paralog_warning"] = str(payload["paralog_warning"])
    elif isinstance(payload.get("fallback"), Mapping) and payload["fallback"].get("paralog_warning"):
        out["paralog_warning"] = str(payload["fallback"]["paralog_warning"])
    if payload.get("offline_reason"):
        out["offline_reason"] = _truncate_str(str(payload["offline_reason"]), 180)
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=("source", "status", "gene", "drug", "fallback_used"),
        mandatory_fields={"source": "cpic"},
    )


def summarize_clinpgx_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact a `ClinPgxClient` payload to <= `max_bytes`."""
    budget = max(256, int(max_bytes))
    out: dict[str, Any] = {
        "source": "clinpgx",
        "status": payload.get("status") or "OK",
        "gene": payload.get("gene"),
        "drug": payload.get("drug"),
        "variant": payload.get("variant"),
        "fallback_used": bool(payload.get("fallback_used", False)),
        "clinical_annotations": [
            {
                "id": a.get("id"),
                "genes": list(a.get("genes") or [])[:4],
                "drugs": list(a.get("drugs") or [])[:4],
                "level_of_evidence": a.get("level_of_evidence"),
                "phenotype_categories": list(a.get("phenotype_categories") or [])[:3],
                "summary": _truncate_str(str(a.get("summary") or ""), 200),
            }
            for a in (payload.get("clinical_annotations") or [])[:5]
            if isinstance(a, Mapping)
        ],
        "dosing_guidelines": [
            {
                "id": g.get("id"),
                "name": _truncate_str(str(g.get("name") or ""), 140),
                "source": g.get("source"),
                "dosing_information": bool(g.get("dosing_information", False)),
            }
            for g in (payload.get("dosing_guidelines") or [])[:4]
            if isinstance(g, Mapping)
        ],
        "drug_labels": [
            {
                "id": lb.get("id"),
                "name": _truncate_str(str(lb.get("name") or ""), 140),
                "source": lb.get("source"),
                "testing_level": lb.get("testing_level"),
                "has_dosing_info": bool(lb.get("has_dosing_info", False)),
            }
            for lb in (payload.get("drug_labels") or [])[:4]
            if isinstance(lb, Mapping)
        ],
    }
    if payload.get("fallback_used") and isinstance(payload.get("fallback"), Mapping):
        fb = payload["fallback"]
        out["fallback_summary"] = _truncate_str(str(fb.get("clinical_summary") or ""), 240)
        out["fallback_cpic_level"] = fb.get("cpic_level")
    if payload.get("offline_reason"):
        out["offline_reason"] = _truncate_str(str(payload["offline_reason"]), 160)
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=("source", "status", "gene", "drug", "variant", "fallback_used"),
        mandatory_fields={"source": "clinpgx"},
    )


def summarize_ensembl_vep_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact an `EnsemblRestClient` VEP or assembly-map payload to <= `max_bytes`."""
    budget = max(256, int(max_bytes))
    if payload.get("mode") == "assembly_map":
        out_map: dict[str, Any] = {
            "source": "ensembl_vep",
            "mode": "assembly_map",
            "from_build": payload.get("from_build"),
            "to_build": payload.get("to_build"),
            "source_chrom": payload.get("source_chrom"),
            "source_pos": payload.get("source_pos"),
            "mapped": bool(payload.get("mapped", False)),
            "target_chrom": payload.get("target_chrom"),
            "target_pos": payload.get("target_pos"),
            "strand": payload.get("strand"),
        }
        return _fit_within_budget(
            out_map,
            budget=budget,
            minimal_keys=("source", "mode", "mapped", "target_chrom", "target_pos", "strand"),
            mandatory_fields={"source": "ensembl_vep"},
        )

    out: dict[str, Any] = {
        "source": "ensembl_vep",
        "query": payload.get("query"),
        "query_mode": payload.get("query_mode"),
        "assembly_name": payload.get("assembly_name"),
        "chrom": payload.get("chrom"),
        "start": payload.get("start"),
        "end": payload.get("end"),
        "allele_string": payload.get("allele_string"),
        "gene_symbol": payload.get("gene_symbol"),
        "transcript_id": payload.get("transcript_id"),
        "canonical_transcript": payload.get("canonical_transcript"),
        "mane_select": payload.get("mane_select"),
        "canonical_consequence": payload.get("canonical_consequence"),
        "most_severe_consequence": payload.get("most_severe_consequence"),
        "impact": payload.get("impact"),
        "hgvsc": payload.get("hgvsc"),
        "hgvsp": payload.get("hgvsp"),
        "sift_prediction": payload.get("sift_prediction"),
        "sift_score": payload.get("sift_score"),
        "polyphen_prediction": payload.get("polyphen_prediction"),
        "polyphen_score": payload.get("polyphen_score"),
        "colocated_variants": list(payload.get("colocated_variants") or [])[:4],
    }
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=(
            "source",
            "query",
            "gene_symbol",
            "mane_select",
            "canonical_consequence",
            "impact",
            "hgvsc",
            "hgvsp",
        ),
        mandatory_fields={"source": "ensembl_vep"},
    )


def summarize_cbioportal_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact a `CBioPortalClient` prevalence & co-mutation payload to <= `max_bytes`."""
    budget = max(256, int(max_bytes))
    cohorts_compact = [
        {
            "study_id": c.get("study_id"),
            "total_samples": c.get("total_samples"),
            "mutated_samples": c.get("mutated_samples"),
            "prevalence_pct": c.get("prevalence_pct"),
            **({"variant_prevalence_pct": c.get("variant_prevalence_pct")} if c.get("variant_prevalence_pct") is not None else {}),
            "top_protein_changes": list(c.get("top_protein_changes") or [])[:5],
            "co_mutations": list(c.get("co_mutations") or [])[:5],
        }
        for c in (payload.get("cohorts") or [])[:6]
        if isinstance(c, Mapping)
    ]
    out: dict[str, Any] = {
        "source": "cbioportal",
        "gene": payload.get("gene"),
        "entrez_gene_id": payload.get("entrez_gene_id"),
        "variant": payload.get("variant"),
        "aggregate": dict(payload.get("aggregate") or {}),
        "cohorts": cohorts_compact,
    }
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=("source", "gene", "variant", "aggregate"),
        mandatory_fields={"source": "cbioportal"},
    )


def summarize_dailymed_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact a `DailyMedClient` SPL label payload to <= `max_bytes`, preserving safety-critical LOINC sections first."""
    budget = max(256, int(max_bytes))
    boxed = str(payload.get("boxed_warning") or "")
    contra = str(payload.get("contraindications") or "")
    dosage = str(payload.get("dosage_and_administration") or "")
    ddi_text = str(payload.get("drug_interactions") or "")
    ddi_raw = payload.get("ddi_separation") if isinstance(payload.get("ddi_separation"), Mapping) else {}

    base: dict[str, Any] = {
        "source": "dailymed",
        "status": payload.get("status") or "OK",
        "drug_name": payload.get("drug_name") or "",
        "setid": payload.get("setid"),
        "title": _truncate_str(str(payload.get("title") or ""), 160),
        "published_date": payload.get("published_date"),
        "ddi_flags": {
            "has_gastric_ph_interaction": bool(ddi_raw.get("has_gastric_ph_interaction", False)),
            "in_vitro_enzymes_flagged": list(ddi_raw.get("in_vitro_enzymes_flagged") or [])[:6],
            "tested_negative_substrates": list(ddi_raw.get("tested_negative_substrates") or [])[:6],
        },
    }

    # Safety-priority truncation tiers: Boxed Warning (34066-1) > Contraindications (34070-3) > Dosage (34068-7) > DDI (34073-7)
    tiers: tuple[tuple[int, int, int, int], ...] = (
        (900, 700, 700, 650),
        (650, 500, 500, 450),
        (450, 340, 340, 300),
        (280, 200, 200, 160),
        (160, 110, 110, 80),
        (80, 50, 50, 30),
        (0, 0, 0, 0),
    )
    for c_box, c_con, c_dos, c_ddi in tiers:
        cand = redact_obj(
            {
                **base,
                "boxed_warning": _truncate_str(boxed, c_box),
                "contraindications": _truncate_str(contra, c_con),
                "dosage_and_administration": _truncate_str(dosage, c_dos),
                "drug_interactions": _truncate_str(ddi_text, c_ddi),
            }
        )
        if _utf8_json_len(cand) <= budget:
            return cand

    return _fit_within_budget(
        {
            "source": "dailymed",
            "drug_name": _truncate_str(str(base["drug_name"]), 40),
            "setid": base["setid"],
            "boxed_warning": "",
            "contraindications": "",
            "dosage_and_administration": "",
            "drug_interactions": "",
        },
        budget=budget,
        minimal_keys=(
            "source",
            "drug_name",
            "setid",
            "boxed_warning",
            "contraindications",
            "dosage_and_administration",
            "drug_interactions",
        ),
        mandatory_fields={"source": "dailymed"},
    )


def summarize_nci_trials_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact an `NciTrialsClient` search or single-trial payload to <= `max_bytes`."""
    budget = max(256, int(max_bytes))
    raw_cards: list[Mapping[str, Any]] = []
    if isinstance(payload.get("trial_card"), Mapping):
        raw_cards = [payload["trial_card"]]
    elif isinstance(payload.get("trial_cards"), list):
        raw_cards = [c for c in payload["trial_cards"] if isinstance(c, Mapping)]

    compact_cards: list[dict[str, Any]] = []
    for c in raw_cards[:8]:
        ig = c.get("inclusion_gates") if isinstance(c.get("inclusion_gates"), Mapping) else {}
        nci_meta = ig.get("nci_metadata") if isinstance(ig.get("nci_metadata"), Mapping) else {}
        compact_cards.append(
            {
                "nct_id": c.get("nct_id"),
                "nci_id": nci_meta.get("nci_id"),
                "title": _truncate_str(str(c.get("title") or ""), 160),
                "overall_status": c.get("overall_status"),
                "verdict": c.get("verdict"),
                "lead_org": nci_meta.get("lead_org"),
                "cooperative_group_tags": list(nci_meta.get("cooperative_group_tags") or [])[:4],
                "interventions": list(c.get("interventions") or [])[:6],
                "us_sites_count": c.get("us_sites_count", 0),
                "us_recruiting_sites_count": c.get("us_recruiting_sites_count", 0),
                "total_recruiting_sites_count": c.get("total_recruiting_sites_count", 0),
                "global_recruiting_zero_us_sites": bool(c.get("global_recruiting_zero_us_sites", False)),
                "conflicts": [_truncate_str(str(x), 140) for x in (c.get("exclusion_conflicts_with_patient") or [])[:3]],
                "non_trial_access_cues_count": len(c.get("non_trial_access_cues") or []),
            }
        )

    out: dict[str, Any] = {
        "source": "nci_trials",
        "mode": payload.get("mode") or ("trial" if payload.get("trial_card") else "search"),
        "query": payload.get("query") or "",
        "total": payload.get("total", len(compact_cards)),
        "count": len(compact_cards),
        "trial_cards": compact_cards,
    }
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=("source", "mode", "query", "total", "count"),
        mandatory_fields={"source": "nci_trials"},
    )


def summarize_oncokb_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Compact an `OncoKbClient` payload to <= `max_bytes`, ALWAYS preserving mandatory `terms_url` attribution."""
    budget = max(256, int(max_bytes))
    mandatory: dict[str, Any] = {
        "source": "oncokb",
        "non_commercial_only": True,
        "terms_url": ONCOKB_TERMS_URL,
    }
    out: dict[str, Any] = {
        **mandatory,
        "status": payload.get("status") or ("OK" if payload.get("enabled") else "SKIPPED_NO_KEY"),
        "enabled": bool(payload.get("enabled", False)),
        "attribution": str(payload.get("attribution") or ONCOKB_ATTRIBUTION),
        "gene": payload.get("gene"),
        "alteration": payload.get("alteration"),
        "tumor_type": payload.get("tumor_type"),
        "oncogenic": payload.get("oncogenic"),
        "highest_sensitive_level": payload.get("highest_sensitive_level"),
        "highest_resistance_level": payload.get("highest_resistance_level"),
        "therapeutic_levels": list(payload.get("therapeutic_levels") or [])[:6],
        "resistance_levels": list(payload.get("resistance_levels") or [])[:4],
        "treatments": [
            {
                "level": t.get("normalized_level") or t.get("level"),
                "is_resistance": bool(t.get("is_resistance", False)),
                "drugs": list(t.get("drugs") or [])[:4],
                "cancer_type": t.get("cancer_type"),
                "pmids": list(t.get("pmids") or [])[:4],
            }
            for t in (payload.get("treatments") or [])[:6]
            if isinstance(t, Mapping)
        ],
        "pmids": list(payload.get("pmids") or [])[:12],
    }
    return _fit_within_budget(
        out,
        budget=budget,
        minimal_keys=(
            "source",
            "status",
            "enabled",
            "gene",
            "alteration",
            "oncogenic",
            "highest_sensitive_level",
            "highest_resistance_level",
            "non_commercial_only",
            "terms_url",
        ),
        mandatory_fields=mandatory,
    )


_SUMMARIZER_DISPATCH: dict[str, Callable[..., dict[str, Any]]] = {
    "civic": summarize_civic_payload,
    "cpic": summarize_cpic_payload,
    "clinpgx": summarize_clinpgx_payload,
    "ensembl_vep": summarize_ensembl_vep_payload,
    "cbioportal": summarize_cbioportal_payload,
    "dailymed": summarize_dailymed_payload,
    "nci_trials": summarize_nci_trials_payload,
    "oncokb": summarize_oncokb_payload,
}


def summarize_precision_oncology_payload(
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_COMPACT_MAX_BYTES,
) -> dict[str, Any]:
    """Dispatch compaction to the appropriate Wave 2A precision-oncology summarizer."""
    src = str(payload.get("source") or "").strip().lower()
    fn = _SUMMARIZER_DISPATCH.get(src)
    if fn is not None:
        return fn(payload, max_bytes=max_bytes)
    return _fit_within_budget(
        dict(payload),
        budget=max(256, int(max_bytes)),
        minimal_keys=("source", "status", "gene", "query"),
    )


__all__ = [
    "CBIOPORTAL_BASE_URL",
    "CIVIC_ATTRIBUTION",
    "CIVIC_GRAPHQL_URL",
    "CIVIC_LICENSE",
    "CLINPGX_BASE_URL",
    "CPIC_BASE_URL",
    "CPIC_LEVEL_A_FALLBACK_TABLE",
    "DAILYMED_BASE_URL",
    "DAILYMED_LOINC_SECTIONS",
    "DEFAULT_CBIOPORTAL_STUDIES",
    "DEFAULT_COMPACT_MAX_BYTES",
    "ENSEMBL_REST_BASE_URL",
    "MAX_SPL_SECTION_CHARS",
    "MAX_SPL_XML_BYTES",
    "NCI_TRIALS_BASE_URL",
    "ONCOKB_ATTRIBUTION",
    "ONCOKB_BASE_URL",
    "ONCOKB_PROVENANCE_ATTRIBUTION",
    "ONCOKB_TERMS_URL",
    "PRECISION_ONCOLOGY_ALLOWED_HOSTS",
    "PRECISION_ONCOLOGY_GRAPHQL_HOSTS",
    "PRECISION_ONCOLOGY_HOST_RATES_PER_SEC",
    "PRECISION_ONCOLOGY_SOURCES",
    "CBioPortalClient",
    "CivicClient",
    "ClinPgxClient",
    "CpicClient",
    "CYP2D6_MODERATE_INHIBITORS",
    "CYP2D6_STRONG_INHIBITORS",
    "DailyMedClient",
    "EnsemblRestClient",
    "NciTrialsClient",
    "OncoKbClient",
    "apply_cyp2d6_phenoconversion",
    "lookup_cpic_fallback",
    "make_ensembl_assembly_mapper",
    "make_ensembl_sequence_fetcher",
    "nci_trial_to_eligibility_card",
    "parse_dailymed_spl_xml",
    "summarize_cbioportal_payload",
    "summarize_civic_payload",
    "summarize_clinpgx_payload",
    "summarize_cpic_payload",
    "summarize_dailymed_payload",
    "summarize_ensembl_vep_payload",
    "summarize_nci_trials_payload",
    "summarize_oncokb_payload",
    "summarize_precision_oncology_payload",
    "translate_pgx_diplotype_to_phenotype",
    "verify_grch38_liftover_ref_base",
]
