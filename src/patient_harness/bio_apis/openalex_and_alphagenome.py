"""Authenticated OpenAlex and Google DeepMind AlphaGenome read-only biomedical API clients."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence
from urllib.parse import quote, urlencode

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from patient_harness.bio_apis.rate_limiter import (
    ALPHAGENOME_GRPC_ADDRESS,
    ALPHAGENOME_GRPC_HOST,
    BioApiClient,
    BioApiError,
    HostNotAllowedError,
    OfflineCacheMissError,
    validate_bio_api_url,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj, redact_text, register_runtime_secret

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_RATE_LIMIT_URL = "https://api.openalex.org/rate-limit"

ALPHAGENOME_TERMS_URL = "https://alphagenome.google/terms"
ALPHAGENOME_LCL_ONTOLOGY_ID = "EFO:0002784"
ALPHAGENOME_DEFAULT_TISSUE_CONDITION = "UBERON:0000955"  # Brain (observed in AlphaGenome v2)
ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER = (
    "AlphaGenome predictions are subject to Google DeepMind AlphaGenome non-commercial "
    f"research terms ({ALPHAGENOME_TERMS_URL}); research-only and not a clinical diagnostic."
)
ALPHAGENOME_ATLAS_WEB_URL = "https://deepmind.google.com/science/alphagenome/atlas"
ALPHAGENOME_ATLAS_BASE_URL = "https://api.alphagenome.google/v1/atlas"

ALPHAGENOME_DEFAULT_V2_SCORER_KEYS: tuple[str, ...] = (
    "RNA_SEQ",
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
)
ALPHAGENOME_ATLAS_DEFAULT_SCORERS: tuple[str, ...] = (
    "AVI_SCORE",
    "AVI_SCORE_FEATURE_IMPORTANCE",
    "RNA_SEQ",
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
)

_AVI_FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "MERGED_SPLICING": "Splicing",
    "MAX_ABS_RNA_SEQ": "RNA-seq",
    "MAX_ABS_ATAC": "ATAC-seq",
    "MAX_ABS_DNASE": "DNASE-seq",
    "MAX_ABS_CHIP_TF": "ChIP-TF",
    "MAX_ABS_CHIP_HISTONE": "ChIP-Histone",
    "MAX_ABS_CAGE": "CAGE",
    "MAX_ABS_PROCAP": "PRO-cap",
    "MAX_ABS_POLYADENYLATION": "Polyadenylation",
    "MAX_ABS_CONTACT_MAPS": "3D Genome Contacts",
    "ALPHAMISSENSE": "AlphaMissense",
    "CACTUS_241_WAY": "Cactus",
    "PROTEIN_TERMINATION": "Protein Termination",
    "START_LOST": "Start Lost",
    "STOP_LOST": "Stop Lost",
    "PHASTCONS_470_WAY": "PhastCons 470",
    "IS_INSERTION": "Insertion",
    "IS_DELETION": "Deletion",
}

_GRCH38_VARIANT_RE = re.compile(
    r"^(?:(?:grch38|hg38):)?(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT)[:\-_](\d+)[:\-_]([ACGTN]+)(?:>|/|[:\-_])([ACGTN]+)$",
    re.IGNORECASE,
)
_NON_GRCH38_PREFIX_RE = re.compile(r"^(?:grch37|hg19)\b", re.IGNORECASE)
_LCL_KEY_MARKERS = (
    "efo:0002784",
    "efo_0002784",
    "efo:0000572",
    "efo_0000572",
    "efo:0005292",
    "efo_0005292",
    "clo:0009318",
    "clo_0009318",
    "lymphoblastoid",
    "ebv-transformed",
    "lcl",
    "gm12878",
)


def reconstruct_abstract_from_inverted_index(
    inv_idx: Optional[Mapping[str, Sequence[int]]],
) -> str:
    """Deterministically reconstruct plain-text abstract from OpenAlex `abstract_inverted_index`."""
    if not inv_idx or not isinstance(inv_idx, Mapping):
        return ""
    positioned_tokens: list[tuple[int, str]] = []
    for token, positions in inv_idx.items():
        if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)):
            continue
        tok_str = str(token)
        for pos in positions:
            try:
                positioned_tokens.append((int(pos), tok_str))
            except (TypeError, ValueError):
                continue
    if not positioned_tokens:
        return ""
    positioned_tokens.sort(key=lambda pair: (pair[0], pair[1]))
    return " ".join(tok for _, tok in positioned_tokens).strip()


def _normalize_doi(raw_doi: Optional[str]) -> Optional[str]:
    if not raw_doi:
        return None
    cleaned = str(raw_doi).strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip() or None


def _normalize_pmid(raw_pmid: Optional[str]) -> Optional[str]:
    if not raw_pmid:
        return None
    cleaned = str(raw_pmid).strip()
    cleaned = re.sub(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^PMID:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip("/")
    m = re.search(r"\b(\d{5,10})\b", cleaned)
    return m.group(1) if m else (cleaned or None)


class OpenAlexWork(BaseModel):
    """Normalized scholarly work record returned by `OpenAlexClient`."""

    model_config = ConfigDict(extra="forbid")

    openalex_id: str = ""
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    venue: Optional[str] = None
    cited_by_count: int = Field(default=0, ge=0)
    open_access_url: Optional[str] = None
    abstract: str = ""
    is_retracted: bool = False
    is_preprint: bool = False


_PREPRINT_VENUE_MARKERS: tuple[str, ...] = (
    "biorxiv",
    "medrxiv",
    "arxiv",
    "research square",
    "ssrn",
    "chemrxiv",
    "preprints.org",
    "authorea",
)


def parse_openalex_work(raw: Mapping[str, Any]) -> OpenAlexWork:
    """Normalize a raw OpenAlex work JSON object into an `OpenAlexWork`."""
    authors: list[str] = []
    for authorship in raw.get("authorships") or []:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author") or {}
        if isinstance(author, Mapping):
            name = str(author.get("display_name") or "").strip()
            if name:
                authors.append(name)

    ids = raw.get("ids") if isinstance(raw.get("ids"), Mapping) else {}
    doi = _normalize_doi(raw.get("doi") or (ids or {}).get("doi"))
    pmid = _normalize_pmid((ids or {}).get("pmid"))

    primary_loc = raw.get("primary_location") if isinstance(raw.get("primary_location"), Mapping) else {}
    source_obj = (primary_loc or {}).get("source") if isinstance((primary_loc or {}).get("source"), Mapping) else {}
    venue = str((source_obj or {}).get("display_name") or "").strip() or None

    oa_obj = raw.get("open_access") if isinstance(raw.get("open_access"), Mapping) else {}
    best_oa = raw.get("best_oa_location") if isinstance(raw.get("best_oa_location"), Mapping) else {}
    oa_url = (
        str((oa_obj or {}).get("oa_url") or "").strip()
        or str((best_oa or {}).get("pdf_url") or "").strip()
        or str((best_oa or {}).get("landing_page_url") or "").strip()
        or None
    )

    pub_year_raw = raw.get("publication_year")
    try:
        year = int(pub_year_raw) if pub_year_raw is not None else None
    except (TypeError, ValueError):
        year = None

    abstract = str(raw.get("abstract") or "").strip()
    if not abstract:
        abstract = reconstruct_abstract_from_inverted_index(raw.get("abstract_inverted_index"))

    title_str = str(raw.get("display_name") or raw.get("title") or "").strip()
    is_retracted = bool(raw.get("is_retracted", False)) or bool(
        re.match(r"^\s*(?:RETRACTED(?:\s+ARTICLE)?|RETRACTION)\s*[:\-]", title_str, re.IGNORECASE)
    )
    work_type = str(raw.get("type") or raw.get("type_crossref") or "").strip().lower()
    venue_low = (venue or "").lower()
    doi_low = (doi or "").lower()
    is_preprint = (
        work_type in {"preprint", "posted-content"}
        or any(marker in venue_low for marker in _PREPRINT_VENUE_MARKERS)
        or doi_low.startswith(("10.1101/", "10.21203/rs."))
    )

    return OpenAlexWork(
        openalex_id=str(raw.get("id") or "").strip(),
        title=title_str,
        authors=authors,
        year=year,
        doi=doi,
        pmid=pmid,
        venue=venue,
        cited_by_count=max(0, int(raw.get("cited_by_count") or 0)),
        open_access_url=oa_url,
        abstract=abstract,
        is_retracted=is_retracted,
        is_preprint=is_preprint,
    )


class OpenAlexClient:
    """Read-only OpenAlex scholarly literature client backed by `BioApiClient` + `OPENALEX_API_KEY`."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def search_works(
        self,
        query: str,
        *,
        per_page: int = 10,
        sort: Optional[str] = None,
    ) -> list[OpenAlexWork]:
        params: dict[str, Any] = {
            "search": query.strip(),
            "per-page": max(1, min(200, int(per_page))),
        }
        if sort:
            params["sort"] = sort
        payload = self.bio_client.get_json(OPENALEX_WORKS_URL, params=params)
        results = payload.get("results") if isinstance(payload, Mapping) else []
        return [parse_openalex_work(row) for row in (results or []) if isinstance(row, Mapping)]

    def fetch_work_by_doi(self, doi: str) -> OpenAlexWork:
        clean_doi = _normalize_doi(doi)
        if not clean_doi:
            raise ValueError(f"Invalid DOI: {doi!r}")
        url = f"{OPENALEX_WORKS_URL}/doi:{quote(clean_doi, safe='/:.-_()')}"
        payload = self.bio_client.get_json(url)
        if isinstance(payload, Mapping) and isinstance(payload.get("results"), list):
            if not payload["results"]:
                raise BioApiError(f"OpenAlex returned no work for DOI {clean_doi}")
            return parse_openalex_work(payload["results"][0])
        if not isinstance(payload, Mapping):
            raise BioApiError(f"Unexpected OpenAlex response for DOI {clean_doi}")
        return parse_openalex_work(payload)

    def fetch_work_by_pmid(self, pmid: str) -> OpenAlexWork:
        clean_pmid = _normalize_pmid(pmid)
        if not clean_pmid:
            raise ValueError(f"Invalid PMID: {pmid!r}")
        url = f"{OPENALEX_WORKS_URL}/pmid:{clean_pmid}"
        payload = self.bio_client.get_json(url)
        if isinstance(payload, Mapping) and isinstance(payload.get("results"), list):
            if not payload["results"]:
                raise BioApiError(f"OpenAlex returned no work for PMID {clean_pmid}")
            return parse_openalex_work(payload["results"][0])
        if not isinstance(payload, Mapping):
            raise BioApiError(f"Unexpected OpenAlex response for PMID {clean_pmid}")
        return parse_openalex_work(payload)


def parse_grch38_variant(variant_str: str, *, assembly: str = "GRCh38") -> tuple[str, int, str, str, str]:
    """Validate GRCh38 assembly and parse `chr:pos:ref>alt` (or `chr:pos:ref:alt` / `chr-pos-ref-alt`)."""
    norm_asm = assembly.strip().lower()
    if norm_asm not in {"grch38", "hg38"}:
        raise ValueError(
            f"AlphaGenome strictly requires GRCh38/hg38 coordinates; rejected assembly={assembly!r}"
        )
    cleaned = variant_str.strip()
    if _NON_GRCH38_PREFIX_RE.match(cleaned):
        raise ValueError(
            f"AlphaGenome strictly requires GRCh38/hg38 coordinates; rejected non-GRCh38 variant={variant_str!r}"
        )
    match = _GRCH38_VARIANT_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"Invalid GRCh38 variant coordinate {variant_str!r}; expected 'chr<N>:<pos>:<REF>><ALT>' (e.g. 'chr17:7674220:C>T')"
        )
    chrom_num, pos_str, ref_raw, alt_raw = match.groups()
    chrom = f"chr{'M' if chrom_num.upper() == 'MT' else chrom_num.upper()}"
    pos = int(pos_str)
    if pos < 1:
        raise ValueError(f"GRCh38 variant position must be >= 1, got {pos}")
    ref = ref_raw.upper()
    alt = alt_raw.upper()
    if ref == alt:
        raise ValueError(f"Variant ref and alt bases cannot be identical ({ref} == {alt})")
    canonical = f"{chrom}:{pos}:{ref}>{alt}"
    return chrom, pos, ref, alt, canonical


def build_alphagenome_atlas_url(variant_grch38: str, *, assembly: str = "GRCh38") -> str:
    """Build an official clickable AlphaGenome Atlas deep-link URL for a 1-based GRCh38 variant."""
    _, _, _, _, canonical = parse_grch38_variant(variant_grch38, assembly=assembly)
    return f"{ALPHAGENOME_ATLAS_WEB_URL}?{urlencode({'q': canonical, 'm': 'variant'})}"


def _assert_no_imputed_exploratory(obj: Any, *, context: str) -> None:
    if isinstance(obj, str):
        if "imputed_exploratory" in obj.lower():
            raise ValueError(
                f"AlphaGenome policy violation ({context}): 'imputed_exploratory' tracks are strictly banned"
            )
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_imputed_exploratory(str(k), context=context)
            _assert_no_imputed_exploratory(v, context=context)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _assert_no_imputed_exploratory(item, context=context)


def _is_lcl_track_key(track_key: str) -> bool:
    low = track_key.lower()
    return any(marker in low for marker in _LCL_KEY_MARKERS)


def _cdf_to_tail_and_phred(cdf_quantile: float) -> tuple[float, float]:
    """Convert an Atlas CDF quantile into `(tail_quantile, avi_phred)`."""
    tail = max(1e-7, min(1.0, 1.0 - float(cdf_quantile)))
    return tail, -10.0 * math.log10(tail)


def _format_avi_feature_name(raw_name: str) -> str:
    return _AVI_FEATURE_DISPLAY_NAMES.get(raw_name.strip().upper(), raw_name.strip())


def _safe_finite_float(val: Any) -> Optional[float]:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


class AlphaGenomeVariantResult(BaseModel):
    """Structured AlphaGenome variant scoring result enforcing GRCh38, LCL separation, and terms URL."""

    model_config = ConfigDict(extra="forbid")

    variant_grch38: str
    assembly: Literal["GRCh38"] = "GRCh38"
    backend: Literal["sdk", "atlas_sdk", "atlas_http", "offline_replay"]
    ag2_tissue_scores: dict[str, float] = Field(default_factory=dict)
    ag2_lcl_scores: dict[str, float] = Field(default_factory=dict)
    splice_scores: dict[str, float] = Field(default_factory=dict)
    avi_scores: dict[str, Any] = Field(default_factory=dict)
    atlas_url: str = ""
    terms_url: str = ALPHAGENOME_TERMS_URL
    provenance_attribution: dict[str, str] = Field(
        default_factory=lambda: {
            "database_name": "Google DeepMind AlphaGenome",
            "version_or_snapshot_date": "AlphaGenome",
            "license_or_terms_url": ALPHAGENOME_TERMS_URL,
            "disclaimer_text": ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
        }
    )
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_alphagenome_invariants(self) -> "AlphaGenomeVariantResult":
        _, _, _, _, canonical = parse_grch38_variant(self.variant_grch38, assembly=self.assembly)
        if not self.atlas_url:
            self.atlas_url = build_alphagenome_atlas_url(canonical, assembly=self.assembly)

        _assert_no_imputed_exploratory(self.ag2_tissue_scores, context="ag2_tissue_scores")
        _assert_no_imputed_exploratory(self.ag2_lcl_scores, context="ag2_lcl_scores")
        _assert_no_imputed_exploratory(self.splice_scores, context="splice_scores")
        _assert_no_imputed_exploratory(self.avi_scores, context="avi_scores")
        _assert_no_imputed_exploratory(self.raw_metadata, context="raw_metadata")

        for field_name, score_map in (
            ("ag2_tissue_scores", self.ag2_tissue_scores),
            ("ag2_lcl_scores", self.ag2_lcl_scores),
            ("splice_scores", self.splice_scores),
        ):
            for k, v in score_map.items():
                if not math.isfinite(float(v)):
                    raise ValueError(f"Non-finite AlphaGenome score in {field_name}[{k!r}]: {v!r}")

        for k in self.ag2_tissue_scores:
            if _is_lcl_track_key(k):
                raise ValueError(
                    f"AlphaGenome LCL proxy track {k!r} (EFO:0002784) must live in ag2_lcl_scores, never ag2_tissue_scores"
                )
        if ALPHAGENOME_TERMS_URL not in self.terms_url:
            raise ValueError(f"AlphaGenome result missing mandatory terms URL: {ALPHAGENOME_TERMS_URL}")
        prov_url = str(self.provenance_attribution.get("license_or_terms_url") or "")
        if ALPHAGENOME_TERMS_URL not in prov_url:
            raise ValueError(
                f"AlphaGenome provenance_attribution missing mandatory terms URL: {ALPHAGENOME_TERMS_URL}"
            )
        return self


def _load_alphagenome_sdk() -> tuple[Optional[Any], Optional[Any]]:
    """Attempt to import official `alphagenome` Python SDK (`v2.dna_client` preferred, plus `genome`)."""
    dna_client_mod = None
    for mod_name in (
        "alphagenome.models.v2.dna_client",
        "alphagenome.models.dna_client",
        "alphagenome.models.v1.dna_client",
    ):
        try:
            dna_client_mod = importlib.import_module(mod_name)
            break
        except ImportError:
            continue
    if dna_client_mod is None:
        try:
            models_mod = importlib.import_module("alphagenome.models")
            dna_client_mod = getattr(models_mod, "dna_client", None)
        except ImportError:
            dna_client_mod = None

    genome_mod = None
    try:
        genome_mod = importlib.import_module("alphagenome.data.genome")
    except ImportError:
        genome_mod = None
    return dna_client_mod, genome_mod


def _load_alphagenome_v2_scorers() -> Optional[Any]:
    """Attempt to import `alphagenome.models.v2.variant_scorers`."""
    try:
        return importlib.import_module("alphagenome.models.v2.variant_scorers")
    except ImportError:
        return None


def _load_alphagenome_atlas_sdk() -> Optional[Any]:
    """Attempt to import official AlphaGenome Atlas gRPC client module (`alphagenome.atlas.atlas`)."""
    try:
        return importlib.import_module("alphagenome.atlas.atlas")
    except ImportError:
        return None


def _create_sdk_client(factory_mod: Any, api_key: str, *, timeout_s: float) -> Any:
    """Invoke `factory_mod.create(api_key, ...)` passing `timeout=` only when supported."""
    create_fn = factory_mod.create
    try:
        sig_params = inspect.signature(create_fn).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "timeout" in sig_params:
        return create_fn(api_key, timeout=timeout_s)
    return create_fn(api_key)


def _clamp_telomere_interval(
    interval: Any,
    *,
    genome_mod: Any,
    chrom: str,
    seq_len: int,
) -> Any:
    """Ensure resized genomic interval has `start >= 0` (telomere safety per AlphaGenome SDK docs)."""
    start_val = getattr(interval, "start", None)
    if isinstance(start_val, (int, float)) and start_val < 0 and hasattr(genome_mod, "Interval"):
        return genome_mod.Interval(chromosome=chrom, start=0, end=int(seq_len))
    return interval


def _clean_str(val: Any) -> str:
    """Convert scalar/pandas cell value to stripped string, treating None/NaN/pd.NA as empty."""
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    if type(val).__name__ in {"NAType", "NaTType"}:
        return ""
    try:
        if val != val:
            return ""
    except TypeError:
        return ""
    text = str(val).strip()
    return "" if text.lower() in {"nan", "none", "<na>", "nat"} else text


def _extract_atlas_scores(
    atlas_scores: Mapping[str, Any],
    *,
    canonical: str,
    explicit_tissue_ontologies: Sequence[str],
    include_lcl_proxy: bool,
    max_auto_tissues: int = 5,
) -> dict[str, Any]:
    """Parse `atlas.AtlasClient.query_variant()` AnnData outputs into structured harness dictionaries."""
    avi_scores: dict[str, Any] = {}
    tissue_scores: dict[str, float] = {}
    lcl_scores: dict[str, float] = {}
    splice_scores: dict[str, float] = {}
    top_tracks: list[dict[str, Any]] = []
    target_genes: list[str] = []
    top_tissue_curie: Optional[str] = None
    top_tissue_abs: float = -1.0

    # 1. AVI_SCORE (calibrated genome-wide Phred, raw, tail quantile, top percentile)
    avi_adata = atlas_scores.get("AVI_SCORE")
    if avi_adata is not None and getattr(avi_adata, "X", None) is not None:
        raw_arr = avi_adata.X
        flat_vals = raw_arr.ravel() if hasattr(raw_arr, "ravel") else list(raw_arr)
        if len(flat_vals) > 0:
            raw_val = _safe_finite_float(flat_vals[0])
            if raw_val is not None:
                avi_scores["avi_raw"] = raw_val
        layers = getattr(avi_adata, "layers", None) or {}
        if "quantiles" in layers and layers["quantiles"] is not None:
            q_arr = layers["quantiles"]
            q_flat = q_arr.ravel() if hasattr(q_arr, "ravel") else list(q_arr)
            if len(q_flat) > 0:
                cdf_q = _safe_finite_float(q_flat[0])
                if cdf_q is not None:
                    tail_q, phred = _cdf_to_tail_and_phred(cdf_q)
                    avi_scores["cdf_quantile"] = cdf_q
                    avi_scores["avi_quantile"] = tail_q
                    avi_scores["avi_phred"] = round(phred, 4)
                    avi_scores["top_percentile"] = round(tail_q * 100.0, 6)

    # 2. AVI_SCORE_FEATURE_IMPORTANCE (18 biological modality SHAP weights)
    fi_adata = atlas_scores.get("AVI_SCORE_FEATURE_IMPORTANCE")
    if fi_adata is not None and getattr(fi_adata, "X", None) is not None:
        fi_arr = fi_adata.X
        fi_flat = fi_arr.ravel() if hasattr(fi_arr, "ravel") else list(fi_arr)
        var_df = getattr(fi_adata, "var", None)
        if var_df is not None and hasattr(var_df, "columns") and "name" in var_df.columns:
            feat_names = [str(x) for x in list(var_df["name"])]
        elif hasattr(fi_adata, "var_names"):
            feat_names = [str(x) for x in list(fi_adata.var_names)]
        else:
            feat_names = []
        if feat_names and len(feat_names) == len(fi_flat):
            fi_map: dict[str, float] = {}
            best_name: Optional[str] = None
            best_val: float = 0.0
            best_abs: float = -1.0
            for fname, fval in zip(feat_names, fi_flat):
                fv = _safe_finite_float(fval)
                if fv is None:
                    continue
                fi_map[fname] = round(fv, 6)
                if abs(fv) > best_abs:
                    best_abs = abs(fv)
                    best_name = _format_avi_feature_name(fname)
                    best_val = round(fv, 6)
            if fi_map:
                avi_scores["feature_importances"] = fi_map
                avi_scores["top_modality"] = best_name
                avi_scores["top_feature_importance"] = best_val

    if avi_scores:
        avi_scores["atlas_url"] = build_alphagenome_atlas_url(canonical)

    # 3. Identify overlapping target genes from splice scorers (typically the exact host gene)
    for splice_key in ("SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"):
        sp_adata = atlas_scores.get(splice_key)
        obs_df = getattr(sp_adata, "obs", None) if sp_adata is not None else None
        if obs_df is not None and hasattr(obs_df, "columns") and "gene_name" in obs_df.columns:
            for gname in list(obs_df["gene_name"]):
                g_str = _clean_str(gname)
                if g_str and g_str not in target_genes:
                    target_genes.append(g_str)

    # 4. Extract observed modality tracks strictly separating tissues vs LCL (EFO:0002784)
    explicit_set = {t.strip().upper() for t in explicit_tissue_ontologies if t.strip()}
    for scorer_name, adata in atlas_scores.items():
        if scorer_name in {"AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE", "AVI_SCORE_MODEL_FEATURES"}:
            continue
        if adata is None or getattr(adata, "X", None) is None:
            continue
        x_mat = adata.X
        if getattr(x_mat, "size", 0) == 0:
            continue

        obs_df = getattr(adata, "obs", None)
        var_df = getattr(adata, "var", None)
        n_obs, n_var = x_mat.shape if hasattr(x_mat, "shape") and len(x_mat.shape) == 2 else (0, 0)
        if n_obs == 0 or n_var == 0:
            continue

        # Select candidate gene rows (prioritize target_genes when present in obs)
        candidate_row_indices: list[int] = list(range(n_obs))
        obs_gene_names: list[str] = [""] * n_obs
        if obs_df is not None and hasattr(obs_df, "columns") and "gene_name" in obs_df.columns:
            obs_gene_names = [_clean_str(g) for g in list(obs_df["gene_name"])]
            if target_genes:
                matched = [i for i, g in enumerate(obs_gene_names) if g in target_genes]
                if matched:
                    candidate_row_indices = matched

        is_splice_scorer = "splice" in scorer_name.lower()
        has_curie_col = var_df is not None and hasattr(var_df, "columns") and "ontology_curie" in var_df.columns
        has_bio_col = var_df is not None and hasattr(var_df, "columns") and "biosample_name" in var_df.columns
        has_name_col = var_df is not None and hasattr(var_df, "columns") and "name" in var_df.columns

        if not has_curie_col:
            # Consensus tracks (e.g. SPLICE_SITES donor/acceptor without per-biosample ontology)
            best_row_i = candidate_row_indices[0]
            best_col_j = 0
            best_abs = -1.0
            best_val: Optional[float] = None
            for i in candidate_row_indices:
                for j in range(n_var):
                    fv = _safe_finite_float(x_mat[i, j])
                    if fv is not None and abs(fv) > best_abs:
                        best_abs = abs(fv)
                        best_val = fv
                        best_row_i = i
                        best_col_j = j
            if best_val is not None:
                tname = (_clean_str(var_df.iloc[best_col_j]["name"]) if has_name_col else "") or scorer_name.lower()
                label = f"consensus:{scorer_name.lower()}"
                if is_splice_scorer:
                    splice_scores[label] = best_val
                else:
                    tissue_scores[label] = best_val
                top_tracks.append(
                    {
                        "source": "atlas",
                        "scorer": scorer_name,
                        "gene_name": obs_gene_names[best_row_i] or None,
                        "ontology_curie": "consensus",
                        "biosample_name": "Consensus",
                        "track_name": tname,
                        "score": best_val,
                    }
                )
            continue

        # Per-biosample tracks: find max-abs score per ontology CURIE across candidate genes & tracks
        best_by_curie: dict[str, tuple[float, int, int, str, str]] = {}
        for j in range(n_var):
            curie = _clean_str(var_df.iloc[j]["ontology_curie"])
            biosample = _clean_str(var_df.iloc[j]["biosample_name"]) if has_bio_col else ""
            tname = (_clean_str(var_df.iloc[j]["name"]) if has_name_col else "") or f"track_{j}"
            if not curie:
                continue
            for i in candidate_row_indices:
                fv = _safe_finite_float(x_mat[i, j])
                if fv is None:
                    continue
                prev = best_by_curie.get(curie)
                if prev is None or abs(fv) > abs(prev[0]):
                    best_by_curie[curie] = (fv, i, j, biosample, tname)

        non_lcl_entries: list[tuple[str, float, int, int, str, str]] = []
        for curie, (fv, row_i, col_j, biosample, tname) in best_by_curie.items():
            label = f"{curie}:{scorer_name.lower()}"
            if _is_lcl_track_key(curie) or _is_lcl_track_key(biosample) or _is_lcl_track_key(label):
                if include_lcl_proxy or curie.upper() in explicit_set:
                    lcl_scores[label] = fv
                    if is_splice_scorer:
                        splice_scores[label] = fv
                    top_tracks.append(
                        {
                            "source": "atlas",
                            "scorer": scorer_name,
                            "gene_name": obs_gene_names[row_i] or None,
                            "ontology_curie": curie,
                            "biosample_name": biosample or "GM12878",
                            "track_name": tname,
                            "score": fv,
                        }
                    )
            else:
                non_lcl_entries.append((curie, fv, row_i, col_j, biosample, tname))

        non_lcl_entries.sort(key=lambda item: abs(item[1]), reverse=True)
        selected_non_lcl = (
            [e for e in non_lcl_entries if e[0].upper() in explicit_set]
            if explicit_set
            else non_lcl_entries[:max_auto_tissues]
        )
        for curie, fv, row_i, _col_j, biosample, tname in selected_non_lcl:
            label = f"{curie}:{scorer_name.lower()}"
            tissue_scores[label] = fv
            if is_splice_scorer:
                splice_scores[label] = fv
            if abs(fv) > top_tissue_abs:
                top_tissue_abs = abs(fv)
                top_tissue_curie = curie
            top_tracks.append(
                {
                    "source": "atlas",
                    "scorer": scorer_name,
                    "gene_name": obs_gene_names[row_i] or None,
                    "ontology_curie": curie,
                    "biosample_name": biosample,
                    "track_name": tname,
                    "score": fv,
                }
            )

    top_tracks.sort(key=lambda r: abs(float(r.get("score") or 0.0)), reverse=True)
    return {
        "avi_scores": avi_scores,
        "ag2_tissue_scores": tissue_scores,
        "ag2_lcl_scores": lcl_scores,
        "splice_scores": splice_scores,
        "target_genes": target_genes,
        "top_tissue_curie": top_tissue_curie,
        "top_tracks": top_tracks[:16],
    }


def _extract_v2_tidy_scores(
    tidy_df: Any,
    *,
    include_lcl_proxy: bool,
    explicit_tissue_ontologies: Sequence[str] = (),
) -> dict[str, Any]:
    """Summarize AlphaGenome v2 `tidy_scores()` DataFrame while strictly banning `imputed_exploratory`."""
    tissue_scores: dict[str, float] = {}
    lcl_scores: dict[str, float] = {}
    splice_scores: dict[str, float] = {}
    top_tracks: list[dict[str, Any]] = []
    target_genes: list[str] = []
    excluded_exploratory_count = 0

    if tidy_df is None or (hasattr(tidy_df, "empty") and tidy_df.empty):
        return {
            "ag2_tissue_scores": tissue_scores,
            "ag2_lcl_scores": lcl_scores,
            "splice_scores": splice_scores,
            "target_genes": target_genes,
            "top_tracks": top_tracks,
            "excluded_exploratory_count": excluded_exploratory_count,
        }

    records: list[dict[str, Any]] = (
        tidy_df.to_dict(orient="records")
        if hasattr(tidy_df, "to_dict")
        else [dict(row) for row in tidy_df if isinstance(row, Mapping)]
    )

    # 1. Hard ban filter: drop every row tagged `imputed_exploratory` BEFORE any aggregation
    clean_rows: list[dict[str, Any]] = []
    for row in records:
        imp_mode = (_clean_str(row.get("imputation_mode")) or "observed").lower()
        tname = _clean_str(row.get("track_name"))
        if "imputed_exploratory" in imp_mode or "imputed_exploratory" in tname.lower():
            excluded_exploratory_count += 1
            continue
        val = _safe_finite_float(row.get("raw_score"))
        if val is None:
            continue
        row_copy = dict(row)
        row_copy["_score"] = val
        row_copy["_imp_mode"] = imp_mode or "observed"
        clean_rows.append(row_copy)

    if not clean_rows:
        return {
            "ag2_tissue_scores": tissue_scores,
            "ag2_lcl_scores": lcl_scores,
            "splice_scores": splice_scores,
            "target_genes": target_genes,
            "top_tracks": top_tracks,
            "excluded_exploratory_count": excluded_exploratory_count,
        }

    # 2. Identify overlapping target genes from SPLICE_* scorers
    for row in clean_rows:
        otype = _clean_str(row.get("output_type")).upper()
        if otype.startswith("SPLICE"):
            gname = _clean_str(row.get("gene_name"))
            if gname and gname not in target_genes:
                target_genes.append(gname)

    # 3. Group by (biosample_curie, output_type), prioritizing target_genes and observed tracks
    explicit_set = {t.strip().upper() for t in explicit_tissue_ontologies if str(t).strip()}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in clean_rows:
        curie = (
            _clean_str(row.get("biosample_curie"))
            or _clean_str(row.get("ontology_curie"))
            or _clean_str(row.get("condition"))
        )
        otype = (_clean_str(row.get("output_type")) or "SCORE").upper()
        if not curie:
            curie = "consensus"
        grouped.setdefault((curie, otype), []).append(row)

    for (curie, otype), rows in sorted(grouped.items()):
        subset = rows
        if target_genes:
            gene_matched = [r for r in subset if _clean_str(r.get("gene_name")) in target_genes]
            if gene_matched:
                subset = gene_matched
        observed_only = [r for r in subset if r["_imp_mode"] == "observed"]
        if observed_only:
            subset = observed_only

        best_row = max(subset, key=lambda r: abs(r["_score"]))
        score_val = float(best_row["_score"])
        biosample = _clean_str(best_row.get("biosample_name"))
        label = f"{curie}:{otype.lower()}"
        is_splice = "splice" in otype.lower()
        is_lcl = _is_lcl_track_key(curie) or _is_lcl_track_key(biosample) or _is_lcl_track_key(label)

        if is_lcl and not (include_lcl_proxy or curie.upper() in explicit_set):
            continue

        if is_splice:
            splice_scores[label] = score_val
        if is_lcl:
            lcl_scores[label] = score_val
        else:
            tissue_scores[label] = score_val

        top_tracks.append(
            {
                "source": "v2_sdk",
                "output_type": otype,
                "gene_name": _clean_str(best_row.get("gene_name")) or None,
                "biosample_curie": curie,
                "biosample_name": biosample or None,
                "track_name": _clean_str(best_row.get("track_name")) or None,
                "imputation_mode": best_row["_imp_mode"],
                "raw_score": score_val,
            }
        )

    top_tracks.sort(key=lambda r: abs(float(r.get("raw_score") or 0.0)), reverse=True)
    return {
        "ag2_tissue_scores": tissue_scores,
        "ag2_lcl_scores": lcl_scores,
        "splice_scores": splice_scores,
        "target_genes": target_genes,
        "top_tracks": top_tracks[:16],
        "excluded_exploratory_count": excluded_exploratory_count,
    }


class AlphaGenomeClient:
    """Safe Google DeepMind AlphaGenome client supporting official v2 SDK and Atlas gRPC API.

    Connects live via the official `alphagenome` Python SDK (`alphagenome.models.v2.dna_client`
    and `alphagenome.atlas.atlas` over gRPC to `gdmscience.googleapis.com:443`), with full
    offline replay & sanitized disk caching support via `BioApiClient`.

    Enforces:
      - GRCh38-only variant validation (rejects GRCh37/hg19)
      - Strict separation between disease/normal tissue scores (`ag2_tissue_scores`) and
        proxy-LCL (`EFO:0002784` / GM12878) scores (`ag2_lcl_scores`)
      - Hard ban on `imputed_exploratory` tracks (requests rejected; upstream exploratory tracks dropped)
      - Mandatory non-commercial attribution (`https://alphagenome.google/terms`) & Atlas deep links
      - Zero API key exposure in logs, cache keys, cache files, or error messages
    """

    def __init__(
        self,
        bio_client: Optional[BioApiClient] = None,
        credential_store: Optional[CredentialStore] = None,
        *,
        atlas_base_url: str = ALPHAGENOME_ATLAS_BASE_URL,
        prefer_sdk: bool = True,
        sdk_timeout_s: float = 30.0,
    ) -> None:
        if bio_client is not None:
            self.bio_client = bio_client
            self.credential_store = credential_store or bio_client.credential_store
        else:
            self.credential_store = credential_store or CredentialStore()
            self.bio_client = BioApiClient(credential_store=self.credential_store)
        self.atlas_base_url = atlas_base_url.rstrip("/")
        self.prefer_sdk = bool(prefer_sdk)
        self.sdk_timeout_s = float(sdk_timeout_s)

    def _get_api_key(self) -> Optional[str]:
        key = self.credential_store.get_key("ALPHAGENOME_API_KEY")
        if key:
            register_runtime_secret(key)
        return key

    def _ensure_grpc_host_allowed(self) -> None:
        validate_bio_api_url(
            f"https://{ALPHAGENOME_GRPC_HOST}",
            allowed_hosts=self.bio_client.allowed_hosts,
        )

    def _sdk_cache_path(
        self,
        *,
        canonical: str,
        ontology_terms: Sequence[str],
        include_lcl_proxy: bool,
        track_types: Sequence[str],
        include_atlas_avi: bool,
        backend_mode: str,
    ) -> Optional[Path]:
        if self.bio_client.cache_dir is None:
            return None
        key_payload = json.dumps(
            {
                "backend_mode": backend_mode,
                "variant": canonical,
                "ontology_terms": sorted({t.strip() for t in ontology_terms if t.strip()}),
                "include_lcl_proxy": bool(include_lcl_proxy),
                "track_types": sorted({t.strip().upper() for t in track_types if t.strip()}),
                "include_atlas_avi": bool(include_atlas_avi),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        return self.bio_client.cache_dir / f"ag_{backend_mode}_{digest}.json"

    def _read_sdk_disk_cache(self, path: Optional[Path]) -> Optional[AlphaGenomeVariantResult]:
        if path is None or not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            res = AlphaGenomeVariantResult.model_validate(raw)
        except (OSError, ValueError, TypeError, ValidationError):
            return None
        updated_meta = dict(res.raw_metadata)
        updated_meta["from_cache"] = True
        return res.model_copy(update={"raw_metadata": redact_obj(updated_meta)})

    def _write_sdk_disk_cache(self, path: Optional[Path], result: AlphaGenomeVariantResult) -> None:
        if path is None:
            return
        safe_payload = redact_obj(result.model_dump(mode="json"))
        atomic_write_json(path, safe_payload)

    def _partition_scores(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Partition raw score maps into strict `ag2_tissue_scores`, `ag2_lcl_scores`, and `splice_scores`."""
        _assert_no_imputed_exploratory(payload, context="alphagenome_response")

        tissue_scores: dict[str, float] = {}
        lcl_scores: dict[str, float] = {}
        splice_scores: dict[str, float] = {}

        def _ingest_map(mapping: Any, *, force_lcl: bool = False, force_splice: bool = False) -> None:
            if not isinstance(mapping, Mapping):
                return
            for k, v in mapping.items():
                key_str = str(k).strip()
                if not key_str:
                    continue
                _assert_no_imputed_exploratory(key_str, context="score_key")
                val = _safe_finite_float(v)
                if val is None:
                    continue
                if force_splice or "splice" in key_str.lower():
                    splice_scores[key_str] = val
                if force_lcl or _is_lcl_track_key(key_str):
                    lcl_key = (
                        key_str
                        if ALPHAGENOME_LCL_ONTOLOGY_ID.lower() in key_str.lower()
                        else f"{ALPHAGENOME_LCL_ONTOLOGY_ID}:{key_str}"
                    )
                    lcl_scores[lcl_key] = val
                elif not force_splice:
                    tissue_scores[key_str] = val

        _ingest_map(payload.get("ag2_tissue_scores"))
        _ingest_map(payload.get("tissue_scores"))
        _ingest_map(payload.get("scores"))
        _ingest_map(payload.get("ag2_lcl_scores"), force_lcl=True)
        _ingest_map(payload.get("lcl_scores"), force_lcl=True)
        _ingest_map(payload.get("splice_scores"), force_splice=True)

        # Also support list-of-track records: [{"ontology_term": ..., "track_type": ..., "score": ...}]
        for track in payload.get("tracks") or []:
            if not isinstance(track, Mapping):
                continue
            _assert_no_imputed_exploratory(track, context="alphagenome_track")
            ont = str(track.get("ontology_term") or track.get("ontology") or track.get("tissue") or "").strip()
            ttype = str(track.get("track_type") or track.get("output_type") or "score").strip()
            val = _safe_finite_float(track.get("score", track.get("value")))
            if val is None:
                continue
            label = f"{ont}:{ttype}" if ont else ttype
            if "splice" in ttype.lower():
                splice_scores[label] = val
            if _is_lcl_track_key(ont) or _is_lcl_track_key(label):
                lcl_scores[label] = val
            else:
                tissue_scores[label] = val

        return tissue_scores, lcl_scores, splice_scores

    def _query_atlas_sdk(
        self,
        chrom: str,
        pos: int,
        ref: str,
        alt: str,
        canonical: str,
        *,
        credential_value: str,
        genome_mod: Any,
        explicit_tissue_ontologies: Sequence[str],
        include_lcl_proxy: bool,
        track_types: Optional[Sequence[str]] = None,
    ) -> Optional[dict[str, Any]]:
        """Query precomputed SNV AVI & observed modality scores via official `alphagenome.atlas.atlas`."""
        atlas_mod = _load_alphagenome_atlas_sdk()
        if atlas_mod is None or not hasattr(atlas_mod, "create") or genome_mod is None:
            return None
        if len(ref) != 1 or len(alt) != 1:
            return {"skipped_reason": "atlas_snv_only_indel"}

        self._ensure_grpc_host_allowed()
        self.bio_client.rate_limiter.acquire(ALPHAGENOME_GRPC_HOST)

        client = _create_sdk_client(atlas_mod, credential_value, timeout_s=self.sdk_timeout_s)
        variant = genome_mod.Variant(
            chromosome=chrom,
            position=pos,
            reference_bases=ref,
            alternate_bases=alt,
        )
        requested_scorers = list(ALPHAGENOME_ATLAS_DEFAULT_SCORERS)
        for tt in track_types or ():
            tt_up = str(tt).strip().upper()
            if tt_up and tt_up not in requested_scorers:
                requested_scorers.append(tt_up)

        filter_ontologies: Optional[list[str]] = None
        if explicit_tissue_ontologies:
            filter_ontologies = list(explicit_tissue_ontologies)
            if include_lcl_proxy and ALPHAGENOME_LCL_ONTOLOGY_ID not in filter_ontologies:
                filter_ontologies.append(ALPHAGENOME_LCL_ONTOLOGY_ID)

        query_kwargs: dict[str, Any] = {"requested_scorers": requested_scorers}
        if filter_ontologies:
            query_kwargs["ontology_terms"] = filter_ontologies

        raw_atlas = client.query_variant(variant, **query_kwargs)
        extracted = _extract_atlas_scores(
            raw_atlas,
            canonical=canonical,
            explicit_tissue_ontologies=explicit_tissue_ontologies,
            include_lcl_proxy=include_lcl_proxy,
        )
        extracted["atlas_module"] = getattr(atlas_mod, "__name__", "alphagenome.atlas.atlas")
        return extracted

    def _score_via_atlas_sdk(
        self,
        chrom: str,
        pos: int,
        ref: str,
        alt: str,
        canonical: str,
        *,
        explicit_tissue_ontologies: Sequence[str],
        include_lcl_proxy: bool,
        track_types: Optional[Sequence[str]] = None,
    ) -> Optional[AlphaGenomeVariantResult]:
        """Run standalone AlphaGenome Atlas gRPC lookup (`backend='atlas_sdk'`)."""
        _, genome_mod = _load_alphagenome_sdk()
        api_key = self._get_api_key()
        if not api_key or genome_mod is None:
            return None
        try:
            extracted = self._query_atlas_sdk(
                chrom,
                pos,
                ref,
                alt,
                canonical,
                credential_value=api_key,
                genome_mod=genome_mod,
                explicit_tissue_ontologies=explicit_tissue_ontologies,
                include_lcl_proxy=include_lcl_proxy,
                track_types=track_types,
            )
        except (ValueError, HostNotAllowedError, PermissionError):
            raise
        except Exception as exc:
            raise BioApiError(
                f"AlphaGenome Atlas SDK lookup failed for {canonical}: {redact_text(str(exc))}"
            ) from None

        if not extracted or extracted.get("skipped_reason"):
            return None

        req_ontologies = list(explicit_tissue_ontologies)
        if include_lcl_proxy and ALPHAGENOME_LCL_ONTOLOGY_ID not in req_ontologies:
            req_ontologies.append(ALPHAGENOME_LCL_ONTOLOGY_ID)

        return AlphaGenomeVariantResult(
            variant_grch38=canonical,
            assembly="GRCh38",
            backend="atlas_sdk",
            ag2_tissue_scores=extracted["ag2_tissue_scores"],
            ag2_lcl_scores=extracted["ag2_lcl_scores"],
            splice_scores=extracted["splice_scores"],
            avi_scores=redact_obj(extracted["avi_scores"]),
            atlas_url=build_alphagenome_atlas_url(canonical),
            provenance_attribution={
                "database_name": "Google DeepMind AlphaGenome Atlas",
                "version_or_snapshot_date": "AlphaGenome-Atlas",
                "license_or_terms_url": ALPHAGENOME_TERMS_URL,
                "disclaimer_text": ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
            },
            raw_metadata=redact_obj(
                {
                    "endpoint": ALPHAGENOME_GRPC_ADDRESS,
                    "atlas_module": extracted.get("atlas_module", "alphagenome.atlas.atlas"),
                    "from_cache": False,
                    "ontology_terms": req_ontologies,
                    "target_genes": extracted.get("target_genes") or [],
                    "top_tracks": extracted.get("top_tracks") or [],
                    "model_version": "AlphaGenome-Atlas",
                }
            ),
        )

    def _resolve_v2_scorers(
        self,
        v2_scorers_mod: Optional[Any],
        track_types: Optional[Sequence[str]],
    ) -> list[Any]:
        if v2_scorers_mod is None or not hasattr(v2_scorers_mod, "RECOMMENDED_VARIANT_SCORERS"):
            return []
        rec_map = v2_scorers_mod.RECOMMENDED_VARIANT_SCORERS
        requested_keys = (
            [str(t).strip().upper() for t in track_types if str(t).strip()]
            if track_types
            else list(ALPHAGENOME_DEFAULT_V2_SCORER_KEYS)
        )
        scorers = [rec_map[k] for k in requested_keys if k in rec_map]
        if not scorers:
            scorers = [rec_map[k] for k in ALPHAGENOME_DEFAULT_V2_SCORER_KEYS if k in rec_map]
        return scorers

    def _score_via_sdk(
        self,
        chrom: str,
        pos: int,
        ref: str,
        alt: str,
        canonical: str,
        *,
        explicit_tissue_ontologies: Sequence[str],
        include_lcl_proxy: bool,
        track_types: Optional[Sequence[str]] = None,
        include_atlas_avi: bool = True,
    ) -> Optional[AlphaGenomeVariantResult]:
        dna_client_mod, genome_mod = _load_alphagenome_sdk()
        if dna_client_mod is None or not hasattr(dna_client_mod, "create"):
            return None
        api_key = self._get_api_key()
        if not api_key:
            return None
        if genome_mod is None or not hasattr(genome_mod, "Variant"):
            return None

        self._ensure_grpc_host_allowed()

        try:
            client = _create_sdk_client(dna_client_mod, api_key, timeout_s=self.sdk_timeout_s)
            if not hasattr(client, "score_variant"):
                return None

            variant = genome_mod.Variant(
                chromosome=chrom,
                position=pos,
                reference_bases=ref,
                alternate_bases=alt,
            )
            seq_len = getattr(dna_client_mod, "SEQUENCE_LENGTH_1MB", 1_048_576)
            interval = _clamp_telomere_interval(
                variant.reference_interval.resize(seq_len),
                genome_mod=genome_mod,
                chrom=chrom,
                seq_len=int(seq_len),
            )

            try:
                sv_params = inspect.signature(client.score_variant).parameters
            except (TypeError, ValueError):
                sv_params = {}
            is_v2_client = "condition" in sv_params

            # 1. Legacy/v1/simple mocked SDK signature: `score_variant(interval=..., variant=...)`
            if not is_v2_client:
                req_ontologies = list(explicit_tissue_ontologies)
                if include_lcl_proxy and ALPHAGENOME_LCL_ONTOLOGY_ID not in req_ontologies:
                    req_ontologies.append(ALPHAGENOME_LCL_ONTOLOGY_ID)
                raw_scores = client.score_variant(interval=interval, variant=variant)
                payload: dict[str, Any] = {"tracks": []}
                if isinstance(raw_scores, Mapping):
                    payload = dict(raw_scores)
                elif isinstance(raw_scores, Sequence):
                    for idx, item in enumerate(raw_scores):
                        if isinstance(item, Mapping):
                            payload["tracks"].append(dict(item))
                        else:
                            ont = str(getattr(item, "ontology_term", "") or f"track_{idx}")
                            ttype = str(getattr(item, "output_type", "score"))
                            val = _safe_finite_float(getattr(item, "score", None))
                            if val is not None:
                                payload["tracks"].append(
                                    {"ontology_term": ont, "track_type": ttype, "score": val}
                                )
                tissue, lcl, splice = self._partition_scores(payload)
                return AlphaGenomeVariantResult(
                    variant_grch38=canonical,
                    assembly="GRCh38",
                    backend="sdk",
                    ag2_tissue_scores=tissue,
                    ag2_lcl_scores=lcl,
                    splice_scores=splice,
                    atlas_url=build_alphagenome_atlas_url(canonical),
                    raw_metadata=redact_obj(
                        {
                            "sdk_module": getattr(dna_client_mod, "__name__", "alphagenome"),
                            "ontology_terms": req_ontologies,
                            "from_cache": False,
                        }
                    ),
                )

            # 2. Official AlphaGenome 2 (`v2.DnaClient`) + optional Atlas AVI enrichment
            atlas_extracted: Optional[dict[str, Any]] = None
            atlas_note: Optional[str] = None
            if include_atlas_avi:
                try:
                    atlas_extracted = self._query_atlas_sdk(
                        chrom,
                        pos,
                        ref,
                        alt,
                        canonical,
                        credential_value=api_key,
                        genome_mod=genome_mod,
                        explicit_tissue_ontologies=explicit_tissue_ontologies,
                        include_lcl_proxy=include_lcl_proxy,
                        track_types=track_types,
                    )
                    if atlas_extracted and atlas_extracted.get("skipped_reason"):
                        atlas_note = str(atlas_extracted["skipped_reason"])
                        atlas_extracted = None
                except Exception as exc:
                    # Non-fatal when v2 live model can still score the variant (e.g. non-SNV or unindexed site)
                    atlas_note = redact_text(str(exc))[:160]
                    atlas_extracted = None

            # Inspect v2 supported_conditions (when available) to avoid unsupported CURIE errors
            supported_set: Optional[set[str]] = None
            observed_rna_set: set[str] = set()
            if hasattr(client, "supported_conditions"):
                try:
                    self.bio_client.rate_limiter.acquire(ALPHAGENOME_GRPC_HOST)
                    conds_df = client.supported_conditions()
                    if conds_df is not None and hasattr(conds_df, "columns") and "condition" in conds_df.columns:
                        supported_set = {
                            c_str
                            for c_str in (_clean_str(c) for c in list(conds_df["condition"]))
                            if c_str
                        }
                        if "rna_seq" in conds_df.columns:
                            for cond_val, rna_mode in zip(list(conds_df["condition"]), list(conds_df["rna_seq"])):
                                cond_clean = _clean_str(cond_val)
                                if cond_clean and _clean_str(rna_mode).lower() == "observed":
                                    observed_rna_set.add(cond_clean)
                except Exception:
                    supported_set = None

            # Determine v2 conditions to score: requested tissue(s) or top Atlas tissue / Brain default + LCL
            candidate_conditions: list[str] = []
            if explicit_tissue_ontologies:
                for t in explicit_tissue_ontologies:
                    if t not in candidate_conditions:
                        candidate_conditions.append(t)
            else:
                atlas_top = (atlas_extracted or {}).get("top_tissue_curie")
                if (
                    atlas_top
                    and not _is_lcl_track_key(atlas_top)
                    and (supported_set is None or atlas_top in supported_set)
                    and (not observed_rna_set or atlas_top in observed_rna_set)
                ):
                    candidate_conditions.append(atlas_top)
                else:
                    candidate_conditions.append(ALPHAGENOME_DEFAULT_TISSUE_CONDITION)

            if include_lcl_proxy and ALPHAGENOME_LCL_ONTOLOGY_ID not in candidate_conditions:
                candidate_conditions.append(ALPHAGENOME_LCL_ONTOLOGY_ID)

            scored_conditions: list[str] = []
            skipped_conditions: list[str] = []
            for cond in candidate_conditions:
                if supported_set is not None and cond not in supported_set:
                    skipped_conditions.append(cond)
                else:
                    scored_conditions.append(cond)
            if not scored_conditions and not explicit_tissue_ontologies and (
                supported_set is None or ALPHAGENOME_DEFAULT_TISSUE_CONDITION in supported_set
            ):
                scored_conditions.append(ALPHAGENOME_DEFAULT_TISSUE_CONDITION)

            v2_scorers_mod = _load_alphagenome_v2_scorers()
            scorers = self._resolve_v2_scorers(v2_scorers_mod, track_types)

            all_raw_adatas: list[Any] = []
            for cond in scored_conditions:
                self.bio_client.rate_limiter.acquire(ALPHAGENOME_GRPC_HOST)
                call_kwargs: dict[str, Any] = {
                    "interval": interval,
                    "variant": variant,
                    "condition": cond,
                }
                if scorers:
                    call_kwargs["variant_scorers"] = scorers
                cond_scores = client.score_variant(**call_kwargs)
                if isinstance(cond_scores, Sequence):
                    all_raw_adatas.extend(cond_scores)
                elif cond_scores is not None:
                    all_raw_adatas.append(cond_scores)

            tidy_df = None
            if all_raw_adatas and v2_scorers_mod is not None and hasattr(v2_scorers_mod, "tidy_scores"):
                tidy_df = v2_scorers_mod.tidy_scores(all_raw_adatas, stringify_objects=True)

            v2_extracted = _extract_v2_tidy_scores(
                tidy_df,
                include_lcl_proxy=include_lcl_proxy,
                explicit_tissue_ontologies=explicit_tissue_ontologies,
            )

            tissue_scores: dict[str, float] = dict(v2_extracted["ag2_tissue_scores"])
            lcl_scores: dict[str, float] = dict(v2_extracted["ag2_lcl_scores"])
            splice_scores: dict[str, float] = dict(v2_extracted["splice_scores"])
            avi_scores: dict[str, Any] = {}
            target_genes: list[str] = list(v2_extracted["target_genes"])
            top_tracks: list[dict[str, Any]] = list(v2_extracted["top_tracks"])

            if atlas_extracted is not None:
                avi_scores = dict(atlas_extracted.get("avi_scores") or {})
                for g in atlas_extracted.get("target_genes") or []:
                    if g not in target_genes:
                        target_genes.append(g)
                # Preserve v2 scores as primary; fill any missing Atlas tissue/LCL/splice keys
                for k, v in (atlas_extracted.get("ag2_tissue_scores") or {}).items():
                    tissue_scores.setdefault(k, v)
                for k, v in (atlas_extracted.get("ag2_lcl_scores") or {}).items():
                    lcl_scores.setdefault(k, v)
                for k, v in (atlas_extracted.get("splice_scores") or {}).items():
                    splice_scores.setdefault(k, v)
                if not top_tracks:
                    top_tracks = list(atlas_extracted.get("top_tracks") or [])

            model_label = "AlphaGenome-v2 + Atlas" if avi_scores else "AlphaGenome-v2"
            safe_meta = redact_obj(
                {
                    "endpoint": ALPHAGENOME_GRPC_ADDRESS,
                    "sdk_module": getattr(dna_client_mod, "__name__", "alphagenome.models.v2.dna_client"),
                    "atlas_enriched": bool(avi_scores),
                    "atlas_note": atlas_note,
                    "from_cache": False,
                    "ontology_terms": scored_conditions,
                    "skipped_unsupported_conditions": skipped_conditions,
                    "target_genes": target_genes,
                    "excluded_exploratory_track_count": v2_extracted["excluded_exploratory_count"],
                    "top_tracks": top_tracks[:16],
                    "model_version": model_label,
                }
            )
            return AlphaGenomeVariantResult(
                variant_grch38=canonical,
                assembly="GRCh38",
                backend="sdk",
                ag2_tissue_scores=tissue_scores,
                ag2_lcl_scores=lcl_scores,
                splice_scores=splice_scores,
                avi_scores=redact_obj(avi_scores),
                atlas_url=build_alphagenome_atlas_url(canonical),
                provenance_attribution={
                    "database_name": "Google DeepMind AlphaGenome",
                    "version_or_snapshot_date": model_label,
                    "license_or_terms_url": ALPHAGENOME_TERMS_URL,
                    "disclaimer_text": ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
                },
                raw_metadata=safe_meta,
            )
        except (ValueError, HostNotAllowedError, PermissionError):
            raise
        except Exception as exc:
            raise BioApiError(
                f"AlphaGenome SDK scoring failed for {canonical}: {redact_text(str(exc))}"
            ) from None

    def score_variant(
        self,
        variant_grch38: str,
        *,
        assembly: str = "GRCh38",
        ontology_terms: Optional[Sequence[str] | str] = None,
        include_lcl_proxy: bool = True,
        track_types: Optional[Sequence[str] | str] = None,
        include_atlas_avi: bool = True,
        use_cache: bool = True,
    ) -> AlphaGenomeVariantResult:
        """Score a GRCh38 variant via official AlphaGenome v2 SDK & Atlas gRPC API (or offline replay)."""
        chrom, pos, ref, alt, canonical = parse_grch38_variant(variant_grch38, assembly=assembly)
        if isinstance(ontology_terms, str):
            ontology_terms = [t.strip() for t in ontology_terms.split(",") if t.strip()]
        if isinstance(track_types, str):
            track_types = [t.strip() for t in track_types.split(",") if t.strip()]
        _assert_no_imputed_exploratory(ontology_terms or [], context="ontology_terms")
        _assert_no_imputed_exploratory(track_types or [], context="track_types")

        explicit_tissue_ontologies: list[str] = []
        for raw_ont in ontology_terms or ():
            ont_clean = str(raw_ont).strip()
            if ont_clean and ont_clean not in explicit_tissue_ontologies:
                explicit_tissue_ontologies.append(ont_clean)

        req_ontologies = list(explicit_tissue_ontologies)
        if include_lcl_proxy and ALPHAGENOME_LCL_ONTOLOGY_ID not in req_ontologies:
            req_ontologies.append(ALPHAGENOME_LCL_ONTOLOGY_ID)

        variant_slug = f"{chrom}-{pos}-{ref}-{alt}"
        atlas_url = f"{self.atlas_base_url}/variants/{variant_slug}"
        atlas_params: dict[str, Any] = {"assembly": "GRCh38"}
        if req_ontologies:
            atlas_params["ontology_terms"] = ",".join(req_ontologies)
        if track_types:
            atlas_params["track_types"] = ",".join(track_types)

        backend_mode = "sdk" if self.prefer_sdk else "atlas_sdk"
        sdk_cache_path = self._sdk_cache_path(
            canonical=canonical,
            ontology_terms=req_ontologies,
            include_lcl_proxy=include_lcl_proxy,
            track_types=list(track_types or ()),
            include_atlas_avi=include_atlas_avi,
            backend_mode=backend_mode,
        )

        # 1. Check sanitized SDK disk cache first when enabled
        if use_cache:
            cached_sdk = self._read_sdk_disk_cache(sdk_cache_path)
            if cached_sdk is not None:
                return cached_sdk

        # 2. Live gRPC SDK paths (skipped strictly when bio_client.offline_only=True / NO_NETWORK=1)
        if not self.bio_client.offline_only:
            if self.prefer_sdk:
                sdk_res = self._score_via_sdk(
                    chrom,
                    pos,
                    ref,
                    alt,
                    canonical,
                    explicit_tissue_ontologies=explicit_tissue_ontologies,
                    include_lcl_proxy=include_lcl_proxy,
                    track_types=track_types,
                    include_atlas_avi=include_atlas_avi,
                )
                if sdk_res is not None:
                    if use_cache:
                        self._write_sdk_disk_cache(sdk_cache_path, sdk_res)
                    return sdk_res

            # Official Atlas gRPC API (`alphagenome.atlas.atlas`) when prefer_sdk=False or (v2 unavailable and Atlas enabled)
            if not self.prefer_sdk or include_atlas_avi:
                atlas_cache_path = self._sdk_cache_path(
                    canonical=canonical,
                    ontology_terms=req_ontologies,
                    include_lcl_proxy=include_lcl_proxy,
                    track_types=list(track_types or ()),
                    include_atlas_avi=include_atlas_avi,
                    backend_mode="atlas_sdk",
                )
                if use_cache and atlas_cache_path != sdk_cache_path:
                    cached_atlas = self._read_sdk_disk_cache(atlas_cache_path)
                    if cached_atlas is not None:
                        return cached_atlas
                atlas_res = self._score_via_atlas_sdk(
                    chrom,
                    pos,
                    ref,
                    alt,
                    canonical,
                    explicit_tissue_ontologies=explicit_tissue_ontologies,
                    include_lcl_proxy=include_lcl_proxy,
                    track_types=track_types,
                )
                if atlas_res is not None:
                    if use_cache:
                        self._write_sdk_disk_cache(atlas_cache_path, atlas_res)
                    return atlas_res

            # Never fall through to the nonexistent public REST URL in live mode; give clear actionable error!
            if self.atlas_base_url == ALPHAGENOME_ATLAS_BASE_URL:
                if not self._get_api_key():
                    raise BioApiError(
                        f"AlphaGenome live scoring requires ALPHAGENOME_API_KEY for {canonical}; "
                        f"register at https://alphagenome.google/api and run 'harness keys set ALPHAGENOME_API_KEY' "
                        f"(non-commercial research terms: {ALPHAGENOME_TERMS_URL})."
                    )
                raise BioApiError(
                    f"AlphaGenome live scoring failed for {canonical}: install the official 'alphagenome>=2.1.0' "
                    f"SDK (gRPC endpoint {ALPHAGENOME_GRPC_ADDRESS}; terms: {ALPHAGENOME_TERMS_URL})."
                )

        # 3. Offline replay fixture / disk cache / explicit custom HTTP Atlas proxy via BioApiClient
        try:
            resp = self.bio_client.get(atlas_url, params=atlas_params, use_cache=use_cache)
            payload = resp.json()
        except (OfflineCacheMissError, HostNotAllowedError, PermissionError):
            raise
        except Exception as exc:
            raise BioApiError(
                f"AlphaGenome Atlas lookup failed for {canonical}: {redact_text(str(exc))}"
            ) from None

        if not isinstance(payload, Mapping):
            raise BioApiError(f"AlphaGenome Atlas returned non-object JSON for {canonical}")

        tissue, lcl, splice = self._partition_scores(payload)
        backend: Literal["sdk", "atlas_sdk", "atlas_http", "offline_replay"] = (
            "offline_replay" if resp.from_cache else "atlas_http"
        )
        safe_meta = redact_obj(
            {
                "endpoint": resp.url,
                "from_cache": resp.from_cache,
                "ontology_terms": req_ontologies,
                "model_version": payload.get("model_version") or "AlphaGenome",
            }
        )
        return AlphaGenomeVariantResult(
            variant_grch38=canonical,
            assembly="GRCh38",
            backend=backend,
            ag2_tissue_scores=tissue,
            ag2_lcl_scores=lcl,
            splice_scores=splice,
            avi_scores=redact_obj(dict(payload.get("avi_scores") or {}))
            if isinstance(payload.get("avi_scores"), Mapping)
            else {},
            atlas_url=build_alphagenome_atlas_url(canonical),
            raw_metadata=safe_meta,
        )


__all__ = [
    "ALPHAGENOME_ATLAS_BASE_URL",
    "ALPHAGENOME_ATLAS_DEFAULT_SCORERS",
    "ALPHAGENOME_ATLAS_WEB_URL",
    "ALPHAGENOME_DEFAULT_TISSUE_CONDITION",
    "ALPHAGENOME_DEFAULT_V2_SCORER_KEYS",
    "ALPHAGENOME_GRPC_ADDRESS",
    "ALPHAGENOME_GRPC_HOST",
    "ALPHAGENOME_LCL_ONTOLOGY_ID",
    "ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER",
    "ALPHAGENOME_TERMS_URL",
    "AlphaGenomeClient",
    "AlphaGenomeVariantResult",
    "OPENALEX_RATE_LIMIT_URL",
    "OPENALEX_WORKS_URL",
    "OpenAlexClient",
    "OpenAlexWork",
    "build_alphagenome_atlas_url",
    "parse_grch38_variant",
    "parse_openalex_work",
    "reconstruct_abstract_from_inverted_index",
]
