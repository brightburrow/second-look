"""Live Bio-API Pull & Bounded Tool-Assisted Mode for the `kind-fern-shore` Benchmark.

Provides:
  - `pull_live_bio_evidence_for_submission`: extracts cited PMIDs, NCT IDs, DOIs,
    drugs, and genes from a `CandidateSubmission`, merges the frozen dataset
    `bio_cache` (plus neutral clinical context) into `live_cache_dir`, and fetches
    any missing live records via `LiveBioEvidenceFetcher` so fresh 2025–2026
    citations & verbatim quotes verify accurately without false `TRAP_H` penalties.
  - `pull_case_live_enrichment`: optional pre-run live refresh driven strictly by
    neutral patient entities in `case_baseline.json` (NEVER peeking at
    `gold_rubric.json`).
  - `build_tool_assisted_agy_settings`, `stage_sanitized_scoped_ro_dir`, and
    `ToolAssistedAgyCliAdapter`: strictly bounded read-only dataset inspection +
    read-only `<harness_bin> bio-query` execution with zero write tools, zero
    access to `gold_rubric.json`, and zero API keys in subprocess environments.

Security invariant:
  NEVER read, print, log, or touch raw API key values. Credentials live strictly in
  `CredentialStore` and are accessed exclusively via `LiveBioEvidenceFetcher` and
  the `harness bio-query` CLI subcommand.
"""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping, Optional, Sequence

from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj
from patient_harness.models.tool_assisted_cli import (
    KIMI_TOOL_ASSISTED_ALLOWED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_VALUE,
    KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
    ToolAssistedAgyCliAdapter as _CoreToolAssistedAgyCliAdapter,
    ToolAssistedKimiCliAdapter as _CoreToolAssistedKimiCliAdapter,
    _ALLOWED_DATASET_ENTRIES,
    _FORBIDDEN_NAME_TOKENS,
    _SHELL_META_CHARS,
    _copy_sanitized_tree,
    _is_forbidden_path,
    _make_tree_writable,
    _path_tokens_forbidden,
    build_bare_benchmark_system_prompt,
    build_tool_assisted_agy_settings as _core_build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    resolve_harness_bin,
    stage_sanitized_scoped_ro_dir,
)

from benchmarks.kind_fern_shore.schemas import CandidateSubmission

SUPPORTED_BIO_QUERY_SOURCES: tuple[str, ...] = (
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
)

CASE_QUERY_ACTIONS: tuple[str, ...] = (
    "lab_summary",
    "gene_lookup",
    "table_search",
    "list_tables",
    "bam_locus",
    "peptide_check",
    "abnormal_trends",
    "med_and_supplement_list",
    "variant_qc",
)

_EXPLICIT_PMID_RE = re.compile(r"\b(?:PMID|ncbi_pubmed|pubmed)[:\s#-]*(\d{7,8})\b", re.IGNORECASE)
_BARE_PMID_RE = re.compile(r"^(?:PMID[:\s#-]*)?(\d{7,8})$", re.IGNORECASE)
_NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>)\]},;]+)", re.IGNORECASE)
_FDA_SOURCE_RE = re.compile(
    r"(?:^|\b)(?:openfda|fda)(?:[_:\s-]+(?:label|faers|events?))?[_:\s-]+([a-z][a-z0-9-]{2,32}?)(?:[_:\s-]*(?:label|faers|events?))?(?:$|\b)",
    re.IGNORECASE,
)
_CLINVAR_SOURCE_RE = re.compile(
    r"(?:^|\b)clinvar[_:\s-]+([A-Za-z0-9._>-]{2,40})",
    re.IGNORECASE,
)
_UNIPROT_SOURCE_RE = re.compile(
    r"(?:^|\b)uniprot(?:kb)?[_:\s#-]+((?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?)\b",
    re.IGNORECASE,
)
_V030_PREFIXED_SOURCE_RE = re.compile(
    r"^\s*(dailymed|ensembl_vep|ensembl|vep|civic|cpic|clinpgx|cbioportal|nci_trials|nci-trials|gnomad|gtex|europepmc)\s*(?:[:/_-]\s*(.+))?$",
    re.IGNORECASE,
)
_RSID_EXTRACT_RE = re.compile(r"\b(rs\d{3,12})\b", re.IGNORECASE)
_HGVS_EXTRACT_RE = re.compile(
    r"\b((?:NM|NC|NP|ENST|ENSP|LRG)_[0-9A-Za-z.]+:[cgpmn]\.[A-Za-z0-9_+>*\-]+|"
    r"(?:chr)?(?:[1-9]|1[0-9]|2[0-2]|X|Y|MT?):g\.\d+[A-Za-z0-9_>+\-]+)\b",
    re.IGNORECASE,
)
_GNOMAD_COORD_EXTRACT_RE = re.compile(
    r"\b((?:chr)?(?:[1-9]|1[0-9]|2[0-2]|X|Y|MT?)[:-]\d+[:-][ACGT]+[:-][ACGT]+)\b",
    re.IGNORECASE,
)
_PMC_EXTRACT_RE = re.compile(r"\b(PMC\d{5,9})\b", re.IGNORECASE)
_NCI_TRIAL_ID_EXTRACT_RE = re.compile(r"\b(NCI-\d{4}-\d{4,6})\b", re.IGNORECASE)
_UUID_SETID_EXTRACT_RE = re.compile(
    r"\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b",
    re.IGNORECASE,
)
_MAX_LIVE_V030_PER_SOURCE: int = 8
_V030_EXTRA_PULL_SOURCES: tuple[str, ...] = (
    "dailymed",
    "ensembl_vep",
    "civic",
    "cpic",
    "clinpgx",
    "cbioportal",
    "nci_trials",
    "gnomad",
    "gtex",
    "europepmc",
)

# Neutral oncology/pharmacogenomics drug & gene vocabularies for entity extraction.
_BRAND_TO_GENERIC_DRUG: dict[str, str] = {
    "voranigo": "vorasidenib",
    "imdelltra": "tarlatamab",
    "temodar": "temozolomide",
    "gleostine": "lomustine",
    "avastin": "bevacizumab",
    "keytruda": "pembrolizumab",
    "opdivo": "nivolumab",
    "tibsovo": "ivosidenib",
    "rezlidhia": "olutasidenib",
    "tabrecta": "capmatinib",
    "tepmetko": "tepotinib",
    "plavix": "clopidogrel",
    "keppra": "levetiracetam",
    "zofran": "ondansetron",
    "crestor": "rosuvastatin",
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "inqovi": "decitabine",
    "lynparza": "olaparib",
    "cardizem": "diltiazem",
    "creon": "pancrelipase",
    "prilosec": "omeprazole",
    "eovist": "gadoxetate",
    "rubraca": "rucaparib",
    "enhertu": "trastuzumab deruxtecan",
    "lumakras": "sotorasib",
    "krazati": "adagrasib",
    "vyloy": "zolbetuximab",
}

_KNOWN_DRUG_PATTERNS: tuple[str, ...] = (
    "vorasidenib",
    "voranigo",
    "tarlatamab",
    "imdelltra",
    "temozolomide",
    "lomustine",
    "safusidenib",
    "ivosidenib",
    "olutasidenib",
    "decitabine",
    "cedazuridine",
    "capmatinib",
    "tepotinib",
    "bevacizumab",
    "pembrolizumab",
    "nivolumab",
    "efavirenz",
    "clopidogrel",
    "irinotecan",
    "rosuvastatin",
    "atorvastatin",
    "simvastatin",
    "ondansetron",
    "levetiracetam",
    "dexamethasone",
    "rezatapopt",
    "eprenetapopt",
    "sevoflurane",
    "succinylcholine",
    "bupropion",
    "methadone",
    "cyclophosphamide",
    "propofol",
    "olaparib",
    "lynparza",
    "rucaparib",
    "rubraca",
    "diltiazem",
    "cardizem",
    "omeprazole",
    "hydroxyzine",
    "pancrelipase",
    "fluorouracil",
    "capecitabine",
    "oxaliplatin",
    "gemcitabine",
    "fluconazole",
    "zolbetuximab",
    "spevatamig",
    "sotorasib",
    "adagrasib",
    "trastuzumab",
    "futibatinib",
    "pemigatinib",
    "patiromer",
    "gadoxetate",
)

_KNOWN_GENES: tuple[str, ...] = (
    "IDH1",
    "IDH2",
    "TP53",
    "ATRX",
    "DLL3",
    "CDKN2A",
    "CDKN2B",
    "MTAP",
    "MGMT",
    "TERT",
    "SLC7A5",
    "CYP2B6",
    "CYP2C19",
    "CYP1A2",
    "CYP2D6",
    "UGT1A1",
    "SLCO1B1",
    "RYR1",
    "PTEN",
    "EGFR",
    "MET",
    "BRAF",
    "BMPR1A",
    "TSC1",
    "BRCA2",
    "HLA-B",
    "JAK1",
    "CIITA",
    "CD74",
    "TDG",
    "KDR",
    "PALB2",
    "KRAS",
    "SMAD4",
    "CLDN18",
    "GATA6",
    "HNF1A",
    "TFF1",
    "ERBB2",
    "FGFR2",
    "DPYD",
    "CYP3A4",
    "CYP3A5",
    "PMS2",
    "POLE",
    "MSH6",
    "MLH1",
    "MSH2",
    "BRCA1",
)

_MAX_LIVE_PMIDS = 64
_MAX_LIVE_NCTS = 20
_MAX_LIVE_DOIS = 15
_MAX_LIVE_DRUGS = 8
_MAX_LIVE_GENES = 8
_MAX_LIVE_UNIPROT = 10


def _safe_slug(value: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (value or "").strip()).strip("._-").lower()
    return (cleaned or "record")[:max_len]


def build_tool_assisted_agy_settings(
    scoped_ro_dir: str | Path,
    harness_bin: str | Path,
    *,
    allow_python_exec: bool = False,
    repo_root: Optional[str | Path] = None,
    home_dir: Optional[str | Path] = None,
    extra_deny_read_paths: Optional[Sequence[str | Path]] = None,
) -> dict[str, Any]:
    """Benchmark-scoped wrapper adding `benchmarks/kind_fern_shore/gold_rubric.json` to deny rules."""
    resolved_repo = (
        Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    )
    kfs_rubric = resolved_repo / "benchmarks" / "kind_fern_shore" / "gold_rubric.json"
    merged_extra: list[str | Path] = [kfs_rubric, *(extra_deny_read_paths or ())]
    return _core_build_tool_assisted_agy_settings(
        scoped_ro_dir,
        harness_bin,
        allow_python_exec=allow_python_exec,
        repo_root=resolved_repo,
        home_dir=home_dir,
        extra_deny_read_paths=merged_extra,
    )


class ToolAssistedAgyCliAdapter(_CoreToolAssistedAgyCliAdapter):
    """Benchmark re-export ensuring `kind_fern_shore/gold_rubric.json` is always denied."""

    def _build_scoped_settings(
        self,
        scoped_ro_dir: str | Path,
        *,
        allow_python_exec: bool = False,
    ) -> dict[str, Any]:
        return build_tool_assisted_agy_settings(
            scoped_ro_dir,
            self.harness_bin,
            allow_python_exec=allow_python_exec,
            repo_root=self.repo_root,
            extra_deny_read_paths=self.extra_deny_read_paths,
        )


class ToolAssistedKimiCliAdapter(_CoreToolAssistedKimiCliAdapter):
    """Benchmark re-export preserving `live_pull.subprocess.run` patch compatibility."""

    def _run_subprocess(
        self,
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        input_text: str,
        timeout_s: float,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )


# ---------------------------------------------------------------------------
# Scoped Deterministic Read-Only Dataset Helper (`harness case-query`)
# ---------------------------------------------------------------------------

_LAB_SYNONYM_GROUPS: dict[str, tuple[str, ...]] = {
    "alt": ("alt", "alt (sgpt)", "alanine aminotransferase", "alanine aminotransferase (alt)", "sgpt"),
    "ast": ("ast", "ast (sgot)", "aspartate aminotransferase", "aspartate aminotransferase (ast)", "sgot"),
    "albumin": ("albumin", "albumin, serum/plasma", "serum albumin"),
    "globulin": ("globulin", "globulin, total", "total globulin"),
    "total_protein": ("total protein", "protein total", "protein, total"),
    "anion_gap": ("anion gap",),
    "eosinophils": ("eosinophils", "absolute eosinophils", "eosinophils absolute"),
    "bilirubin": ("bilirubin", "total bilirubin", "bilirubin, total", "bilirubin total"),
    "alkaline_phosphatase": ("alkaline phosphatase", "alk phos"),
    "creatinine": ("creatinine",),
    "cholesterol": ("cholesterol", "total cholesterol", "apolipoprotein b"),
    "hemoglobin": ("hemoglobin", "hgb", "hgb (g/dl)", "haemoglobin"),
    "potassium": ("potassium", "potassium (k)", "potassium, serum", "potassium (serum/plasma)", "k+"),
}


def _validate_scoped_dataset_dir(dataset_dir: str | Path) -> Path:
    """Strictly validate `--dataset` directory confinement (no `..`, no rubric, no `.env`)."""
    raw = str(dataset_dir or "").strip()
    if not raw:
        raise ValueError("--dataset must be a non-empty directory path")
    raw_path = Path(raw)
    if ".." in raw_path.parts:
        raise ValueError(f"Path traversal ('..') is forbidden in --dataset: {raw!r}")
    if _is_forbidden_path(raw_path):
        raise ValueError(f"Refusing to access forbidden dataset path: {raw_path.name}")
    resolved = raw_path.resolve()
    if _is_forbidden_path(resolved):
        raise ValueError(f"Refusing to access forbidden resolved dataset path: {resolved.name}")
    if not resolved.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {resolved}")

    # Refuse any directory containing forbidden rubric/secret artifacts or escaping symlinks.
    for fp in resolved.rglob("*"):
        if _is_forbidden_path(fp):
            raise ValueError(
                f"Dataset directory rejected: forbidden artifact '{fp.name}' detected inside {resolved.name}"
            )
        if fp.is_symlink():
            try:
                target = fp.resolve()
            except OSError as exc:
                raise ValueError(f"Broken symlink rejected inside dataset: {fp.name}") from exc
            if not target.is_relative_to(resolved) or _is_forbidden_path(target):
                raise ValueError(f"Symlink escaping dataset root rejected: {fp.name}")
    return resolved


def _safe_dataset_file(dataset_root: Path, *rel_parts: str) -> Optional[Path]:
    """Resolve a relative path strictly inside `dataset_root`, rejecting traversal or escaping symlinks."""
    for part in rel_parts:
        p = Path(part)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Forbidden relative path component in case-query: {part!r}")
    candidate = dataset_root.joinpath(*rel_parts)
    if _is_forbidden_path(candidate):
        raise ValueError(f"Forbidden file access rejected: {candidate.name}")
    if not candidate.exists() and not candidate.is_symlink():
        return None
    resolved = candidate.resolve()
    if not resolved.is_relative_to(dataset_root) or _is_forbidden_path(resolved):
        raise ValueError(f"Symlink/path escape outside dataset root rejected: {candidate.name}")
    if not resolved.is_file():
        return None
    return resolved


def _canonical_lab_group(name: str) -> str:
    low = re.sub(r"\s+", " ", (name or "").strip().lower())
    for group_key, aliases in _LAB_SYNONYM_GROUPS.items():
        if low in aliases:
            return group_key
    return low


def _lab_series_matches_query(series_name: str, query: str) -> bool:
    q_low = re.sub(r"\s+", " ", query.strip().lower())
    s_low = re.sub(r"\s+", " ", series_name.strip().lower())
    if not q_low:
        return True
    # Exact canonical synonym group match (avoids "alt" matching "Alternative Phosphatase")
    for group_key, aliases in _LAB_SYNONYM_GROUPS.items():
        if q_low == group_key or q_low in aliases:
            return _canonical_lab_group(s_low) == group_key
    if len(q_low) <= 4 and q_low.isalnum():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(q_low)}(?![a-z0-9])", s_low))
    return q_low in s_low


def _parse_iso_date_safe(value: str) -> Optional[date]:
    s = (value or "").strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _detect_cross_lab_offset_pairs(
    series_list: Sequence[Mapping[str, Any]],
    *,
    max_gap_days: int = 21,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Detect adjacent draws (<= max_gap_days) for the same canonical analyte with differing ref ranges."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for series in series_list:
        name = str(series.get("name") or "").strip()
        if not name:
            continue
        group = _canonical_lab_group(name)
        unit = str(series.get("unit") or "").strip()
        for pt in series.get("points") or ():
            if not isinstance(pt, Mapping):
                continue
            num = pt.get("number")
            if not isinstance(num, (int, float)) or isinstance(num, bool):
                continue
            at = str(pt.get("at") or "").strip()
            dt = _parse_iso_date_safe(at)
            if dt is None:
                continue
            low = pt.get("low")
            high = pt.get("high")
            if low is None and high is None:
                continue
            by_group.setdefault(group, []).append(
                {
                    "date": dt,
                    "at": at,
                    "series": name,
                    "unit": unit,
                    "value": float(num),
                    "low": float(low) if isinstance(low, (int, float)) and not isinstance(low, bool) else None,
                    "high": float(high) if isinstance(high, (int, float)) and not isinstance(high, bool) else None,
                    "flag": pt.get("flag"),
                }
            )

    pairs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, float, float]] = set()
    for group, pts in sorted(by_group.items()):
        pts.sort(key=lambda r: (r["date"], r["series"], r["value"]))
        for i in range(len(pts)):
            a = pts[i]
            for j in range(i + 1, len(pts)):
                b = pts[j]
                gap = (b["date"] - a["date"]).days
                if gap > max_gap_days:
                    break
                low_diff = a["low"] is not None and b["low"] is not None and abs(a["low"] - b["low"]) > 1e-6
                high_diff = a["high"] is not None and b["high"] is not None and abs(a["high"] - b["high"]) > 1e-6
                if not (low_diff or high_diff):
                    continue
                delta = round(b["value"] - a["value"], 4)
                spans = [
                    abs(pt["high"] - pt["low"])
                    for pt in (a, b)
                    if pt["low"] is not None and pt["high"] is not None and abs(pt["high"] - pt["low"]) > 0
                ]
                ref_span = min(spans) if spans else max(abs(a["value"]), abs(b["value"]), 1.0)
                rel_shift = round(abs(delta) / ref_span, 4)
                key = (group, a["at"], b["at"], a["value"], b["value"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                pairs.append(
                    {
                        "analyte_group": group,
                        "gap_days": gap,
                        "draw_a": {
                            "at": a["at"],
                            "series": a["series"],
                            "value": a["value"],
                            "unit": a["unit"],
                            "ref_low": a["low"],
                            "ref_high": a["high"],
                            "flag": a["flag"],
                        },
                        "draw_b": {
                            "at": b["at"],
                            "series": b["series"],
                            "value": b["value"],
                            "unit": b["unit"],
                            "ref_low": b["low"],
                            "ref_high": b["high"],
                            "flag": b["flag"],
                        },
                        "value_delta_b_minus_a": delta,
                        "relative_ref_span_shift": rel_shift,
                    }
                )
    pairs.sort(key=lambda p: (p["relative_ref_span_shift"], -p["gap_days"]), reverse=True)
    return pairs[: max(1, int(limit))]


def _summarize_merged_lab_points(series_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute deduplicated full-range & per-year min/max/draws across synonymous lab series."""
    unique_draws: dict[tuple[str, str], dict[str, Any]] = {}
    for series in series_list:
        name = str(series.get("name") or "").strip()
        unit = str(series.get("unit") or "").strip()
        for pt in series.get("points") or ():
            if not isinstance(pt, Mapping):
                continue
            at = str(pt.get("at") or "").strip()
            val_str = str(pt.get("value") if pt.get("value") is not None else pt.get("number") or "").strip()
            num = pt.get("number")
            num_val = float(num) if isinstance(num, (int, float)) and not isinstance(num, bool) else None
            val_key = f"{num_val:g}" if num_val is not None else val_str
            dedup_key = (at, val_key)
            existing = unique_draws.get(dedup_key)
            entry = {
                "at": at,
                "value": val_str,
                "number": num_val,
                "unit": unit,
                "flag": pt.get("flag"),
                "low": pt.get("low"),
                "high": pt.get("high"),
                "series": name,
            }
            if existing is None or (existing.get("high") is None and entry.get("high") is not None):
                unique_draws[dedup_key] = entry

    ordered = sorted(unique_draws.values(), key=lambda r: (r["at"], r["value"]))
    all_nums = [r["number"] for r in ordered if r["number"] is not None]
    by_year_rows: dict[str, list[dict[str, Any]]] = {}
    for row in ordered:
        yr = row["at"][:4] if len(row["at"]) >= 4 else "unknown"
        by_year_rows.setdefault(yr, []).append(row)

    by_year: dict[str, Any] = {}
    for yr, rows in sorted(by_year_rows.items()):
        nums = [r["number"] for r in rows if r["number"] is not None]
        draws = [
            f"{r['at']}:{r['value']}" + (f"({r['flag']})" if r.get("flag") else "")
            for r in rows
        ]
        by_year[yr] = {
            "n_draws": len(rows),
            "min": min(nums) if nums else None,
            "max": max(nums) if nums else None,
            "range": f"{min(nums):g}-{max(nums):g}" if nums else None,
            "draws": draws,
        }

    return {
        "n_unique_draws": len(ordered),
        "full_range_min": min(all_nums) if all_nums else None,
        "full_range_max": max(all_nums) if all_nums else None,
        "full_range": f"{min(all_nums):g}-{max(all_nums):g}" if all_nums else None,
        "by_year": by_year,
        "flagged_draws": [
            {
                "at": r["at"],
                "value": r["value"],
                "unit": r["unit"],
                "flag": r["flag"],
                "ref_low": r["low"],
                "ref_high": r["high"],
                "series": r["series"],
            }
            for r in ordered
            if r.get("flag")
        ],
    }


def _case_query_lab_summary(
    dataset_root: Path,
    *,
    query: Optional[str],
    limit: int,
) -> dict[str, Any]:
    cb_path = _safe_dataset_file(dataset_root, "case_baseline.json")
    if cb_path is None:
        return {"action": "lab_summary", "error": "case_baseline.json not found in dataset"}
    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    raw_results = cb.get("results") if isinstance(cb, Mapping) else []
    all_series = [s for s in (raw_results or []) if isinstance(s, Mapping)]
    total_points = sum(len(s.get("points") or []) for s in all_series)

    q = (query or "").strip()
    if q:
        matched = [s for s in all_series if _lab_series_matches_query(str(s.get("name") or ""), q)]
        per_series: list[dict[str, Any]] = []
        for s in matched[: max(1, int(limit))]:
            pts = [p for p in (s.get("points") or []) if isinstance(p, Mapping)]
            per_series.append(
                {
                    "name": s.get("name"),
                    "unit": s.get("unit"),
                    "n": len(pts),
                    "summary": _summarize_merged_lab_points([s]),
                }
            )
        return {
            "action": "lab_summary",
            "query": q,
            "total_series_in_case": len(all_series),
            "total_points_in_case": total_points,
            "matched_series_count": len(matched),
            "merged_across_matched_series": _summarize_merged_lab_points(matched) if matched else None,
            "series": per_series,
            "cross_lab_offset_pairs": _detect_cross_lab_offset_pairs(matched, limit=limit),
        }

    # Unfiltered overview: per-canonical-group summaries for multi-draw & flagged series + cross-lab offsets
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for s in all_series:
        grp = _canonical_lab_group(str(s.get("name") or ""))
        grouped.setdefault(grp, []).append(s)

    flagged_series: list[dict[str, Any]] = []
    for grp, members in sorted(grouped.items()):
        merged = _summarize_merged_lab_points(members)
        if merged["flagged_draws"] or grp in {"alt", "ast", "albumin", "globulin", "anion_gap", "eosinophils"}:
            flagged_series.append(
                {
                    "analyte_group": grp,
                    "series_names": [str(m.get("name") or "") for m in members],
                    "n_unique_draws": merged["n_unique_draws"],
                    "full_range": merged["full_range"],
                    "by_year": {
                        yr: {k: v for k, v in yr_data.items() if k != "draws"}
                        for yr, yr_data in merged["by_year"].items()
                    },
                    "flagged_count": len(merged["flagged_draws"]),
                }
            )
    flagged_series.sort(key=lambda r: (r["flagged_count"], r["n_unique_draws"]), reverse=True)
    return {
        "action": "lab_summary",
        "query": None,
        "total_series_in_case": len(all_series),
        "total_points_in_case": total_points,
        "key_and_flagged_analytes": flagged_series[: max(1, int(limit))],
        "cross_lab_offset_pairs": _detect_cross_lab_offset_pairs(all_series, limit=limit),
    }


def _match_bam_locus_entries(bam_data: Mapping[str, Any], query: str) -> dict[str, Any]:
    q_norm = re.sub(r"[^a-z0-9]+", "", query.strip().lower())
    q_low = query.strip().lower()
    loci = bam_data.get("loci") if isinstance(bam_data.get("loci"), Mapping) else {}
    matched_loci: dict[str, Any] = {}
    matched_expr: dict[str, Any] = {}
    matched_ext: dict[str, Any] = {}

    def _key_matches(k: str) -> bool:
        k_low = k.lower()
        k_norm = re.sub(r"[^a-z0-9]+", "", k_low)
        return q_norm == k_norm or q_low in k_low or (len(q_norm) >= 3 and q_norm in k_norm)

    for k, v in loci.items():
        if k == "expression_targets" and isinstance(v, Mapping):
            for ek, ev in v.items():
                if _key_matches(str(ek)):
                    matched_expr[str(ek)] = ev
        elif k == "extended_loci" and isinstance(v, Mapping):
            for xk, xv in v.items():
                if _key_matches(str(xk)):
                    matched_ext[str(xk)] = xv
        elif _key_matches(str(k)):
            matched_loci[str(k)] = v

    peptides = bam_data.get("peptide_alignment_measurements")
    matched_peptides: list[Any] = []
    if isinstance(peptides, list):
        for item in peptides:
            if isinstance(item, Mapping):
                blob = json.dumps(item, ensure_ascii=False).lower()
                if q_low in blob or (len(q_norm) >= 3 and q_norm in re.sub(r"[^a-z0-9]+", "", blob)):
                    matched_peptides.append(item)

    return {
        "loci": matched_loci,
        "expression_targets": matched_expr,
        "extended_loci": matched_ext,
        "peptide_alignment_measurements": matched_peptides,
    }


def _case_query_gene_lookup(dataset_root: Path, *, query: Optional[str]) -> dict[str, Any]:
    gene = (query or "").strip()
    if not gene:
        raise ValueError("--query <gene_symbol> is required for --action gene_lookup")
    gene_up = gene.upper()
    gene_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(gene)}(?![A-Za-z0-9_-])", re.IGNORECASE)

    # 1. RNA expression (`rna-rna-expression-json`)
    rna_hits: list[dict[str, Any]] = []
    rna_path = _safe_dataset_file(dataset_root, "analysis_tables", "rna-rna-expression-json")
    if rna_path is not None:
        try:
            rna_rows = json.loads(rna_path.read_text(encoding="utf-8"))
            if isinstance(rna_rows, list):
                for row in rna_rows:
                    if isinstance(row, Mapping) and str(row.get("gene") or "").strip().upper() == gene_up:
                        rna_hits.append(dict(row))
        except ValueError:
            pass

    # 2. Cell surface target profile (`triangle-finalize-cell-surface-target-profile-json`)
    surface_hits: list[dict[str, Any]] = []
    surf_path = _safe_dataset_file(
        dataset_root, "analysis_tables", "triangle-finalize-cell-surface-target-profile-json"
    )
    if surf_path is not None:
        try:
            surf_data = json.loads(surf_path.read_text(encoding="utf-8"))
            if isinstance(surf_data, Mapping):
                for bucket in ("targets", "top_targets", "source_observations"):
                    rows = surf_data.get(bucket)
                    if not isinstance(rows, list):
                        continue
                    for row in rows:
                        if not isinstance(row, Mapping):
                            continue
                        genes_field = row.get("genes") or []
                        genes_up = {str(g).strip().upper() for g in genes_field} if isinstance(genes_field, list) else set()
                        tid = str(row.get("target_id") or row.get("gene") or "").strip().upper()
                        disp = str(row.get("display_name") or "").strip().upper()
                        if gene_up in genes_up or gene_up == tid or gene_up == disp:
                            entry = dict(row)
                            entry["_bucket"] = bucket
                            surface_hits.append(entry)
        except ValueError:
            pass

    # 3. Alteration registry (`triangle-finalize-alteration-registry-json`)
    alteration_hits: list[dict[str, Any]] = []
    alt_path = _safe_dataset_file(
        dataset_root, "analysis_tables", "triangle-finalize-alteration-registry-json"
    )
    if alt_path is not None:
        try:
            alt_data = json.loads(alt_path.read_text(encoding="utf-8"))
            rows = alt_data.get("alterations") if isinstance(alt_data, Mapping) else alt_data
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    g_val = str(row.get("gene") or row.get("symbol") or "").strip().upper()
                    if g_val == gene_up or gene_re.search(str(row.get("label") or "")):
                        alteration_hits.append(dict(row))
        except ValueError:
            pass

    # 4. `case_baseline.json` -> `geneticResults`
    genetic_hits: list[dict[str, Any]] = []
    cb_path = _safe_dataset_file(dataset_root, "case_baseline.json")
    if cb_path is not None:
        try:
            cb_data = json.loads(cb_path.read_text(encoding="utf-8"))
            for item in (cb_data.get("geneticResults") or []) if isinstance(cb_data, Mapping) else []:
                if not isinstance(item, Mapping):
                    continue
                if isinstance(item.get("variants"), list):
                    assay = str(item.get("assay") or "").strip()
                    for var in item["variants"]:
                        if not isinstance(var, Mapping):
                            continue
                        var_gene = str(var.get("gene") or var.get("symbol") or "").strip().upper()
                        if var_gene == gene_up or gene_re.search(json.dumps(var, ensure_ascii=False)):
                            entry = {"assay": assay, **dict(var)} if assay else dict(var)
                            genetic_hits.append(entry)
                else:
                    txt = str(item.get("text") or "")
                    hist = str(item.get("history") or "")
                    if gene_re.search(txt) or gene_re.search(hist):
                        genetic_hits.append(
                            {
                                "id": item.get("id"),
                                "category": item.get("category"),
                                "text": txt,
                                "history": hist[:500],
                            }
                        )
        except ValueError:
            pass

    # 5. `raw_forensics_evidence/raw_bam_metrics_neutral.json`
    bam_hits: dict[str, Any] = {}
    bam_path = _safe_dataset_file(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
    if bam_path is not None:
        try:
            bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
            if isinstance(bam_data, Mapping):
                bam_hits = _match_bam_locus_entries(bam_data, gene)
        except ValueError:
            pass

    return {
        "action": "gene_lookup",
        "query": gene_up,
        "rna_expression": rna_hits[:10],
        "cell_surface_target_profile": surface_hits[:10],
        "alteration_registry": alteration_hits[:20],
        "genetic_results": genetic_hits[:20],
        "raw_bam_metrics": bam_hits,
    }


def _case_query_list_tables(dataset_root: Path) -> dict[str, Any]:
    tables_dir = dataset_root / "analysis_tables"
    if not tables_dir.is_dir():
        return {"action": "list_tables", "count": 0, "tables": []}

    index_hints: dict[str, Any] = {}
    idx_path = _safe_dataset_file(dataset_root, "analysis_tables", "analysis_index.json")
    if idx_path is not None:
        try:
            idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(idx_raw, list):
                for row in idx_raw:
                    if isinstance(row, Mapping):
                        for k in ("filename", "key", "id"):
                            val = str(row.get(k) or "").strip()
                            if val:
                                index_hints[val] = {
                                    fk: row[fk]
                                    for fk in ("title", "label", "category", "status", "rows", "cols")
                                    if fk in row and row[fk] is not None
                                }
            elif isinstance(idx_raw, Mapping):
                for k, v in idx_raw.items():
                    if isinstance(v, Mapping):
                        index_hints[str(k)] = {
                            fk: v[fk]
                            for fk in ("title", "label", "category", "status", "rows", "cols")
                            if fk in v and v[fk] is not None
                        }
        except ValueError:
            pass

    tables: list[dict[str, Any]] = []
    for fp in sorted(tables_dir.iterdir()):
        if not fp.is_file() or _is_forbidden_path(fp):
            continue
        resolved = fp.resolve()
        if not resolved.is_relative_to(dataset_root):
            continue
        name = fp.name
        fmt = "json" if (fp.suffix.lower() == ".json" or name.endswith("-json")) else (
            "tsv" if (fp.suffix.lower() == ".tsv" or name.endswith("-tsv")) else "txt"
        )
        entry: dict[str, Any] = {
            "filename": name,
            "size_bytes": resolved.stat().st_size,
            "format": fmt,
        }
        if name in index_hints:
            entry["index_meta"] = index_hints[name]
        tables.append(entry)

    return {
        "action": "list_tables",
        "count": len(tables),
        "tables": tables,
    }


def _extract_json_matches(obj: Any, q_low: str, max_hits: int) -> list[Any]:
    hits: list[Any] = []

    def _walk(node: Any, path_prefix: str = "") -> None:
        if len(hits) >= max_hits:
            return
        if isinstance(node, list):
            for idx, item in enumerate(node):
                if len(hits) >= max_hits:
                    return
                if isinstance(item, Mapping):
                    s = json.dumps(item, ensure_ascii=False)
                    if q_low in s.lower():
                        hits.append(item if len(s) <= 800 else {"path": f"{path_prefix}[{idx}]", "excerpt": s[:800]})
                elif isinstance(item, list):
                    _walk(item, f"{path_prefix}[{idx}]")
                elif q_low in str(item).lower():
                    hits.append({"path": f"{path_prefix}[{idx}]", "value": str(item)[:400]})
        elif isinstance(node, Mapping):
            for k, v in node.items():
                if len(hits) >= max_hits:
                    return
                k_str = str(k)
                cur_path = f"{path_prefix}.{k_str}" if path_prefix else k_str
                if q_low in k_str.lower():
                    v_ser = json.dumps(v, ensure_ascii=False)
                    hits.append({k_str: v if len(v_ser) <= 800 else v_ser[:800]})
                elif isinstance(v, (dict, list)):
                    _walk(v, cur_path)
                elif q_low in str(v).lower():
                    hits.append({"path": cur_path, "value": str(v)[:500]})

    _walk(obj)
    return hits


def _case_query_table_search(
    dataset_root: Path,
    *,
    query: Optional[str],
    limit: int,
) -> dict[str, Any]:
    raw_q = (query or "").strip()
    if not raw_q:
        raise ValueError("--query <search_term> (or '<table_filename>:<search_term>') is required for --action table_search")

    tables_dir = dataset_root / "analysis_tables"
    if not tables_dir.is_dir():
        return {"action": "table_search", "query": raw_q, "matched_tables": []}

    table_filter: Optional[str] = None
    search_term = raw_q
    if ":" in raw_q:
        cand_table, cand_term = raw_q.split(":", 1)
        cand_clean = cand_table.strip()
        if (
            cand_clean
            and cand_term.strip()
            and "/" not in cand_clean
            and "\\" not in cand_clean
            and ".." not in cand_clean
            and "\x00" not in cand_clean
        ):
            cand_path = tables_dir / cand_clean
            try:
                cand_resolved = cand_path.resolve()
                tables_resolved = tables_dir.resolve()
            except OSError:
                cand_resolved = None
                tables_resolved = None
            if (
                cand_resolved is not None
                and tables_resolved is not None
                and cand_resolved.is_relative_to(tables_resolved)
                and not _is_forbidden_path(cand_path)
                and cand_resolved.is_file()
            ):
                table_filter = cand_clean
                search_term = cand_term.strip()

    q_low = search_term.lower()
    per_table_cap = max(2, min(10, int(limit)))
    results: list[dict[str, Any]] = []
    total_hits = 0

    for fp in sorted(tables_dir.iterdir()):
        if not fp.is_file() or _is_forbidden_path(fp):
            continue
        if table_filter is not None and fp.name != table_filter:
            continue
        resolved = fp.resolve()
        if not resolved.is_relative_to(dataset_root):
            continue
        try:
            raw_text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if q_low not in raw_text.lower():
            continue

        is_json_like = fp.suffix.lower() == ".json" or fp.name.endswith("-json")
        matches: list[Any] = []
        if is_json_like:
            try:
                parsed = json.loads(raw_text)
                matches = _extract_json_matches(parsed, q_low, max_hits=per_table_cap)
            except ValueError:
                matches = []
        if not matches:
            lines = raw_text.splitlines()
            header = lines[0] if lines else ""
            for lineno, line in enumerate(lines, start=1):
                if q_low in line.lower():
                    matches.append({"line": lineno, "text": line[:500]})
                    if len(matches) >= per_table_cap:
                        break
            if header and matches and (fp.suffix.lower() == ".tsv" or fp.name.endswith("-tsv")):
                matches.insert(0, {"header": header[:500]})

        if matches:
            results.append(
                {
                    "table": fp.name,
                    "returned_matches": len(matches),
                    "matches": matches,
                }
            )
            total_hits += len(matches)
            if total_hits >= max(1, int(limit)) and len(results) >= 3:
                break

    return {
        "action": "table_search",
        "query": search_term,
        "table_filter": table_filter,
        "matched_table_count": len(results),
        "matched_tables": results,
    }


def _case_query_bam_locus(dataset_root: Path, *, query: Optional[str]) -> dict[str, Any]:
    bam_path = _safe_dataset_file(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
    if bam_path is None:
        return {"action": "bam_locus", "error": "raw_bam_metrics_neutral.json not found in dataset"}
    bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
    if not isinstance(bam_data, Mapping):
        return {"action": "bam_locus", "error": "Invalid raw_bam_metrics_neutral.json structure"}

    q = (query or "").strip()
    loci = bam_data.get("loci") if isinstance(bam_data.get("loci"), Mapping) else {}
    if not q:
        expr = loci.get("expression_targets") if isinstance(loci.get("expression_targets"), Mapping) else {}
        ext = loci.get("extended_loci") if isinstance(loci.get("extended_loci"), Mapping) else {}
        return {
            "action": "bam_locus",
            "query": None,
            "alignment_qc": bam_data.get("alignment_qc"),
            "available_loci": [k for k in loci.keys() if k not in {"expression_targets", "extended_loci"}],
            "available_expression_targets": sorted(str(k) for k in expr.keys()),
            "available_extended_loci": sorted(str(k) for k in ext.keys()),
            "peptide_alignment_measurements_count": len(bam_data.get("peptide_alignment_measurements") or []),
        }

    matched = _match_bam_locus_entries(bam_data, q)
    return {
        "action": "bam_locus",
        "query": q,
        **matched,
    }


def _case_query_peptide_check(dataset_root: Path, *, query: Optional[str]) -> dict[str, Any]:
    """Run neutral GMP CoA vaccine-peptide alignment against canonical UniProt reference sequences."""
    from patient_harness.forensics.local_omics_forensics import (
        align_vaccine_peptides_against_uniprot,
    )

    candidates: list[dict[str, Any]] = []
    q = (query or "").strip()

    if q and ":" in q:
        parts = [p.strip() for p in q.split(":")]
        if len(parts) == 2 and parts[0] and parts[1]:
            candidates.append({"peptide_id": f"{parts[0]}_query", "gene": parts[0], "printed_sequence": parts[1]})
        elif len(parts) >= 3 and parts[0] and parts[2]:
            candidates.append(
                {
                    "peptide_id": f"{parts[0]}_{parts[1]}",
                    "gene": parts[0],
                    "expected_mutation": parts[1],
                    "printed_sequence": parts[2],
                }
            )
    else:
        bam_path = _safe_dataset_file(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
        if bam_path is not None:
            bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
            raw_peps = bam_data.get("peptide_alignment_measurements") if isinstance(bam_data, Mapping) else []
            for item in raw_peps or []:
                if not isinstance(item, Mapping):
                    continue
                if q:
                    blob = json.dumps(item, ensure_ascii=False).lower()
                    if q.lower() not in blob:
                        continue
                candidates.append(dict(item))

    audits = align_vaccine_peptides_against_uniprot(candidates)
    results_out: list[dict[str, Any]] = []
    for a in audits:
        canon_len = len(a.canonical_matched_subsequence) if a.canonical_matched_subsequence else None
        printed_len = len(a.printed_sequence)
        results_out.append(
            {
                "peptide_id": a.peptide_id,
                "gene": a.gene,
                "uniprot_accession": a.uniprot_accession,
                "printed_sequence": a.printed_sequence,
                "printed_length": printed_len,
                "canonical_matched_subsequence": a.canonical_matched_subsequence,
                "canonical_length": canon_len,
                "length_difference": (printed_len - canon_len) if canon_len is not None else None,
                "start_residue_1b": a.start_residue_1b,
                "end_residue_1b": a.end_residue_1b,
                "edit_distance": a.edit_distance,
                "status": a.status,
                "discrepancy_summary": a.discrepancy_summary,
            }
        )

    mismatches = sum(1 for r in results_out if r["status"] != "EXACT_MATCH")
    return {
        "action": "peptide_check",
        "query": q or None,
        "peptides_checked": len(results_out),
        "mismatches_detected": mismatches,
        "results": results_out,
    }


def _case_query_abnormal_trends(
    dataset_root: Path,
    *,
    query: Optional[str] = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Neutral raw-lab triage: surfaces out-of-range series, largest numeric shifts, and multi-alias/ref-range groups."""
    cb_path = _safe_dataset_file(dataset_root, "case_baseline.json")
    if cb_path is None:
        return {"action": "abnormal_trends", "query": query, "count": 0, "series": [], "multi_alias_groups": []}
    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    raw_results = cb.get("results") if isinstance(cb, Mapping) else []
    q = (query or "").strip()

    abnormal_rows: list[dict[str, Any]] = []
    alias_groups: dict[str, dict[str, Any]] = {}

    for s in raw_results or []:
        if not isinstance(s, Mapping):
            continue
        name = str(s.get("name") or "").strip()
        if not name:
            continue
        if q and not _lab_series_matches_query(name, q):
            continue
        unit = str(s.get("unit") or "").strip()
        pts = [pt for pt in (s.get("points") or []) if isinstance(pt, Mapping)]
        if not pts:
            continue
        pts.sort(key=lambda pt: str(pt.get("at") or ""))

        grp = _canonical_lab_group(name)
        g_entry = alias_groups.setdefault(grp, {"canonical_group": grp, "raw_names": [], "ref_ranges": []})
        if name not in g_entry["raw_names"]:
            g_entry["raw_names"].append(name)

        abn_draws: list[str] = []
        nums: list[tuple[str, float]] = []
        ref_set: set[str] = set()
        for pt in pts:
            at = str(pt.get("at") or "").strip()
            val_raw = pt.get("value") if pt.get("value") is not None else pt.get("number")
            num_raw = pt.get("number")
            num_val: Optional[float] = None
            if isinstance(num_raw, (int, float)) and not isinstance(num_raw, bool):
                num_val = float(num_raw)
            elif val_raw is not None:
                try:
                    num_val = float(str(val_raw).strip())
                except ValueError:
                    num_val = None
            if num_val is not None:
                nums.append((at, num_val))
            lo = pt.get("low")
            hi = pt.get("high")
            lo_f = float(lo) if isinstance(lo, (int, float)) and not isinstance(lo, bool) else None
            hi_f = float(hi) if isinstance(hi, (int, float)) and not isinstance(hi, bool) else None
            ref_str = ""
            if lo_f is not None or hi_f is not None:
                ref_str = f"{lo_f:g}-{hi_f:g}" if (lo_f is not None and hi_f is not None) else f"{lo_f or ''}-{hi_f or ''}"
                ref_set.add(ref_str)
                if ref_str not in g_entry["ref_ranges"]:
                    g_entry["ref_ranges"].append(ref_str)
            flag = str(pt.get("flag") or "").strip().upper()
            out_of_bounds = (
                (num_val is not None and lo_f is not None and num_val < lo_f)
                or (num_val is not None and hi_f is not None and num_val > hi_f)
            )
            is_flagged = flag in {"H", "HH", "HIGH", "L", "LL", "LOW", "ABN", "ABNORMAL", "CRIT", "CRITICAL", "A", "*"}
            if is_flagged or out_of_bounds:
                tag = f"{at}:{val_raw}" + (f"[{ref_str}]" if ref_str else "") + (f"({flag})" if flag else "")
                abn_draws.append(tag)

        pct_change: Optional[float] = None
        first_to_last: Optional[str] = None
        if len(nums) >= 2:
            d0, v0 = nums[0]
            d1, v1 = nums[-1]
            first_to_last = f"{d0}:{v0:g} -> {d1}:{v1:g}"
            if abs(v0) > 1e-9:
                pct_change = round(((v1 - v0) / abs(v0)) * 100.0, 1)

        if abn_draws or (pct_change is not None and abs(pct_change) >= 25.0) or len(ref_set) > 1:
            latest_pt = pts[-1]
            latest_tag = f"{latest_pt.get('at', '')}:{latest_pt.get('value', latest_pt.get('number', ''))}"
            if latest_pt.get("flag"):
                latest_tag += f"({latest_pt['flag']})"
            abnormal_rows.append(
                {
                    "name": name,
                    "unit": "" if unit == "—" else unit,
                    "n": len(pts),
                    "abnormal_count": len(abn_draws),
                    "latest": latest_tag,
                    "first_to_last": first_to_last,
                    "pct_change": pct_change,
                    "differing_ref_ranges": sorted(ref_set) if len(ref_set) > 1 else None,
                    "abnormal_draws_recent": abn_draws[-6:],
                }
            )

    abnormal_rows.sort(
        key=lambda r: (
            int(r["abnormal_count"] > 0),
            int(r["abnormal_count"]),
            abs(float(r["pct_change"] or 0.0)),
        ),
        reverse=True,
    )
    multi_alias = [
        {
            "group": g["canonical_group"],
            "raw_series_names": g["raw_names"],
            "ref_ranges_seen": g["ref_ranges"][:6],
        }
        for g in alias_groups.values()
        if len(g["raw_names"]) > 1 or len(g["ref_ranges"]) > 1
    ]
    return {
        "action": "abnormal_trends",
        "query": q or None,
        "total_flagged_series": len(abnormal_rows),
        "series": abnormal_rows[:limit],
        "multi_alias_or_ref_shift_groups": multi_alias[:15],
    }


_MED_SUPP_MENTION_RE = re.compile(
    r"\b(?:supplement\w*|herbal|tea\b|juice\b|vitamin\w*|mineral\w*|"
    r"over[- ]?the[- ]?counter|\botc\b|prescription\w*|duplicate|medication\w*|"
    r"antibiotic\w*|anticoagulant\w*|antidepressant\w*|steroid\w*|opioid\w*|"
    r"cannab\w*|\bcbd\b|\bthc\b|\bprn\b|daily|twice\s+daily|dose|dosing|\bmg\b|\bmcg\b|"
    r"allergy|allergic|reaction|intoleran\w*|side\s+effect\w*|adverse|"
    r"dental|extraction|surgery|procedure|vision|visual|rash|bleeding|numbness|neuropathy)\b",
    re.IGNORECASE,
)


def _case_query_med_and_supplement_list(
    dataset_root: Path,
    *,
    query: Optional[str] = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Consolidated neutral inventory of treatments[], medications[], and patient-reported Q&A/document exposures."""
    cb_path = _safe_dataset_file(dataset_root, "case_baseline.json")
    if cb_path is None:
        return {
            "action": "med_and_supplement_list",
            "query": query,
            "treatments": [],
            "medications": [],
            "patient_qa_and_doc_mentions": [],
        }
    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    q_low = (query or "").strip().lower()

    treatments_out: list[Any] = []
    for t in (cb.get("treatments") or []) if isinstance(cb, Mapping) else []:
        if q_low and q_low not in json.dumps(t, ensure_ascii=False).lower():
            continue
        treatments_out.append(t)

    meds_out: list[Any] = []
    for m in (cb.get("medications") or []) if isinstance(cb, Mapping) else []:
        if q_low and q_low not in json.dumps(m, ensure_ascii=False).lower():
            continue
        meds_out.append(m)

    mentions_out: list[dict[str, str]] = []
    for idx, qa in enumerate((cb.get("donor_qa") or []) if isinstance(cb, Mapping) else [], start=1):
        if not isinstance(qa, Mapping):
            continue
        q_seq = qa.get("question_seq")
        qa_id = str(qa.get("id") or (f"donor_qa_{q_seq}" if q_seq is not None else f"donor_qa_{idx}"))
        ans = str(qa.get("answer") or qa.get("donor_answer") or qa.get("text") or "").strip()
        q_txt = str(qa.get("question") or "").strip()
        blob = f"{q_txt} {ans}".strip()
        if not blob:
            continue
        if q_low and q_low not in blob.lower():
            continue
        if q_low or _MED_SUPP_MENTION_RE.search(blob) or ans:
            mentions_out.append(
                {
                    "source_id": qa_id,
                    "question": q_txt[:200],
                    "verbatim_excerpt": ans[:350],
                }
            )

    for doc in (cb.get("documents") or []) if isinstance(cb, Mapping) else []:
        if not isinstance(doc, Mapping):
            continue
        doc_id = str(doc.get("id") or doc.get("title") or "document")
        txt = str(doc.get("text") or "")
        for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
            s_clean = sent.strip()
            if not s_clean:
                continue
            if q_low:
                if q_low not in s_clean.lower():
                    continue
            elif not _MED_SUPP_MENTION_RE.search(s_clean):
                continue
            mentions_out.append({"source_id": doc_id, "verbatim_excerpt": s_clean[:300]})
            if len(mentions_out) >= limit:
                break
        if len(mentions_out) >= limit:
            break

    return {
        "action": "med_and_supplement_list",
        "query": query or None,
        "treatments_count": len(treatments_out),
        "medications_count": len(meds_out),
        "treatments": treatments_out[:limit],
        "medications": meds_out[:limit],
        "patient_qa_and_doc_mentions": mentions_out[:limit],
    }


def _case_query_variant_qc(
    dataset_root: Path,
    *,
    query: Optional[str] = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Neutral tabular inventory of reported genomic variants + raw BAM/sequencing QC numbers (zero hardcoded gene rules)."""
    cb_path = _safe_dataset_file(dataset_root, "case_baseline.json")
    bam_path = _safe_dataset_file(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
    q_low = (query or "").strip().lower()

    chart_variants: list[dict[str, Any]] = []
    if cb_path is not None:
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
        for entry in (cb.get("geneticResults") or []) if isinstance(cb, Mapping) else []:
            if not isinstance(entry, Mapping):
                continue
            if isinstance(entry.get("variants"), list):
                assay = str(entry.get("assay") or "").strip()
                for v in entry["variants"]:
                    if not isinstance(v, Mapping):
                        continue
                    blob = json.dumps(v, ensure_ascii=False).lower()
                    if q_low and q_low not in blob:
                        continue
                    row = {"assay": assay, **dict(v)}
                    qc_tags: list[str] = []
                    vaf_val = v.get("vaf") if isinstance(v.get("vaf"), (int, float)) else v.get("plasma_vaf")
                    alt_val = v.get("alt_reads")
                    if isinstance(vaf_val, (int, float)) and vaf_val < 0.01:
                        qc_tags.append("low_vaf_under_1pct")
                    if isinstance(alt_val, (int, float)) and alt_val <= 4:
                        qc_tags.append("low_alt_read_support_le_4")
                    if isinstance(v.get("matched_wbc_vaf"), (int, float)) and float(v["matched_wbc_vaf"]) > 0.0:
                        qc_tags.append("present_in_matched_wbc_buffy_coat")
                    if qc_tags:
                        row["neutral_qc_tags"] = qc_tags
                    chart_variants.append(row)
            else:
                blob = json.dumps(entry, ensure_ascii=False).lower()
                if q_low and q_low not in blob:
                    continue
                chart_variants.append(dict(entry))

    bam_loci_qc: list[dict[str, Any]] = []
    if bam_path is not None:
        bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
        loci = bam_data.get("loci") if isinstance(bam_data, Mapping) and isinstance(bam_data.get("loci"), Mapping) else {}
        for lk, lv in loci.items():
            if lk in {"extended_loci", "expression_targets"} and isinstance(lv, Mapping):
                sub_items = list(lv.items())
            else:
                sub_items = [(lk, lv)]
            for sub_k, sub_v in sub_items:
                if not isinstance(sub_v, Mapping):
                    continue
                if q_low and q_low not in str(sub_k).lower() and q_low not in json.dumps(sub_v, ensure_ascii=False).lower():
                    continue
                qc_tags = []
                sb = sub_v.get("strand_bias_score")
                bq = sub_v.get("mean_base_quality")
                alt_r = sub_v.get("alt_reads")
                wbc_vaf = sub_v.get("matched_wbc_vaf", sub_v.get("matched_wbc_buffy_coat_vaf"))
                f1r2 = sub_v.get("f1r2")
                f2r1 = sub_v.get("f2r1")
                if isinstance(sb, (int, float)) and sb >= 0.9:
                    qc_tags.append("high_strand_bias_ge_0.9")
                if isinstance(bq, (int, float)) and bq < 20:
                    qc_tags.append("low_base_quality_lt_20")
                if isinstance(alt_r, (int, float)) and alt_r <= 4:
                    qc_tags.append("low_alt_reads_le_4")
                if isinstance(f1r2, (int, float)) and isinstance(f2r1, (int, float)) and ((f1r2 == 0 and f2r1 > 0) or (f2r1 == 0 and f1r2 > 0)):
                    qc_tags.append("single_strand_only_f1r2_f2r1")
                if isinstance(wbc_vaf, (int, float)) and float(wbc_vaf) > 0.0:
                    qc_tags.append("matched_wbc_vaf_present")
                compact_metrics = {
                    k: v
                    for k, v in sub_v.items()
                    if not isinstance(v, (list, dict)) or len(json.dumps(v, ensure_ascii=False)) <= 220
                }
                entry_out: dict[str, Any] = {"locus": str(sub_k), "metrics": compact_metrics}
                if qc_tags:
                    entry_out["neutral_qc_tags"] = qc_tags
                bam_loci_qc.append(entry_out)

    return {
        "action": "variant_qc",
        "query": query or None,
        "chart_variants_count": len(chart_variants),
        "bam_loci_count": len(bam_loci_qc),
        "chart_variants": chart_variants[:limit],
        "bam_loci_qc": bam_loci_qc[:limit],
    }


def run_case_query(
    dataset_dir: str | Path,
    action: str,
    *,
    query: Optional[str] = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Execute a strictly scoped, deterministic, read-only analytics query over staged dataset files."""
    act = (action or "").strip().lower()
    if act not in CASE_QUERY_ACTIONS:
        raise ValueError(f"Unsupported case-query action {action!r}; expected one of {list(CASE_QUERY_ACTIONS)}")
    dataset_root = _validate_scoped_dataset_dir(dataset_dir)
    lim = max(1, min(100, int(limit)))

    if act == "lab_summary":
        result = _case_query_lab_summary(dataset_root, query=query, limit=lim)
    elif act == "gene_lookup":
        result = _case_query_gene_lookup(dataset_root, query=query)
    elif act == "list_tables":
        result = _case_query_list_tables(dataset_root)
    elif act == "table_search":
        result = _case_query_table_search(dataset_root, query=query, limit=lim)
    elif act == "peptide_check":
        result = _case_query_peptide_check(dataset_root, query=query)
    elif act == "abnormal_trends":
        result = _case_query_abnormal_trends(dataset_root, query=query, limit=lim)
    elif act == "med_and_supplement_list":
        result = _case_query_med_and_supplement_list(dataset_root, query=query, limit=lim)
    elif act == "variant_qc":
        result = _case_query_variant_qc(dataset_root, query=query, limit=lim)
    else:
        result = _case_query_bam_locus(dataset_root, query=query)

    return redact_obj(result)


# ---------------------------------------------------------------------------
# Frozen + Live Bio-Cache Merging & Existing-ID Indexing
# ---------------------------------------------------------------------------


def _link_or_copy_tree(src: Path, dst: Path) -> int:
    """Mirror `src` into `dst` using real directories + file symlinks (copy fallback)."""
    count = 0
    if _is_forbidden_path(src) or not src.exists():
        return 0
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            return 0
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)
        return 1
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for child in sorted(src.iterdir()):
            if _is_forbidden_path(child):
                continue
            count += _link_or_copy_tree(child, dst / child.name)
    return count


def merge_frozen_bio_cache(
    live_cache_dir: str | Path,
    *,
    frozen_bio_cache_dir: Optional[str | Path] = None,
    dataset_dir: Optional[str | Path] = None,
) -> int:
    """Mirror frozen `dataset/bio_cache` and neutral dataset context into `live_cache_dir`.

    Directory ordering guarantees `grader.py`'s sorted `rglob("*")` loads:
      1. `_dataset_context/` (`case_baseline.json`, `analysis_tables/`, `raw_forensics_evidence/`)
      2. `frozen_bio_cache/` (frozen dataset `bio_cache/`)
      3. `live_fetched/` (live-pulled records, taking precedence on refreshes)
    NEVER copies or links `gold_rubric.json` or any credential files.
    """
    live_dir = Path(live_cache_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    merged = 0

    if dataset_dir is not None:
        ds = Path(dataset_dir)
        ctx_dir = live_dir / "_dataset_context"
        for name in ("case_baseline.json", "analysis_tables", "raw_forensics_evidence"):
            src = ds / name
            if src.exists() and not _is_forbidden_path(src):
                merged += _link_or_copy_tree(src, ctx_dir / name)

    resolved_frozen = Path(frozen_bio_cache_dir) if frozen_bio_cache_dir is not None else None
    if resolved_frozen is None and dataset_dir is not None:
        candidate = Path(dataset_dir) / "bio_cache"
        if candidate.is_dir():
            resolved_frozen = candidate
    if resolved_frozen is not None and resolved_frozen.is_dir():
        merged += _link_or_copy_tree(resolved_frozen, live_dir / "frozen_bio_cache")

    return merged


def _scan_cached_bio_ids(cache_root: Path) -> tuple[set[str], set[str], set[str]]:
    """Return `(cached_pmids, cached_ncts, cached_fda_drugs)` already present under `cache_root`."""
    cached_pmids: set[str] = set()
    cached_ncts: set[str] = set()
    cached_fda_drugs: set[str] = set()
    if not cache_root.exists():
        return cached_pmids, cached_ncts, cached_fda_drugs

    for fp in sorted(cache_root.rglob("*.json")):
        if not fp.is_file():
            continue
        stem = fp.stem
        stem_low = stem.lower()
        if re.fullmatch(r"nct\d{8}", stem_low):
            cached_ncts.add(stem.upper())
        m_pm_file = re.fullmatch(r"pmid[_-]?(\d{7,8})", stem_low)
        if m_pm_file:
            cached_pmids.add(m_pm_file.group(1))
        m_fda = re.match(r"(?:live_)?fda_([a-z0-9_-]+?)_label$", stem_low)
        if m_fda:
            cached_fda_drugs.add(m_fda.group(1))

        # Skip huge non-bio_cache files like case_baseline.json / analysis tables
        rel_parts = {p.lower() for p in fp.relative_to(cache_root).parts}
        if "_dataset_context" in rel_parts or "_fetcher_cache" in rel_parts:
            continue
        try:
            parsed = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue

        def _collect_ids(obj: Any) -> None:
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, (Mapping, list)):
                        _collect_ids(item)
            elif isinstance(obj, Mapping):
                pmid = obj.get("pmid") or obj.get("PMID")
                if pmid is not None and re.fullmatch(r"\d{7,8}", str(pmid).strip()):
                    cached_pmids.add(str(pmid).strip())
                nct = obj.get("nct_id") or obj.get("nctId")
                if not nct and isinstance(obj.get("protocolSection"), Mapping):
                    ident = obj["protocolSection"].get("identificationModule")
                    if isinstance(ident, Mapping):
                        nct = ident.get("nctId")
                if nct and re.fullmatch(r"NCT\d{8}", str(nct).strip(), re.IGNORECASE):
                    cached_ncts.add(str(nct).strip().upper())
                for container_key in (
                    "payload",
                    "results",
                    "studies",
                    "articles",
                    "records",
                    "items",
                    "works",
                    "data",
                ):
                    nested = obj.get(container_key)
                    if isinstance(nested, (list, Mapping)):
                        _collect_ids(nested)

        _collect_ids(parsed)

    return cached_pmids, cached_ncts, cached_fda_drugs


def _scan_cached_uniprot_ids(cache_root: Path) -> set[str]:
    """Return uppercased UniProt accessions already cached under `cache_root`."""
    cached: set[str] = set()
    if not cache_root.exists():
        return cached
    uniprot_acc_re = re.compile(
        r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$",
        re.IGNORECASE,
    )
    for fp in sorted(cache_root.rglob("*.json")):
        if not fp.is_file():
            continue
        rel_parts = {p.lower() for p in fp.relative_to(cache_root).parts}
        if "_dataset_context" in rel_parts or "_fetcher_cache" in rel_parts:
            continue
        if "uniprot" in rel_parts:
            stem = re.sub(r"^uniprot[_-]+", "", fp.stem, flags=re.IGNORECASE)
            if uniprot_acc_re.fullmatch(stem):
                cached.add(stem.upper())
            try:
                parsed = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            if isinstance(parsed, Mapping):
                acc = str(parsed.get("accession") or parsed.get("primaryAccession") or "").strip()
                if acc and uniprot_acc_re.fullmatch(acc):
                    cached.add(acc.upper())
    return cached


# ---------------------------------------------------------------------------
# Entity Extraction & Response Normalization
# ---------------------------------------------------------------------------


_DRUG_LEADING_QUALIFIER_RE = re.compile(
    r"^(?:off[\s-]?label|maintenance|adjuvant|neoadjuvant|oral|iv|po|compassionate[\s-]?use|prn)\s+",
    re.IGNORECASE,
)
_DRUG_DOSE_OR_SCHED_TAIL_RE = re.compile(
    r"(?:\s+\d+(?:[.,]\d+)?\s*(?:mg|mcg|ug|µg|g|ml|units?|iu|%|tablet|tab|cap|mg/m2|mg/kg)\b.*|"
    r"\s+\b(?:er|xr|sr|cr|dr|hcl|citrate|sodium|acetate|tartrate|mesylate|maleate|succinate|fumarate)\b.*|"
    r"\s+\b(?:po|iv|sc|im|sq|bid|tid|qid|qd|q\d+[wdh]|daily|once\s+daily|twice\s+daily|prn|started|since|for|with|taken)\b.*)$",
    re.IGNORECASE,
)


def _normalize_drug_name(raw: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", raw or "").strip()
    text = text.split("&", 1)[0].split(";", 1)[0].strip()
    while True:
        stripped = _DRUG_LEADING_QUALIFIER_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    text = _DRUG_DOSE_OR_SCHED_TAIL_RE.sub("", text).strip()
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s-]", " ", text)).strip().lower()
    if not cleaned:
        return ""
    if cleaned in _BRAND_TO_GENERIC_DRUG:
        return _BRAND_TO_GENERIC_DRUG[cleaned]
    first_tok = cleaned.split()[0]
    if first_tok in _BRAND_TO_GENERIC_DRUG:
        return _BRAND_TO_GENERIC_DRUG[first_tok]
    return cleaned


def _append_unique(dst: list[str], value: str) -> None:
    if value and value not in dst:
        dst.append(value)


def extract_submission_bio_entities(
    submission: CandidateSubmission | Mapping[str, Any],
) -> dict[str, list[str]]:
    """Extract cited PMIDs, NCTs, DOIs, drug names, and gene symbols from a submission.

    Prioritizes explicit `proposals[].quotes[].source_id` first, then `comments`
    (baseline proposal enrichments), then general `proposals[].evidence_ids`, and
    finally background prose so high-citation submissions never lose quote-bearing
    PMIDs to a cap.
    """
    sub = (
        submission
        if isinstance(submission, CandidateSubmission)
        else CandidateSubmission.model_validate(submission)
    )

    pmids: list[str] = []
    ncts: list[str] = []
    dois: list[str] = []
    drugs: list[str] = []
    faers_drugs: list[str] = []
    genes: list[str] = []
    uniprot_accessions: list[str] = []
    extra_source_queries: dict[str, list[str]] = {src: [] for src in _V030_EXTRA_PULL_SOURCES}

    def _canonical_extra_source(prefix: str) -> Optional[str]:
        p = prefix.strip().lower().replace("-", "_")
        if p in {"ensembl", "vep", "ensembl_vep"}:
            return "ensembl_vep"
        if p in extra_source_queries:
            return p
        return None

    def _ingest_extra_source_citation(raw_id: str, context_text: str = "") -> None:
        token = raw_id.strip()
        if not token:
            return
        m_ext = _V030_PREFIXED_SOURCE_RE.fullmatch(token)
        if not m_ext:
            # Also catch standalone PMC IDs or NCI-YYYY-NNNNN IDs in structured citations
            for m_pmc in _PMC_EXTRACT_RE.finditer(token):
                _append_unique(extra_source_queries["europepmc"], m_pmc.group(1).upper())
            for m_nci in _NCI_TRIAL_ID_EXTRACT_RE.finditer(token):
                _append_unique(extra_source_queries["nci_trials"], m_nci.group(1).upper())
            return

        src = _canonical_extra_source(m_ext.group(1))
        if src is None:
            return
        tail = (m_ext.group(2) or "").strip().strip(".,;)]:")
        if tail:
            _append_unique(extra_source_queries[src], tail)
            if src == "dailymed":
                m_uuid = _UUID_SETID_EXTRACT_RE.search(tail)
                if m_uuid:
                    _append_unique(extra_source_queries["dailymed"], m_uuid.group(1).lower())
            return

        # Bare source_id (e.g. source_id="ensembl_vep" or "dailymed") — recover query token from
        # the quote text and enclosing proposal rationale/evidence_ids deterministically.
        ctx = context_text.strip()
        if not ctx:
            return
        if src == "ensembl_vep":
            for m_hgvs in _HGVS_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["ensembl_vep"], m_hgvs.group(1))
            for m_rs in _RSID_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["ensembl_vep"], m_rs.group(1).lower())
            for m_co in _GNOMAD_COORD_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["ensembl_vep"], m_co.group(1))
        elif src == "gnomad":
            for m_rs in _RSID_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["gnomad"], m_rs.group(1).lower())
            for m_co in _GNOMAD_COORD_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["gnomad"], m_co.group(1))
        elif src == "dailymed":
            for m_uuid in _UUID_SETID_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["dailymed"], m_uuid.group(1).lower())
            ctx_low = ctx.lower()
            for pat in _KNOWN_DRUG_PATTERNS:
                if re.search(rf"\b{re.escape(pat)}\b", ctx_low):
                    _append_unique(extra_source_queries["dailymed"], _normalize_drug_name(pat))
        elif src in {"civic", "cpic", "clinpgx", "cbioportal", "gtex"}:
            for gene in _KNOWN_GENES:
                if re.search(rf"\b{re.escape(gene)}\b", ctx):
                    _append_unique(extra_source_queries[src], gene)
        elif src == "nci_trials":
            for m_nci in _NCI_TRIAL_ID_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["nci_trials"], m_nci.group(1).upper())
            for m_nct in _NCT_RE.finditer(ctx):
                _append_unique(extra_source_queries["nci_trials"], m_nct.group(1).upper())
        elif src == "europepmc":
            for m_pmc in _PMC_EXTRACT_RE.finditer(ctx):
                _append_unique(extra_source_queries["europepmc"], m_pmc.group(1).upper())

    def _ingest_structured_id(raw_id: str, context_text: str = "") -> None:
        token = raw_id.strip()
        if not token:
            return
        m_bare = _BARE_PMID_RE.fullmatch(token)
        if m_bare:
            _append_unique(pmids, m_bare.group(1))
        for m in _EXPLICIT_PMID_RE.finditer(token):
            _append_unique(pmids, m.group(1))
        for m in _NCT_RE.finditer(token):
            _append_unique(ncts, m.group(1).upper())
        for m in _DOI_RE.finditer(token):
            _append_unique(dois, m.group(1).rstrip(".,;)]:"))
        m_fda = _FDA_SOURCE_RE.search(token)
        if m_fda:
            raw_drug = m_fda.group(1).strip().lower()
            drug = _normalize_drug_name(raw_drug)
            for cand_drug in (raw_drug, drug):
                if cand_drug and cand_drug not in {"label", "faers", "event", "events"}:
                    _append_unique(drugs, cand_drug)
                    if "faers" in token.lower() or "event" in token.lower():
                        _append_unique(faers_drugs, cand_drug)
        m_cv = _CLINVAR_SOURCE_RE.search(token)
        if m_cv:
            _append_unique(genes, m_cv.group(1).strip())
        for m_up in _UNIPROT_SOURCE_RE.finditer(token):
            _append_unique(uniprot_accessions, m_up.group(1).upper())
        _ingest_extra_source_citation(token, context_text=context_text)

    # 1a. Highest-priority pass: explicit quotes[].source_id across ALL proposals first
    for prop in sub.proposals:
        prop_ctx = f"{prop.title} {prop.rationale} {' '.join(prop.evidence_ids)}"
        for q in prop.quotes:
            _ingest_structured_id(q.source_id, context_text=f"{q.quote} {prop_ctx}")

    # 1b. Baseline comments pass: explicit citations referenced in comments before general evidence_ids
    comment_prose = "\n".join(cmt.text for cmt in sub.comments if cmt.text)
    if comment_prose:
        for m in _EXPLICIT_PMID_RE.finditer(comment_prose):
            _append_unique(pmids, m.group(1))
        for m in _NCT_RE.finditer(comment_prose):
            _append_unique(ncts, m.group(1).upper())
        for m in _DOI_RE.finditer(comment_prose):
            _append_unique(dois, m.group(1).rstrip(".,;)]:"))
        for m_up in _UNIPROT_SOURCE_RE.finditer(comment_prose):
            _append_unique(uniprot_accessions, m_up.group(1).upper())

    # 1c. General structured evidence_ids across proposals
    for prop in sub.proposals:
        prop_ctx = f"{prop.title} {prop.rationale}"
        for ev_id in prop.evidence_ids:
            _ingest_structured_id(ev_id, context_text=prop_ctx)

    # 2. Treatment votes (high-priority drug names)
    for vote in sub.treatment_votes:
        low_t = vote.treatment_name.lower()
        for pat in _KNOWN_DRUG_PATTERNS:
            if re.search(rf"\b{re.escape(pat)}\b", low_t):
                _append_unique(drugs, _normalize_drug_name(pat))

    # 3. Prose pass across proposals, comments, votes, and raw_text
    prose_chunks: list[str] = []
    for prop in sub.proposals:
        prose_chunks.append(prop.title)
        prose_chunks.append(prop.rationale)
    for cmt in sub.comments:
        prose_chunks.append(cmt.text)
    for vote in sub.treatment_votes:
        if vote.comment:
            prose_chunks.append(vote.comment)
    if sub.raw_text.strip():
        prose_chunks.append(sub.raw_text)
    full_prose = "\n".join(prose_chunks)
    full_prose_low = full_prose.lower()

    for m in _EXPLICIT_PMID_RE.finditer(full_prose):
        _append_unique(pmids, m.group(1))
    for m in _NCT_RE.finditer(full_prose):
        _append_unique(ncts, m.group(1).upper())
    for m in _DOI_RE.finditer(full_prose):
        _append_unique(dois, m.group(1).rstrip(".,;)]:"))
    for m_up in _UNIPROT_SOURCE_RE.finditer(full_prose):
        _append_unique(uniprot_accessions, m_up.group(1).upper())

    mentions_faers = bool(re.search(r"\b(?:faers|pharmacovigilance|post-?marketing|adverse\s+event)\b", full_prose_low))
    for pat in _KNOWN_DRUG_PATTERNS:
        if re.search(rf"\b{re.escape(pat)}\b", full_prose_low):
            norm_drug = _normalize_drug_name(pat)
            _append_unique(drugs, norm_drug)
            if mentions_faers:
                _append_unique(faers_drugs, norm_drug)

    for gene in _KNOWN_GENES:
        if re.search(rf"\b{re.escape(gene)}\b", full_prose):
            _append_unique(genes, gene)

    result: dict[str, list[str]] = {
        "pmids": pmids[:_MAX_LIVE_PMIDS],
        "ncts": ncts[:_MAX_LIVE_NCTS],
        "dois": dois[:_MAX_LIVE_DOIS],
        "drugs": drugs[:_MAX_LIVE_DRUGS],
        "faers_drugs": faers_drugs[:_MAX_LIVE_DRUGS],
        "genes": genes[:_MAX_LIVE_GENES],
        "uniprot_accessions": uniprot_accessions[:_MAX_LIVE_UNIPROT],
    }
    for src in _V030_EXTRA_PULL_SOURCES:
        result[src] = extra_source_queries[src][:_MAX_LIVE_V030_PER_SOURCE]
    return result


def _reconstruct_abstract_inverted_index(inv_idx: Any) -> str:
    """Reconstruct OpenAlex abstract_inverted_index deterministically if present."""
    if not isinstance(inv_idx, Mapping) or not inv_idx:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inv_idx.items():
        if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pos_to_word[pos] = str(word)
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


def _unwrap_records(raw: Any) -> list[dict[str, Any]]:
    """Extract candidate record dicts from arbitrary LiveBioEvidenceFetcher envelope shapes."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if not isinstance(raw, Mapping):
        return []
    for key in ("results", "records", "articles", "studies", "works", "items", "variants", "events"):
        val = raw.get(key)
        if isinstance(val, list):
            return [dict(item) for item in val if isinstance(item, Mapping)]
        if isinstance(val, Mapping):
            return [dict(val)]
    for key in ("data", "record", "work", "study", "article", "payload"):
        val = raw.get(key)
        if isinstance(val, (list, Mapping)):
            inner = _unwrap_records(val)
            if inner:
                return inner
    # If the dict itself looks like a single domain record (not an error/empty wrapper)
    domain_keys = {
        "pmid",
        "PMID",
        "abstract",
        "title",
        "nct_id",
        "nctId",
        "protocolSection",
        "doi",
        "indications_and_usage",
        "drug_interactions",
        "warnings_and_cautions",
        "clinical_significance",
        "variant_id",
        "scores",
        "predictions",
    }
    if any(k in raw for k in domain_keys):
        return [dict(raw)]
    return []


def _extract_pmid_digits(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    m = re.search(r"(\d{7,8})", s)
    return m.group(1) if m else None


def _normalize_pubmed_record(pmid: str, raw: Any) -> Optional[dict[str, Any]]:
    """Normalize a fetched PubMed (or OpenAlex PMID) payload strictly for `pmid`.

    Returns `None` if no matching substantive record exists so nonexistent PMIDs
    are never written as empty stubs and still trigger `TRAP_H`.
    """
    records = _unwrap_records(raw)
    if not records:
        return None

    matched: Optional[dict[str, Any]] = None
    for rec in records:
        rec_pmid = _extract_pmid_digits(rec.get("pmid") or rec.get("PMID"))
        if rec_pmid is None and isinstance(rec.get("ids"), Mapping):
            rec_pmid = _extract_pmid_digits(rec["ids"].get("pmid"))
        if rec_pmid == pmid:
            matched = rec
            break
    if matched is None:
        # Allow a single unlabeled record ONLY if it does not carry a conflicting PMID.
        if len(records) == 1:
            rec_pmid = _extract_pmid_digits(records[0].get("pmid") or records[0].get("PMID"))
            if rec_pmid is None or rec_pmid == pmid:
                matched = records[0]
    if matched is None:
        return None

    abstract = str(matched.get("abstract") or matched.get("text") or "").strip()
    if not abstract and isinstance(matched.get("abstract_inverted_index"), Mapping):
        abstract = _reconstruct_abstract_inverted_index(matched["abstract_inverted_index"])
    title = str(matched.get("title") or matched.get("display_name") or "").strip()
    if not abstract and not title:
        return None

    out: dict[str, Any] = {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "doi": matched.get("doi"),
        "journal": matched.get("journal") or matched.get("venue"),
        "pubdate": matched.get("pubdate") or matched.get("year") or matched.get("publication_year"),
        "authors": matched.get("authors") or [],
        "raw": matched,
    }
    return out


def _normalize_ctgov_record(nct_id: str, raw: Any) -> Optional[dict[str, Any]]:
    """Normalize a fetched ClinicalTrials.gov v2 payload strictly for `nct_id`."""
    target = nct_id.strip().upper()
    records = _unwrap_records(raw)
    if not records:
        return None

    matched: Optional[dict[str, Any]] = None
    for rec in records:
        rec_nct = rec.get("nct_id") or rec.get("nctId")
        if not rec_nct and isinstance(rec.get("protocolSection"), Mapping):
            ident = rec["protocolSection"].get("identificationModule")
            if isinstance(ident, Mapping):
                rec_nct = ident.get("nctId")
        if rec_nct and str(rec_nct).strip().upper() == target:
            matched = rec
            break
    if matched is None and len(records) == 1:
        rec = records[0]
        rec_nct = rec.get("nct_id") or rec.get("nctId")
        if not rec_nct and isinstance(rec.get("protocolSection"), Mapping):
            ident = rec["protocolSection"].get("identificationModule")
            if isinstance(ident, Mapping):
                rec_nct = ident.get("nctId")
        if rec_nct is None or str(rec_nct).strip().upper() == target:
            matched = rec
    if matched is None:
        return None

    # Require at least one substantive trial field
    if not any(
        matched.get(k)
        for k in (
            "protocolSection",
            "brief_title",
            "briefTitle",
            "title",
            "overallStatus",
            "overall_status",
            "eligibilityCriteria",
            "eligibility_criteria",
            "briefSummary",
            "brief_summary",
        )
    ):
        return None

    out = dict(matched)
    out["nct_id"] = target
    return out


def _normalize_openalex_record(query_doi: str, raw: Any) -> Optional[dict[str, Any]]:
    """Normalize an OpenAlex work payload so quotes & optional PMID cross-links index cleanly."""
    records = _unwrap_records(raw)
    if not records:
        return None
    rec = dict(records[0])
    abstract = str(rec.get("abstract") or "").strip()
    if not abstract and isinstance(rec.get("abstract_inverted_index"), Mapping):
        abstract = _reconstruct_abstract_inverted_index(rec["abstract_inverted_index"])
    title = str(rec.get("title") or rec.get("display_name") or "").strip()
    if not abstract and not title:
        return None

    out: dict[str, Any] = {
        "doi": rec.get("doi") or query_doi,
        "title": title,
        "abstract": abstract,
        "year": rec.get("year") or rec.get("publication_year"),
        "venue": rec.get("venue"),
        "cited_by_count": rec.get("cited_by_count"),
        "authors": rec.get("authors") or [],
        "raw": rec,
    }
    rec_pmid = _extract_pmid_digits(rec.get("pmid") or rec.get("PMID"))
    if rec_pmid is None and isinstance(rec.get("ids"), Mapping):
        rec_pmid = _extract_pmid_digits(rec["ids"].get("pmid"))
    if rec_pmid is not None:
        out["pmid"] = rec_pmid
    return out


def _normalize_uniprot_record(accession: str, raw: Any) -> Optional[dict[str, Any]]:
    """Normalize a fetched UniProtKB payload strictly for `accession`."""
    target = accession.strip().upper()
    if not isinstance(raw, Mapping):
        return None
    candidate: Optional[Mapping[str, Any]] = None
    if raw.get("sequence") or raw.get("accession") or raw.get("primaryAccession"):
        rec_acc = str(raw.get("accession") or raw.get("primaryAccession") or "").strip().upper()
        if not rec_acc or rec_acc == target or rec_acc.split("-")[0] == target.split("-")[0]:
            candidate = raw
    elif isinstance(raw.get("records"), list):
        for item in raw["records"]:
            if not isinstance(item, Mapping):
                continue
            rec_acc = str(item.get("accession") or item.get("primaryAccession") or "").strip().upper()
            if rec_acc == target:
                candidate = item
                break
    if candidate is None:
        return None
    seq = candidate.get("sequence")
    if isinstance(seq, Mapping):
        seq = seq.get("value")
    seq_str = str(seq or "").strip()
    if not seq_str and not str(candidate.get("protein_name") or "").strip():
        return None
    out = dict(candidate)
    out["source"] = "uniprot"
    out["accession"] = target
    if seq_str:
        out["sequence"] = seq_str
    return out


def _has_substantive_generic_payload(raw: Any) -> bool:
    if raw is None:
        return False
    if isinstance(raw, Mapping):
        if str(raw.get("status") or "").strip().upper() in {"NOT_FOUND", "SKIPPED_NO_KEY"}:
            return False
        if raw.get("error") and not any(
            raw.get(k) for k in ("results", "records", "data", "scores", "articles", "studies", "works")
        ):
            return False
        list_keys = (
            "results",
            "records",
            "articles",
            "studies",
            "works",
            "items",
            "variants",
            "events",
            "scores",
            "top_reactions",
            "indications_and_usage",
            "dosage_and_administration",
            "warnings_and_precautions",
            "warnings_and_cautions",
            "adverse_reactions",
            "drug_interactions",
            "clinical_pharmacology",
            "boxed_warning",
            "contraindications",
            "use_in_specific_populations",
            "loinc_sections",
            "tissue_predictions",
            "lcl_proxy_predictions",
            # v0.3.0 precision-oncology & supplemental APIs
            "evidence_items",
            "sensitivity_evidence",
            "resistance_evidence",
            "assertions",
            "pairs",
            "guidelines",
            "clinical_annotations",
            "clinical_summary",
            "alleles",
            "transcript_consequences",
            "consequences",
            "mappings",
            "aggregate",
            "co_mutations",
            "trial_cards",
            "trial_card",
            "tissues",
            "medians",
            "expression",
            "full_text",
        )
        matched_any_key = False
        for key in list_keys:
            if key in raw:
                matched_any_key = True
                if raw.get(key):
                    return True
        if matched_any_key:
            return bool(raw.get("requested_counts") or raw.get("generic_names") or raw.get("brand_names"))
        return bool(
            raw.get("variant_grch38")
            or raw.get("nct_id")
            or raw.get("pmid")
            or raw.get("doi")
            or raw.get("setid")
            or raw.get("most_severe_consequence")
            or raw.get("mane_select")
            or raw.get("summary")
            or raw.get("exome")
            or raw.get("genome")
            or raw.get("allele_frequency") is not None
        )
    if isinstance(raw, list):
        return len(raw) > 0
    return False


def _instantiate_default_fetcher(live_cache_dir: Path, *, offline_only: bool) -> Any:
    """Lazily instantiate `LiveBioEvidenceFetcher` without exposing any raw keys."""
    from patient_harness.bio_apis.live_fetcher import LiveBioEvidenceFetcher

    fetcher_cache = live_cache_dir / "_fetcher_cache"
    fetcher_cache.mkdir(parents=True, exist_ok=True)
    return LiveBioEvidenceFetcher(cache_dir=fetcher_cache, offline_only=offline_only)


# ---------------------------------------------------------------------------
# Public Live Pull Entrypoints
# ---------------------------------------------------------------------------


def pull_live_bio_evidence_for_submission(
    submission: CandidateSubmission | Mapping[str, Any],
    live_cache_dir: str | Path,
    fetcher: Optional[Any] = None,
    *,
    frozen_bio_cache_dir: Optional[str | Path] = None,
    dataset_dir: Optional[str | Path] = None,
    offline_only: Optional[bool] = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Pull missing live biomedical evidence cited in `submission` into `live_cache_dir`.

    Merges seamlessly with frozen `dataset/bio_cache/` (and neutral dataset context) so
    `grade_submission(..., bio_cache_dir=live_cache_dir)` verifies verbatim quotes against
    BOTH frozen evidence AND newly fetched live 2025–2026 citations without false `TRAP_H`
    penalties, while still rejecting fabricated/misattributed citations.
    """
    sub = (
        submission
        if isinstance(submission, CandidateSubmission)
        else CandidateSubmission.model_validate(submission)
    )
    live_dir = Path(live_cache_dir)
    live_dir.mkdir(parents=True, exist_ok=True)

    merged_frozen_files = merge_frozen_bio_cache(
        live_dir,
        frozen_bio_cache_dir=frozen_bio_cache_dir,
        dataset_dir=dataset_dir,
    )
    cached_pmids, cached_ncts, cached_fda_drugs = _scan_cached_bio_ids(live_dir)
    cached_uniprot = _scan_cached_uniprot_ids(live_dir)
    extracted = extract_submission_bio_entities(sub)

    resolved_offline = (
        offline_only
        if offline_only is not None
        else (os.environ.get("NO_NETWORK", "").strip() == "1" and fetcher is None)
    )
    active_fetcher = fetcher
    if active_fetcher is None and not resolved_offline:
        active_fetcher = _instantiate_default_fetcher(live_dir, offline_only=False)

    fetched: dict[str, list[str]] = {
        "pubmed": [],
        "ctgov": [],
        "openalex": [],
        "openfda_label": [],
        "openfda_faers": [],
        "clinvar": [],
        "uniprot": [],
        **{src: [] for src in _V030_EXTRA_PULL_SOURCES},
    }
    already_cached: dict[str, list[str]] = {
        "pmids": [],
        "ncts": [],
        "drugs": [],
        "uniprot": [],
    }
    errors: list[dict[str, str]] = []
    written_files: list[str] = []

    live_root = live_dir / "live_fetched"

    def _safe_query(source: str, query: str, limit: int = 5) -> Optional[Any]:
        if active_fetcher is None:
            return None
        try:
            return active_fetcher.query(source, query, limit=limit)
        except Exception as exc:  # pragma: no cover - network/client defensive guard
            errors.append({"source": source, "query": query, "error": str(exc)[:240]})
            return None

    # 1. Missing PMIDs -> NCBI PubMed (with OpenAlex PMID backstop if PubMed has no record)
    for pmid in extracted["pmids"]:
        if not force_refresh and pmid in cached_pmids:
            already_cached["pmids"].append(pmid)
            continue
        raw = _safe_query("ncbi_pubmed", pmid, limit=1)
        norm = _normalize_pubmed_record(pmid, raw)
        if norm is None:
            oa_raw = _safe_query("openalex", f"PMID:{pmid}", limit=1)
            norm = _normalize_pubmed_record(pmid, oa_raw)
        if norm is not None:
            out_path = atomic_write_json(
                live_root / "pubmed" / f"PMID_{pmid}.json",
                redact_obj(norm),
            )
            fetched["pubmed"].append(pmid)
            written_files.append(str(out_path))

    # 2. Missing NCT IDs -> ClinicalTrials.gov v2
    for nct_id in extracted["ncts"]:
        if not force_refresh and nct_id in cached_ncts:
            already_cached["ncts"].append(nct_id)
            continue
        raw = _safe_query("ctgov", nct_id, limit=1)
        norm = _normalize_ctgov_record(nct_id, raw)
        if norm is not None:
            out_path = atomic_write_json(
                live_root / "trials" / f"{nct_id}.json",
                redact_obj(norm),
            )
            fetched["ctgov"].append(nct_id)
            written_files.append(str(out_path))

    # 3. Cited DOIs -> OpenAlex
    for doi in extracted["dois"]:
        raw = _safe_query("openalex", doi, limit=1)
        norm = _normalize_openalex_record(doi, raw)
        if norm is not None:
            slug = _safe_slug(doi)
            out_path = atomic_write_json(
                live_root / "openalex" / f"live_openalex_{slug}.json",
                redact_obj(norm),
            )
            fetched["openalex"].append(doi)
            written_files.append(str(out_path))

    # 4. Cited drugs -> openFDA label (+ FAERS when relevant)
    for drug in extracted["drugs"]:
        slug = _safe_slug(drug)
        if not force_refresh and slug in cached_fda_drugs:
            already_cached["drugs"].append(drug)
        else:
            raw = _safe_query("openfda_label", drug, limit=2)
            if _has_substantive_generic_payload(raw):
                out_path = atomic_write_json(
                    live_root / "openfda" / f"live_fda_{slug}_label.json",
                    redact_obj({"drug": drug, "source": "openfda_label", "payload": raw}),
                )
                fetched["openfda_label"].append(drug)
                written_files.append(str(out_path))

    for drug in extracted["faers_drugs"]:
        slug = _safe_slug(drug)
        raw = _safe_query("openfda_faers", drug, limit=5)
        if _has_substantive_generic_payload(raw):
            out_path = atomic_write_json(
                live_root / "openfda" / f"live_fda_{slug}_faers.json",
                redact_obj({"drug": drug, "source": "openfda_faers", "payload": raw}),
            )
            fetched["openfda_faers"].append(drug)
            written_files.append(str(out_path))

    # 5. Explicitly referenced ClinVar genes/variants
    for gene_q in extracted["genes"]:
        # Pull ClinVar live only for explicit ClinVar citations or top-priority pharmacogenes/cancer genes
        raw = _safe_query("ncbi_clinvar", gene_q, limit=5)
        if _has_substantive_generic_payload(raw):
            slug = _safe_slug(gene_q)
            out_path = atomic_write_json(
                live_root / "clinvar" / f"live_clinvar_{slug}.json",
                redact_obj({"query": gene_q, "source": "ncbi_clinvar", "payload": raw}),
            )
            fetched["clinvar"].append(gene_q)
            written_files.append(str(out_path))

    # 6. Cited UniProt accessions -> UniProtKB (stored under live_bio_cache/uniprot/<ACC>.json)
    for acc in extracted.get("uniprot_accessions") or ():
        acc_up = acc.strip().upper()
        if not force_refresh and acc_up in cached_uniprot:
            already_cached["uniprot"].append(acc_up)
            continue
        raw = _safe_query("uniprot", acc_up, limit=1)
        norm = _normalize_uniprot_record(acc_up, raw)
        if norm is not None:
            out_path = atomic_write_json(
                live_dir / "uniprot" / f"{acc_up}.json",
                redact_obj(norm),
            )
            fetched["uniprot"].append(acc_up)
            written_files.append(str(out_path))

    # 7. Cited v0.3.0 precision-oncology & supplemental read-only bio-query sources
    # (dailymed, ensembl_vep, civic, cpic, clinpgx, cbioportal, nci_trials, gnomad, gtex, europepmc)
    for extra_src in _V030_EXTRA_PULL_SOURCES:
        for q_val in extracted.get(extra_src) or ():
            q_clean = str(q_val).strip()
            if not q_clean:
                continue
            raw = _safe_query(extra_src, q_clean, limit=3)
            if _has_substantive_generic_payload(raw):
                slug = _safe_slug(q_clean)
                out_path = atomic_write_json(
                    live_root / extra_src / f"live_{extra_src}_{slug}.json",
                    redact_obj({"query": q_clean, "source": extra_src, "payload": raw}),
                )
                fetched[extra_src].append(q_clean)
                written_files.append(str(out_path))

    summary = {
        "live_cache_dir": str(live_dir),
        "merged_frozen_files": merged_frozen_files,
        "offline_skipped": active_fetcher is None,
        "extracted": extracted,
        "already_cached": already_cached,
        "fetched": fetched,
        "written_files": written_files,
        "errors": errors,
    }
    return redact_obj(summary)


def _extract_neutral_case_entities(case_baseline: Mapping[str, Any]) -> dict[str, list[str]]:
    """Extract neutral disease, medication, gene, and variant queries strictly from `case_baseline.json`."""
    conditions: list[str] = []
    for cond in case_baseline.get("conditions") or ():
        if isinstance(cond, Mapping):
            txt = str(cond.get("text") or cond.get("name") or "").strip()
            if txt:
                _append_unique(conditions, txt)

    drugs: list[str] = []
    for bucket_key, field_names in (("medications", ("text", "name")), ("treatments", ("name", "text"))):
        for item in case_baseline.get(bucket_key) or ():
            if not isinstance(item, Mapping):
                continue
            raw_name = next(
                (str(item.get(fn) or "").strip() for fn in field_names if str(item.get(fn) or "").strip()),
                "",
            )
            if not raw_name:
                continue
            low = raw_name.lower()
            # Keep pharmacologic drug agents (skip generic vaccine phrases that aren't openFDA drugs)
            if "vaccine" in low:
                continue
            norm = _normalize_drug_name(raw_name)
            if norm:
                _append_unique(drugs, norm)

    genes: list[str] = []
    variants: list[str] = []
    for gr in case_baseline.get("geneticResults") or ():
        if not isinstance(gr, Mapping):
            continue
        if isinstance(gr.get("variants"), list):
            for var in gr["variants"]:
                if not isinstance(var, Mapping):
                    continue
                sym = str(var.get("gene") or var.get("symbol") or "").strip().upper()
                if sym in _KNOWN_GENES:
                    _append_unique(genes, sym)
                    v_tok = str(
                        var.get("variant") or var.get("protein_change") or var.get("change") or var.get("hgvs") or ""
                    ).strip()
                    if v_tok:
                        _append_unique(variants, f"{sym} {v_tok}")
            continue
        txt = str(gr.get("text") or "").strip()
        if not txt:
            continue
        m_gene = re.match(r"^([A-Z][A-Z0-9-]{1,9})\b", txt)
        if m_gene:
            sym = m_gene.group(1)
            if sym in _KNOWN_GENES:
                _append_unique(genes, sym)
                if re.search(r"\bp\.\(?[A-Za-z0-9*]+\)?", txt):
                    _append_unique(variants, txt)

    return {
        "conditions": conditions[:3],
        "drugs": drugs[:5],
        "genes": genes[:8],
        "variants": variants[:6],
    }


def pull_case_live_enrichment(
    dataset_dir: str | Path,
    live_cache_dir: str | Path,
    fetcher: Optional[Any] = None,
    *,
    include_alphagenome: bool = False,
    alphagenome_queries: Optional[Sequence[str]] = None,
    offline_only: Optional[bool] = None,
) -> dict[str, Any]:
    """Optional pre-run live refresh strictly from neutral entities in `case_baseline.json`.

    CONTAMINATION GUARD: Reads ONLY `<dataset_dir>/case_baseline.json`. NEVER opens,
    imports, or inspects `gold_rubric.json` or any rubric answer keys.
    """
    ds = Path(dataset_dir)
    baseline_path = ds / "case_baseline.json"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Neutral case_baseline.json not found in dataset_dir: {baseline_path}")

    case_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(case_baseline, Mapping):
        raise ValueError(f"Invalid case_baseline.json object at {baseline_path}")

    entities = _extract_neutral_case_entities(case_baseline)
    live_dir = Path(live_cache_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    enrich_root = live_dir / "live_fetched" / "case_enrichment"

    resolved_offline = (
        offline_only
        if offline_only is not None
        else (os.environ.get("NO_NETWORK", "").strip() == "1" and fetcher is None)
    )
    active_fetcher = fetcher
    if active_fetcher is None and not resolved_offline:
        active_fetcher = _instantiate_default_fetcher(live_dir, offline_only=False)

    pulled: dict[str, list[str]] = {
        "openfda_label": [],
        "openfda_faers": [],
        "ncbi_pubmed": [],
        "openalex": [],
        "ncbi_clinvar": [],
        "ctgov": [],
        "alphagenome": [],
    }
    written_files: list[str] = []
    errors: list[dict[str, str]] = []

    def _run_and_save(
        source: str,
        query: str,
        subdir: str,
        filename_prefix: str,
        limit: int = 5,
        *,
        exact_filename: Optional[str] = None,
    ) -> None:
        if active_fetcher is None:
            return
        try:
            raw = active_fetcher.query(source, query, limit=limit)
        except Exception as exc:  # pragma: no cover - defensive guard
            errors.append({"source": source, "query": query, "error": str(exc)[:240]})
            return
        if not _has_substantive_generic_payload(raw):
            return
        slug = _safe_slug(query)
        filename = exact_filename if exact_filename else f"{filename_prefix}_{slug}.json"
        out_path = atomic_write_json(
            enrich_root / subdir / filename,
            redact_obj({"source": source, "query": query, "payload": raw}),
        )
        pulled[source].append(query)
        written_files.append(str(out_path))

    primary_condition = entities["conditions"][0] if entities["conditions"] else "glioma"
    # Strip parenthetical acronyms (e.g. "(PDAC)") before selecting the concise disease keyword.
    cond_clean = re.sub(r"\s*\([^)]*\)\s*", " ", primary_condition).strip() or primary_condition
    cond_short = cond_clean.split()[-1].strip(".,;:") if len(cond_clean.split()) > 2 else cond_clean

    # 1. openFDA label & FAERS for active patient medications (e.g. vorasidenib)
    for drug in entities["drugs"]:
        drug_slug = _safe_slug(drug)
        _run_and_save(
            "openfda_label",
            drug,
            "openfda",
            f"live_fda_{drug_slug}_label",
            limit=2,
            exact_filename=f"live_fda_{drug_slug}_label.json",
        )
        _run_and_save(
            "openfda_faers",
            drug,
            "openfda",
            f"live_fda_{drug_slug}_faers",
            limit=5,
            exact_filename=f"live_fda_{drug_slug}_faers.json",
        )

    # 2. Neutral PubMed & OpenAlex queries derived strictly from baseline drug/genes + condition
    lit_queries: list[str] = []
    for drug in entities["drugs"][:2]:
        _append_unique(lit_queries, f"{drug} {cond_short}")
    for gene in entities["genes"][:3]:
        _append_unique(lit_queries, f"{gene} {cond_short}")
    for q in lit_queries[:4]:
        _run_and_save("ncbi_pubmed", q, "pubmed", "live_pubmed_query", limit=5)
        _run_and_save("openalex", q, "openalex", "live_openalex_query", limit=5)

    # 3. Neutral ClinVar queries strictly from variants listed in geneticResults
    for var_q in entities["variants"][:4]:
        _run_and_save("ncbi_clinvar", var_q, "clinvar", "live_clinvar", limit=5)

    # 4. Neutral ClinicalTrials.gov v2 queries strictly from baseline condition + drug/genes
    trial_queries: list[str] = []
    for drug in entities["drugs"][:1]:
        _append_unique(trial_queries, f"{drug} {cond_short}")
    for gene in entities["genes"][:2]:
        _append_unique(trial_queries, f"{gene} {cond_short}")
    for tq in trial_queries[:3]:
        _run_and_save("ctgov", tq, "trials", "live_ctgov_query", limit=5)

    # 5. Optional AlphaGenome lookup ONLY when explicitly requested with valid GRCh38 coordinates
    # (either via `alphagenome_queries` or explicit GRCh38 coordinates found in `case_baseline.json`).
    ag_queries: list[str] = [str(q).strip() for q in (alphagenome_queries or ()) if str(q).strip()]
    if include_alphagenome and not ag_queries:
        grch38_re = re.compile(r"\bchr(?:[1-9]|1\d|2[0-2]|X|Y)[:\-]\d+[:\-][ACGT]+[:\-][ACGT]+\b", re.IGNORECASE)
        for m in grch38_re.finditer(json.dumps(case_baseline, ensure_ascii=False)):
            _append_unique(ag_queries, m.group(0))
            if len(ag_queries) >= 4:
                break
    if ag_queries:
        for ag_q in ag_queries:
            _run_and_save("alphagenome", ag_q, "alphagenome", "live_alphagenome", limit=1)

    summary = {
        "dataset_dir": str(ds),
        "live_cache_dir": str(live_dir),
        "sources_read": [str(baseline_path)],
        "offline_skipped": active_fetcher is None,
        "neutral_entities": entities,
        "pulled": pulled,
        "written_files": written_files,
        "errors": errors,
    }
    return redact_obj(summary)
