"""Stage 6B blind clean-room numeric re-computation verifier.

Independently re-computes numerical claims from raw quantitative inputs without
trusting cached prose or upstream summary numbers:
  (a) PharmacologyGateResult: ``cmax_u_nm / potency_nm`` vs ``cmax_u_to_potency_ratio``
      (and 0-ATP occupancy upper bound when populated), recursively across
      combination ``component_gates``.
  (b) LabSeriesAudit: all-time min/max, yearly min/max, standard half-year
      sub-windows, and exact draw counts directly from raw normalized lab draws.
  (c) FAERS pharmacovigilance panels: 2x2 PRR & ROR recomputation plus BH-FDR
      bounds (``0 <= q <= 1``), ``q >= p``, and monotonicity across sorted p-values.
  (d) CoverageManifest accounting invariants: ``docs_extracted <= docs_total``,
      ``docs_ocr_fallback <= docs_total``, ``tables_downloaded <= tables_total``,
      ``tables_downloaded + unique(tables_413_capped) <= tables_total``, and
      explicit accounting of all checksum failures.
  (e) Clinical calculators (Wave 1): independent blind recomputation of
      Albumin-corrected Calcium, Cockcroft-Gault CrCl, Mosteller BSA,
      Carboplatin Calvert AUC dose (with 125 mL/min FDA/GOG GFR cap),
      NCI-ODWG Hepatic Dysfunction Group (exact categorical match), and
      Child-Pugh score/class when present in CaseLedger or calculator payloads.
  (f) Serial radiologic response criteria (Wave 3): independent blind recomputation
      of RECIST 1.1, iRECIST (iUPD/iCPD), RANO 2.0, and Lugano SLD/SPD,
      ``pct_change_from_baseline``, ``pct_change_from_nadir``,
      ``abs_change_from_nadir_mm``, and categorical ``response_call`` directly from
      raw ``CaseLedger.lesion_measurements``.

Enforces strict <= 0.1% relative tolerance (``0.001``) matching
``PreflightReport.cleanroom_max_rel_diff <= 0.001`` in ``contracts.py``.
"""

from __future__ import annotations

from datetime import date
import math
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from patient_harness.ingest.lab_normalizer import (
    LabNormalizer,
    NormalizedLabBundle,
    parse_lab_date,
    parse_raw_lab_value,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    LabSeriesAudit,
    PharmacologyGateResult,
    ResponseAssessmentRecord,
    ResponseCriteriaSystem,
    SerialLesionRecord,
)

DEFAULT_CLEANROOM_TOLERANCE: float = 0.001
_MONOTONICITY_EPS: float = 1e-12
_ROUND4_MATCH_EPS: float = 1e-12
_CR_EPS: float = 1e-9

CheckCategory = Literal[
    "pharmacology",
    "lab_audit",
    "ctcae_grade",
    "faers",
    "coverage_manifest",
    "clinical_calculator",
    "response_criteria",
    "statistical_bound",
]


class CleanRoomCheckItem(BaseModel):
    """Single deterministic check evaluated during Stage 6B clean-room recomputation."""

    model_config = ConfigDict(allow_inf_nan=False)

    check_id: str
    category: CheckCategory
    entity: str
    metric: str
    reported_value: Optional[float] = None
    expected_value: Optional[float] = None
    rel_diff: float = Field(default=0.0, ge=0.0)
    tolerance: float = Field(default=DEFAULT_CLEANROOM_TOLERANCE, ge=0.0)
    passed: bool
    reason: str = ""


class CleanRoomReport(BaseModel):
    """Aggregate result of Stage 6B blind clean-room numeric re-computation."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    max_rel_diff: float = Field(default=0.0, ge=0.0)
    tolerance: float = Field(default=DEFAULT_CLEANROOM_TOLERANCE, ge=0.0)
    checks_run: int = Field(default=0, ge=0)
    failed_checks: list[CleanRoomCheckItem] = Field(default_factory=list)
    raw_labs_independent: bool = True
    summary: str = ""

    @model_validator(mode="after")
    def enforce_pass_invariant(self) -> "CleanRoomReport":
        if self.passed and (self.failed_checks or self.max_rel_diff > self.tolerance):
            raise ValueError(
                "CleanRoomReport.passed=True forbidden when failed_checks is non-empty "
                f"or max_rel_diff ({self.max_rel_diff}) > tolerance ({self.tolerance})"
            )
        return self


def compute_rel_diff(reported: float, expected: float) -> float:
    """Compute non-negative relative difference ``|reported - expected| / |expected|``.

    Handles zero expected values safely without division-by-zero or non-finite floats.
    """
    rep = float(reported)
    exp = float(expected)
    if not (math.isfinite(rep) and math.isfinite(exp)):
        return 1.0
    if rep == exp:
        return 0.0
    denom = abs(exp)
    if denom == 0.0:
        return max(1.0, abs(rep))
    return abs(rep - exp) / denom


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _canonical_lab_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").strip().lower())


def _safe_float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    try:
        fval = float(str(value).strip().replace(",", ""))
        return fval if math.isfinite(fval) else None
    except (TypeError, ValueError):
        return None


def _safe_int_or_none(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_draw_entry(entry: Any) -> Optional[tuple[date, Optional[float]]]:
    """Extract ``(draw_date, numeric_value_or_None)`` from a LabDraw, object, or dict."""
    if isinstance(entry, Mapping):
        raw_dt = (
            entry.get("draw_date")
            or entry.get("date")
            or entry.get("collected_date")
            or entry.get("collectionDate")
        )
        if raw_dt is None:
            return None
        try:
            dt = parse_lab_date(raw_dt)
        except (TypeError, ValueError):
            return None

        val_num: Optional[float] = None
        if "value_num" in entry and entry.get("value_num") is not None:
            val_num = _safe_float_or_none(entry.get("value_num"))
        else:
            raw_val = entry.get("value", entry.get("result", entry.get("value_raw")))
            if raw_val is not None:
                _, parsed_num, _ = parse_raw_lab_value(raw_val)
                val_num = parsed_num
        return dt, val_num

    raw_dt = getattr(entry, "draw_date", None) or getattr(entry, "date", None)
    if raw_dt is None:
        return None
    try:
        dt = parse_lab_date(raw_dt)
    except (TypeError, ValueError):
        return None
    raw_num = getattr(entry, "value_num", None)
    if raw_num is not None:
        val_num = _safe_float_or_none(raw_num)
    else:
        raw_val = getattr(entry, "value", None)
        if raw_val is None:
            raw_val = getattr(entry, "value_raw", None)
        _, val_num, _ = parse_raw_lab_value(raw_val)
    return dt, val_num


def _extract_raw_lab_series_map(
    normalized_labs: Any,
) -> dict[str, list[tuple[date, Optional[float]]]]:
    """Normalize diverse raw lab inputs into ``{canonical_key: [(draw_date, value_num), ...]}``.

    Accepts:
      - ``NormalizedLabBundle``
      - ``Mapping[str, NormalizedLabSeries | Sequence[LabDraw | Mapping]]``
      - ``Sequence[NormalizedLabSeries]``
      - ``Sequence[NormalizedLabRecord | Mapping[str, Any]]`` (flat normalized records)
    """
    grouped: dict[str, list[tuple[date, Optional[float]]]] = {}

    def _add_series_draws(name: str, draws: Sequence[Any]) -> None:
        key = _canonical_lab_key(name)
        if not key:
            return
        bucket = grouped.setdefault(key, [])
        for draw in draws:
            parsed = _parse_draw_entry(draw)
            if parsed is not None:
                bucket.append(parsed)

    if isinstance(normalized_labs, NormalizedLabBundle) or (
        hasattr(normalized_labs, "series") and isinstance(getattr(normalized_labs, "series"), Mapping)
    ):
        series_map: Mapping[str, Any] = getattr(normalized_labs, "series")
        for s_key, s_obj in series_map.items():
            draws = getattr(s_obj, "draws", None)
            if draws is None and isinstance(s_obj, Mapping):
                draws = s_obj.get("draws", [])
            if draws is None:
                continue
            canon = getattr(s_obj, "canonical_name", None) or str(s_key)
            _add_series_draws(str(canon), list(draws))
            alt_key = _canonical_lab_key(str(s_key))
            canon_key = _canonical_lab_key(str(canon))
            if alt_key and alt_key != canon_key and canon_key in grouped:
                grouped.setdefault(alt_key, list(grouped[canon_key]))
        return grouped

    if isinstance(normalized_labs, Mapping):
        for s_key, s_val in normalized_labs.items():
            if hasattr(s_val, "draws"):
                canon = getattr(s_val, "canonical_name", None) or str(s_key)
                _add_series_draws(str(canon), list(getattr(s_val, "draws")))
            elif isinstance(s_val, Sequence) and not isinstance(s_val, (str, bytes)):
                _add_series_draws(str(s_key), list(s_val))
        return grouped

    if isinstance(normalized_labs, Sequence) and not isinstance(normalized_labs, (str, bytes)):
        normalizer: Optional[LabNormalizer] = None
        for item in normalized_labs:
            if hasattr(item, "draws") and hasattr(item, "canonical_name"):
                _add_series_draws(str(getattr(item, "canonical_name")), list(getattr(item, "draws")))
                continue
            raw_name: Optional[str] = None
            has_explicit_canonical = False
            if isinstance(item, Mapping):
                if item.get("canonical_name"):
                    raw_name = str(item["canonical_name"])
                    has_explicit_canonical = True
                else:
                    raw_name = str(
                        item.get("analyte")
                        or item.get("test_name")
                        or item.get("name")
                        or item.get("test")
                        or item.get("label")
                        or ""
                    )
            else:
                if getattr(item, "canonical_name", None):
                    raw_name = str(getattr(item, "canonical_name"))
                    has_explicit_canonical = True
                else:
                    raw_name = str(
                        getattr(item, "analyte", None)
                        or getattr(item, "test_name", None)
                        or getattr(item, "name", None)
                        or ""
                    )
            if not raw_name or not raw_name.strip():
                continue
            if not has_explicit_canonical:
                if normalizer is None:
                    normalizer = LabNormalizer()
                resolved_name, _ = normalizer.resolve_canonical_name(raw_name)
                target_name = resolved_name
            else:
                target_name = raw_name
            parsed = _parse_draw_entry(item)
            if parsed is not None:
                grouped.setdefault(_canonical_lab_key(target_name), []).append(parsed)
        return grouped

    raise TypeError(
        f"Unsupported normalized_labs type for Stage 6B cleanroom recomputation: "
        f"{type(normalized_labs).__name__}"
    )


def _iter_pharmacology_gates(
    ledger: CaseLedger,
) -> list[tuple[str, PharmacologyGateResult]]:
    """Collect every PharmacologyGateResult in CaseLedger including nested component_gates."""
    gates: list[tuple[str, PharmacologyGateResult]] = []

    def _walk(prefix: str, gate: PharmacologyGateResult) -> None:
        entity = f"{prefix}:{gate.candidate_name}"
        gates.append((entity, gate))
        for comp in gate.component_gates:
            _walk(entity, comp)

    for hyp in ledger.actionable_hypotheses:
        if hyp.pharmacology_gate is not None:
            _walk(hyp.hypothesis_id, hyp.pharmacology_gate)
    return gates


def _extract_faers_row(item: Any, idx: int) -> dict[str, Any]:
    """Normalize a FaersTermResult or dict row into a uniform dictionary."""
    if hasattr(item, "model_dump"):
        raw: Mapping[str, Any] = item.model_dump(mode="python")
    elif isinstance(item, Mapping):
        raw = item
    else:
        raw = {
            "preferred_term": getattr(item, "preferred_term", None),
            "a_drug_event": getattr(item, "a_drug_event", None),
            "b_drug_other": getattr(item, "b_drug_other", None),
            "c_other_event": getattr(item, "c_other_event", None),
            "d_other_other": getattr(item, "d_other_other", None),
            "prr": getattr(item, "prr", None),
            "ror": getattr(item, "ror", None),
            "p_value": getattr(item, "p_value", None),
            "bh_fdr": getattr(item, "bh_fdr", None),
            "drug": getattr(item, "drug", None) or getattr(item, "drug_name", None),
        }

    def _first_non_none(*keys: str) -> Any:
        for k in keys:
            if k in raw and raw[k] is not None:
                return raw[k]
        return None

    pt = str(raw.get("preferred_term") or raw.get("pt") or raw.get("term") or f"faers_row_{idx}").strip()
    a = _safe_int_or_none(_first_non_none("a_drug_event", "a"))
    b = _safe_int_or_none(_first_non_none("b_drug_other", "b"))
    c = _safe_int_or_none(_first_non_none("c_other_event", "c"))
    d = _safe_int_or_none(_first_non_none("d_other_other", "d"))
    has_2x2 = (
        all(k in raw and raw[k] is not None for k in ("a_drug_event", "b_drug_other", "c_other_event", "d_other_other"))
        or all(k in raw and raw[k] is not None for k in ("a", "b", "c", "d"))
        or all(v is not None for v in (a, b, c, d))
    )

    raw_prr = raw.get("prr")
    raw_ror = raw.get("ror")
    raw_p = _first_non_none("p_value", "pval")
    raw_q = _first_non_none("bh_fdr", "q_value", "fdr", "q")
    drug_group = str(raw.get("drug") or raw.get("drug_name") or "").strip().lower()

    return {
        "pt": pt,
        "has_2x2": has_2x2,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "raw_prr": raw_prr,
        "raw_ror": raw_ror,
        "raw_p": raw_p,
        "raw_q": raw_q,
        "drug_group": drug_group,
    }


def _faers_ratio_rel_diff(reported: float, expected_raw: float) -> float:
    """Compute rel_diff for PRR/ROR, treating exact 4-decimal rounding as zero drift."""
    if not (math.isfinite(reported) and math.isfinite(expected_raw)):
        return 1.0
    if abs(reported - round(expected_raw, 4)) <= _ROUND4_MATCH_EPS:
        return 0.0
    return compute_rel_diff(reported, expected_raw)


def _to_plain_mapping(obj: Any) -> Optional[dict[str, Any]]:
    """Convert a Pydantic model or Mapping into a plain dict without importing lab_forensics."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        dumped = obj.model_dump(mode="python")
        return dict(dumped) if isinstance(dumped, Mapping) else None
    if isinstance(obj, Mapping):
        return dict(obj)
    return None


def _infer_calculator_type(item: Mapping[str, Any], hint_key: str = "") -> Optional[str]:
    explicit = str(item.get("calculator_type") or "").strip().lower()
    if explicit in {
        "albumin_corrected_calcium",
        "cockcroft_gault_crcl",
        "mosteller_bsa",
        "carboplatin_calvert_auc",
        "nci_odwg_hepatic",
        "child_pugh",
    }:
        return explicit

    hk = hint_key.strip().lower()
    if hk in {
        "albumin_corrected_calcium",
        "corrected_calcium",
        "corrected_calcium_series",
    }:
        return "albumin_corrected_calcium"
    if hk in {"cockcroft_gault_crcl", "cockcroft_gault", "crcl"}:
        return "cockcroft_gault_crcl"
    if hk in {"mosteller_bsa", "bsa"}:
        return "mosteller_bsa"
    if hk in {"carboplatin_calvert_auc", "carboplatin_calvert", "carboplatin_calvert_checks", "calvert"}:
        return "carboplatin_calvert_auc"
    if hk in {"nci_odwg_hepatic", "nci_odwg", "odwg"}:
        return "nci_odwg_hepatic"
    if hk in {"child_pugh"}:
        return "child_pugh"

    keys = set(item.keys())
    if ({"corrected_calcium_mg_dl", "ca_corr"} & keys) and ({"albumin_g_dl", "albumin"} & keys):
        return "albumin_corrected_calcium"
    if ({"crcl_ml_min", "crcl"} & keys) and ({"serum_cr_mg_dl", "creatinine_mg_dl", "cr_mg_dl"} & keys):
        return "cockcroft_gault_crcl"
    if ({"bsa_m2", "bsa"} & keys) and ("height_cm" in keys) and ("weight_kg" in keys):
        return "mosteller_bsa"
    if ("target_auc" in keys) and ({"gfr_ml_min", "gfr"} & keys):
        return "carboplatin_calvert_auc"
    if ({"odwg_group", "hepatic_group"} & keys) and ({"total_bilirubin_mg_dl", "tbil_mg_dl", "tbil"} & keys):
        return "nci_odwg_hepatic"
    if "child_pugh_class" in keys and "total_score" in keys:
        return "child_pugh"
    return None


def _collect_clinical_calculator_payloads(
    ledger: CaseLedger,
    clinical_calculators: Optional[Any],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Collect ``(calc_type, entity_label, payload_dict)`` from explicit inputs and CaseLedger."""
    collected: list[tuple[str, str, dict[str, Any]]] = []
    seen_signatures: set[tuple[str, tuple[tuple[str, str], ...]]] = set()

    def _add(calc_type: str, label: str, payload: Mapping[str, Any]) -> None:
        # Deduplicate identical dicts (e.g. corrected_calcium also appearing in corrected_calcium_series)
        sig_items = tuple(
            sorted(
                (str(k), repr(v))
                for k, v in payload.items()
                if not isinstance(v, (list, dict))
            )
        )
        sig = (calc_type, sig_items)
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)
        collected.append((calc_type, label, dict(payload)))

    def _walk(obj: Any, hint_key: str = "") -> None:
        if obj is None:
            return
        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for idx, elem in enumerate(obj, start=1):
                _walk(elem, hint_key=f"{hint_key}[{idx}]" if hint_key else f"calc_{idx}")
            return

        as_map = _to_plain_mapping(obj)
        if as_map is None:
            return

        base_hint = hint_key.split("[", 1)[0]
        direct_type = _infer_calculator_type(as_map, hint_key=base_hint)
        if direct_type is not None:
            label = hint_key or direct_type
            _add(direct_type, label, as_map)
            return

        # Container / report mapping (e.g. OncologyPharmacyCalculatorReport or dict keyed by calculator name)
        container_keys = (
            "corrected_calcium",
            "corrected_calcium_series",
            "albumin_corrected_calcium",
            "cockcroft_gault_crcl",
            "cockcroft_gault",
            "mosteller_bsa",
            "bsa",
            "carboplatin_calvert_checks",
            "carboplatin_calvert_auc",
            "carboplatin_calvert",
            "nci_odwg_hepatic",
            "nci_odwg",
            "child_pugh",
            "clinical_calculators",
        )
        matched_container = False
        for ck in container_keys:
            if ck in as_map and as_map[ck] is not None:
                matched_container = True
                _walk(as_map[ck], hint_key=ck)
        if not matched_container:
            for k, v in as_map.items():
                if isinstance(v, (Mapping, Sequence)) and not isinstance(v, (str, bytes)):
                    _walk(v, hint_key=str(k))
                elif hasattr(v, "model_dump"):
                    _walk(v, hint_key=str(k))

    if clinical_calculators is not None:
        _walk(clinical_calculators)

    # Also inspect optional attributes attached to CaseLedger (forwards-compatible with Wave 1B wiring)
    for attr_name in ("clinical_calculators", "pharmacy_calculator_report"):
        attached = getattr(ledger, attr_name, None)
        if attached is not None:
            _walk(attached)
    extra = getattr(ledger, "model_extra", None)
    if isinstance(extra, Mapping):
        for attr_name in ("clinical_calculators", "pharmacy_calculator_report"):
            if attr_name in extra and extra[attr_name] is not None:
                _walk(extra[attr_name])
    for finding in ledger.imaging_and_pathology_findings:
        if isinstance(finding.measurements, Mapping) and "calculator_type" in finding.measurements:
            _walk(finding.measurements, hint_key=finding.finding_id)

    return collected


# ---------------------------------------------------------------------------
# Pure First-Principles Clean-Room Math Helpers (ZERO shared forensics imports)
# ---------------------------------------------------------------------------


def cleanroom_fisher_exact_p(
    a: int,
    b: int,
    c: int,
    d: int,
    *,
    alternative: Literal["greater", "less", "two-sided"] = "greater",
) -> float:
    """Compute exact Fisher 2x2 hypergeometric p-value from first principles using `math.lgamma`."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"2x2 counts must be >= 0, got ({a}, {b}, {c}, {d})")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    n = r1 + r2
    if n == 0:
        return 1.0

    k_min = max(0, c1 - r2)
    k_max = min(r1, c1)
    log_denom = math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(c2 + 1)

    def _log_pmf(k: int) -> float:
        b_k = r1 - k
        c_k = c1 - k
        d_k = r2 - c_k
        return (
            math.lgamma(r1 + 1)
            - math.lgamma(k + 1)
            - math.lgamma(b_k + 1)
            + math.lgamma(r2 + 1)
            - math.lgamma(c_k + 1)
            - math.lgamma(d_k + 1)
            - log_denom
        )

    if alternative == "greater":
        ks = range(a, k_max + 1)
    elif alternative == "less":
        ks = range(k_min, a + 1)
    else:
        obs_lp = _log_pmf(a)
        ks = [k for k in range(k_min, k_max + 1) if _log_pmf(k) <= obs_lp + 1e-12]

    lps = [_log_pmf(k) for k in ks]
    if not lps:
        return 0.0
    m_lp = max(lps)
    total = math.exp(m_lp) * sum(math.exp(lp - m_lp) for lp in lps)
    return float(min(1.0, max(0.0, total)))


def cleanroom_benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute exact Benjamini-Hochberg step-up FDR q-values from first principles."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda t: t[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_minus_1 in range(m - 1, -1, -1):
        rank = rank_minus_1 + 1
        _, p_val = indexed[rank_minus_1]
        raw_q = (p_val * m) / float(rank)
        running_min = min(running_min, raw_q)
        q_sorted[rank_minus_1] = min(1.0, max(0.0, running_min))
    out = [0.0] * m
    for pos, (orig_idx, _) in enumerate(indexed):
        out[orig_idx] = q_sorted[pos]
    return out


def cleanroom_clopper_pearson_upper(
    k: int,
    n: int,
    *,
    alpha: float = 0.05,
    one_sided: bool = False,
) -> float:
    """Compute exact Clopper-Pearson binomial upper confidence bound via log-binomial bisection."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Invalid alpha={alpha}")
    if k == n:
        return 1.0
    tail_alpha = alpha if one_sided else (alpha / 2.0)
    if k == 0:
        return float(1.0 - (tail_alpha ** (1.0 / float(n))))

    def _binom_cdf(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        lp = math.log(p)
        lq = math.log(1.0 - p)
        lgn = math.lgamma(n + 1)
        terms = [
            lgn - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq
            for j in range(0, k + 1)
        ]
        mx = max(terms)
        return math.exp(mx) * sum(math.exp(t - mx) for t in terms)

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(mid) > tail_alpha:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def cleanroom_grade_ctcae_v5_draw(
    analyte: str,
    value: float,
    *,
    uln: Optional[float] = None,
    lln: Optional[float] = None,
    baseline: Optional[float] = None,
    comparator: Optional[str] = None,
) -> int:
    """First-principles CTCAE v5.0 single-draw grader including abnormal-baseline liver rules."""
    key = re.sub(r"[^a-z0-9]+", "_", (analyte or "").strip().lower()).strip("_")
    comp = (comparator or "").strip()
    eff_val = float(value) + (1e-6 if comp == ">" else (-1e-6 if comp == "<" else 0.0))

    if key in {"alt", "alanine_aminotransferase", "sgpt", "ast", "aspartate_aminotransferase", "sgot"}:
        eff_uln = float(uln) if (uln is not None and uln > 0) else 40.0
        abnormal_base = baseline is not None and baseline > eff_uln
        ref = float(baseline) if abnormal_base else eff_uln
        ratio = eff_val / ref
        if ratio > 20.0:
            return 4
        if ratio > 5.0:
            return 3
        if ratio > 3.0:
            return 2
        if abnormal_base:
            return 1 if ratio > 1.5 else 0
        return 1 if eff_val > eff_uln else 0

    if key in {"alp", "alkaline_phosphatase"}:
        eff_uln = float(uln) if (uln is not None and uln > 0) else 120.0
        abnormal_base = baseline is not None and baseline > eff_uln
        ref = float(baseline) if abnormal_base else eff_uln
        ratio = eff_val / ref
        if ratio > 20.0:
            return 4
        if ratio > 5.0:
            return 3
        if ratio > 2.5:
            return 2
        if abnormal_base:
            return 1 if ratio > 2.0 else 0
        return 1 if eff_val > eff_uln else 0

    if key in {"total_bilirubin", "bilirubin", "tbil"}:
        eff_uln = float(uln) if (uln is not None and uln > 0) else 1.2
        abnormal_base = baseline is not None and baseline > eff_uln
        ref = float(baseline) if abnormal_base else eff_uln
        ratio = eff_val / ref
        if ratio > 10.0:
            return 4
        if ratio > 3.0:
            return 3
        if ratio > 1.5:
            return 2
        return 1 if ratio > 1.0 else 0

    if key in {"potassium", "k"}:
        if eff_val > 7.0 or eff_val < 2.5:
            return 4
        if eff_val > 6.0 or eff_val < 3.0:
            return 3
        if eff_val > 5.5:
            return 2
        eff_lln = float(lln) if (lln is not None and lln > 0) else 3.5
        eff_uln = float(uln) if (uln is not None and uln > 0) else 5.0
        if eff_val > eff_uln or eff_val < eff_lln:
            return 1
        return 0

    if key in {"platelets", "plt"}:
        # Support both /uL (e.g. 45000) and K/uL (e.g. 45)
        plt_ul = eff_val * 1000.0 if eff_val < 1000.0 and (uln is None or uln < 1000.0) else eff_val
        if plt_ul < 25_000.0:
            return 4
        if plt_ul < 50_000.0:
            return 3
        if plt_ul < 75_000.0:
            return 2
        eff_lln = (
            (float(lln) * 1000.0 if float(lln) < 1000.0 else float(lln))
            if (lln is not None and lln > 0)
            else 150_000.0
        )
        return 1 if plt_ul < eff_lln else 0

    if key in {"anc", "neutrophils_absolute", "absolute_neutrophil_count"}:
        anc_ul = eff_val * 1000.0 if eff_val < 100.0 and (uln is None or uln < 100.0) else eff_val
        if anc_ul < 500.0:
            return 4
        if anc_ul < 1000.0:
            return 3
        if anc_ul < 1500.0:
            return 2
        eff_lln = (
            (float(lln) * 1000.0 if float(lln) < 100.0 else float(lln))
            if (lln is not None and lln > 0)
            else 1800.0
        )
        return 1 if anc_ul < eff_lln else 0

    if key in {"hemoglobin", "hgb", "hb"}:
        if eff_val < 6.5:
            return 4
        if eff_val < 8.0:
            return 3
        if eff_val < 10.0:
            return 2
        eff_lln = float(lln) if (lln is not None and lln > 0) else 12.0
        return 1 if eff_val < eff_lln else 0

    if key in {"creatinine", "serum_creatinine", "scr"}:
        eff_uln = float(uln) if (uln is not None and uln > 0) else 1.2
        ratio = eff_val / eff_uln
        if ratio > 6.0:
            return 4
        if ratio > 3.0:
            return 3
        if ratio > 1.5 or (baseline is not None and baseline > 0 and (eff_val / baseline) > 1.5):
            return 2
        return 1 if eff_val > eff_uln else 0

    return 0


# ---------------------------------------------------------------------------
# First-Principles Clean-Room Serial Response Criteria Implementation
# (RECIST 1.1, iRECIST, RANO 2.0, Lugano 2014, PCWG3/OTHER)
# ---------------------------------------------------------------------------

_CR_VALID_SYSTEMS: frozenset[str] = frozenset(
    {"RECIST_1_1", "IRECIST", "RANO_2_0", "LUGANO", "PCWG3", "OTHER"}
)


def _cr_round6(val: float) -> float:
    return round(float(val), 6)


def _cr_norm_system(raw: Optional[str]) -> Optional[ResponseCriteriaSystem]:
    if raw is None:
        return None
    s = str(raw).strip().upper().replace("-", "_").replace(".", "_").replace(" ", "_")
    mapping: dict[str, ResponseCriteriaSystem] = {
        "RECIST": "RECIST_1_1",
        "RECIST11": "RECIST_1_1",
        "RECIST_1_1": "RECIST_1_1",
        "RECIST1_1": "RECIST_1_1",
        "IRECIST": "IRECIST",
        "I_RECIST": "IRECIST",
        "RANO": "RANO_2_0",
        "RANO2": "RANO_2_0",
        "RANO20": "RANO_2_0",
        "RANO_2_0": "RANO_2_0",
        "RANO_2": "RANO_2_0",
        "LUGANO": "LUGANO",
        "LUGANO_2014": "LUGANO",
        "PCWG3": "PCWG3",
        "OTHER": "OTHER",
    }
    if s in mapping:
        return mapping[s]
    if s in _CR_VALID_SYSTEMS:
        return s  # type: ignore[return-value]
    raise ValueError(f"Unsupported cleanroom response criteria_system: {raw!r}")


def _cr_coerce_lesion(item: SerialLesionRecord | Mapping[str, Any]) -> SerialLesionRecord:
    if isinstance(item, SerialLesionRecord):
        return item
    if isinstance(item, Mapping):
        d = dict(item)
        if d.get("criteria_system") is not None:
            d["criteria_system"] = _cr_norm_system(str(d["criteria_system"]))
        return SerialLesionRecord.model_validate(d)
    raise TypeError(f"Unsupported lesion entry type: {type(item).__name__}")


def _cr_organ_bucket(site: Optional[str], lesion_id: str) -> str:
    if not site or not site.strip():
        return f"_unassigned_{lesion_id}"
    s = site.strip().lower()
    for side in ("left ", "right ", "bilateral ", "upper ", "lower ", "middle ", "medial ", "lateral "):
        s = s.replace(side, "")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or f"_unassigned_{lesion_id}"


def _cr_recist_diameter(rec: SerialLesionRecord, *, is_baseline: bool = False) -> Optional[float]:
    tstm = bool(getattr(rec, "too_small_to_measure", False))
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    if rec.is_lymph_node:
        # Pathological lymph nodes MUST be measured along the short axis (RECIST 1.1 Sec 3.1.2)
        if ld is not None and pd is not None:
            val = min(float(ld), float(pd))
        elif pd is not None:
            val = float(pd)
        elif ld is not None and float(ld) == 0.0:
            val = 0.0
        else:
            return 5.0 if (tstm and not is_baseline) else None
        if tstm and not is_baseline and val > 0.0:
            return 5.0
        return val
    if ld is not None:
        val = float(ld)
        if tstm and not is_baseline and val > 0.0:
            return 5.0
        return val
    if tstm and not is_baseline:
        return 5.0
    return None


def _cr_bidim_product(rec: SerialLesionRecord) -> Optional[float]:
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    if ld is not None and pd is not None:
        return float(ld) * float(pd)
    if (ld is not None and float(ld) == 0.0) or (pd is not None and float(pd) == 0.0):
        return 0.0
    return None


def _cr_pct_delta(cur: float, ref: float) -> Optional[float]:
    if not (math.isfinite(cur) and math.isfinite(ref)):
        return None
    if ref == 0.0:
        return 0.0 if cur == 0.0 else None
    return ((cur - ref) / ref) * 100.0


def _cr_non_target_status(non_targets: Sequence[SerialLesionRecord]) -> tuple[bool, bool]:
    """Return `(unequivocal_pd, non_target_persists)` across non-target lesions on a scan."""
    unequivocal_pd = False
    persists = False
    for r in non_targets:
        notes_low = (r.notes or "").lower()
        if "unequivocal" in notes_low and ("pd" in notes_low or "progress" in notes_low):
            unequivocal_pd = True
        if any(tok in notes_low for tok in ("disappeared", "resolved", "complete response", "absent", "cr")):
            continue
        if r.is_lymph_node:
            d = _cr_recist_diameter(r)
            if d is None or d >= 10.0 - _CR_EPS:
                persists = True
        else:
            d = r.longest_diameter_mm
            if d is None or float(d) > 0.0 or bool(getattr(r, "too_small_to_measure", False)):
                persists = True
    return unequivocal_pd, persists


def _cr_eval_recist_or_irecist(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
    criteria: ResponseCriteriaSystem,
) -> list[ResponseAssessmentRecord]:
    is_irecist = criteria == "IRECIST"
    out: list[ResponseAssessmentRecord] = []

    baseline_target_ids: list[str] = []
    baseline_sld: Optional[float] = None
    nadir_sld: Optional[float] = None
    nadir_date: Optional[date] = None

    in_iupd = False
    icpd_locked = False
    iupd_date: Optional[date] = None
    iupd_sld: Optional[float] = None
    iupd_new_ids: set[str] = set()
    iupd_new_target_sum: float = 0.0
    iupd_new_diams: dict[str, float] = {}

    for idx, dt in enumerate(ordered_dates):
        recs = by_date[dt]
        modality = next((r.modality.strip() for r in recs if r.modality and r.modality.strip()), None)
        deauv = [r.deauville_score for r in recs if r.deauville_score is not None]
        suvs = [r.suv_max for r in recs if r.suv_max is not None]
        non_targets = [r for r in recs if (not r.is_target and not r.new_lesion)]
        nt_pd, nt_persists = _cr_non_target_status(non_targets)

        if idx == 0:
            # Select measurable baseline target lesions (max 5 total, max 2 per organ)
            cand_targets: list[tuple[SerialLesionRecord, float]] = []
            all_raw_targets: list[tuple[SerialLesionRecord, float]] = []
            for r in recs:
                if r.is_target and not r.new_lesion:
                    d = _cr_recist_diameter(r, is_baseline=True)
                    if d is not None:
                        all_raw_targets.append((r, d))
                        min_req = 15.0 if r.is_lymph_node else 10.0
                        if d >= min_req - _CR_EPS:
                            cand_targets.append((r, d))
            # If synthetic legacy fixture used sub-threshold lesions only, fall back safely; otherwise enforce >=10/>=15mm
            pool = cand_targets if cand_targets else all_raw_targets
            if len(pool) > 5 or any(
                sum(1 for r, _ in pool if _cr_organ_bucket(r.anatomical_site, r.lesion_id) == _cr_organ_bucket(r0.anatomical_site, r0.lesion_id)) > 2
                for r0, _ in pool
            ):
                pool_sorted = sorted(pool, key=lambda pair: (-pair[1], pair[0].lesion_id))
            else:
                pool_sorted = pool
            selected: list[tuple[SerialLesionRecord, float]] = []
            organ_counts: dict[str, int] = {}
            for r, d in pool_sorted:
                if len(selected) >= 5:
                    break
                org = _cr_organ_bucket(r.anatomical_site, r.lesion_id)
                if organ_counts.get(org, 0) >= 2:
                    continue
                organ_counts[org] = organ_counts.get(org, 0) + 1
                selected.append((r, d))

            baseline_target_ids = [r.lesion_id for r, _ in selected]
            sld = sum(d for _, d in selected) if selected else None
            baseline_sld = sld
            nadir_sld = sld
            nadir_date = dt if sld is not None else None
            out.append(
                ResponseAssessmentRecord(
                    scan_date=dt,
                    criteria_system=criteria,
                    modality=modality,
                    target_lesion_count=len(selected),
                    sld_mm=_cr_round6(sld) if sld is not None else None,
                    baseline_metric=_cr_round6(sld) if sld is not None else None,
                    nadir_metric=_cr_round6(sld) if sld is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=(0.0 if sld is not None else None),
                    pct_change_from_nadir=(0.0 if sld is not None else None),
                    abs_change_from_nadir_mm=(0.0 if sld is not None else None),
                    new_lesion_present=any(r.new_lesion for r in recs),
                    deauville_score=(max(deauv) if deauv else None),
                    max_suv=(_cr_round6(max(suvs)) if suvs else None),
                    response_call="BASELINE",
                    irecist_confirmation_status=("NONE" if is_irecist else None),
                )
            )
            continue

        by_id: dict[str, tuple[SerialLesionRecord, float]] = {}
        for r in recs:
            if r.is_target and not r.new_lesion:
                if not baseline_target_ids or r.lesion_id in baseline_target_ids:
                    d = _cr_recist_diameter(r, is_baseline=False)
                    if d is not None:
                        by_id[r.lesion_id] = (r, d)

        missing_targets = [lid for lid in baseline_target_ids if lid not in by_id]
        target_pairs = list(by_id.values())
        new_recs = [r for r in recs if r.new_lesion]
        new_present = bool(new_recs)
        sld = sum(d for _, d in target_pairs) if target_pairs else None

        # Only update nadir when ALL baseline target lesions were measured on this scan!
        if sld is not None and not missing_targets:
            if nadir_sld is None or sld < nadir_sld:
                nadir_sld = sld
                nadir_date = dt

        pct_base = (
            _cr_pct_delta(sld, baseline_sld)
            if (sld is not None and baseline_sld is not None and not missing_targets)
            else None
        )
        pct_nadir = _cr_pct_delta(sld, nadir_sld) if (sld is not None and nadir_sld is not None) else None
        abs_nadir = (sld - nadir_sld) if (sld is not None and nadir_sld is not None) else None

        sld_pd = (
            pct_nadir is not None
            and abs_nadir is not None
            and pct_nadir >= 20.0 - _CR_EPS
            and abs_nadir >= 5.0 - _CR_EPS
        )
        reappeared_after_cr = (nadir_sld == 0.0 and sld is not None and sld > 0.0)
        recist_pd = new_present or reappeared_after_cr or sld_pd or nt_pd

        all_non_nodal_zero = all(d == 0.0 for r, d in target_pairs if not r.is_lymph_node)
        all_nodes_normal = all(d < 10.0 - _CR_EPS for r, d in target_pairs if r.is_lymph_node)
        is_cr = (
            bool(target_pairs)
            and not missing_targets
            and all_non_nodal_zero
            and all_nodes_normal
            and not new_present
            and not nt_persists
            and not nt_pd
        )
        is_pr = (
            not recist_pd
            and not is_cr
            and not missing_targets
            and (
                (pct_base is not None and pct_base <= -30.0 + _CR_EPS)
                or (bool(target_pairs) and all_non_nodal_zero and all_nodes_normal and nt_persists)
            )
        )

        notes: list[str] = []
        irecist_status: Optional[str] = None

        if missing_targets and not recist_pd:
            call = "NE"
            notes.append(f"Missing baseline target lesion(s): {missing_targets}; response not evaluable (nadir unchanged).")
            if is_irecist:
                irecist_status = "UNCONFIRMED_IUPD" if in_iupd else "NONE"
        elif not is_irecist:
            if recist_pd:
                call = "PD"
                if new_present:
                    notes.append("New lesion(s) detected.")
                if sld_pd:
                    notes.append("Target SLD increased >=20% and >=5 mm from nadir.")
                if nt_pd:
                    notes.append("Unequivocal non-target progression.")
            elif is_cr:
                call = "CR"
            elif is_pr:
                call = "PR"
            elif target_pairs:
                call = "SD"
            else:
                call = "NE"
        else:
            new_target_diams = {
                r.lesion_id: d
                for r in new_recs
                if (d := _cr_recist_diameter(r, is_baseline=False)) is not None and (not r.is_target or d >= 5.0 - _CR_EPS)
            }
            cur_new_sum = sum(d for lid, d in new_target_diams.items() if d >= 5.0 - _CR_EPS)
            if icpd_locked:
                call = "iCPD"
                irecist_status = "CONFIRMED_ICPD"
            elif not in_iupd:
                if recist_pd:
                    call = "iUPD"
                    irecist_status = "UNCONFIRMED_IUPD"
                    in_iupd = True
                    iupd_date = dt
                    iupd_sld = sld
                    iupd_new_ids = {r.lesion_id for r in new_recs}
                    iupd_new_diams = dict(new_target_diams)
                    iupd_new_target_sum = cur_new_sum
                    notes.append("Initial progression under iRECIST is unconfirmed (iUPD); confirm in >=28 days if clinically stable.")
                elif is_cr:
                    call = "iCR"
                    irecist_status = "NONE"
                elif is_pr:
                    call = "iPR"
                    irecist_status = "NONE"
                elif target_pairs:
                    call = "iSD"
                    irecist_status = "NONE"
                else:
                    call = "NE"
                    irecist_status = "NONE"
            else:
                days_since_iupd = (dt - iupd_date).days if iupd_date is not None else 28
                further_target = sld is not None and iupd_sld is not None and (sld - iupd_sld) >= 5.0 - _CR_EPS
                add_new = bool({r.lesion_id for r in new_recs} - iupd_new_ids)
                new_sum_growth = (cur_new_sum - iupd_new_target_sum) >= 5.0 - _CR_EPS
                single_new_growth = any(
                    lid in iupd_new_diams and (d - iupd_new_diams[lid]) >= 5.0 - _CR_EPS
                    for lid, d in new_target_diams.items()
                )
                if not recist_pd:
                    in_iupd = False
                    iupd_date = None
                    iupd_sld = None
                    iupd_new_ids = set()
                    iupd_new_diams = {}
                    iupd_new_target_sum = 0.0
                    irecist_status = "RESET_AFTER_IUPD"
                    call = "iCR" if is_cr else ("iPR" if is_pr else ("iSD" if target_pairs else "NE"))
                    notes.append("Pseudoprogression reset after prior iUPD.")
                elif (further_target or add_new or new_sum_growth or single_new_growth or nt_pd) and days_since_iupd >= 28:
                    call = "iCPD"
                    irecist_status = "CONFIRMED_ICPD"
                    icpd_locked = True
                    notes.append("Confirmed iCPD >=28 days after initial iUPD.")
                else:
                    call = "iUPD"
                    irecist_status = "UNCONFIRMED_IUPD"
                    if days_since_iupd < 28:
                        notes.append(f"Scan at {days_since_iupd}d (<28d minimum iRECIST confirmation window); remains iUPD.")

        out.append(
            ResponseAssessmentRecord(
                scan_date=dt,
                criteria_system=criteria,
                modality=modality,
                target_lesion_count=len(target_pairs),
                sld_mm=_cr_round6(sld) if sld is not None else None,
                baseline_metric=_cr_round6(baseline_sld) if baseline_sld is not None else None,
                nadir_metric=_cr_round6(nadir_sld) if nadir_sld is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_cr_round6(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_cr_round6(pct_nadir) if pct_nadir is not None else None,
                abs_change_from_nadir_mm=_cr_round6(abs_nadir) if abs_nadir is not None else None,
                new_lesion_present=new_present,
                deauville_score=(max(deauv) if deauv else None),
                max_suv=(_cr_round6(max(suvs)) if suvs else None),
                response_call=call,
                irecist_confirmation_status=irecist_status,  # type: ignore[arg-type]
                notes=(" ".join(notes) if notes else None),
            )
        )
    return out


def _cr_eval_rano_2_0(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
) -> list[ResponseAssessmentRecord]:
    out: list[ResponseAssessmentRecord] = []
    baseline_target_ids: list[str] = []
    baseline_spd: Optional[float] = None
    nadir_spd: Optional[float] = None
    nadir_date: Optional[date] = None
    baseline_steroid_mg: Optional[float] = None

    for idx, dt in enumerate(ordered_dates):
        recs = by_date[dt]
        modality = next((r.modality.strip() for r in recs if r.modality and r.modality.strip()), None)
        suvs = [r.suv_max for r in recs if r.suv_max is not None]
        steroid_doses = [
            float(sd)
            for r in recs
            if (sd := getattr(r, "steroid_dose_mg", None)) is not None and math.isfinite(float(sd))
        ]
        cur_steroid_mg = max(steroid_doses) if steroid_doses else None
        steroid_trends = {(str(getattr(r, "steroid_trend", "") or "")).strip().lower() for r in recs}
        neuro_states = {(str(getattr(r, "neurologic_status", "") or "")).strip().lower() for r in recs}
        rt_days_list = [
            int(d_rt)
            for r in recs
            if (d_rt := getattr(r, "days_from_radiotherapy_end", None)) is not None
        ]

        if idx == 0:
            selected: list[tuple[SerialLesionRecord, float]] = []
            for r in recs:
                if r.is_target and not r.new_lesion:
                    p = _cr_bidim_product(r)
                    if p is not None:
                        selected.append((r, p))
            baseline_target_ids = [r.lesion_id for r, _ in selected]
            spd = sum(p for _, p in selected) if selected else None
            baseline_spd = spd
            nadir_spd = spd
            nadir_date = dt if spd is not None else None
            baseline_steroid_mg = cur_steroid_mg
            out.append(
                ResponseAssessmentRecord(
                    scan_date=dt,
                    criteria_system="RANO_2_0",
                    modality=modality,
                    target_lesion_count=len(selected),
                    spd_mm2=_cr_round6(spd) if spd is not None else None,
                    baseline_metric=_cr_round6(spd) if spd is not None else None,
                    nadir_metric=_cr_round6(spd) if spd is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=(0.0 if spd is not None else None),
                    pct_change_from_nadir=(0.0 if spd is not None else None),
                    new_lesion_present=any(r.new_lesion for r in recs),
                    max_suv=(_cr_round6(max(suvs)) if suvs else None),
                    response_call="BASELINE",
                )
            )
            continue

        by_id: dict[str, float] = {}
        for r in recs:
            if r.is_target and not r.new_lesion:
                if not baseline_target_ids or r.lesion_id in baseline_target_ids:
                    p = _cr_bidim_product(r)
                    if p is not None:
                        by_id[r.lesion_id] = p
        missing_targets = [lid for lid in baseline_target_ids if lid not in by_id]
        new_recs = [r for r in recs if r.new_lesion]
        new_present = bool(new_recs)
        spd = sum(by_id.values()) if by_id else None

        if spd is not None and not missing_targets:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = dt

        pct_base = (
            _cr_pct_delta(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None and not missing_targets)
            else None
        )
        pct_nadir = _cr_pct_delta(spd, nadir_spd) if (spd is not None and nadir_spd is not None) else None

        neuro_declined = bool(neuro_states & {"declined", "worsened", "deteriorated", "clinical_decline"})
        steroids_increasing = bool(steroid_trends & {"increasing", "increased", "escalated"}) or (
            cur_steroid_mg is not None
            and baseline_steroid_mg is not None
            and cur_steroid_mg > baseline_steroid_mg + _CR_EPS
        )
        on_therapeutic_steroids = (
            cur_steroid_mg is not None
            and cur_steroid_mg > 0.0
            and not bool(steroid_trends & {"off", "none", "physiologic"})
        )
        in_post_rt_12wk = any(0 <= d_rt <= 84 for d_rt in rt_days_list)
        out_of_field_new = any(
            "out of field" in (r.notes or "").lower() or "outside radiation" in (r.notes or "").lower()
            for r in new_recs
        )

        reappeared_after_cr = (nadir_spd == 0.0 and spd is not None and spd > 0.0)
        spd_pd = pct_nadir is not None and pct_nadir >= 25.0 - _CR_EPS
        raw_pd = new_present or reappeared_after_cr or spd_pd or neuro_declined
        notes: list[str] = []

        if in_post_rt_12wk and raw_pd and not out_of_field_new and not neuro_declined:
            call = "SD"
            notes.append("Apparent progression within <=12 weeks (84 days) of radiotherapy; RANO 2.0 requires confirmatory scan to exclude pseudoprogression.")
        elif raw_pd:
            call = "PD"
            if neuro_declined:
                notes.append("Clinical neurologic deterioration under RANO 2.0.")
            if new_present:
                notes.append("New measurable lesion detected under RANO 2.0.")
            if spd_pd:
                notes.append("Target SPD increased >=25% from nadir.")
        elif missing_targets:
            call = "NE"
            notes.append(f"Missing baseline target lesion(s): {missing_targets}.")
        elif spd is not None and spd == 0.0 and by_id:
            if steroids_increasing:
                call = "SD"
                notes.append("Radiographic disappearance on increasing corticosteroids cannot be called CR/PR under RANO 2.0.")
            elif on_therapeutic_steroids:
                call = "PR"
                notes.append("Radiographic disappearance while on therapeutic corticosteroids capped at PR under RANO 2.0.")
            else:
                call = "CR"
        elif pct_base is not None and pct_base <= -50.0 + _CR_EPS:
            call = "SD" if steroids_increasing else "PR"
            if steroids_increasing:
                notes.append("Increasing corticosteroids preclude PR under RANO 2.0.")
        elif pct_base is not None and pct_base <= -25.0 + _CR_EPS:
            call = "SD" if steroids_increasing else "MR"
        elif by_id:
            call = "SD"
        else:
            call = "NE"

        out.append(
            ResponseAssessmentRecord(
                scan_date=dt,
                criteria_system="RANO_2_0",
                modality=modality,
                target_lesion_count=len(by_id),
                spd_mm2=_cr_round6(spd) if spd is not None else None,
                baseline_metric=_cr_round6(baseline_spd) if baseline_spd is not None else None,
                nadir_metric=_cr_round6(nadir_spd) if nadir_spd is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_cr_round6(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_cr_round6(pct_nadir) if pct_nadir is not None else None,
                new_lesion_present=new_present,
                max_suv=(_cr_round6(max(suvs)) if suvs else None),
                response_call=call,
                notes=(" ".join(notes) if notes else None),
            )
        )
    return out


def _cr_eval_lugano(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
) -> list[ResponseAssessmentRecord]:
    out: list[ResponseAssessmentRecord] = []
    baseline_target_ids: list[str] = []
    baseline_spd: Optional[float] = None
    nadir_spd: Optional[float] = None
    nadir_date: Optional[date] = None
    baseline_suv: Optional[float] = None
    nadir_suv: Optional[float] = None
    baseline_deauville: Optional[int] = None
    lesion_nadir_ppd: dict[str, float] = {}
    lesion_nadir_ldi: dict[str, float] = {}

    for idx, dt in enumerate(ordered_dates):
        recs = by_date[dt]
        modality = next((r.modality.strip() for r in recs if r.modality and r.modality.strip()), None)
        deauv_vals = [r.deauville_score for r in recs if r.deauville_score is not None]
        scan_deauv = max(deauv_vals) if deauv_vals else None
        suv_vals = [r.suv_max for r in recs if r.suv_max is not None]
        scan_suv = max(suv_vals) if suv_vals else None

        if idx == 0:
            cands: list[tuple[SerialLesionRecord, float]] = []
            for r in recs:
                if r.is_target and not r.new_lesion:
                    p = _cr_bidim_product(r)
                    if p is not None:
                        cands.append((r, p))
            # Lugano 2014: up to 6 largest dominant target nodes/masses
            selected = sorted(cands, key=lambda pair: (-pair[1], pair[0].lesion_id))[:6] if len(cands) > 6 else cands
            baseline_target_ids = [r.lesion_id for r, _ in selected]
            for r, p in selected:
                lesion_nadir_ppd[r.lesion_id] = p
                if r.longest_diameter_mm is not None:
                    lesion_nadir_ldi[r.lesion_id] = float(r.longest_diameter_mm)
            spd = sum(p for _, p in selected) if selected else None
            baseline_spd = spd
            nadir_spd = spd
            nadir_date = dt if spd is not None else None
            baseline_suv = scan_suv
            nadir_suv = scan_suv
            baseline_deauville = scan_deauv
            out.append(
                ResponseAssessmentRecord(
                    scan_date=dt,
                    criteria_system="LUGANO",
                    modality=modality,
                    target_lesion_count=len(selected),
                    spd_mm2=_cr_round6(spd) if spd is not None else None,
                    baseline_metric=_cr_round6(spd) if spd is not None else None,
                    nadir_metric=_cr_round6(spd) if spd is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=(0.0 if spd is not None else None),
                    pct_change_from_nadir=(0.0 if spd is not None else None),
                    new_lesion_present=any(r.new_lesion for r in recs),
                    deauville_score=scan_deauv,
                    max_suv=(_cr_round6(scan_suv) if scan_suv is not None else None),
                    response_call="BASELINE",
                )
            )
            continue

        by_id: dict[str, tuple[SerialLesionRecord, float]] = {}
        single_lesion_pd = False
        spleen_pd = False
        for r in recs:
            site_low = (r.anatomical_site or "").lower()
            if "spleen" in site_low and r.longest_diameter_mm is not None:
                prev_sp = lesion_nadir_ldi.get(r.lesion_id, 130.0)
                cur_sp = float(r.longest_diameter_mm)
                if cur_sp > 130.0 and (cur_sp - 130.0) >= max(10.0, 0.5 * max(0.0, prev_sp - 130.0)):
                    spleen_pd = True
            if r.is_target and not r.new_lesion:
                if not baseline_target_ids or r.lesion_id in baseline_target_ids:
                    p = _cr_bidim_product(r)
                    if p is not None:
                        by_id[r.lesion_id] = (r, p)
                        prev_ppd = lesion_nadir_ppd.get(r.lesion_id)
                        prev_ldi = lesion_nadir_ldi.get(r.lesion_id)
                        cur_ldi = float(r.longest_diameter_mm) if r.longest_diameter_mm is not None else None
                        # Cheson 2014 single-lesion CT progression rule:
                        # PPD >= +50% from lesion nadir AND LDi > 15 mm AND delta_LDi >= 5 mm (<=20mm) or >= 10 mm (>20mm)
                        if (
                            prev_ppd is not None
                            and prev_ppd > 0.0
                            and ((p - prev_ppd) / prev_ppd) * 100.0 >= 50.0 - _CR_EPS
                            and cur_ldi is not None
                            and cur_ldi > 15.0 + _CR_EPS
                            and prev_ldi is not None
                        ):
                            req_inc = 5.0 if prev_ldi <= 20.0 + _CR_EPS else 10.0
                            if (cur_ldi - prev_ldi) >= req_inc - _CR_EPS:
                                single_lesion_pd = True
                        if prev_ppd is None or p < prev_ppd:
                            lesion_nadir_ppd[r.lesion_id] = p
                        if cur_ldi is not None and (prev_ldi is None or cur_ldi < prev_ldi):
                            lesion_nadir_ldi[r.lesion_id] = cur_ldi

        missing_targets = [lid for lid in baseline_target_ids if lid not in by_id]
        target_pairs = list(by_id.values())
        new_recs = [r for r in recs if r.new_lesion]
        new_present = bool(new_recs)
        fdg_avid_new = any((r.deauville_score is None or r.deauville_score >= 4) for r in new_recs)
        spd = sum(p for _, p in target_pairs) if target_pairs else None

        if spd is not None and not missing_targets:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = dt

        pct_base = (
            _cr_pct_delta(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None and not missing_targets)
            else None
        )
        pct_nadir = _cr_pct_delta(spd, nadir_spd) if (spd is not None and nadir_spd is not None) else None

        prev_nadir_suv = nadir_suv
        if scan_suv is not None and (nadir_suv is None or scan_suv < nadir_suv):
            nadir_suv = scan_suv

        ct_pd = (
            new_present
            or single_lesion_pd
            or spleen_pd
            or (nadir_spd == 0.0 and spd is not None and spd > 0.0)
            or (pct_nadir is not None and pct_nadir >= 50.0 - _CR_EPS)
        )
        notes: list[str] = []

        if scan_deauv is not None:
            if fdg_avid_new:
                call = "PMD"
                notes.append("New FDG-avid lesion(s) detected (Lugano PMD).")
            elif scan_deauv <= 3:
                call = "CMR"
            else:
                # Require >= 5% noise floor on SUV/SPD change so -0.01% jitter on Deauville 5 is NEVER PMR
                suv_inc = (
                    scan_suv is not None
                    and prev_nadir_suv is not None
                    and prev_nadir_suv > 0.0
                    and ((scan_suv - prev_nadir_suv) / prev_nadir_suv) * 100.0 >= 5.0 - _CR_EPS
                )
                suv_dec = (
                    scan_suv is not None
                    and baseline_suv is not None
                    and baseline_suv > 0.0
                    and ((scan_suv - baseline_suv) / baseline_suv) * 100.0 <= -5.0 + _CR_EPS
                )
                deauv_inc = baseline_deauville is not None and scan_deauv > baseline_deauville
                deauv_dec = baseline_deauville is not None and scan_deauv < baseline_deauville
                spd_dec = pct_base is not None and pct_base <= -5.0 + _CR_EPS

                if single_lesion_pd or spleen_pd or (pct_nadir is not None and pct_nadir >= 50.0 - _CR_EPS) or suv_inc or (scan_deauv == 5 and deauv_inc):
                    call = "PMD"
                elif suv_dec or deauv_dec or spd_dec:
                    call = "PMR"
                else:
                    call = "NMR"
        else:
            all_targets_cr = (
                bool(target_pairs)
                and not missing_targets
                and all(
                    (
                        r.is_lymph_node
                        and (r.longest_diameter_mm is not None and r.longest_diameter_mm <= 15.0 + _CR_EPS)
                        and (r.perpendicular_diameter_mm is None or r.perpendicular_diameter_mm <= 15.0 + _CR_EPS)
                    )
                    or (not r.is_lymph_node and prod == 0.0)
                    for r, prod in target_pairs
                )
            )
            if ct_pd:
                call = "PD"
            elif missing_targets:
                call = "NE"
            elif spd is not None and (spd == 0.0 or all_targets_cr) and target_pairs:
                call = "CR"
            elif pct_base is not None and pct_base <= -50.0 + _CR_EPS:
                call = "PR"
            elif target_pairs:
                call = "SD"
            else:
                call = "NE"

        out.append(
            ResponseAssessmentRecord(
                scan_date=dt,
                criteria_system="LUGANO",
                modality=modality,
                target_lesion_count=len(target_pairs),
                spd_mm2=_cr_round6(spd) if spd is not None else None,
                baseline_metric=_cr_round6(baseline_spd) if baseline_spd is not None else None,
                nadir_metric=_cr_round6(nadir_spd) if nadir_spd is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_cr_round6(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_cr_round6(pct_nadir) if pct_nadir is not None else None,
                new_lesion_present=new_present,
                deauville_score=scan_deauv,
                max_suv=(_cr_round6(scan_suv) if scan_suv is not None else None),
                response_call=call,
                notes=(" ".join(notes) if notes else None),
            )
        )
    return out


def cleanroom_compute_serial_response_assessments(
    lesion_measurements: Sequence[SerialLesionRecord | Mapping[str, Any]],
    criteria_system: Optional[str] = None,
) -> list[ResponseAssessmentRecord]:
    """First-principles clean-room serial response assessment independent of `forensics/response_criteria.py`."""
    if not lesion_measurements:
        return []
    coerced = [_cr_coerce_lesion(x) for x in lesion_measurements]
    explicit = _cr_norm_system(criteria_system)

    def _run_one(subset: Sequence[SerialLesionRecord], crit: ResponseCriteriaSystem) -> list[ResponseAssessmentRecord]:
        by_dt: dict[date, list[SerialLesionRecord]] = {}
        for r in subset:
            by_dt.setdefault(r.scan_date, []).append(r)
        dts = sorted(by_dt.keys())
        if not dts:
            return []
        if crit in {"RECIST_1_1", "IRECIST"}:
            return _cr_eval_recist_or_irecist(dts, by_dt, crit)
        if crit == "RANO_2_0":
            return _cr_eval_rano_2_0(dts, by_dt)
        if crit == "LUGANO":
            return _cr_eval_lugano(dts, by_dt)
        # PCWG3 / OTHER nodal <10mm CR + SLD fallback
        return _cr_eval_recist_or_irecist(dts, by_dt, crit)

    if explicit is not None:
        distinct = {r.criteria_system for r in coerced}
        sub = [r for r in coerced if r.criteria_system == explicit] if (len(distinct) > 1 and explicit in distinct) else coerced
        return _run_one(sub, explicit)

    grouped: dict[ResponseCriteriaSystem, list[SerialLesionRecord]] = {}
    for r in coerced:
        grouped.setdefault(r.criteria_system, []).append(r)
    combined: list[ResponseAssessmentRecord] = []
    for ck in sorted(grouped.keys()):
        combined.extend(_run_one(grouped[ck], ck))
    combined.sort(key=lambda a: (a.scan_date, a.criteria_system))
    return combined


def run_cleanroom_recomputation(
    ledger: CaseLedger,
    *,
    normalized_labs: Optional[Any] = None,
    audited_faers: Optional[Sequence[Any]] = None,
    clinical_calculators: Optional[Any] = None,
    response_assessments: Optional[Sequence[Any]] = None,
    ctcae_grades: Optional[Any] = None,
    zero_ae_audits: Optional[Sequence[Mapping[str, Any]]] = None,
    require_independent_raw_labs: bool = False,
    max_rel_diff_tolerance: float = DEFAULT_CLEANROOM_TOLERANCE,
) -> CleanRoomReport:
    """Independently recompute quantitative metrics across CaseLedger without trusting cached prose.

    Returns a ``CleanRoomReport`` where ``passed`` is ``True`` iff ``len(failed_checks) == 0``
    and ``max_rel_diff <= max_rel_diff_tolerance``.
    """
    if (
        isinstance(max_rel_diff_tolerance, bool)
        or not isinstance(max_rel_diff_tolerance, (int, float))
        or not math.isfinite(float(max_rel_diff_tolerance))
        or float(max_rel_diff_tolerance) < 0.0
    ):
        raise ValueError(
            f"max_rel_diff_tolerance must be a finite float >= 0, got {max_rel_diff_tolerance!r}"
        )

    tol = float(max_rel_diff_tolerance)
    checks: list[CleanRoomCheckItem] = []
    check_seq = 0

    def _record(
        *,
        category: CheckCategory,
        entity: str,
        metric: str,
        reported_value: Optional[float],
        expected_value: Optional[float],
        rel_diff: float,
        passed: bool,
        reason: str = "",
    ) -> None:
        nonlocal check_seq
        check_seq += 1
        clean_rep = (
            float(reported_value)
            if (reported_value is not None and math.isfinite(float(reported_value)))
            else None
        )
        clean_exp = (
            float(expected_value)
            if (expected_value is not None and math.isfinite(float(expected_value)))
            else None
        )
        clean_rd = float(rel_diff) if math.isfinite(float(rel_diff)) else 1.0
        clean_rd = max(0.0, clean_rd)
        checks.append(
            CleanRoomCheckItem(
                check_id=f"cr_{check_seq:04d}",
                category=category,
                entity=entity,
                metric=metric,
                reported_value=clean_rep,
                expected_value=clean_exp,
                rel_diff=clean_rd,
                tolerance=tol,
                passed=bool(passed) and (clean_rd <= tol),
                reason=reason,
            )
        )

    def _record_numeric_parity(
        *,
        category: CheckCategory,
        entity: str,
        metric: str,
        reported: Any,
        expected: float,
        exact_int: bool = False,
        rel_diff_override: Optional[float] = None,
    ) -> None:
        if not _is_finite_number(reported):
            _record(
                category=category,
                entity=entity,
                metric=metric,
                reported_value=None,
                expected_value=expected,
                rel_diff=1.0,
                passed=False,
                reason=f"Reported {metric} is missing or non-finite ({reported!r}); expected {expected:.6g}.",
            )
            return
        rep_f = float(reported)
        rd = (
            float(rel_diff_override)
            if rel_diff_override is not None
            else compute_rel_diff(rep_f, expected)
        )
        if exact_int:
            ok = int(round(rep_f)) == int(round(expected)) and abs(rep_f - expected) <= 1e-9
            reason = (
                ""
                if ok
                else f"Exact count mismatch on {metric}: reported={rep_f:g} vs expected={expected:g} (rel_diff={rd:.6g})."
            )
            _record(
                category=category,
                entity=entity,
                metric=metric,
                reported_value=rep_f,
                expected_value=expected,
                rel_diff=rd,
                passed=ok,
                reason=reason,
            )
        else:
            ok = rd <= tol
            reason = (
                ""
                if ok
                else f"Numeric drift on {metric}: reported={rep_f:.6g} vs expected={expected:.6g} "
                f"(rel_diff={rd:.6g} > tolerance={tol:.6g})."
            )
            _record(
                category=category,
                entity=entity,
                metric=metric,
                reported_value=rep_f,
                expected_value=expected,
                rel_diff=rd,
                passed=ok,
                reason=reason,
            )

    # ------------------------------------------------------------------
    # (a) PharmacologyGateResult independent re-computation
    # ------------------------------------------------------------------
    for entity, gate in _iter_pharmacology_gates(ledger):
        # 1. Total-to-unbound Cmax molar conversion when total Cmax + fu_primary are populated
        cmax_tot_um = _safe_float_or_none(getattr(gate, "cmax_total_um", None))
        cmax_tot_ng_ml = _safe_float_or_none(getattr(gate, "cmax_total_ng_ml", None))
        fu_val = _safe_float_or_none(gate.fu_primary)
        mw_val = _safe_float_or_none(gate.mw_g_mol)
        if fu_val is not None and 0.0 < fu_val <= 1.0 and gate.cmax_u_nm is not None:
            if cmax_tot_um is not None and cmax_tot_um >= 0.0:
                exp_cmax_u_nm = cmax_tot_um * 1000.0 * fu_val
                _record_numeric_parity(
                    category="pharmacology",
                    entity=entity,
                    metric="cmax_u_nm_from_total_um",
                    reported=gate.cmax_u_nm,
                    expected=exp_cmax_u_nm,
                )
            elif cmax_tot_ng_ml is not None and cmax_tot_ng_ml >= 0.0 and mw_val is not None and mw_val > 0.0:
                exp_cmax_u_nm = (cmax_tot_ng_ml / mw_val) * 1000.0 * fu_val
                _record_numeric_parity(
                    category="pharmacology",
                    entity=entity,
                    metric="cmax_u_nm_from_total_ng_ml",
                    reported=gate.cmax_u_nm,
                    expected=exp_cmax_u_nm,
                )

        # 2. Cheng-Prusoff intracellular ATP-shifted IC50_app range check when populated
        cp_range = gate.cheng_prusoff_ic50_app_range_nm
        if cp_range is not None and gate.potency_nm is not None and _is_finite_number(gate.potency_nm):
            pot_f = float(gate.potency_nm)
            lo_cp, hi_cp = float(cp_range[0]), float(cp_range[1])
            cp_valid = (
                math.isfinite(lo_cp)
                and math.isfinite(hi_cp)
                and lo_cp > pot_f
                and hi_cp >= lo_cp - _CR_EPS
            )
            _record(
                category="pharmacology",
                entity=entity,
                metric="cheng_prusoff_ic50_app_bounds",
                reported_value=lo_cp,
                expected_value=pot_f,
                rel_diff=(0.0 if cp_valid else 1.0),
                passed=cp_valid,
                reason=(
                    ""
                    if cp_valid
                    else f"Invalid Cheng-Prusoff IC50_app range ({lo_cp}, {hi_cp}) for potency_nm={pot_f}."
                ),
            )

        if gate.cmax_u_nm is not None and gate.potency_nm is not None:
            if not _is_finite_number(gate.cmax_u_nm) or not _is_finite_number(gate.potency_nm) or float(gate.potency_nm) <= 0.0:
                _record(
                    category="pharmacology",
                    entity=entity,
                    metric="cmax_u_to_potency_ratio",
                    reported_value=_safe_float_or_none(gate.cmax_u_to_potency_ratio),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=f"Invalid pharmacology inputs: cmax_u_nm={gate.cmax_u_nm!r}, potency_nm={gate.potency_nm!r}.",
                )
            else:
                expected_ratio = float(gate.cmax_u_nm) / float(gate.potency_nm)
                _record_numeric_parity(
                    category="pharmacology",
                    entity=entity,
                    metric="cmax_u_to_potency_ratio",
                    reported=gate.cmax_u_to_potency_ratio,
                    expected=expected_ratio,
                )

                if gate.occ_0atp_upper_bound_pct is not None:
                    # Strictly bind 0-ATP upper-bound occupancy to cmax_u_nm (no permissive min-drift cavg swap)
                    cmax_val = float(gate.cmax_u_nm)
                    pot_val = float(gate.potency_nm)
                    expected_occ = (cmax_val / (cmax_val + pot_val)) * 100.0
                    _record_numeric_parity(
                        category="pharmacology",
                        entity=entity,
                        metric="occ_0atp_upper_bound_pct",
                        reported=gate.occ_0atp_upper_bound_pct,
                        expected=expected_occ,
                    )
        elif (
            gate.cmax_u_nm is None
            and gate.cavg_u_nm is not None
            and gate.potency_nm is not None
            and gate.occ_0atp_upper_bound_pct is not None
            and _is_finite_number(gate.cavg_u_nm)
            and _is_finite_number(gate.potency_nm)
            and float(gate.potency_nm) > 0.0
        ):
            cavg_val = float(gate.cavg_u_nm)
            pot_val = float(gate.potency_nm)
            expected_occ_cavg = (cavg_val / (cavg_val + pot_val)) * 100.0
            _record_numeric_parity(
                category="pharmacology",
                entity=entity,
                metric="occ_0atp_upper_bound_pct",
                reported=gate.occ_0atp_upper_bound_pct,
                expected=expected_occ_cavg,
            )

    # ------------------------------------------------------------------
    # (b) LabSeriesAudit independent re-computation from raw draws
    # ------------------------------------------------------------------
    raw_lab_map: Optional[dict[str, list[tuple[date, Optional[float]]]]] = (
        _extract_raw_lab_series_map(normalized_labs)
        if normalized_labs is not None
        else None
    )

    def _audit_single_lab(
        audit: LabSeriesAudit,
        raw_draws: list[tuple[date, Optional[float]]],
    ) -> None:
        entity = audit.canonical_name
        # 1. Total raw draw count parity
        _record_numeric_parity(
            category="lab_audit",
            entity=entity,
            metric="all_draws_count",
            reported=len(audit.all_draws),
            expected=float(len(raw_draws)),
            exact_int=True,
        )

        numeric_draws: list[tuple[date, float]] = [
            (dt, float(val))
            for dt, val in raw_draws
            if val is not None and math.isfinite(float(val))
        ]
        if not numeric_draws:
            if audit.by_year:
                _record(
                    category="lab_audit",
                    entity=entity,
                    metric="by_year_keys",
                    reported_value=float(len(audit.by_year)),
                    expected_value=0.0,
                    rel_diff=1.0,
                    passed=False,
                    reason=f"LabAudit '{entity}' reports {len(audit.by_year)} year windows despite 0 numeric raw draws.",
                )
            return

        all_vals = [val for _, val in numeric_draws]
        exp_all_min = min(all_vals)
        exp_all_max = max(all_vals)
        exp_all_count = len(all_vals)

        # 2. All-time min/max/count parity
        if "all_time" in audit.sub_windows:
            sw_all = audit.sub_windows["all_time"]
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_min",
                reported=sw_all.min_val,
                expected=exp_all_min,
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_max",
                reported=sw_all.max_val,
                expected=exp_all_max,
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_count",
                reported=sw_all.count,
                expected=float(exp_all_count),
                exact_int=True,
            )
        elif audit.by_year:
            rep_all_min = min(w.min_val for w in audit.by_year.values())
            rep_all_max = max(w.max_val for w in audit.by_year.values())
            rep_all_count = sum(w.count for w in audit.by_year.values())
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_min",
                reported=rep_all_min,
                expected=exp_all_min,
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_max",
                reported=rep_all_max,
                expected=exp_all_max,
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric="all_time_count",
                reported=rep_all_count,
                expected=float(exp_all_count),
                exact_int=True,
            )

        # 3. Yearly min/max/count parity
        by_year_raw: dict[str, list[tuple[date, float]]] = {}
        for dt, val in numeric_draws:
            by_year_raw.setdefault(str(dt.year), []).append((dt, val))

        missing_years = sorted(set(by_year_raw) - set(audit.by_year))
        extra_years = sorted(set(audit.by_year) - set(by_year_raw))
        if missing_years or extra_years:
            _record(
                category="lab_audit",
                entity=entity,
                metric="by_year_coverage",
                reported_value=float(len(audit.by_year)),
                expected_value=float(len(by_year_raw)),
                rel_diff=max(
                    compute_rel_diff(float(len(audit.by_year)), float(len(by_year_raw))),
                    1.0,
                ),
                passed=False,
                reason=(
                    f"LabAudit '{entity}' year mismatch: missing={missing_years}, "
                    f"extra={extra_years}."
                ),
            )

        for yr in sorted(by_year_raw):
            if yr not in audit.by_year:
                continue
            yr_vals = [val for _, val in by_year_raw[yr]]
            yr_stats = audit.by_year[yr]
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric=f"year_{yr}_min",
                reported=yr_stats.min_val,
                expected=min(yr_vals),
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric=f"year_{yr}_max",
                reported=yr_stats.max_val,
                expected=max(yr_vals),
            )
            _record_numeric_parity(
                category="lab_audit",
                entity=entity,
                metric=f"year_{yr}_count",
                reported=yr_stats.count,
                expected=float(len(yr_vals)),
                exact_int=True,
            )

            # 4. Standard half-year sub-windows when present
            yr_int = int(yr)
            early_key = f"{yr}_jan_jul"
            if early_key in audit.sub_windows:
                early_vals = [val for dt, val in by_year_raw[yr] if dt < date(yr_int, 8, 1)]
                sw_early = audit.sub_windows[early_key]
                if not early_vals:
                    _record(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{early_key}_count",
                        reported_value=float(sw_early.count),
                        expected_value=0.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Sub-window '{early_key}' populated despite 0 raw draws.",
                    )
                else:
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{early_key}_min",
                        reported=sw_early.min_val,
                        expected=min(early_vals),
                    )
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{early_key}_max",
                        reported=sw_early.max_val,
                        expected=max(early_vals),
                    )
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{early_key}_count",
                        reported=sw_early.count,
                        expected=float(len(early_vals)),
                        exact_int=True,
                    )

            late_key = f"{yr}_aug_dec"
            if late_key in audit.sub_windows:
                late_vals = [val for dt, val in by_year_raw[yr] if dt >= date(yr_int, 8, 1)]
                sw_late = audit.sub_windows[late_key]
                if not late_vals:
                    _record(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{late_key}_count",
                        reported_value=float(sw_late.count),
                        expected_value=0.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Sub-window '{late_key}' populated despite 0 raw draws.",
                    )
                else:
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{late_key}_min",
                        reported=sw_late.min_val,
                        expected=min(late_vals),
                    )
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{late_key}_max",
                        reported=sw_late.max_val,
                        expected=max(late_vals),
                    )
                    _record_numeric_parity(
                        category="lab_audit",
                        entity=entity,
                        metric=f"{late_key}_count",
                        reported=sw_late.count,
                        expected=float(len(late_vals)),
                        exact_int=True,
                    )

    raw_labs_independent = (normalized_labs is not None) or (not bool(ledger.lab_audits))
    if raw_lab_map is not None:
        for audit in ledger.lab_audits:
            key = _canonical_lab_key(audit.canonical_name)
            if key not in raw_lab_map:
                _record(
                    category="lab_audit",
                    entity=audit.canonical_name,
                    metric="raw_series_present",
                    reported_value=1.0,
                    expected_value=0.0,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"LabAudit '{audit.canonical_name}' has no matching raw series "
                        "in normalized_labs."
                    ),
                )
                continue
            _audit_single_lab(audit, raw_lab_map[key])
    else:
        if require_independent_raw_labs and ledger.lab_audits:
            _record(
                category="lab_audit",
                entity="normalized_labs",
                metric="independent_raw_labs_supplied",
                reported_value=0.0,
                expected_value=1.0,
                rel_diff=1.0,
                passed=False,
                reason=(
                    f"CaseLedger contains {len(ledger.lab_audits)} lab_audits without independent normalized_labs; "
                    "self-comparison against ledger.lab_audits.all_draws is prohibited in strict cleanroom mode."
                ),
            )
        for audit in ledger.lab_audits:
            if audit.all_draws:
                internal_draws = [(d.draw_date, d.value_num) for d in audit.all_draws]
                _audit_single_lab(audit, internal_draws)

    # ------------------------------------------------------------------
    # (b2) Independent Clean-Room CTCAE v5.0 Peak Grade Recomputation
    # ------------------------------------------------------------------
    if ctcae_grades is not None:
        ctcae_items: list[Mapping[str, Any]] = []
        if isinstance(ctcae_grades, Mapping):
            for k, v in ctcae_grades.items():
                vm = _to_plain_mapping(v)
                if vm is not None:
                    d_copy = dict(vm)
                    d_copy.setdefault("analyte", str(k))
                    ctcae_items.append(d_copy)
        elif isinstance(ctcae_grades, Sequence) and not isinstance(ctcae_grades, (str, bytes)):
            for v in ctcae_grades:
                vm = _to_plain_mapping(v)
                if vm is not None:
                    ctcae_items.append(vm)
        for c_idx, c_item in enumerate(ctcae_items, start=1):
            analyte_name = str(c_item.get("analyte") or c_item.get("canonical_name") or f"ctcae#{c_idx}")
            peak_val = _safe_float_or_none(c_item.get("peak_value", c_item.get("value")))
            rep_grade = _safe_int_or_none(c_item.get("max_grade", c_item.get("grade")))
            if peak_val is not None and rep_grade is not None:
                exp_grade = cleanroom_grade_ctcae_v5_draw(
                    analyte_name,
                    peak_val,
                    uln=_safe_float_or_none(c_item.get("uln", c_item.get("ref_high"))),
                    lln=_safe_float_or_none(c_item.get("lln", c_item.get("ref_low"))),
                    baseline=_safe_float_or_none(c_item.get("baseline", c_item.get("baseline_value"))),
                    comparator=(str(c_item["comparator"]) if c_item.get("comparator") else None),
                )
                _record_numeric_parity(
                    category="ctcae_grade",
                    entity=analyte_name,
                    metric="ctcae_v5_grade",
                    reported=float(rep_grade),
                    expected=float(exp_grade),
                    exact_int=True,
                )

    # ------------------------------------------------------------------
    # (b3) Independent Clean-Room Clopper-Pearson Statistical Bounds
    # ------------------------------------------------------------------
    if zero_ae_audits:
        for z_idx, z_item in enumerate(zero_ae_audits, start=1):
            ev_lbl = str(z_item.get("event_name") or f"zero_ae#{z_idx}")
            n_val = _safe_int_or_none(z_item.get("denominator_n", z_item.get("n")))
            k_val = _safe_int_or_none(z_item.get("k", 0)) or 0
            rep_cp = _safe_float_or_none(z_item.get("clopper_pearson_95_upper_bound", z_item.get("upper_bound")))
            alpha_cp = _safe_float_or_none(z_item.get("alpha")) or 0.05
            one_sided_cp = bool(z_item.get("one_sided", False))
            if n_val is not None and n_val > 0 and rep_cp is not None:
                exp_cp = cleanroom_clopper_pearson_upper(
                    k_val,
                    n_val,
                    alpha=alpha_cp,
                    one_sided=one_sided_cp,
                )
                _record_numeric_parity(
                    category="statistical_bound",
                    entity=ev_lbl,
                    metric="clopper_pearson_upper_bound",
                    reported=rep_cp,
                    expected=exp_cp,
                )

    # ------------------------------------------------------------------
    # (c) FAERS 2x2 PRR / ROR & BH-FDR bounds + monotonicity
    # ------------------------------------------------------------------
    if audited_faers is not None:
        pq_groups: dict[str, list[tuple[float, float, str]]] = {}
        exact_2x2_groups: dict[str, list[tuple[str, float, Optional[float]]]] = {}

        for idx, raw_item in enumerate(audited_faers, start=1):
            row = _extract_faers_row(raw_item, idx)
            pt = row["pt"]

            if row["has_2x2"]:
                a, b, c, d = row["a"], row["b"], row["c"], row["d"]
                if (
                    a is None
                    or b is None
                    or c is None
                    or d is None
                    or min(a, b, c, d) < 0
                ):
                    _record(
                        category="faers",
                        entity=pt,
                        metric="contingency_2x2_counts",
                        reported_value=None,
                        expected_value=0.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Invalid non-negative 2x2 counts for '{pt}': ({a}, {b}, {c}, {d}).",
                    )
                else:
                    denom_drug = a + b
                    denom_other = c + d
                    if denom_drug > 0 and denom_other > 0 and c > 0:
                        expected_prr = (a / denom_drug) / (c / denom_other)
                        rep_prr = row["raw_prr"]
                        if _is_finite_number(rep_prr):
                            rd_prr = _faers_ratio_rel_diff(float(rep_prr), expected_prr)
                            _record_numeric_parity(
                                category="faers",
                                entity=pt,
                                metric="prr",
                                reported=float(rep_prr),
                                expected=expected_prr,
                                rel_diff_override=rd_prr,
                            )
                        else:
                            _record(
                                category="faers",
                                entity=pt,
                                metric="prr",
                                reported_value=None,
                                expected_value=expected_prr,
                                rel_diff=1.0,
                                passed=False,
                                reason=f"FAERS '{pt}' missing finite PRR (expected {expected_prr:.4f}).",
                            )
                    elif row["raw_prr"] is not None:
                        _record(
                            category="faers",
                            entity=pt,
                            metric="prr",
                            reported_value=_safe_float_or_none(row["raw_prr"]),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=f"FAERS '{pt}' reports PRR={row['raw_prr']!r} despite zero denominator.",
                        )

                    if b > 0 and c > 0:
                        expected_ror = (a * d) / (b * c)
                        rep_ror = row["raw_ror"]
                        if _is_finite_number(rep_ror):
                            rd_ror = _faers_ratio_rel_diff(float(rep_ror), expected_ror)
                            _record_numeric_parity(
                                category="faers",
                                entity=pt,
                                metric="ror",
                                reported=float(rep_ror),
                                expected=expected_ror,
                                rel_diff_override=rd_ror,
                            )
                        else:
                            _record(
                                category="faers",
                                entity=pt,
                                metric="ror",
                                reported_value=None,
                                expected_value=expected_ror,
                                rel_diff=1.0,
                                passed=False,
                                reason=f"FAERS '{pt}' missing finite ROR (expected {expected_ror:.4f}).",
                            )
                    elif row["raw_ror"] is not None:
                        _record(
                            category="faers",
                            entity=pt,
                            metric="ror",
                            reported_value=_safe_float_or_none(row["raw_ror"]),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=f"FAERS '{pt}' reports ROR={row['raw_ror']!r} despite zero b*c.",
                        )

            raw_p = row["raw_p"]
            p_val: Optional[float] = None
            if raw_p is not None:
                if _is_finite_number(raw_p) and 0.0 <= float(raw_p) <= 1.0:
                    p_val = float(raw_p)
                    _record(
                        category="faers",
                        entity=pt,
                        metric="p_value_bounds",
                        reported_value=p_val,
                        expected_value=p_val,
                        rel_diff=0.0,
                        passed=True,
                    )
                else:
                    _record(
                        category="faers",
                        entity=pt,
                        metric="p_value_bounds",
                        reported_value=_safe_float_or_none(raw_p),
                        expected_value=None,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"FAERS '{pt}' p_value={raw_p!r} out of [0, 1] bounds.",
                    )

            raw_q = row["raw_q"]
            q_val: Optional[float] = None
            if raw_q is not None:
                if _is_finite_number(raw_q) and 0.0 <= float(raw_q) <= 1.0:
                    q_val = float(raw_q)
                    _record(
                        category="faers",
                        entity=pt,
                        metric="bh_fdr_bounds",
                        reported_value=q_val,
                        expected_value=q_val,
                        rel_diff=0.0,
                        passed=True,
                    )
                else:
                    _record(
                        category="faers",
                        entity=pt,
                        metric="bh_fdr_bounds",
                        reported_value=_safe_float_or_none(raw_q),
                        expected_value=None,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"FAERS '{pt}' bh_fdr={raw_q!r} out of [0, 1] bounds.",
                    )
            elif row["has_2x2"]:
                _record(
                    category="faers",
                    entity=pt,
                    metric="bh_fdr_bounds",
                    reported_value=None,
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=f"FAERS '{pt}' missing required bh_fdr value.",
                )

            if p_val is not None and row["has_2x2"] and min(row["a"] or 0, row["b"] or 0, row["c"] or 0, row["d"] or 0) >= 0:
                a_i, b_i, c_i, d_i = int(row["a"]), int(row["b"]), int(row["c"]), int(row["d"])
                exp_p_gt = cleanroom_fisher_exact_p(a_i, b_i, c_i, d_i, alternative="greater")
                exp_p_2s = cleanroom_fisher_exact_p(a_i, b_i, c_i, d_i, alternative="two-sided")
                rd_gt = compute_rel_diff(p_val, exp_p_gt)
                rd_2s = compute_rel_diff(p_val, exp_p_2s)
                # Accept exact Fisher one-sided enrichment p-value (primary) or exact two-sided Fisher p-value
                best_exp_p = exp_p_gt if rd_gt <= rd_2s else exp_p_2s
                best_rd_p = min(rd_gt, rd_2s)
                # Avoid underflow false failures below 1e-12 machine precision
                if max(p_val, best_exp_p) < 1e-12:
                    best_rd_p = 0.0
                _record_numeric_parity(
                    category="faers",
                    entity=pt,
                    metric="fisher_exact_p_value",
                    reported=p_val,
                    expected=best_exp_p,
                    rel_diff_override=best_rd_p,
                )

            if p_val is not None and q_val is not None:
                if q_val + _MONOTONICITY_EPS < p_val:
                    rd_qp = compute_rel_diff(q_val, p_val)
                    _record(
                        category="faers",
                        entity=pt,
                        metric="bh_fdr_ge_p_value",
                        reported_value=q_val,
                        expected_value=p_val,
                        rel_diff=max(rd_qp, tol + 1e-6) if rd_qp <= tol else rd_qp,
                        passed=False,
                        reason=f"FAERS '{pt}' violates BH-FDR invariant q >= p: q={q_val:.6g} < p={p_val:.6g}.",
                    )
                else:
                    _record(
                        category="faers",
                        entity=pt,
                        metric="bh_fdr_ge_p_value",
                        reported_value=q_val,
                        expected_value=p_val,
                        rel_diff=0.0,
                        passed=True,
                    )
                pq_groups.setdefault(row["drug_group"], []).append((p_val, q_val, pt))
                if row["has_2x2"]:
                    exact_2x2_groups.setdefault(row["drug_group"], []).append((pt, p_val, q_val))

        # Exact Benjamini-Hochberg q-value vector recomputation across complete 2x2 FAERS panels
        for grp_name, items_2x2 in sorted(exact_2x2_groups.items()):
            if len(items_2x2) == len(pq_groups.get(grp_name, [])):
                exp_qs = cleanroom_benjamini_hochberg([it[1] for it in items_2x2])
                for (pt_name, _pv, rep_qv), exp_qv in zip(items_2x2, exp_qs):
                    if rep_qv is not None:
                        rd_q = 0.0 if max(rep_qv, exp_qv) < 1e-12 else compute_rel_diff(rep_qv, exp_qv)
                        _record_numeric_parity(
                            category="faers",
                            entity=pt_name,
                            metric="bh_fdr_exact_vector",
                            reported=rep_qv,
                            expected=exp_qv,
                            rel_diff_override=rd_q,
                        )

        # Verify BH-FDR monotonicity across items sorted by ascending raw p-value
        for grp_name, pairs in sorted(pq_groups.items()):
            ordered = sorted(pairs, key=lambda t: (t[0], t[2]))
            entity_grp = f"faers_panel:{grp_name}" if grp_name else "faers_panel"
            mono_ok = True
            worst_rd = 0.0
            violations: list[str] = []
            for i in range(len(ordered) - 1):
                p_curr, q_curr, pt_curr = ordered[i]
                p_next, q_next, pt_next = ordered[i + 1]
                if q_curr > q_next + _MONOTONICITY_EPS:
                    mono_ok = False
                    rd_pair = compute_rel_diff(q_curr, q_next)
                    worst_rd = max(worst_rd, rd_pair)
                    violations.append(
                        f"{pt_curr}(p={p_curr:.4g},q={q_curr:.4g}) > {pt_next}(p={p_next:.4g},q={q_next:.4g})"
                    )
                elif math.isclose(p_curr, p_next, rel_tol=1e-9, abs_tol=0.0):
                    rd_tie = compute_rel_diff(q_curr, q_next)
                    if rd_tie > tol:
                        mono_ok = False
                        worst_rd = max(worst_rd, rd_tie)
                        violations.append(
                            f"tied p={p_curr:.4g} inconsistent q: {pt_curr}(q={q_curr:.4g}) vs {pt_next}(q={q_next:.4g})"
                        )
            _record(
                category="faers",
                entity=entity_grp,
                metric="bh_fdr_monotonicity",
                reported_value=float(len(ordered)),
                expected_value=float(len(ordered)),
                rel_diff=(0.0 if mono_ok else max(worst_rd, tol + 1e-6)),
                passed=mono_ok,
                reason=(
                    ""
                    if mono_ok
                    else f"BH-FDR monotonicity violated: {'; '.join(violations[:5])}"
                ),
            )

    # ------------------------------------------------------------------
    # (d) CoverageManifest accounting invariants
    # ------------------------------------------------------------------
    cm = ledger.coverage_manifest
    cm_entity = f"coverage_manifest:{cm.case_id}"

    docs_ok = cm.docs_total >= 0 and cm.docs_extracted >= 0 and cm.docs_extracted <= cm.docs_total
    _record(
        category="coverage_manifest",
        entity=cm_entity,
        metric="docs_extracted_le_docs_total",
        reported_value=float(cm.docs_extracted),
        expected_value=float(cm.docs_total),
        rel_diff=(0.0 if docs_ok else max(compute_rel_diff(float(cm.docs_extracted), float(cm.docs_total)), 1.0)),
        passed=docs_ok,
        reason=(
            ""
            if docs_ok
            else f"CoverageManifest invalid: docs_extracted ({cm.docs_extracted}) > docs_total ({cm.docs_total})."
        ),
    )

    ocr_ok = cm.docs_ocr_fallback >= 0 and cm.docs_ocr_fallback <= cm.docs_total
    _record(
        category="coverage_manifest",
        entity=cm_entity,
        metric="docs_ocr_fallback_le_docs_total",
        reported_value=float(cm.docs_ocr_fallback),
        expected_value=float(cm.docs_total),
        rel_diff=(0.0 if ocr_ok else max(compute_rel_diff(float(cm.docs_ocr_fallback), float(cm.docs_total)), 1.0)),
        passed=ocr_ok,
        reason=(
            ""
            if ocr_ok
            else f"CoverageManifest invalid: docs_ocr_fallback ({cm.docs_ocr_fallback}) > docs_total ({cm.docs_total})."
        ),
    )

    tables_ok = (
        cm.tables_total >= 0
        and cm.tables_downloaded >= 0
        and cm.tables_downloaded <= cm.tables_total
    )
    _record(
        category="coverage_manifest",
        entity=cm_entity,
        metric="tables_downloaded_le_tables_total",
        reported_value=float(cm.tables_downloaded),
        expected_value=float(cm.tables_total),
        rel_diff=(0.0 if tables_ok else max(compute_rel_diff(float(cm.tables_downloaded), float(cm.tables_total)), 1.0)),
        passed=tables_ok,
        reason=(
            ""
            if tables_ok
            else f"CoverageManifest invalid: tables_downloaded ({cm.tables_downloaded}) > tables_total ({cm.tables_total})."
        ),
    )

    unique_413 = set(cm.tables_413_capped)
    tables_sum = cm.tables_downloaded + len(unique_413)
    tables_sum_ok = tables_sum <= cm.tables_total
    _record(
        category="coverage_manifest",
        entity=cm_entity,
        metric="tables_downloaded_plus_413_le_tables_total",
        reported_value=float(tables_sum),
        expected_value=float(cm.tables_total),
        rel_diff=(0.0 if tables_sum_ok else max(compute_rel_diff(float(tables_sum), float(cm.tables_total)), 1.0)),
        passed=tables_sum_ok,
        reason=(
            ""
            if tables_sum_ok
            else f"CoverageManifest invalid: tables_downloaded ({cm.tables_downloaded}) + "
            f"tables_413_capped ({len(unique_413)}) > tables_total ({cm.tables_total})."
        ),
    )

    failed_checksum_files = sorted(
        fname for fname, status in cm.raw_archives_md5_verified.items() if status == "FAIL"
    )
    unaccounted_failures: list[str] = []
    for fname in failed_checksum_files:
        in_unread = any(
            item == f"checksum_fail:{fname}"
            or item == fname
            or bool(re.search(rf"(?<![A-Za-z0-9._-]){re.escape(fname)}(?![A-Za-z0-9._-])", item))
            for item in cm.unread_items
        )
        in_fallback = fname in cm.fallback_mappings
        if not (in_unread or in_fallback):
            unaccounted_failures.append(fname)

    contradictory_checksums: list[str] = []
    for item in cm.unread_items:
        if item.startswith("checksum_fail:"):
            fname = item[len("checksum_fail:") :].strip()
            if fname and cm.raw_archives_md5_verified.get(fname) == "PASS":
                contradictory_checksums.append(fname)

    checksum_ok = (len(unaccounted_failures) == 0) and (len(contradictory_checksums) == 0)
    accounted_count = len(failed_checksum_files) - len(unaccounted_failures)
    checksum_reasons: list[str] = []
    if unaccounted_failures:
        checksum_reasons.append(
            f"unaccounted checksum FAIL files missing from unread_items/fallback_mappings: {unaccounted_failures}"
        )
    if contradictory_checksums:
        checksum_reasons.append(
            f"checksum_fail unread_items contradicted by PASS status: {contradictory_checksums}"
        )
    _record(
        category="coverage_manifest",
        entity=cm_entity,
        metric="checksum_failures_accounted",
        reported_value=float(accounted_count),
        expected_value=float(len(failed_checksum_files)),
        rel_diff=(0.0 if checksum_ok else 1.0),
        passed=checksum_ok,
        reason="; ".join(checksum_reasons),
    )

    # ------------------------------------------------------------------
    # (e) Independent blind re-computation of Wave 1 Clinical Calculators
    # ------------------------------------------------------------------
    calc_payloads = _collect_clinical_calculator_payloads(ledger, clinical_calculators)
    for idx, (calc_type, entity_label, payload) in enumerate(calc_payloads, start=1):
        calc_entity = f"{calc_type}:{entity_label}" if entity_label != calc_type else f"{calc_type}#{idx}"

        if calc_type == "albumin_corrected_calcium":
            ca = _safe_float_or_none(
                payload.get("measured_calcium_mg_dl")
                if "measured_calcium_mg_dl" in payload
                else (
                    payload.get("calcium_mg_dl")
                    if "calcium_mg_dl" in payload
                    else payload.get("ca_mg_dl")
                )
            )
            alb = _safe_float_or_none(
                payload.get("albumin_g_dl") if "albumin_g_dl" in payload else payload.get("albumin")
            )
            rep = (
                payload.get("corrected_calcium_mg_dl")
                if "corrected_calcium_mg_dl" in payload
                else payload.get("ca_corr")
            )
            if ca is None or alb is None or ca <= 0.0 or alb <= 0.0:
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="albumin_corrected_calcium_mg_dl",
                    reported_value=_safe_float_or_none(rep),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"Invalid Albumin-corrected Calcium inputs: calcium={ca!r}, albumin={alb!r}."
                    ),
                )
            else:
                expected_ca_corr = ca + 0.8 * (4.0 - alb) if alb < 4.0 else ca
                _record_numeric_parity(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="albumin_corrected_calcium_mg_dl",
                    reported=rep,
                    expected=expected_ca_corr,
                )

        elif calc_type == "cockcroft_gault_crcl":
            age = _safe_float_or_none(
                payload.get("age_years") if "age_years" in payload else payload.get("age")
            )
            weight = _safe_float_or_none(
                payload.get("weight_kg") if "weight_kg" in payload else payload.get("weight")
            )
            cr = _safe_float_or_none(
                payload.get("serum_cr_mg_dl")
                if "serum_cr_mg_dl" in payload
                else (
                    payload.get("creatinine_mg_dl")
                    if "creatinine_mg_dl" in payload
                    else payload.get("cr_mg_dl")
                )
            )
            rep_crcl = payload.get("crcl_ml_min") if "crcl_ml_min" in payload else payload.get("crcl")

            raw_sex = payload.get("sex")
            raw_sex_factor = _safe_float_or_none(payload.get("sex_factor"))
            expected_sex_factor: Optional[float] = None
            sex_consistent = True
            if raw_sex is not None:
                s_low = str(raw_sex).strip().lower()
                if s_low in {"f", "female", "woman"}:
                    expected_sex_factor = 0.85
                elif s_low in {"m", "male", "man"}:
                    expected_sex_factor = 1.0
                else:
                    sex_consistent = False
                if (
                    expected_sex_factor is not None
                    and raw_sex_factor is not None
                    and abs(raw_sex_factor - expected_sex_factor) > 1e-9
                ):
                    sex_consistent = False
            elif raw_sex_factor in (0.85, 1.0):
                expected_sex_factor = raw_sex_factor
            else:
                sex_consistent = False

            if (
                age is None
                or weight is None
                or cr is None
                or expected_sex_factor is None
                or not sex_consistent
                or age <= 0.0
                or age >= 140.0
                or weight <= 0.0
                or cr <= 0.0
            ):
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="cockcroft_gault_crcl_ml_min",
                    reported_value=_safe_float_or_none(rep_crcl),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"Invalid Cockcroft-Gault inputs: age={age!r}, weight={weight!r}, "
                        f"cr={cr!r}, sex={raw_sex!r}, sex_factor={raw_sex_factor!r}."
                    ),
                )
            else:
                ht_cm = _safe_float_or_none(payload.get("height_cm"))
                weight_basis = str(
                    payload.get("weight_basis")
                    or payload.get("dosing_weight_basis")
                    or payload.get("weight_used_basis")
                    or ""
                ).strip().upper()
                expected_weight = weight
                if ht_cm is not None and ht_cm > 0.0:
                    ht_in = ht_cm / 2.54
                    base_ibw = 50.0 if expected_sex_factor == 1.0 else 45.5
                    ibw_kg = max(20.0, base_ibw + 2.3 * (ht_in - 60.0))
                    adjbw_04_kg = ibw_kg + 0.4 * (weight - ibw_kg)
                    if payload.get("ibw_kg") is not None:
                        _record_numeric_parity(
                            category="clinical_calculator",
                            entity=calc_entity,
                            metric="cockcroft_gault_ibw_kg",
                            reported=payload.get("ibw_kg"),
                            expected=ibw_kg,
                        )
                    if payload.get("adjbw_04_kg") is not None or payload.get("adjbw_kg") is not None:
                        _record_numeric_parity(
                            category="clinical_calculator",
                            entity=calc_entity,
                            metric="cockcroft_gault_adjbw_04_kg",
                            reported=(
                                payload.get("adjbw_04_kg")
                                if payload.get("adjbw_04_kg") is not None
                                else payload.get("adjbw_kg")
                            ),
                            expected=adjbw_04_kg,
                        )
                    if weight >= 1.2 * ibw_kg:
                        # Obesity >= 1.2x IBW: oncology dosing requires AdjBW_0.4 (never raw TBW overestimation)
                        expected_weight = adjbw_04_kg
                    elif weight_basis in {"IBW", "IDEAL"}:
                        expected_weight = ibw_kg
                    elif weight_basis in {"ADJBW", "ADJBW_0.4", "ADJBW_04", "ADJUSTED"}:
                        expected_weight = adjbw_04_kg
                    elif weight_basis in {"TBW", "ACTUAL"}:
                        expected_weight = weight
                    elif weight >= ibw_kg and payload.get("crcl_tbw_ml_min") is not None:
                        # Updated Stage 2A calculator reporting all 3 weights uses IBW in [1.0, 1.2)x IBW
                        expected_weight = ibw_kg
                expected_crcl = ((140.0 - age) * expected_weight) / (72.0 * cr) * expected_sex_factor
                _record_numeric_parity(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="cockcroft_gault_crcl_ml_min",
                    reported=rep_crcl,
                    expected=expected_crcl,
                )

        elif calc_type == "mosteller_bsa":
            ht = _safe_float_or_none(payload.get("height_cm"))
            wt = _safe_float_or_none(payload.get("weight_kg"))
            rep_bsa = payload.get("bsa_m2") if "bsa_m2" in payload else payload.get("bsa")
            if ht is None or wt is None or ht <= 0.0 or wt <= 0.0:
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="mosteller_bsa_m2",
                    reported_value=_safe_float_or_none(rep_bsa),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=f"Invalid Mosteller BSA inputs: height_cm={ht!r}, weight_kg={wt!r}.",
                )
            else:
                expected_bsa = math.sqrt((ht * wt) / 3600.0)
                _record_numeric_parity(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="mosteller_bsa_m2",
                    reported=rep_bsa,
                    expected=expected_bsa,
                )

        elif calc_type == "carboplatin_calvert_auc":
            auc = _safe_float_or_none(payload.get("target_auc"))
            gfr = _safe_float_or_none(
                payload.get("gfr_ml_min") if "gfr_ml_min" in payload else payload.get("gfr")
            )
            raw_cap = _safe_float_or_none(payload.get("gfr_cap_ml_min"))
            rep_dose = (
                payload.get("expected_dose_mg")
                if "expected_dose_mg" in payload
                else (
                    payload.get("dose_mg")
                    if "dose_mg" in payload
                    else payload.get("calvert_dose_mg")
                )
            )
            if auc is None or gfr is None or auc <= 0.0 or gfr <= 0.0:
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="carboplatin_calvert_dose_mg",
                    reported_value=_safe_float_or_none(rep_dose),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=f"Invalid Carboplatin Calvert inputs: target_auc={auc!r}, gfr_ml_min={gfr!r}.",
                )
            elif (
                "gfr_cap_ml_min" in payload
                and payload.get("gfr_cap_ml_min") is not None
                and raw_cap is None
            ):
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="carboplatin_gfr_cap_ml_min",
                    reported_value=None,
                    expected_value=125.0,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"Invalid non-numeric/non-finite carboplatin GFR cap: {payload.get('gfr_cap_ml_min')!r}."
                    ),
                )
            elif raw_cap is not None and (raw_cap <= 0.0 or raw_cap > 125.0):
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="carboplatin_gfr_cap_ml_min",
                    reported_value=raw_cap,
                    expected_value=125.0,
                    rel_diff=max(compute_rel_diff(raw_cap, 125.0), 1.0),
                    passed=False,
                    reason=(
                        f"Carboplatin GFR cap {raw_cap:g} violates FDA/GOG <= 125 mL/min safety cap."
                    ),
                )
            else:
                cap_applied = min(raw_cap, 125.0) if raw_cap is not None else 125.0
                expected_eff_gfr = min(gfr, cap_applied)
                expected_dose = auc * (expected_eff_gfr + 25.0)
                if "effective_gfr_ml_min" in payload and payload.get("effective_gfr_ml_min") is not None:
                    _record_numeric_parity(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="carboplatin_effective_gfr_ml_min",
                        reported=payload.get("effective_gfr_ml_min"),
                        expected=expected_eff_gfr,
                    )
                _record_numeric_parity(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="carboplatin_calvert_dose_mg",
                    reported=rep_dose,
                    expected=expected_dose,
                )

        elif calc_type == "nci_odwg_hepatic":
            tbil = _safe_float_or_none(
                payload.get("total_bilirubin_mg_dl")
                if "total_bilirubin_mg_dl" in payload
                else (
                    payload.get("tbil_mg_dl") if "tbil_mg_dl" in payload else payload.get("tbil")
                )
            )
            tbil_uln = _safe_float_or_none(
                payload.get("tbil_uln_mg_dl")
                if "tbil_uln_mg_dl" in payload
                else payload.get("tbil_uln", 1.2)
            )
            ast = _safe_float_or_none(
                payload.get("ast_u_l") if "ast_u_l" in payload else payload.get("ast")
            )
            ast_uln = _safe_float_or_none(
                payload.get("ast_uln_u_l")
                if "ast_uln_u_l" in payload
                else payload.get("ast_uln", 40.0)
            )
            rep_group_raw = (
                payload.get("odwg_group")
                if "odwg_group" in payload
                else (
                    payload.get("hepatic_group")
                    if "hepatic_group" in payload
                    else payload.get("group")
                )
            )
            if (
                tbil is None
                or tbil_uln is None
                or ast is None
                or ast_uln is None
                or tbil < 0.0
                or ast < 0.0
                or tbil_uln <= 0.0
                or ast_uln <= 0.0
            ):
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="nci_odwg_hepatic_group",
                    reported_value=None,
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"Invalid NCI-ODWG inputs: tbil={tbil!r}/{tbil_uln!r}, ast={ast!r}/{ast_uln!r}."
                    ),
                )
            else:
                exp_tbil_ratio = tbil / tbil_uln
                exp_ast_ratio = ast / ast_uln
                if exp_tbil_ratio > 3.0:
                    expected_group = "SEVERE"
                elif exp_tbil_ratio > 1.5:
                    expected_group = "MODERATE"
                elif exp_tbil_ratio > 1.0 or exp_ast_ratio > 1.0:
                    expected_group = "MILD"
                else:
                    expected_group = "NORMAL"

                if payload.get("tbil_uln_ratio") is not None:
                    _record_numeric_parity(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="nci_odwg_tbil_uln_ratio",
                        reported=payload.get("tbil_uln_ratio"),
                        expected=exp_tbil_ratio,
                    )
                if payload.get("ast_uln_ratio") is not None:
                    _record_numeric_parity(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="nci_odwg_ast_uln_ratio",
                        reported=payload.get("ast_uln_ratio"),
                        expected=exp_ast_ratio,
                    )

                rep_group = str(rep_group_raw or "").strip().upper()
                group_ord = {"NORMAL": 0.0, "MILD": 1.0, "MODERATE": 2.0, "SEVERE": 3.0}
                exact_ok = rep_group == expected_group
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="nci_odwg_hepatic_group",
                    reported_value=group_ord.get(rep_group),
                    expected_value=group_ord[expected_group],
                    rel_diff=0.0 if exact_ok else 1.0,
                    passed=exact_ok,
                    reason=(
                        ""
                        if exact_ok
                        else f"NCI-ODWG categorical mismatch: reported={rep_group!r} vs expected={expected_group!r} "
                        f"(TBIL/ULN={exp_tbil_ratio:.4f}, AST/ULN={exp_ast_ratio:.4f})."
                    ),
                )

        elif calc_type == "child_pugh":
            tbil = _safe_float_or_none(payload.get("total_bilirubin_mg_dl"))
            alb = _safe_float_or_none(payload.get("albumin_g_dl"))
            inr = _safe_float_or_none(payload.get("inr"))
            asc = str(payload.get("ascites") or "").strip().lower()
            enc = str(payload.get("encephalopathy") or "").strip().lower()
            undoc_set = {"", "undocumented", "unverified", "unknown", "none_documented"}
            asc_undoc = payload.get("ascites") is None or asc in undoc_set
            enc_undoc = payload.get("encephalopathy") is None or enc in undoc_set
            asc_pts = {"none": 1, "mild_moderate": 2, "severe": 3}.get(asc)
            enc_pts = {"none": 1, "grade_1_2": 2, "grade_3_4": 3}.get(enc)
            has_range_fields = (
                payload.get("min_total_score") is not None
                or payload.get("score_min") is not None
            )
            if (
                tbil is None
                or alb is None
                or inr is None
                or tbil < 0.0
                or alb <= 0.0
                or inr <= 0.0
                or (not has_range_fields and (asc_pts is None or enc_pts is None))
                or (has_range_fields and ((not asc_undoc and asc_pts is None) or (not enc_undoc and enc_pts is None)))
            ):
                _record(
                    category="clinical_calculator",
                    entity=calc_entity,
                    metric="child_pugh_score",
                    reported_value=_safe_float_or_none(payload.get("total_score")),
                    expected_value=None,
                    rel_diff=1.0,
                    passed=False,
                    reason=(
                        f"Invalid Child-Pugh inputs: tbil={tbil!r}, alb={alb!r}, inr={inr!r}, "
                        f"ascites={asc!r}, encephalopathy={enc!r}."
                    ),
                )
            else:
                b_pts = 1 if tbil < 2.0 else (2 if tbil <= 3.0 else 3)
                a_pts = 1 if alb > 3.5 else (2 if alb >= 2.8 else 3)
                i_pts = 1 if inr < 1.7 else (2 if inr <= 2.3 else 3)
                if has_range_fields and (asc_undoc or enc_undoc):
                    min_score = b_pts + a_pts + i_pts + (1 if asc_undoc else int(asc_pts or 1)) + (1 if enc_undoc else int(enc_pts or 1))
                    max_score = b_pts + a_pts + i_pts + (3 if asc_undoc else int(asc_pts or 3)) + (3 if enc_undoc else int(enc_pts or 3))
                    rep_min = payload.get("min_total_score") if payload.get("min_total_score") is not None else payload.get("score_min")
                    rep_max = payload.get("max_total_score") if payload.get("max_total_score") is not None else payload.get("score_max")
                    _record_numeric_parity(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="child_pugh_min_score",
                        reported=rep_min,
                        expected=float(min_score),
                        exact_int=True,
                    )
                    if rep_max is not None:
                        _record_numeric_parity(
                            category="clinical_calculator",
                            entity=calc_entity,
                            metric="child_pugh_max_score",
                            reported=rep_max,
                            expected=float(max_score),
                            exact_int=True,
                        )
                else:
                    exp_score = b_pts + a_pts + i_pts + int(asc_pts or 1) + int(enc_pts or 1)
                    exp_cls = "A" if exp_score <= 6 else ("B" if exp_score <= 9 else "C")
                    _record_numeric_parity(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="child_pugh_score",
                        reported=payload.get("total_score"),
                        expected=float(exp_score),
                        exact_int=True,
                    )
                    rep_cls = str(payload.get("child_pugh_class") or "").strip().upper()
                    cls_ok = rep_cls == exp_cls
                    cls_ord = {"A": 1.0, "B": 2.0, "C": 3.0}
                    _record(
                        category="clinical_calculator",
                        entity=calc_entity,
                        metric="child_pugh_class",
                        reported_value=cls_ord.get(rep_cls),
                        expected_value=cls_ord[exp_cls],
                        rel_diff=0.0 if cls_ok else 1.0,
                        passed=cls_ok,
                        reason=(
                            ""
                            if cls_ok
                            else f"Child-Pugh class mismatch: reported={rep_cls!r} vs expected={exp_cls!r} (score={exp_score})."
                        ),
                    )

    # ------------------------------------------------------------------
    # (f) Independent blind re-computation of Serial Response Criteria
    #     (RECIST 1.1 / iRECIST / RANO 2.0 / Lugano) from lesion_measurements
    # ------------------------------------------------------------------
    raw_reported_assessments: list[Any] = []
    if response_assessments is not None:
        raw_reported_assessments.extend(list(response_assessments))
    elif ledger.response_assessments:
        raw_reported_assessments.extend(list(ledger.response_assessments))

    if raw_reported_assessments:
        if not ledger.lesion_measurements:
            _record(
                category="response_criteria",
                entity="response_assessments",
                metric="raw_lesion_measurements_present",
                reported_value=float(len(raw_reported_assessments)),
                expected_value=0.0,
                rel_diff=1.0,
                passed=False,
                reason=(
                    f"CaseLedger/payload reports {len(raw_reported_assessments)} response_assessments "
                    "without raw lesion_measurements to recompute from."
                ),
            )
        else:
            parsed_reported: list[tuple[str, dict[str, Any]]] = []
            criteria_groups_needed: set[str] = set()
            for r_idx, raw_item in enumerate(raw_reported_assessments, start=1):
                rmap = _to_plain_mapping(raw_item)
                if rmap is None:
                    _record(
                        category="response_criteria",
                        entity=f"assessment#{r_idx}",
                        metric="schema_valid",
                        reported_value=None,
                        expected_value=1.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Unsupported response_assessment entry type: {type(raw_item).__name__}.",
                    )
                    continue
                crit = str(rmap.get("criteria_system") or "RECIST_1_1").strip().upper()
                criteria_groups_needed.add(crit)
                parsed_reported.append((crit, rmap))

            expected_index: dict[tuple[str, date], ResponseAssessmentRecord] = {}
            for crit in sorted(criteria_groups_needed):
                try:
                    recomputed_list = cleanroom_compute_serial_response_assessments(
                        ledger.lesion_measurements,
                        criteria_system=crit,
                    )
                except ValueError as exc:
                    _record(
                        category="response_criteria",
                        entity=f"criteria:{crit}",
                        metric="criteria_system_supported",
                        reported_value=None,
                        expected_value=1.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Invalid response criteria_system {crit!r}: {exc}",
                    )
                    continue
                for exp_rec in recomputed_list:
                    expected_index[(crit, exp_rec.scan_date)] = exp_rec

            for r_idx, (crit, rmap) in enumerate(parsed_reported, start=1):
                raw_dt = rmap.get("scan_date")
                try:
                    scan_dt = raw_dt if isinstance(raw_dt, date) else parse_lab_date(raw_dt)
                except (TypeError, ValueError):
                    _record(
                        category="response_criteria",
                        entity=f"{crit}#assessment_{r_idx}",
                        metric="scan_date_valid",
                        reported_value=None,
                        expected_value=1.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=f"Invalid or missing scan_date in response assessment: {raw_dt!r}.",
                    )
                    continue

                entity = f"{crit}:{scan_dt.isoformat()}"
                exp_rec = expected_index.get((crit, scan_dt))
                if exp_rec is None:
                    _record(
                        category="response_criteria",
                        entity=entity,
                        metric="scan_date_present_in_raw_lesions",
                        reported_value=1.0,
                        expected_value=0.0,
                        rel_diff=1.0,
                        passed=False,
                        reason=(
                            f"Reported response assessment for {crit} on {scan_dt.isoformat()} "
                            "has no matching raw lesion_measurements scan_date."
                        ),
                    )
                    continue

                # SLD (mm) parity for RECIST 1.1 / iRECIST / generic
                if exp_rec.sld_mm is not None or rmap.get("sld_mm") is not None:
                    if exp_rec.sld_mm is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="sld_mm",
                            reported_value=_safe_float_or_none(rmap.get("sld_mm")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=f"Reported sld_mm={rmap.get('sld_mm')!r} when {crit} does not compute SLD.",
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="sld_mm",
                            reported=rmap.get("sld_mm"),
                            expected=float(exp_rec.sld_mm),
                        )

                # SPD / PPD (mm^2) parity for RANO 2.0 / Lugano
                if exp_rec.spd_mm2 is not None or rmap.get("spd_mm2") is not None:
                    if exp_rec.spd_mm2 is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="spd_mm2",
                            reported_value=_safe_float_or_none(rmap.get("spd_mm2")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=f"Reported spd_mm2={rmap.get('spd_mm2')!r} when {crit} does not compute SPD.",
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="spd_mm2",
                            reported=rmap.get("spd_mm2"),
                            expected=float(exp_rec.spd_mm2),
                        )

                # % change from baseline parity
                if exp_rec.pct_change_from_baseline is not None or rmap.get("pct_change_from_baseline") is not None:
                    if exp_rec.pct_change_from_baseline is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="pct_change_from_baseline",
                            reported_value=_safe_float_or_none(rmap.get("pct_change_from_baseline")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=(
                                f"Reported pct_change_from_baseline={rmap.get('pct_change_from_baseline')!r} "
                                "when baseline reference metric is undefined/zero."
                            ),
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="pct_change_from_baseline",
                            reported=rmap.get("pct_change_from_baseline"),
                            expected=float(exp_rec.pct_change_from_baseline),
                        )

                # % change from nadir parity
                if exp_rec.pct_change_from_nadir is not None or rmap.get("pct_change_from_nadir") is not None:
                    if exp_rec.pct_change_from_nadir is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="pct_change_from_nadir",
                            reported_value=_safe_float_or_none(rmap.get("pct_change_from_nadir")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=(
                                f"Reported pct_change_from_nadir={rmap.get('pct_change_from_nadir')!r} "
                                "when nadir reference metric is undefined/zero."
                            ),
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="pct_change_from_nadir",
                            reported=rmap.get("pct_change_from_nadir"),
                            expected=float(exp_rec.pct_change_from_nadir),
                        )

                # Absolute mm increase from nadir when populated
                if (
                    "abs_change_from_nadir_mm" in rmap
                    and rmap.get("abs_change_from_nadir_mm") is not None
                ):
                    if exp_rec.abs_change_from_nadir_mm is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="abs_change_from_nadir_mm",
                            reported_value=_safe_float_or_none(rmap.get("abs_change_from_nadir_mm")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=(
                                f"Reported abs_change_from_nadir_mm={rmap.get('abs_change_from_nadir_mm')!r} "
                                "when nadir reference metric is undefined."
                            ),
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="abs_change_from_nadir_mm",
                            reported=rmap.get("abs_change_from_nadir_mm"),
                            expected=float(exp_rec.abs_change_from_nadir_mm),
                        )

                # Deauville score exact int parity when populated
                if exp_rec.deauville_score is not None or rmap.get("deauville_score") is not None:
                    if exp_rec.deauville_score is None:
                        _record(
                            category="response_criteria",
                            entity=entity,
                            metric="deauville_score",
                            reported_value=_safe_float_or_none(rmap.get("deauville_score")),
                            expected_value=None,
                            rel_diff=1.0,
                            passed=False,
                            reason=f"Reported deauville_score={rmap.get('deauville_score')!r} absent in raw lesions.",
                        )
                    else:
                        _record_numeric_parity(
                            category="response_criteria",
                            entity=entity,
                            metric="deauville_score",
                            reported=rmap.get("deauville_score"),
                            expected=float(exp_rec.deauville_score),
                            exact_int=True,
                        )

                # Exact categorical response_call verification when reported
                if rmap.get("response_call") is not None:
                    rep_call = str(rmap.get("response_call")).strip()
                    exp_call = exp_rec.response_call
                    call_ok = rep_call.upper() == exp_call.upper()
                    _record(
                        category="response_criteria",
                        entity=entity,
                        metric="response_call",
                        reported_value=1.0 if call_ok else 0.0,
                        expected_value=1.0,
                        rel_diff=0.0 if call_ok else 1.0,
                        passed=call_ok,
                        reason=(
                            ""
                            if call_ok
                            else f"Response call mismatch on {entity}: reported={rep_call!r} vs recomputed={exp_call!r}."
                        ),
                    )

    # ------------------------------------------------------------------
    # Aggregate report
    # ------------------------------------------------------------------
    failed_checks = [c for c in checks if not c.passed]
    max_rel_diff = max((c.rel_diff for c in checks), default=0.0)
    passed = (len(failed_checks) == 0) and (max_rel_diff <= tol)

    if passed:
        summary = (
            f"Stage 6B clean-room recomputation PASSED: {len(checks)}/{len(checks)} checks "
            f"within tolerance {tol:.4g} (max_rel_diff={max_rel_diff:.6g})."
        )
    else:
        sample_fails = "; ".join(
            f"{fc.category}:{fc.entity}.{fc.metric} ({fc.reason or f'rel_diff={fc.rel_diff:.4g}'})"
            for fc in failed_checks[:5]
        )
        summary = (
            f"Stage 6B clean-room recomputation FAILED: {len(failed_checks)}/{len(checks)} checks failed "
            f"(max_rel_diff={max_rel_diff:.6g}, tolerance={tol:.4g}): {sample_fails}"
        )

    return CleanRoomReport(
        passed=passed,
        max_rel_diff=max_rel_diff,
        tolerance=tol,
        checks_run=len(checks),
        failed_checks=failed_checks,
        raw_labs_independent=raw_labs_independent,
        summary=summary,
    )


__all__ = [
    "CheckCategory",
    "CleanRoomCheckItem",
    "CleanRoomReport",
    "DEFAULT_CLEANROOM_TOLERANCE",
    "cleanroom_benjamini_hochberg",
    "cleanroom_clopper_pearson_upper",
    "cleanroom_compute_serial_response_assessments",
    "cleanroom_fisher_exact_p",
    "cleanroom_grade_ctcae_v5_draw",
    "compute_rel_diff",
    "run_cleanroom_recomputation",
]
