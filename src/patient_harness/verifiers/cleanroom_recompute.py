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
)

DEFAULT_CLEANROOM_TOLERANCE: float = 0.001
_MONOTONICITY_EPS: float = 1e-12
_ROUND4_MATCH_EPS: float = 1e-12

CheckCategory = Literal["pharmacology", "lab_audit", "faers", "coverage_manifest"]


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
                grouped.setdefault(alt_key, grouped[canon_key])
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

    pt = str(raw.get("preferred_term") or raw.get("pt") or raw.get("term") or f"faers_row_{idx}").strip()
    has_2x2 = (
        all(k in raw and raw[k] is not None for k in ("a_drug_event", "b_drug_other", "c_other_event", "d_other_other"))
        or all(k in raw and raw[k] is not None for k in ("a", "b", "c", "d"))
    )
    a = _safe_int_or_none(raw.get("a_drug_event", raw.get("a")))
    b = _safe_int_or_none(raw.get("b_drug_other", raw.get("b")))
    c = _safe_int_or_none(raw.get("c_other_event", raw.get("c")))
    d = _safe_int_or_none(raw.get("d_other_other", raw.get("d")))

    raw_prr = raw.get("prr")
    raw_ror = raw.get("ror")
    raw_p = raw.get("p_value", raw.get("pval"))
    raw_q = raw.get("bh_fdr", raw.get("q_value", raw.get("fdr", raw.get("q"))))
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


def run_cleanroom_recomputation(
    ledger: CaseLedger,
    *,
    normalized_labs: Optional[Any] = None,
    audited_faers: Optional[Sequence[Any]] = None,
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
                    cmax_val = float(gate.cmax_u_nm)
                    pot_val = float(gate.potency_nm)
                    expected_occ = (cmax_val / (cmax_val + pot_val)) * 100.0
                    best_expected_occ = expected_occ
                    if gate.cavg_u_nm is not None and _is_finite_number(gate.cavg_u_nm) and float(gate.cavg_u_nm) >= 0.0:
                        cavg_val = float(gate.cavg_u_nm)
                        expected_occ_cavg = (cavg_val / (cavg_val + pot_val)) * 100.0
                        if _is_finite_number(gate.occ_0atp_upper_bound_pct):
                            rep_occ = float(gate.occ_0atp_upper_bound_pct)
                            if compute_rel_diff(rep_occ, expected_occ_cavg) < compute_rel_diff(rep_occ, expected_occ):
                                best_expected_occ = expected_occ_cavg
                    _record_numeric_parity(
                        category="pharmacology",
                        entity=entity,
                        metric="occ_0atp_upper_bound_pct",
                        reported=gate.occ_0atp_upper_bound_pct,
                        expected=best_expected_occ,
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
        for audit in ledger.lab_audits:
            if audit.all_draws:
                internal_draws = [(d.draw_date, d.value_num) for d in audit.all_draws]
                _audit_single_lab(audit, internal_draws)

    # ------------------------------------------------------------------
    # (c) FAERS 2x2 PRR / ROR & BH-FDR bounds + monotonicity
    # ------------------------------------------------------------------
    if audited_faers is not None:
        pq_groups: dict[str, list[tuple[float, float, str]]] = {}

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
            item == f"checksum_fail:{fname}" or fname in item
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
        summary=summary,
    )


__all__ = [
    "CheckCategory",
    "CleanRoomCheckItem",
    "CleanRoomReport",
    "DEFAULT_CLEANROOM_TOLERANCE",
    "compute_rel_diff",
    "run_cleanroom_recomputation",
]
