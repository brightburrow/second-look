"""Deterministic oncology radiologic response-criteria calculator.

Implements reproducible, zero-dependency, case-agnostic serial response assessment for:
  - RECIST 1.1 (Eisenhauer et al., Eur J Cancer 2009): Sum of Longest Diameters (SLD, mm),
    using short axis for pathological lymph nodes when perpendicular diameter is provided;
    CR (non-nodal == 0 mm and lymph-node short axis < 10 mm), PR (<= -30% from baseline),
    SD, and PD (>= +20% AND >= +5 mm absolute increase from nadir, or new lesion).
  - iRECIST (Seymour et al., Lancet Oncol 2017): Unconfirmed progression (iUPD) on initial
    RECIST-equivalent progression vs confirmed progression (iCPD) on a subsequent scan with
    >= +5 mm further SLD growth or additional new lesion, plus pseudoprogression reset
    (iUPD -> iCR/iPR/iSD) when burden regresses below progression criteria.
  - RANO 2.0 (Wen et al., J Clin Oncol 2023): Sum of Products of Perpendicular Diameters
    (SPD/PPD, mm^2 = sum(longest * perpendicular)); CR (0 mm^2), PR (<= -50% from baseline),
    MR (-25% to -50% from baseline), SD, and PD (>= +25% from nadir or new measurable lesion).
  - Lugano 2014 (Cheson et al., J Clin Oncol 2014): PET 5-point Deauville score (1-3 CMR;
    4-5 with metabolic/anatomic decrease PMR; 4-5 with unchanged uptake NMR; 4-5 with
    increase or new FDG-avid lesion PMD) alongside CT-based SPD (PR <= -50% from baseline,
    PD >= +50% from nadir or new lesion).
  - PCWG3 / OTHER: Clean deterministic SLD/SPD trajectory fallback.

All calculations are pure Python and independently verified by Stage 6B clean-room
recomputation (`cleanroom_recompute.py`) within <= 0.1% relative tolerance.
"""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Mapping, Optional, Sequence

from patient_harness.schemas.contracts import (
    ResponseAssessmentRecord,
    ResponseCriteriaSystem,
    SerialLesionRecord,
)

_EPS: float = 1e-9
_VALID_CRITERIA: frozenset[str] = frozenset(
    {"RECIST_1_1", "IRECIST", "RANO_2_0", "LUGANO", "PCWG3", "OTHER"}
)


def _round_metric(val: float) -> float:
    """Round deterministic outputs to 6 decimals so clean-room drift stays well below 1e-6."""
    return round(float(val), 6)


def _normalize_criteria_system(raw: Optional[str]) -> Optional[ResponseCriteriaSystem]:
    if raw is None:
        return None
    norm = str(raw).strip().upper().replace("-", "_").replace(".", "_").replace(" ", "_")
    aliases: dict[str, ResponseCriteriaSystem] = {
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
    if norm in aliases:
        return aliases[norm]
    if norm in _VALID_CRITERIA:
        return norm  # type: ignore[return-value]
    raise ValueError(
        f"Unsupported response criteria_system {raw!r}; expected one of {sorted(_VALID_CRITERIA)}"
    )


def _coerce_lesion_record(item: SerialLesionRecord | Mapping[str, Any]) -> SerialLesionRecord:
    if isinstance(item, SerialLesionRecord):
        return item
    if isinstance(item, Mapping):
        d = dict(item)
        if "criteria_system" in d and d["criteria_system"] is not None:
            d["criteria_system"] = _normalize_criteria_system(str(d["criteria_system"]))
        return SerialLesionRecord.model_validate(d)
    raise TypeError(
        f"Expected SerialLesionRecord or Mapping, got {type(item).__name__}"
    )


def _recist_lesion_diameter_mm(rec: SerialLesionRecord) -> Optional[float]:
    """Return effective RECIST 1.1 / iRECIST diameter in mm (short axis for lymph nodes)."""
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    if rec.is_lymph_node:
        if ld is not None and pd is not None:
            return min(float(ld), float(pd))
        if pd is not None:
            return float(pd)
        if ld is not None:
            return float(ld)
        return None
    if ld is not None:
        return float(ld)
    return None


def _bidimensional_product_mm2(rec: SerialLesionRecord) -> Optional[float]:
    """Return bidimensional lesion product (longest * perpendicular) in mm^2."""
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    if ld is not None and pd is not None:
        return float(ld) * float(pd)
    if ld is not None and float(ld) == 0.0 and pd is None:
        return 0.0
    if pd is not None and float(pd) == 0.0 and ld is None:
        return 0.0
    return None


def _pct_change(current: float, reference: float) -> Optional[float]:
    """Compute signed percentage change ``(current - reference) / reference * 100``."""
    if not (math.isfinite(current) and math.isfinite(reference)):
        return None
    if reference == 0.0:
        return 0.0 if current == 0.0 else None
    return ((current - reference) / reference) * 100.0


def _pick_scan_modality(records: Sequence[SerialLesionRecord]) -> Optional[str]:
    for r in records:
        if r.modality and r.modality.strip():
            return r.modality.strip()
    return None


def _compute_for_single_system(
    records: Sequence[SerialLesionRecord],
    criteria: ResponseCriteriaSystem,
) -> list[ResponseAssessmentRecord]:
    by_date: dict[date, list[SerialLesionRecord]] = {}
    for rec in records:
        by_date.setdefault(rec.scan_date, []).append(rec)

    ordered_dates = sorted(by_date.keys())
    if not ordered_dates:
        return []

    if criteria in {"RECIST_1_1", "IRECIST"}:
        return _compute_recist_or_irecist(ordered_dates, by_date, criteria)
    if criteria == "RANO_2_0":
        return _compute_rano_2_0(ordered_dates, by_date)
    if criteria == "LUGANO":
        return _compute_lugano(ordered_dates, by_date)
    return _compute_generic_fallback(ordered_dates, by_date, criteria)


def _compute_recist_or_irecist(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
    criteria: ResponseCriteriaSystem,
) -> list[ResponseAssessmentRecord]:
    is_irecist = criteria == "IRECIST"
    assessments: list[ResponseAssessmentRecord] = []

    baseline_sld: Optional[float] = None
    nadir_sld: Optional[float] = None
    nadir_date: Optional[date] = None

    # iRECIST progression confirmation state
    in_iupd: bool = False
    iupd_confirmed: bool = False
    iupd_sld: Optional[float] = None
    iupd_new_lesion_ids: set[str] = set()
    iupd_new_lesion_diams: dict[str, float] = {}

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_pairs: list[tuple[SerialLesionRecord, float]] = []
        for r in scan_recs:
            if r.is_target and not r.new_lesion:
                diam = _recist_lesion_diameter_mm(r)
                if diam is not None:
                    target_pairs.append((r, diam))

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        sld = sum(d for _, d in target_pairs) if target_pairs else None
        deauville_vals = [r.deauville_score for r in scan_recs if r.deauville_score is not None]
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]

        if idx == 0:
            baseline_sld = sld
            nadir_sld = sld
            nadir_date = scan_dt if sld is not None else None
            pct_base = 0.0 if sld is not None else None
            pct_nadir = 0.0 if sld is not None else None
            abs_nadir = 0.0 if sld is not None else None
            assessments.append(
                ResponseAssessmentRecord(
                    scan_date=scan_dt,
                    criteria_system=criteria,
                    modality=modality,
                    target_lesion_count=len(target_pairs),
                    sld_mm=_round_metric(sld) if sld is not None else None,
                    baseline_metric=_round_metric(baseline_sld) if baseline_sld is not None else None,
                    nadir_metric=_round_metric(nadir_sld) if nadir_sld is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=pct_base,
                    pct_change_from_nadir=pct_nadir,
                    abs_change_from_nadir_mm=abs_nadir,
                    new_lesion_present=bool(new_recs),
                    deauville_score=max(deauville_vals) if deauville_vals else None,
                    max_suv=_round_metric(max(suv_vals)) if suv_vals else None,
                    response_call="BASELINE",
                    irecist_confirmation_status="NONE" if is_irecist else None,
                )
            )
            continue

        # Update nadir if current SLD establishes a new smallest sum on study
        if sld is not None:
            if nadir_sld is None or sld < nadir_sld:
                nadir_sld = sld
                nadir_date = scan_dt

        pct_base = (
            _pct_change(sld, baseline_sld)
            if (sld is not None and baseline_sld is not None)
            else None
        )
        pct_nadir = (
            _pct_change(sld, nadir_sld)
            if (sld is not None and nadir_sld is not None)
            else None
        )
        abs_nadir = (
            (sld - nadir_sld)
            if (sld is not None and nadir_sld is not None)
            else None
        )

        # Standard RECIST 1.1 CR / PR / PD predicates
        all_non_nodal_zero = all(d == 0.0 for r, d in target_pairs if not r.is_lymph_node)
        all_nodes_normal = all(d < 10.0 - _EPS for r, d in target_pairs if r.is_lymph_node)
        is_cr = bool(target_pairs) and all_non_nodal_zero and all_nodes_normal and not new_lesion_present

        reappeared_after_cr = nadir_sld == 0.0 and sld is not None and sld > 0.0
        sld_pd = (
            pct_nadir is not None
            and abs_nadir is not None
            and pct_nadir >= 20.0 - _EPS
            and abs_nadir >= 5.0 - _EPS
        )
        recist_pd = new_lesion_present or reappeared_after_cr or sld_pd
        is_pr = (
            not recist_pd
            and not is_cr
            and pct_base is not None
            and pct_base <= -30.0 + _EPS
        )

        irecist_status: Optional[str] = None
        note_parts: list[str] = []

        if not is_irecist:
            if recist_pd:
                call = "PD"
                if new_lesion_present:
                    note_parts.append("New lesion(s) detected.")
                if sld_pd:
                    note_parts.append("Target SLD increased >=20% and >=5 mm from nadir.")
            elif is_cr:
                call = "CR"
            elif is_pr:
                call = "PR"
            elif target_pairs:
                call = "SD"
            else:
                call = "NE"
        else:
            # iRECIST state machine (Seymour et al., Lancet Oncol 2017)
            if iupd_confirmed:
                call = "iCPD"
                irecist_status = "CONFIRMED_ICPD"
                note_parts.append("Previously confirmed iCPD.")
            elif not in_iupd:
                if recist_pd:
                    call = "iUPD"
                    irecist_status = "UNCONFIRMED_IUPD"
                    in_iupd = True
                    iupd_sld = sld
                    iupd_new_lesion_ids = {r.lesion_id for r in new_recs}
                    iupd_new_lesion_diams = {
                        r.lesion_id: d
                        for r in new_recs
                        if (d := _recist_lesion_diameter_mm(r)) is not None
                    }
                    note_parts.append(
                        "Initial progression under iRECIST is unconfirmed (iUPD); requires confirmatory scan (typically 4-8 weeks)."
                    )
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
                # Subsequent scan after prior iUPD: evaluate confirmation (iCPD) vs pseudoprogression reset
                further_target_growth = (
                    sld is not None
                    and iupd_sld is not None
                    and (sld - iupd_sld) >= 5.0 - _EPS
                )
                cur_new_ids = {r.lesion_id for r in new_recs}
                additional_new_lesion = bool(cur_new_ids - iupd_new_lesion_ids)
                new_lesion_growth = any(
                    (
                        r.lesion_id in iupd_new_lesion_diams
                        and (d := _recist_lesion_diameter_mm(r)) is not None
                        and (d - iupd_new_lesion_diams[r.lesion_id]) >= 5.0 - _EPS
                    )
                    for r in new_recs
                )
                if further_target_growth or additional_new_lesion or new_lesion_growth:
                    call = "iCPD"
                    irecist_status = "CONFIRMED_ICPD"
                    iupd_confirmed = True
                    note_parts.append(
                        "Confirmed immune progression (iCPD) on subsequent scan after prior iUPD."
                    )
                elif not recist_pd:
                    # Pseudoprogression resolved: bar resets cleanly
                    in_iupd = False
                    iupd_sld = None
                    iupd_new_lesion_ids = set()
                    iupd_new_lesion_diams = {}
                    irecist_status = "RESET_AFTER_IUPD"
                    if is_cr:
                        call = "iCR"
                    elif is_pr:
                        call = "iPR"
                    elif target_pairs:
                        call = "iSD"
                    else:
                        call = "NE"
                    note_parts.append(
                        "Prior unconfirmed iUPD regressed below progression threshold (pseudoprogression pattern; iRECIST bar reset)."
                    )
                else:
                    call = "iUPD"
                    irecist_status = "UNCONFIRMED_IUPD"
                    note_parts.append(
                        "Remains unconfirmed iUPD (no >=5 mm further target growth or additional new lesion since initial iUPD)."
                    )

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system=criteria,
                modality=modality,
                target_lesion_count=len(target_pairs),
                sld_mm=_round_metric(sld) if sld is not None else None,
                baseline_metric=_round_metric(baseline_sld) if baseline_sld is not None else None,
                nadir_metric=_round_metric(nadir_sld) if nadir_sld is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_round_metric(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_round_metric(pct_nadir) if pct_nadir is not None else None,
                abs_change_from_nadir_mm=_round_metric(abs_nadir) if abs_nadir is not None else None,
                new_lesion_present=new_lesion_present,
                deauville_score=max(deauville_vals) if deauville_vals else None,
                max_suv=_round_metric(max(suv_vals)) if suv_vals else None,
                response_call=call,
                irecist_confirmation_status=irecist_status,  # type: ignore[arg-type]
                notes=" ".join(note_parts) if note_parts else None,
            )
        )

    return assessments


def _compute_rano_2_0(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
) -> list[ResponseAssessmentRecord]:
    assessments: list[ResponseAssessmentRecord] = []
    baseline_spd: Optional[float] = None
    nadir_spd: Optional[float] = None
    nadir_date: Optional[date] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_products: list[float] = []
        for r in scan_recs:
            if r.is_target and not r.new_lesion:
                prod = _bidimensional_product_mm2(r)
                if prod is not None:
                    target_products.append(prod)

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        spd = sum(target_products) if target_products else None
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]

        if idx == 0:
            baseline_spd = spd
            nadir_spd = spd
            nadir_date = scan_dt if spd is not None else None
            assessments.append(
                ResponseAssessmentRecord(
                    scan_date=scan_dt,
                    criteria_system="RANO_2_0",
                    modality=modality,
                    target_lesion_count=len(target_products),
                    spd_mm2=_round_metric(spd) if spd is not None else None,
                    baseline_metric=_round_metric(baseline_spd) if baseline_spd is not None else None,
                    nadir_metric=_round_metric(nadir_spd) if nadir_spd is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=0.0 if spd is not None else None,
                    pct_change_from_nadir=0.0 if spd is not None else None,
                    new_lesion_present=bool(new_recs),
                    max_suv=_round_metric(max(suv_vals)) if suv_vals else None,
                    response_call="BASELINE",
                )
            )
            continue

        if spd is not None:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = scan_dt

        pct_base = (
            _pct_change(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None)
            else None
        )
        pct_nadir = (
            _pct_change(spd, nadir_spd)
            if (spd is not None and nadir_spd is not None)
            else None
        )

        reappeared_after_cr = nadir_spd == 0.0 and spd is not None and spd > 0.0
        spd_pd = pct_nadir is not None and pct_nadir >= 25.0 - _EPS
        is_pd = new_lesion_present or reappeared_after_cr or spd_pd
        note_parts: list[str] = []

        if is_pd:
            call = "PD"
            if new_lesion_present:
                note_parts.append("New measurable lesion detected under RANO 2.0.")
            if spd_pd:
                note_parts.append("Target SPD increased >=25% from nadir.")
        elif spd is not None and spd == 0.0 and target_products:
            call = "CR"
        elif pct_base is not None and pct_base <= -50.0 + _EPS:
            call = "PR"
        elif pct_base is not None and pct_base <= -25.0 + _EPS:
            call = "MR"
            note_parts.append("Minor response (-25% to -50% SPD reduction from baseline per RANO 2.0).")
        elif target_products:
            call = "SD"
        else:
            call = "NE"

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system="RANO_2_0",
                modality=modality,
                target_lesion_count=len(target_products),
                spd_mm2=_round_metric(spd) if spd is not None else None,
                baseline_metric=_round_metric(baseline_spd) if baseline_spd is not None else None,
                nadir_metric=_round_metric(nadir_spd) if nadir_spd is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_round_metric(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_round_metric(pct_nadir) if pct_nadir is not None else None,
                new_lesion_present=new_lesion_present,
                max_suv=_round_metric(max(suv_vals)) if suv_vals else None,
                response_call=call,
                notes=" ".join(note_parts) if note_parts else None,
            )
        )

    return assessments


def _compute_lugano(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
) -> list[ResponseAssessmentRecord]:
    assessments: list[ResponseAssessmentRecord] = []
    baseline_spd: Optional[float] = None
    nadir_spd: Optional[float] = None
    nadir_date: Optional[date] = None
    baseline_suv: Optional[float] = None
    nadir_suv: Optional[float] = None
    baseline_deauville: Optional[int] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_pairs: list[tuple[SerialLesionRecord, float]] = []
        for r in scan_recs:
            if r.is_target and not r.new_lesion:
                prod = _bidimensional_product_mm2(r)
                if prod is not None:
                    target_pairs.append((r, prod))

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        spd = sum(p for _, p in target_pairs) if target_pairs else None
        deauville_vals = [r.deauville_score for r in scan_recs if r.deauville_score is not None]
        scan_deauville = max(deauville_vals) if deauville_vals else None
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]
        scan_max_suv = max(suv_vals) if suv_vals else None

        if idx == 0:
            baseline_spd = spd
            nadir_spd = spd
            nadir_date = scan_dt if spd is not None else None
            baseline_suv = scan_max_suv
            nadir_suv = scan_max_suv
            baseline_deauville = scan_deauville
            assessments.append(
                ResponseAssessmentRecord(
                    scan_date=scan_dt,
                    criteria_system="LUGANO",
                    modality=modality,
                    target_lesion_count=len(target_pairs),
                    spd_mm2=_round_metric(spd) if spd is not None else None,
                    baseline_metric=_round_metric(baseline_spd) if baseline_spd is not None else None,
                    nadir_metric=_round_metric(nadir_spd) if nadir_spd is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=0.0 if spd is not None else None,
                    pct_change_from_nadir=0.0 if spd is not None else None,
                    new_lesion_present=bool(new_recs),
                    deauville_score=scan_deauville,
                    max_suv=_round_metric(scan_max_suv) if scan_max_suv is not None else None,
                    response_call="BASELINE",
                )
            )
            continue

        if spd is not None:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = scan_dt

        pct_base = (
            _pct_change(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None)
            else None
        )
        pct_nadir = (
            _pct_change(spd, nadir_spd)
            if (spd is not None and nadir_spd is not None)
            else None
        )

        prev_nadir_suv = nadir_suv
        if scan_max_suv is not None and (nadir_suv is None or scan_max_suv < nadir_suv):
            nadir_suv = scan_max_suv

        note_parts: list[str] = []
        ct_pd = (
            new_lesion_present
            or (nadir_spd == 0.0 and spd is not None and spd > 0.0)
            or (pct_nadir is not None and pct_nadir >= 50.0 - _EPS)
        )

        if scan_deauville is not None:
            # PET-CT Lugano 5-point Deauville response classification
            if new_lesion_present:
                call = "PMD"
                note_parts.append("New FDG-avid lesion(s) detected (Lugano PMD).")
            elif scan_deauville <= 3:
                call = "CMR"
                note_parts.append(f"Deauville score {scan_deauville} (1-3) indicates Complete Metabolic Response.")
            else:
                # Deauville 4 or 5: distinguish PMD vs PMR vs NMR using SUV / Deauville / SPD trend
                suv_increased = (
                    scan_max_suv is not None
                    and prev_nadir_suv is not None
                    and scan_max_suv > prev_nadir_suv + _EPS
                )
                suv_decreased = (
                    scan_max_suv is not None
                    and baseline_suv is not None
                    and scan_max_suv < baseline_suv - _EPS
                )
                deauville_increased = (
                    baseline_deauville is not None and scan_deauville > baseline_deauville
                )
                deauville_decreased = (
                    baseline_deauville is not None and scan_deauville < baseline_deauville
                )
                spd_decreased = pct_base is not None and pct_base < -_EPS

                if ct_pd or suv_increased or (scan_deauville == 5 and deauville_increased):
                    call = "PMD"
                    note_parts.append(
                        f"Deauville score {scan_deauville} with increased uptake/burden indicates Progressive Metabolic Disease."
                    )
                elif suv_decreased or deauville_decreased or spd_decreased:
                    call = "PMR"
                    note_parts.append(
                        f"Deauville score {scan_deauville} with reduced uptake/burden compared to baseline indicates Partial Metabolic Response."
                    )
                else:
                    call = "NMR"
                    note_parts.append(
                        f"Deauville score {scan_deauville} without meaningful uptake change indicates No Metabolic Response."
                    )
        else:
            # CT-based Lugano response (SPD): nodes <=15 mm in LDi AND extranodal targets 0 mm
            all_targets_cr = bool(target_pairs) and all(
                (
                    r.is_lymph_node
                    and (r.longest_diameter_mm is not None and r.longest_diameter_mm <= 15.0 + _EPS)
                    and (r.perpendicular_diameter_mm is None or r.perpendicular_diameter_mm <= 15.0 + _EPS)
                )
                or (not r.is_lymph_node and prod == 0.0)
                for r, prod in target_pairs
            )
            if ct_pd:
                call = "PD"
                if new_lesion_present:
                    note_parts.append("New lesion(s) detected on CT (Lugano PD).")
                elif pct_nadir is not None and pct_nadir >= 50.0 - _EPS:
                    note_parts.append("Target SPD increased >=50% from nadir (Lugano CT PD).")
            elif spd is not None and (spd == 0.0 or all_targets_cr) and target_pairs:
                call = "CR"
            elif pct_base is not None and pct_base <= -50.0 + _EPS:
                call = "PR"
            elif target_pairs:
                call = "SD"
            else:
                call = "NE"

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system="LUGANO",
                modality=modality,
                target_lesion_count=len(target_pairs),
                spd_mm2=_round_metric(spd) if spd is not None else None,
                baseline_metric=_round_metric(baseline_spd) if baseline_spd is not None else None,
                nadir_metric=_round_metric(nadir_spd) if nadir_spd is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_round_metric(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_round_metric(pct_nadir) if pct_nadir is not None else None,
                new_lesion_present=new_lesion_present,
                deauville_score=scan_deauville,
                max_suv=_round_metric(scan_max_suv) if scan_max_suv is not None else None,
                response_call=call,
                notes=" ".join(note_parts) if note_parts else None,
            )
        )

    return assessments


def _compute_generic_fallback(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
    criteria: ResponseCriteriaSystem,
) -> list[ResponseAssessmentRecord]:
    assessments: list[ResponseAssessmentRecord] = []
    baseline_val: Optional[float] = None
    nadir_val: Optional[float] = None
    nadir_date: Optional[date] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_diams = [
            d
            for r in scan_recs
            if r.is_target and not r.new_lesion and (d := _recist_lesion_diameter_mm(r)) is not None
        ]
        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        sld = sum(target_diams) if target_diams else None

        if idx == 0:
            baseline_val = sld
            nadir_val = sld
            nadir_date = scan_dt if sld is not None else None
            call = "BASELINE"
            pct_base = 0.0 if sld is not None else None
            pct_nadir = 0.0 if sld is not None else None
            abs_nadir = 0.0 if sld is not None else None
        else:
            if sld is not None and (nadir_val is None or sld < nadir_val):
                nadir_val = sld
                nadir_date = scan_dt
            pct_base = _pct_change(sld, baseline_val) if (sld is not None and baseline_val is not None) else None
            pct_nadir = _pct_change(sld, nadir_val) if (sld is not None and nadir_val is not None) else None
            abs_nadir = (sld - nadir_val) if (sld is not None and nadir_val is not None) else None
            if new_lesion_present or (pct_nadir is not None and pct_nadir >= 20.0 - _EPS and abs_nadir is not None and abs_nadir >= 5.0 - _EPS):
                call = "PD"
            elif sld is not None and sld == 0.0 and target_diams:
                call = "CR"
            elif pct_base is not None and pct_base <= -30.0 + _EPS:
                call = "PR"
            elif target_diams:
                call = "SD"
            else:
                call = "NE"

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system=criteria,
                modality=modality,
                target_lesion_count=len(target_diams),
                sld_mm=_round_metric(sld) if sld is not None else None,
                baseline_metric=_round_metric(baseline_val) if baseline_val is not None else None,
                nadir_metric=_round_metric(nadir_val) if nadir_val is not None else None,
                nadir_date=nadir_date,
                pct_change_from_baseline=_round_metric(pct_base) if pct_base is not None else None,
                pct_change_from_nadir=_round_metric(pct_nadir) if pct_nadir is not None else None,
                abs_change_from_nadir_mm=_round_metric(abs_nadir) if abs_nadir is not None else None,
                new_lesion_present=new_lesion_present,
                response_call=call,
            )
        )

    return assessments


def compute_serial_response_assessments(
    lesion_measurements: Sequence[SerialLesionRecord | Mapping[str, Any]],
    criteria_system: Optional[str] = None,
) -> list[ResponseAssessmentRecord]:
    """Deterministically compute per-scan RECIST 1.1 / iRECIST / RANO 2.0 / Lugano assessments.

    Parameters
    ----------
    lesion_measurements:
        Serial lesion measurements (``SerialLesionRecord`` or compatible dicts).
    criteria_system:
        Optional explicit criteria override (``RECIST_1_1``, ``IRECIST``, ``RANO_2_0``,
        ``LUGANO``, ``PCWG3``, ``OTHER``). When ``None``, infers criteria from each
        record's ``criteria_system`` (grouping cleanly when multiple criteria exist).
    """
    if not lesion_measurements:
        return []

    coerced = [_coerce_lesion_record(item) for item in lesion_measurements]
    explicit_criteria = _normalize_criteria_system(criteria_system)

    if explicit_criteria is not None:
        distinct = {r.criteria_system for r in coerced}
        if len(distinct) > 1 and explicit_criteria in distinct:
            subset = [r for r in coerced if r.criteria_system == explicit_criteria]
        else:
            subset = coerced
        return _compute_for_single_system(subset, explicit_criteria)

    grouped: dict[ResponseCriteriaSystem, list[SerialLesionRecord]] = {}
    for rec in coerced:
        grouped.setdefault(rec.criteria_system, []).append(rec)

    results: list[ResponseAssessmentRecord] = []
    for crit_key in sorted(grouped.keys()):
        results.extend(_compute_for_single_system(grouped[crit_key], crit_key))
    results.sort(key=lambda a: (a.scan_date, a.criteria_system))
    return results


_RESPONSE_RANK: dict[str, int] = {
    "CR": 1,
    "iCR": 1,
    "CMR": 1,
    "PR": 2,
    "iPR": 2,
    "PMR": 2,
    "MR": 3,
    "SD": 4,
    "iSD": 4,
    "NMR": 4,
    "iUPD": 5,
    "PD": 6,
    "iCPD": 6,
    "PMD": 6,
    "BASELINE": 7,
    "NE": 8,
}


def summarize_response_trajectory(
    assessments: Sequence[ResponseAssessmentRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a compact JSON-serializable summary of a serial response trajectory."""
    parsed = [
        a if isinstance(a, ResponseAssessmentRecord) else ResponseAssessmentRecord.model_validate(a)
        for a in assessments
    ]
    if not parsed:
        return {
            "scan_count": 0,
            "criteria_systems": [],
            "baseline_date": None,
            "latest_date": None,
            "latest_response": None,
            "best_response": None,
            "nadir_metric": None,
            "nadir_date": None,
            "latest_pct_change_from_baseline": None,
            "latest_pct_change_from_nadir": None,
        }

    ordered = sorted(parsed, key=lambda a: (a.scan_date, a.criteria_system))
    latest = ordered[-1]
    follow_ups = [a for a in ordered if a.response_call != "BASELINE"]
    best = (
        min(follow_ups, key=lambda a: _RESPONSE_RANK.get(a.response_call, 99)).response_call
        if follow_ups
        else latest.response_call
    )
    return {
        "scan_count": len(ordered),
        "criteria_systems": sorted({a.criteria_system for a in ordered}),
        "baseline_date": ordered[0].scan_date.isoformat(),
        "latest_date": latest.scan_date.isoformat(),
        "latest_response": latest.response_call,
        "best_response": best,
        "nadir_metric": latest.nadir_metric,
        "nadir_date": latest.nadir_date.isoformat() if latest.nadir_date else None,
        "latest_pct_change_from_baseline": latest.pct_change_from_baseline,
        "latest_pct_change_from_nadir": latest.pct_change_from_nadir,
    }


__all__ = [
    "compute_serial_response_assessments",
    "summarize_response_trajectory",
]
