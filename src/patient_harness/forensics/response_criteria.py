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
import re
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
_UNEQUIVOCAL_NONTARGET_PD_RE = re.compile(
    r"(?<!no\s)(?<!not\s)(?<!without\s)\b(?:unequivocal\s+progression|non[- ]?target\s+progression)\b",
    re.IGNORECASE,
)
_BONE_SITE_TOKENS: frozenset[str] = frozenset(
    {
        "bone", "bones", "osseous", "skeleton", "skeletal", "spine", "vertebral",
        "vertebra", "pelvis", "iliac", "sacrum", "rib", "ribs", "femur", "humerus",
        "sternum", "skull", "calvarium",
    }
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
    """Return effective RECIST 1.1 / iRECIST diameter in mm (short axis for lymph nodes).

    Enforces RECIST 1.1 rules:
      - ``too_small_to_measure=True`` assigns the canonical ``5.0 mm`` floor when a
        lesion remains faintly visible rather than completely disappeared (``0.0 mm``).
      - Pathological lymph nodes (``is_lymph_node=True``) MUST be measured along their
        short axis (``perpendicular_diameter_mm`` or ``min(longest, perpendicular)``);
        if only a non-zero ``longest_diameter_mm`` is provided without a perpendicular
        short-axis measurement, returns ``None`` rather than falsely substituting long axis.
    """
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    tstm = bool(getattr(rec, "too_small_to_measure", False))
    if tstm:
        return 5.0
    if rec.is_lymph_node:
        if ld is not None and pd is not None:
            return min(float(ld), float(pd))
        if pd is not None:
            return float(pd)
        if ld is not None and float(ld) == 0.0:
            return 0.0
        return None
    if ld is not None:
        return float(ld)
    return None


def _bidimensional_product_mm2(rec: SerialLesionRecord) -> Optional[float]:
    """Return bidimensional lesion product (longest * perpendicular) in mm^2."""
    if bool(getattr(rec, "too_small_to_measure", False)):
        return 25.0
    ld = rec.longest_diameter_mm
    pd = rec.perpendicular_diameter_mm
    if ld is not None and pd is not None:
        return float(ld) * float(pd)
    if ld is not None and float(ld) == 0.0 and pd is None:
        return 0.0
    if pd is not None and float(pd) == 0.0 and ld is None:
        return 0.0
    return None


def _select_recist_baseline_targets(
    candidates: Sequence[tuple[SerialLesionRecord, float]],
    *,
    max_total: int = 5,
    max_per_organ: int = 2,
) -> tuple[list[tuple[SerialLesionRecord, float]], list[str], list[str]]:
    """Enforce RECIST 1.1 baseline target caps (<=5 total, <=2 per organ) and measurability checks."""
    notes: list[str] = []
    for r, d in candidates:
        if r.is_lymph_node and 0.0 < d < 15.0 - _EPS:
            notes.append(
                f"Baseline target lymph node {r.lesion_id!r} has short axis {d:g} mm (<15 mm RECIST 1.1 target threshold)."
            )
        elif not r.is_lymph_node and 0.0 < d < 10.0 - _EPS:
            notes.append(
                f"Baseline non-nodal target {r.lesion_id!r} measures {d:g} mm (<10 mm RECIST 1.1 CT target threshold)."
            )

    # Sort largest first for deterministic organ/total capping when exceeded
    exceeded_organ_or_total = len(candidates) > max_total
    if not exceeded_organ_or_total:
        organ_counts_check: dict[str, int] = {}
        for r, _ in candidates:
            site_key = (r.anatomical_site or "").strip().lower()
            if site_key:
                organ_counts_check[site_key] = organ_counts_check.get(site_key, 0) + 1
                if organ_counts_check[site_key] > max_per_organ:
                    exceeded_organ_or_total = True
                    break

    if not exceeded_organ_or_total:
        return list(candidates), [], notes

    ranked = sorted(candidates, key=lambda pair: (-pair[1], pair[0].lesion_id))
    selected: list[tuple[SerialLesionRecord, float]] = []
    excess_ids: list[str] = []
    organ_counts: dict[str, int] = {}
    for r, d in ranked:
        site_key = (r.anatomical_site or "").strip().lower()
        if len(selected) >= max_total:
            excess_ids.append(r.lesion_id)
            continue
        if site_key and organ_counts.get(site_key, 0) >= max_per_organ:
            excess_ids.append(r.lesion_id)
            continue
        selected.append((r, d))
        if site_key:
            organ_counts[site_key] = organ_counts.get(site_key, 0) + 1

    # Restore original scan order among selected targets
    sel_id_set = {r.lesion_id for r, _ in selected}
    ordered_selected = [(r, d) for r, d in candidates if r.lesion_id in sel_id_set]
    notes.append(
        f"RECIST 1.1 target cap applied (<={max_total} total, <={max_per_organ} per organ); "
        f"excess lesions tracked as non-target: {', '.join(excess_ids)}."
    )
    return ordered_selected, excess_ids, notes


def _evaluate_nontarget_status(
    nontarget_recs: Sequence[SerialLesionRecord],
) -> tuple[bool, bool]:
    """Return ``(unequivocal_pd, persistent_non_cr)`` across non-target records on a scan."""
    unequivocal_pd = False
    persistent_non_cr = False
    for r in nontarget_recs:
        nt_st = (getattr(r, "non_target_status", None) or "").strip().upper().replace("-", "_").replace(" ", "_")
        note_txt = (r.notes or "").strip()
        if nt_st in {"PD", "UNEQUIVOCAL_PD", "UNEQUIVOCAL_PROGRESSION", "PROGRESSION"} or (
            note_txt and _UNEQUIVOCAL_NONTARGET_PD_RE.search(note_txt)
        ):
            unequivocal_pd = True
            persistent_non_cr = True
            continue
        if nt_st in {"CR", "COMPLETE_RESPONSE", "ABSENT", "DISAPPEARED", "RESOLVED"}:
            continue
        if nt_st in {"NON_CR_NON_PD", "PRESENT", "PERSISTENT", "SD", "INCOMPLETE_RESPONSE"}:
            persistent_non_cr = True
            continue
        if bool(getattr(r, "too_small_to_measure", False)):
            persistent_non_cr = True
            continue
        if r.is_lymph_node:
            diam = _recist_lesion_diameter_mm(r)
            if diam is not None and diam >= 10.0 - _EPS:
                persistent_non_cr = True
        else:
            if r.longest_diameter_mm is not None and float(r.longest_diameter_mm) > 0.0:
                persistent_non_cr = True
    return unequivocal_pd, persistent_non_cr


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
    if criteria == "PCWG3":
        return _compute_pcwg3(ordered_dates, by_date)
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
    baseline_target_ids: set[str] = set()
    demoted_nontarget_ids: set[str] = set()

    # iRECIST progression confirmation state
    in_iupd: bool = False
    iupd_confirmed: bool = False
    iupd_date: Optional[date] = None
    iupd_sld: Optional[float] = None
    iupd_new_lesion_ids: set[str] = set()
    iupd_new_lesion_diams: dict[str, float] = {}

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        raw_target_pairs: list[tuple[SerialLesionRecord, float]] = []
        unmeasured_target_ids: list[str] = []
        for r in scan_recs:
            if r.is_target and not r.new_lesion:
                if idx > 0 and r.lesion_id in demoted_nontarget_ids:
                    continue
                diam = _recist_lesion_diameter_mm(r)
                if diam is not None:
                    raw_target_pairs.append((r, diam))
                else:
                    unmeasured_target_ids.append(r.lesion_id)

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        deauville_vals = [r.deauville_score for r in scan_recs if r.deauville_score is not None]
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]

        if idx == 0:
            target_pairs, excess_ids, base_notes = _select_recist_baseline_targets(raw_target_pairs)
            demoted_nontarget_ids = set(excess_ids)
            baseline_target_ids = {r.lesion_id for r, _ in target_pairs}
            if unmeasured_target_ids:
                base_notes.append(
                    f"Baseline target lesion(s) {unmeasured_target_ids} lacked valid RECIST 1.1 axis measurements."
                )
            sld = sum(d for _, d in target_pairs) if target_pairs else None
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
                    notes=" ".join(base_notes) if base_notes else None,
                )
            )
            continue

        target_pairs = [
            (r, d)
            for r, d in raw_target_pairs
            if (not baseline_target_ids or r.lesion_id in baseline_target_ids)
        ]
        measured_ids = {r.lesion_id for r, _ in target_pairs}
        missing_baseline_targets = sorted(
            (baseline_target_ids - measured_ids) | set(unmeasured_target_ids)
        )
        incomplete_targets = bool(missing_baseline_targets)

        nontarget_recs = [
            r
            for r in scan_recs
            if (not r.new_lesion) and ((not r.is_target) or (r.lesion_id in demoted_nontarget_ids))
        ]
        nontarget_pd, nontarget_persists = _evaluate_nontarget_status(nontarget_recs)

        sld = sum(d for _, d in target_pairs) if target_pairs else None

        # Only update nadir when ALL baseline target lesions were measured on this scan!
        if sld is not None and not incomplete_targets:
            if nadir_sld is None or sld < nadir_sld:
                nadir_sld = sld
                nadir_date = scan_dt

        pct_base = (
            _pct_change(sld, baseline_sld)
            if (sld is not None and baseline_sld is not None and not incomplete_targets)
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
        target_cr = (
            bool(target_pairs)
            and not incomplete_targets
            and all_non_nodal_zero
            and all_nodes_normal
            and not new_lesion_present
            and not nontarget_pd
        )
        is_cr = target_cr and not nontarget_persists

        reappeared_after_cr = nadir_sld == 0.0 and sld is not None and sld > 0.0
        sld_pd = (
            pct_nadir is not None
            and abs_nadir is not None
            and pct_nadir >= 20.0 - _EPS
            and abs_nadir >= 5.0 - _EPS
        )
        recist_pd = new_lesion_present or nontarget_pd or reappeared_after_cr or sld_pd
        is_pr = (
            not recist_pd
            and not is_cr
            and not incomplete_targets
            and (
                (pct_base is not None and pct_base <= -30.0 + _EPS)
                or (target_cr and nontarget_persists and (baseline_sld or 0.0) > 0.0)
            )
        )

        irecist_status: Optional[str] = None
        note_parts: list[str] = []
        if incomplete_targets:
            note_parts.append(
                f"Baseline target lesion(s) {missing_baseline_targets} unassessed on follow-up scan; nadir preserved."
            )
        if target_cr and nontarget_persists:
            note_parts.append(
                "Target lesions met CR criteria, but persistent non-target disease (Non-CR/Non-PD) precludes overall CR."
            )

        if not is_irecist:
            if recist_pd:
                call = "PD"
                if new_lesion_present:
                    note_parts.append("New lesion(s) detected.")
                if nontarget_pd:
                    note_parts.append("Unequivocal progression of non-target disease.")
                if sld_pd:
                    note_parts.append("Target SLD increased >=20% and >=5 mm from nadir.")
            elif incomplete_targets:
                call = "NE"
            elif is_cr:
                call = "CR"
            elif is_pr:
                call = "PR"
            elif target_pairs or nontarget_recs:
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
                    iupd_date = scan_dt
                    iupd_sld = sld
                    iupd_new_lesion_ids = {r.lesion_id for r in new_recs}
                    iupd_new_lesion_diams = {
                        r.lesion_id: d
                        for r in new_recs
                        if (d := _recist_lesion_diameter_mm(r)) is not None
                    }
                    note_parts.append(
                        "Initial progression under iRECIST is unconfirmed (iUPD); continued treatment requires clinical stability and confirmatory scan >=4 weeks (28-56 days) later."
                    )
                elif incomplete_targets:
                    call = "NE"
                    irecist_status = "NONE"
                elif is_cr:
                    call = "iCR"
                    irecist_status = "NONE"
                elif is_pr:
                    call = "iPR"
                    irecist_status = "NONE"
                elif target_pairs or nontarget_recs:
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
                prev_new_sum = sum(iupd_new_lesion_diams.values())
                cur_matched_new_diams = [
                    d
                    for r in new_recs
                    if r.lesion_id in iupd_new_lesion_diams
                    and (d := _recist_lesion_diameter_mm(r)) is not None
                ]
                sum_new_growth = (
                    bool(iupd_new_lesion_diams)
                    and bool(cur_matched_new_diams)
                    and (sum(cur_matched_new_diams) - prev_new_sum) >= 5.0 - _EPS
                )
                single_new_growth = any(
                    (
                        r.lesion_id in iupd_new_lesion_diams
                        and (d := _recist_lesion_diameter_mm(r)) is not None
                        and (d - iupd_new_lesion_diams[r.lesion_id]) >= 5.0 - _EPS
                    )
                    for r in new_recs
                )
                new_lesion_growth = sum_new_growth or single_new_growth
                days_since_iupd = (scan_dt - iupd_date).days if iupd_date is not None else 28

                if not recist_pd and not incomplete_targets:
                    # Pseudoprogression resolved: bar resets cleanly
                    in_iupd = False
                    iupd_date = None
                    iupd_sld = None
                    iupd_new_lesion_ids = set()
                    iupd_new_lesion_diams = {}
                    irecist_status = "RESET_AFTER_IUPD"
                    if is_cr:
                        call = "iCR"
                    elif is_pr:
                        call = "iPR"
                    elif target_pairs or nontarget_recs:
                        call = "iSD"
                    else:
                        call = "NE"
                    note_parts.append(
                        "Prior unconfirmed iUPD regressed below progression threshold (pseudoprogression pattern; iRECIST bar reset)."
                    )
                elif further_target_growth or additional_new_lesion or new_lesion_growth:
                    if days_since_iupd < 28:
                        call = "iUPD"
                        irecist_status = "UNCONFIRMED_IUPD"
                        note_parts.append(
                            f"Follow-up scan occurred {days_since_iupd} days after initial iUPD (<28-day minimum iRECIST confirmation window); remains unconfirmed iUPD."
                        )
                    else:
                        call = "iCPD"
                        irecist_status = "CONFIRMED_ICPD"
                        iupd_confirmed = True
                        note_parts.append(
                            "Confirmed immune progression (iCPD) on subsequent scan >=4 weeks after prior iUPD."
                        )
                else:
                    call = "iUPD"
                    irecist_status = "UNCONFIRMED_IUPD"
                    note_parts.append(
                        "Remains unconfirmed iUPD (no >=5 mm further target/new-lesion sum growth or additional new lesion since initial iUPD)."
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
    baseline_target_ids: set[str] = set()
    nadir_by_compartment: dict[str, float] = {}
    baseline_steroid_dose: Optional[float] = None
    pending_post_rt_pd: bool = False
    post_rt_pd_date: Optional[date] = None
    post_rt_pd_spd: Optional[float] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_pairs: list[tuple[SerialLesionRecord, float]] = []
        unmeasured_ids: list[str] = []
        comp_spds: dict[str, float] = {}

        for r in scan_recs:
            if r.is_target and not r.new_lesion:
                prod = _bidimensional_product_mm2(r)
                if prod is not None:
                    target_pairs.append((r, prod))
                    comp_key = (getattr(r, "compartment", None) or "enhancing").strip().lower()
                    comp_spds[comp_key] = comp_spds.get(comp_key, 0.0) + prod
                else:
                    unmeasured_ids.append(r.lesion_id)

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        spd = sum(p for _, p in target_pairs) if target_pairs else None
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]

        steroid_doses = [
            float(d)
            for r in scan_recs
            if (d := getattr(r, "steroid_dose_mg", None)) is not None
        ]
        scan_steroid_mg = max(steroid_doses) if steroid_doses else None
        steroid_trends = [
            str(t).strip().lower()
            for r in scan_recs
            if (t := getattr(r, "steroid_trend", None))
        ]
        neuro_statuses = [
            str(ns).strip().lower()
            for r in scan_recs
            if (ns := getattr(r, "neurologic_status", None))
        ]
        rt_days_list = [
            int(d)
            for r in scan_recs
            if (d := getattr(r, "days_from_radiotherapy_end", None)) is not None
        ]
        days_post_rt = min(rt_days_list) if rt_days_list else None

        if idx == 0:
            baseline_target_ids = {r.lesion_id for r, _ in target_pairs}
            baseline_spd = spd
            nadir_spd = spd
            nadir_date = scan_dt if spd is not None else None
            nadir_by_compartment = dict(comp_spds)
            baseline_steroid_dose = scan_steroid_mg
            base_notes: list[str] = []
            for r, _ in target_pairs:
                if (
                    r.longest_diameter_mm is not None
                    and r.perpendicular_diameter_mm is not None
                    and (0.0 < r.longest_diameter_mm < 10.0 - _EPS or 0.0 < r.perpendicular_diameter_mm < 10.0 - _EPS)
                ):
                    base_notes.append(
                        f"Baseline RANO 2.0 target {r.lesion_id!r} has an axis <10 mm ({r.longest_diameter_mm:g}x{r.perpendicular_diameter_mm:g} mm)."
                    )
            assessments.append(
                ResponseAssessmentRecord(
                    scan_date=scan_dt,
                    criteria_system="RANO_2_0",
                    modality=modality,
                    target_lesion_count=len(target_pairs),
                    spd_mm2=_round_metric(spd) if spd is not None else None,
                    baseline_metric=_round_metric(baseline_spd) if baseline_spd is not None else None,
                    nadir_metric=_round_metric(nadir_spd) if nadir_spd is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=0.0 if spd is not None else None,
                    pct_change_from_nadir=0.0 if spd is not None else None,
                    new_lesion_present=bool(new_recs),
                    max_suv=_round_metric(max(suv_vals)) if suv_vals else None,
                    response_call="BASELINE",
                    notes=" ".join(base_notes) if base_notes else None,
                )
            )
            continue

        measured_ids = {r.lesion_id for r, _ in target_pairs}
        missing_targets = sorted((baseline_target_ids - measured_ids) | set(unmeasured_ids))
        incomplete_targets = bool(missing_targets)
        nontarget_recs = [r for r in scan_recs if not r.is_target and not r.new_lesion]
        nontarget_pd, nontarget_persists = _evaluate_nontarget_status(nontarget_recs)

        if spd is not None and not incomplete_targets:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = scan_dt
            for ck, cv in comp_spds.items():
                if ck not in nadir_by_compartment or cv < nadir_by_compartment[ck]:
                    nadir_by_compartment[ck] = cv

        pct_base = (
            _pct_change(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None and not incomplete_targets)
            else None
        )
        pct_nadir = (
            _pct_change(spd, nadir_spd)
            if (spd is not None and nadir_spd is not None)
            else None
        )

        comp_pd = False
        if len(comp_spds) > 1 or any(k != "enhancing" for k in comp_spds):
            for ck, cv in comp_spds.items():
                cnad = nadir_by_compartment.get(ck)
                if cnad is not None and cnad > 0.0 and ((cv - cnad) / cnad) * 100.0 >= 25.0 - _EPS:
                    comp_pd = True
                    break

        neuro_declined = any(
            ns in {"worsened", "declined", "deteriorated", "worse"}
            for ns in neuro_statuses
        )
        steroids_increased = (
            "increased" in steroid_trends
            or (
                scan_steroid_mg is not None
                and baseline_steroid_dose is not None
                and scan_steroid_mg > baseline_steroid_dose + _EPS
            )
        )
        on_therapeutic_steroids = (
            (scan_steroid_mg is not None and scan_steroid_mg > 0.0)
            or any(st in {"stable", "increased", "decreased", "active", "on"} for st in steroid_trends)
        )

        reappeared_after_cr = nadir_spd == 0.0 and spd is not None and spd > 0.0
        spd_pd = (pct_nadir is not None and pct_nadir >= 25.0 - _EPS) or comp_pd
        radiographic_pd = new_lesion_present or nontarget_pd or reappeared_after_cr or spd_pd
        note_parts: list[str] = []

        if incomplete_targets:
            note_parts.append(
                f"Baseline RANO 2.0 target lesion(s) {missing_targets} unassessed on follow-up MRI; nadir preserved."
            )

        in_post_rt_window = days_post_rt is not None and 0 <= days_post_rt <= 84
        if neuro_declined:
            call = "PD"
            note_parts.append("Clinical neurologic deterioration documented (RANO 2.0 clinical PD).")
        elif pending_post_rt_pd:
            days_since_unconf = (scan_dt - post_rt_pd_date).days if post_rt_pd_date is not None else 28
            further_growth = (
                spd is not None
                and post_rt_pd_spd is not None
                and spd > post_rt_pd_spd + _EPS
            ) or new_lesion_present
            if radiographic_pd and further_growth and days_since_unconf >= 28:
                call = "PD"
                note_parts.append(
                    "Confirmed RANO 2.0 progression on repeat MRI >=4 weeks after post-radiotherapy window increase."
                )
            elif not radiographic_pd and not incomplete_targets:
                pending_post_rt_pd = False
                post_rt_pd_date = None
                post_rt_pd_spd = None
                if spd is not None and spd == 0.0 and target_pairs and not on_therapeutic_steroids and not nontarget_persists:
                    call = "CR"
                elif pct_base is not None and pct_base <= -50.0 + _EPS and not steroids_increased:
                    call = "PR"
                elif pct_base is not None and pct_base <= -25.0 + _EPS and not steroids_increased:
                    call = "MR"
                else:
                    call = "SD"
                note_parts.append("Prior post-RT radiographic increase stabilized/regressed (pseudoprogression pattern).")
            else:
                call = "SD"
                note_parts.append(
                    "Preliminary post-radiotherapy increase remains unconfirmed pending >=4-week repeat MRI progression."
                )
        elif radiographic_pd and in_post_rt_window:
            call = "SD"
            pending_post_rt_pd = True
            post_rt_pd_date = scan_dt
            post_rt_pd_spd = spd
            note_parts.append(
                f"Apparent radiographic increase at {days_post_rt} days post-radiotherapy (<=84-day RANO 2.0 pseudoprogression window); held as preliminary unconfirmed pending repeat MRI >=4 weeks later."
            )
        elif radiographic_pd:
            call = "PD"
            if new_lesion_present:
                note_parts.append("New measurable lesion detected under RANO 2.0.")
            if nontarget_pd:
                note_parts.append("Unequivocal non-target T2/FLAIR or leptomeningeal progression.")
            if spd_pd:
                note_parts.append("Target SPD increased >=25% from nadir.")
        elif incomplete_targets:
            call = "NE"
        elif spd is not None and spd == 0.0 and target_pairs and not nontarget_persists:
            if on_therapeutic_steroids:
                call = "SD" if steroids_increased else "PR"
                note_parts.append(
                    "Complete radiographic disappearance on active corticosteroids cannot be classified as RANO 2.0 CR (downgraded pending steroid discontinuation)."
                )
            else:
                call = "CR"
        elif pct_base is not None and pct_base <= -50.0 + _EPS:
            if steroids_increased:
                call = "SD"
                note_parts.append(
                    "SPD reduction >=50% accompanied by increased corticosteroid dose cannot be classified as RANO 2.0 PR (steroid pseudoresponse guard)."
                )
            else:
                call = "PR"
        elif pct_base is not None and pct_base <= -25.0 + _EPS:
            if steroids_increased:
                call = "SD"
                note_parts.append(
                    "SPD reduction 25-50% accompanied by increased corticosteroid dose cannot be classified as RANO 2.0 MR (steroid pseudoresponse guard)."
                )
            else:
                call = "MR"
                note_parts.append("Minor response (-25% to -50% SPD reduction from baseline per RANO 2.0).")
        elif target_pairs or nontarget_recs:
            call = "SD"
        else:
            call = "NE"

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system="RANO_2_0",
                modality=modality,
                target_lesion_count=len(target_pairs),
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
    baseline_target_ids: set[str] = set()
    demoted_ids: set[str] = set()

    # Per-lesion nadir tracking for Cheson 2014 single-lesion CT PD rule & splenic vertical length
    nadir_lesion_ppd: dict[str, float] = {}
    nadir_lesion_ldi: dict[str, float] = {}
    nadir_lesion_sdi: dict[str, float] = {}
    baseline_spleen_mm: Optional[float] = None
    nadir_spleen_mm: Optional[float] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        raw_target_pairs: list[tuple[SerialLesionRecord, float]] = []
        unmeasured_ids: list[str] = []
        spleen_recs: list[SerialLesionRecord] = []

        for r in scan_recs:
            site_low = (r.anatomical_site or "").strip().lower()
            if site_low in {"spleen", "splenic"} and not r.new_lesion and r.perpendicular_diameter_mm is None:
                spleen_recs.append(r)
                continue
            if r.is_target and not r.new_lesion:
                if idx > 0 and r.lesion_id in demoted_ids:
                    continue
                prod = _bidimensional_product_mm2(r)
                if prod is not None:
                    raw_target_pairs.append((r, prod))
                else:
                    unmeasured_ids.append(r.lesion_id)

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_lesion_present = bool(new_recs) and idx > 0
        deauville_vals = [r.deauville_score for r in scan_recs if r.deauville_score is not None]
        scan_deauville = max(deauville_vals) if deauville_vals else None
        suv_vals = [r.suv_max for r in scan_recs if r.suv_max is not None]
        scan_max_suv = max(suv_vals) if suv_vals else None

        if idx == 0:
            base_notes: list[str] = []
            if len(raw_target_pairs) > 6:
                ranked = sorted(raw_target_pairs, key=lambda pair: (-pair[1], pair[0].lesion_id))
                keep_ids = {r.lesion_id for r, _ in ranked[:6]}
                demoted_ids = {r.lesion_id for r, _ in ranked[6:]}
                target_pairs = [(r, p) for r, p in raw_target_pairs if r.lesion_id in keep_ids]
                base_notes.append(
                    f"Lugano 2014 target cap applied (<=6 largest nodal/extranodal lesions); excess tracked as non-target: {', '.join(sorted(demoted_ids))}."
                )
            else:
                target_pairs = raw_target_pairs
            baseline_target_ids = {r.lesion_id for r, _ in target_pairs}
            for r, p in target_pairs:
                nadir_lesion_ppd[r.lesion_id] = p
                if r.longest_diameter_mm is not None:
                    nadir_lesion_ldi[r.lesion_id] = float(r.longest_diameter_mm)
                if r.perpendicular_diameter_mm is not None:
                    nadir_lesion_sdi[r.lesion_id] = float(r.perpendicular_diameter_mm)
            if spleen_recs and spleen_recs[0].longest_diameter_mm is not None:
                baseline_spleen_mm = float(spleen_recs[0].longest_diameter_mm)
                nadir_spleen_mm = baseline_spleen_mm

            spd = sum(p for _, p in target_pairs) if target_pairs else None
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
                    notes=" ".join(base_notes) if base_notes else None,
                )
            )
            continue

        target_pairs = [
            (r, p)
            for r, p in raw_target_pairs
            if (not baseline_target_ids or r.lesion_id in baseline_target_ids)
        ]
        measured_ids = {r.lesion_id for r, _ in target_pairs}
        missing_targets = sorted((baseline_target_ids - measured_ids) | set(unmeasured_ids))
        incomplete_targets = bool(missing_targets)
        spd = sum(p for _, p in target_pairs) if target_pairs else None

        # Evaluate Cheson 2014 single-lesion PPD >= +50% progression BEFORE updating per-lesion nadirs
        single_lesion_pd_ids: list[str] = []
        for r, cur_ppd in target_pairs:
            lid = r.lesion_id
            cur_ldi = float(r.longest_diameter_mm) if r.longest_diameter_mm is not None else 0.0
            cur_sdi = float(r.perpendicular_diameter_mm) if r.perpendicular_diameter_mm is not None else None
            nad_ppd = nadir_lesion_ppd.get(lid)
            nad_ldi = nadir_lesion_ldi.get(lid, cur_ldi)
            nad_sdi = nadir_lesion_sdi.get(lid)
            if nad_ppd is not None and cur_ldi > 15.0 + _EPS:
                if nad_ppd == 0.0 and cur_ppd > 0.0:
                    single_lesion_pd_ids.append(lid)
                elif nad_ppd > 0.0 and cur_ppd >= 1.5 * nad_ppd - _EPS:
                    req_delta = 5.0 if nad_ldi <= 20.0 + _EPS else 10.0
                    ldi_grew = (cur_ldi - nad_ldi) >= req_delta - _EPS
                    sdi_grew = (
                        cur_sdi is not None
                        and nad_sdi is not None
                        and (cur_sdi - nad_sdi) >= req_delta - _EPS
                    )
                    if ldi_grew or sdi_grew:
                        single_lesion_pd_ids.append(lid)

            # Update per-lesion nadir if current PPD is smaller
            if nad_ppd is None or cur_ppd < nad_ppd:
                nadir_lesion_ppd[lid] = cur_ppd
                nadir_lesion_ldi[lid] = cur_ldi
                if cur_sdi is not None:
                    nadir_lesion_sdi[lid] = cur_sdi

        spleen_pd = False
        spleen_norm = True
        if spleen_recs and spleen_recs[0].longest_diameter_mm is not None:
            cur_sp = float(spleen_recs[0].longest_diameter_mm)
            spleen_norm = cur_sp <= 130.0 + _EPS
            ref_sp = nadir_spleen_mm if nadir_spleen_mm is not None else baseline_spleen_mm
            if cur_sp > 130.0 + _EPS:
                if ref_sp is None or ref_sp <= 130.0 + _EPS:
                    spleen_pd = (cur_sp - 130.0) >= 20.0 - _EPS
                else:
                    prev_excess = max(0.0, ref_sp - 130.0)
                    cur_excess = cur_sp - 130.0
                    if prev_excess > 0.0 and cur_excess > 1.5 * prev_excess - _EPS:
                        spleen_pd = True
            if nadir_spleen_mm is None or cur_sp < nadir_spleen_mm:
                nadir_spleen_mm = cur_sp

        if spd is not None and not incomplete_targets:
            if nadir_spd is None or spd < nadir_spd:
                nadir_spd = spd
                nadir_date = scan_dt

        pct_base = (
            _pct_change(spd, baseline_spd)
            if (spd is not None and baseline_spd is not None and not incomplete_targets)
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
        if incomplete_targets:
            note_parts.append(
                f"Baseline Lugano target lesion(s) {missing_targets} unassessed on follow-up scan; nadir preserved."
            )

        max_cur_ldi = max(
            (float(r.longest_diameter_mm) for r, _ in target_pairs if r.longest_diameter_mm is not None),
            default=0.0,
        )
        ct_pd = (
            new_lesion_present
            or (nadir_spd == 0.0 and spd is not None and spd > 0.0)
            or bool(single_lesion_pd_ids)
            or spleen_pd
            or (pct_nadir is not None and pct_nadir >= 50.0 - _EPS and max_cur_ldi > 15.0 + _EPS)
        )

        if scan_deauville is not None:
            # PET-CT Lugano 5-point Deauville response classification
            avid_new_lesion = any(
                (r.deauville_score is None or r.deauville_score >= 4)
                for r in new_recs
            ) and idx > 0
            if avid_new_lesion:
                call = "PMD"
                note_parts.append("New FDG-avid lesion(s) detected (Lugano PMD).")
            elif scan_deauville <= 3 and not spleen_pd:
                if incomplete_targets:
                    call = "NE"
                else:
                    call = "CMR"
                    note_parts.append(f"Deauville score {scan_deauville} (1-3) indicates Complete Metabolic Response.")
            else:
                # Deauville 4 or 5: distinguish PMD vs PMR vs NMR using meaningful SUV / Deauville / SPD change
                suv_increased = (
                    scan_max_suv is not None
                    and prev_nadir_suv is not None
                    and scan_max_suv >= prev_nadir_suv * 1.15 - _EPS
                    and (scan_max_suv - prev_nadir_suv) >= 1.0 - _EPS
                )
                suv_decreased = (
                    scan_max_suv is not None
                    and baseline_suv is not None
                    and scan_max_suv <= baseline_suv * 0.90 + _EPS
                )
                deauville_increased = (
                    baseline_deauville is not None and scan_deauville > baseline_deauville
                )
                deauville_decreased = (
                    baseline_deauville is not None and scan_deauville < baseline_deauville
                )
                spd_decreased = pct_base is not None and pct_base <= -5.0 + _EPS

                if ct_pd or suv_increased or (scan_deauville == 5 and deauville_increased):
                    call = "PMD"
                    note_parts.append(
                        f"Deauville score {scan_deauville} with increased uptake/burden indicates Progressive Metabolic Disease."
                    )
                elif incomplete_targets:
                    call = "NE"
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
            # CT-based Lugano response (SPD + single-lesion Cheson 2014 rule): nodes <=15 mm in LDi AND extranodal targets 0 mm
            all_targets_cr = bool(target_pairs) and spleen_norm and all(
                (
                    r.is_lymph_node
                    and (r.longest_diameter_mm is not None and r.longest_diameter_mm <= 15.0 + _EPS)
                )
                or (not r.is_lymph_node and prod == 0.0)
                for r, prod in target_pairs
            )
            if ct_pd:
                call = "PD"
                if new_lesion_present:
                    note_parts.append("New lesion(s) detected on CT (Lugano PD).")
                elif single_lesion_pd_ids:
                    note_parts.append(
                        f"Single-lesion PPD increased >=50% from lesion nadir with LDi >15 mm in {single_lesion_pd_ids} (Lugano 2014 CT PD)."
                    )
                elif spleen_pd:
                    note_parts.append("Splenic vertical length enlargement >50% over excess above 130 mm (Lugano CT PD).")
                elif pct_nadir is not None and pct_nadir >= 50.0 - _EPS:
                    note_parts.append("Target SPD increased >=50% from nadir (Lugano CT PD).")
            elif incomplete_targets:
                call = "NE"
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


def _is_bone_lesion(rec: SerialLesionRecord) -> bool:
    site = (rec.anatomical_site or "").strip().lower()
    mod = (rec.modality or "").strip().upper()
    if any(tok in site for tok in _BONE_SITE_TOKENS):
        return True
    return mod in {"BONE_SCAN", "TC99M_BONE_SCAN", "BONE_SCINTIGRAPHY"}


def _compute_pcwg3(
    ordered_dates: Sequence[date],
    by_date: Mapping[date, list[SerialLesionRecord]],
) -> list[ResponseAssessmentRecord]:
    """PCWG3 (Scher et al., J Clin Oncol 2016) soft-tissue modified RECIST 1.1 + 2+2 bone-scan flare rule."""
    assessments: list[ResponseAssessmentRecord] = []
    baseline_sld: Optional[float] = None
    nadir_sld: Optional[float] = None
    nadir_date: Optional[date] = None
    baseline_target_ids: set[str] = set()
    flare_bone_ids: set[str] = set()
    flare_scan_date: Optional[date] = None

    for idx, scan_dt in enumerate(ordered_dates):
        scan_recs = by_date[scan_dt]
        modality = _pick_scan_modality(scan_recs)
        target_pairs: list[tuple[SerialLesionRecord, float]] = []
        unmeasured_ids: list[str] = []
        for r in scan_recs:
            if r.is_target and not r.new_lesion and not _is_bone_lesion(r):
                d = _recist_lesion_diameter_mm(r)
                if d is not None:
                    target_pairs.append((r, d))
                else:
                    unmeasured_ids.append(r.lesion_id)

        new_recs = [r for r in scan_recs if r.new_lesion]
        new_bone = [r for r in new_recs if _is_bone_lesion(r)]
        new_soft = [r for r in new_recs if not _is_bone_lesion(r)]
        new_lesion_present = bool(new_recs) and idx > 0
        sld = sum(d for _, d in target_pairs) if target_pairs else None

        if idx == 0:
            baseline_target_ids = {r.lesion_id for r, _ in target_pairs}
            baseline_sld = sld
            nadir_sld = sld
            nadir_date = scan_dt if sld is not None else None
            assessments.append(
                ResponseAssessmentRecord(
                    scan_date=scan_dt,
                    criteria_system="PCWG3",
                    modality=modality,
                    target_lesion_count=len(target_pairs),
                    sld_mm=_round_metric(sld) if sld is not None else None,
                    baseline_metric=_round_metric(baseline_sld) if baseline_sld is not None else None,
                    nadir_metric=_round_metric(nadir_sld) if nadir_sld is not None else None,
                    nadir_date=nadir_date,
                    pct_change_from_baseline=0.0 if sld is not None else None,
                    pct_change_from_nadir=0.0 if sld is not None else None,
                    abs_change_from_nadir_mm=0.0 if sld is not None else None,
                    new_lesion_present=bool(new_recs),
                    response_call="BASELINE",
                )
            )
            continue

        measured_ids = {r.lesion_id for r, _ in target_pairs}
        missing_targets = sorted((baseline_target_ids - measured_ids) | set(unmeasured_ids))
        incomplete_targets = bool(missing_targets)
        if sld is not None and not incomplete_targets and (nadir_sld is None or sld < nadir_sld):
            nadir_sld = sld
            nadir_date = scan_dt

        pct_base = (
            _pct_change(sld, baseline_sld)
            if (sld is not None and baseline_sld is not None and not incomplete_targets)
            else None
        )
        pct_nadir = _pct_change(sld, nadir_sld) if (sld is not None and nadir_sld is not None) else None
        abs_nadir = (sld - nadir_sld) if (sld is not None and nadir_sld is not None) else None

        soft_sld_pd = (
            pct_nadir is not None
            and abs_nadir is not None
            and pct_nadir >= 20.0 - _EPS
            and abs_nadir >= 5.0 - _EPS
        )
        note_parts: list[str] = []
        bone_pd_confirmed = False
        cur_bone_ids = {r.lesion_id for r in new_bone}
        if cur_bone_ids:
            if not flare_bone_ids:
                if len(cur_bone_ids) >= 2:
                    flare_bone_ids = set(cur_bone_ids)
                    flare_scan_date = scan_dt
                    note_parts.append(
                        f"PCWG3 2+2 bone-scan flare guard: {len(cur_bone_ids)} new bone lesions on initial follow-up require >=2 additional new bone lesions on confirmatory bone scan >=6 weeks later."
                    )
                else:
                    note_parts.append(
                        "Single new bone lesion (<2 lesions) does not meet PCWG3 2+2 bone progression criteria; confirmatory scan required."
                    )
            else:
                additional_bone = cur_bone_ids - flare_bone_ids
                days_since_flare = (scan_dt - flare_scan_date).days if flare_scan_date is not None else 42
                if len(additional_bone) >= 2 and days_since_flare >= 42:
                    bone_pd_confirmed = True
                    note_parts.append(
                        f"Confirmed PCWG3 2+2 bone progression ({len(additional_bone)} additional new bone lesions >=6 weeks after initial bone flare scan)."
                    )
                else:
                    note_parts.append(
                        "Remains unconfirmed under PCWG3 2+2 bone-scan criteria (<2 additional new bone lesions or <6-week interval)."
                    )

        all_non_nodal_zero = all(d == 0.0 for r, d in target_pairs if not r.is_lymph_node)
        all_nodes_normal = all(d < 10.0 - _EPS for r, d in target_pairs if r.is_lymph_node)
        is_cr = (
            bool(target_pairs)
            and not incomplete_targets
            and all_non_nodal_zero
            and all_nodes_normal
            and not new_lesion_present
        )

        if bool(new_soft) or soft_sld_pd or bone_pd_confirmed:
            call = "PD"
        elif incomplete_targets:
            call = "NE"
        elif is_cr:
            call = "CR"
        elif pct_base is not None and pct_base <= -30.0 + _EPS:
            call = "PR"
        elif target_pairs or cur_bone_ids:
            call = "SD"
        else:
            call = "NE"

        assessments.append(
            ResponseAssessmentRecord(
                scan_date=scan_dt,
                criteria_system="PCWG3",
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
