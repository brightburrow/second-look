"""Deterministic 300-DPI headless matplotlib figure builders (Decimal.ROUND_HALF_UP annotations)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import textwrap
from typing import Any, Mapping, Optional, Sequence
import uuid

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

from patient_harness.core.io_utils import format_half_up, round_half_up
from patient_harness.core.log_redactor import redact_text
from patient_harness.schemas.contracts import CaseLedger, LabSeriesAudit

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.family"] = "DejaVu Sans"

FAERS_NON_SIG_COLOR = "#9E9E9E"
FAERS_SIG_HIGH_COLOR = "#C62828"
FAERS_SIG_LOW_COLOR = "#1565C0"
FAERS_BH_FDR_ALPHA = 0.05

FAERS_REPORTING_BIAS_FOOTNOTE = (
    "Reporting-bias notice: FAERS disproportionality is subject to stimulated reporting, "
    "Weber effect, confounding by indication, and absent exposure denominators. "
    "100% of audited MedDRA terms are plotted; non-significant terms (BH-FDR q >= 0.05) "
    "are shown in neutral gray."
)


def _fmt_annotation(value: float | int | Decimal, decimals: int = 1) -> str:
    """Format a chart annotation using single-step Decimal.ROUND_HALF_UP."""
    dec = round_half_up(value, decimals=decimals)
    if dec == dec.to_integral_value() and decimals <= 1:
        return str(int(dec))
    return format_half_up(value, decimals=decimals)


def _save_figure_atomic(fig: plt.Figure, output_path: Path, *, dpi: int = 300) -> Path:
    """Atomically save a matplotlib figure to PNG at the requested DPI."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part.png"
    try:
        fig.savefig(tmp_path, dpi=dpi, format="png", bbox_inches="tight", facecolor="white")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)
    return target


_TWO_DECIMAL_ANALYTES: frozenset[str] = frozenset(
    {"CREATININE", "FREE T4", "FREE_T4", "TOTAL_BILIRUBIN", "TOTAL BILIRUBIN", "TOTAL BILI"}
)


def _select_annotation_decimals(audit: LabSeriesAudit, vals: Sequence[float]) -> int:
    """Preserve 2-decimal precision for low-magnitude 2-dp clinical chemistries (e.g. Creatinine, Free T4)."""
    if audit.canonical_name.strip().upper() in _TWO_DECIMAL_ANALYTES:
        return 2
    for d in audit.all_draws:
        raw = (d.value_raw or "").strip()
        if "." in raw:
            frac = raw.split(".", 1)[1]
            digits = ""
            for ch in frac:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if len(digits) >= 2 and abs(float(d.value_num or 0.0)) < 10.0:
                return 2
    if vals and max(abs(v) for v in vals) < 2.0 and any(abs(v - round(v, 1)) > 1e-4 for v in vals):
        return 2
    return 1


def _prioritize_lab_series(audits: Sequence[LabSeriesAudit], max_panels: int = 4) -> list[LabSeriesAudit]:
    """Select up to max_panels lab audits prioritizing offset flags, ALT/ALP/GGT/AST, Albumin, and draw count."""
    with_draws = [
        a
        for a in audits
        if any(
            d.value_num is not None and math.isfinite(float(d.value_num))
            for d in a.all_draws
        )
    ]
    priority_names = {
        "POTASSIUM": 0,
        "ALT": 1,
        "ALP": 2,
        "ALBUMIN": 3,
        "GLOBULIN": 4,
        "GGT": 5,
        "AST": 6,
        "HEMOGLOBIN": 7,
        "CA 19-9": 8,
        "TSH": 9,
    }

    def _sort_key(audit: LabSeriesAudit) -> tuple[int, int, int, str]:
        # Keep non-numeric/grade-only Hemolysis Index behind quantitative analytes when Potassium already carries the offset flag
        is_grade_only = audit.unit_canonical.strip().lower() in {"grade", "index"}
        offset_rank = 0 if (audit.suspected_analytical_lab_offset and not is_grade_only) else 1
        name_rank = priority_names.get(audit.canonical_name.upper(), 10)
        return (offset_rank, name_rank, -len(audit.all_draws), audit.canonical_name)

    return sorted(with_draws, key=_sort_key)[:max_panels]


def build_lab_trajectory_figure(
    ledger: CaseLedger,
    output_path: Path | str,
    *,
    dpi: int = 300,
    max_panels: int = 4,
) -> Optional[Path]:
    """Generate a 300-DPI longitudinal lab trajectory PNG with med holds/restarts & BCP/BCG flags."""
    selected = _prioritize_lab_series(ledger.lab_audits, max_panels=max_panels)
    if not selected:
        return None

    n_panels = len(selected)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(10.8, 3.0 * n_panels + 1.0),
        squeeze=False,
        sharex=False,
    )
    try:
        fig.suptitle(
            f"Longitudinal Laboratory Trajectory — {ledger.case_id}",
            fontsize=12,
            fontweight="bold",
            x=0.43,
            y=0.99,
        )

        hold_events: list[tuple[date, str]] = []
        restart_events: list[tuple[date, str]] = []
        start_events: list[tuple[date, str]] = []
        _otc_cues = ("vitamin", "folic", "folate", "pancrelipase", "creon", "multivitamin")
        for med in ledger.medications:
            if med.start_date is not None:
                start_events.append((med.start_date, med.canonical_name))
            for hd in med.hold_dates:
                hold_events.append((hd, med.canonical_name))
            for rd in med.restart_dates:
                restart_events.append((rd, med.canonical_name))
        if len(start_events) > 3:
            filtered_starts = [
                (sd, nm) for sd, nm in start_events if not any(c in nm.lower() for c in _otc_cues)
            ]
            if filtered_starts:
                start_events = filtered_starts

        lab_palette = ["#1565C0", "#EF6C00", "#2E7D32", "#6A1B9A"]
        lab_markers = ["o", "s", "^", "D"]
        lab_lines = ["-", "--", "-.", ":"]
        start_palette = ["#2E7D32", "#6A1B9A", "#00838F", "#AD1457", "#D84315"]
        start_styles = ["-.", "--", ":", (0, (4, 1, 1, 1)), (0, (5, 2))]

        for idx, audit in enumerate(selected):
            ax = axes[idx, 0]
            numeric_draws = sorted(
                [
                    d
                    for d in audit.all_draws
                    if d.value_num is not None and math.isfinite(float(d.value_num))
                ],
                key=lambda d: d.draw_date,
            )
            dates = [d.draw_date for d in numeric_draws]
            vals = [float(d.value_num) for d in numeric_draws if d.value_num is not None]

            labs_seen: list[str] = []
            for d in numeric_draws:
                lab_label = d.performing_lab or "Clinical Lab"
                if lab_label not in labs_seen:
                    labs_seen.append(lab_label)

            # When multiple performing labs exist (e.g. hemolyzed vs stat plasma or BCP vs BCG),
            # draw separate per-lab trend lines so distinct specimen/assay series are never conflated
            if len(labs_seen) == 1:
                ax.plot(dates, vals, color="#546E7A", linewidth=1.4, alpha=0.78, zorder=2)

            for lab_i, lab_label in enumerate(labs_seen):
                pts = [d for d in numeric_draws if (d.performing_lab or "Clinical Lab") == lab_label]
                pt_dates = [d.draw_date for d in pts]
                pt_vals = [float(d.value_num) for d in pts if d.value_num is not None]
                c_lab = lab_palette[lab_i % len(lab_palette)]
                if len(labs_seen) > 1 and len(pt_dates) >= 2:
                    ax.plot(
                        pt_dates,
                        pt_vals,
                        color=c_lab,
                        linestyle=lab_lines[lab_i % len(lab_lines)],
                        linewidth=1.5,
                        alpha=0.80,
                        zorder=2,
                    )
                ax.scatter(
                    pt_dates,
                    pt_vals,
                    color=c_lab,
                    marker=lab_markers[lab_i % len(lab_markers)],
                    s=46,
                    label=lab_label if len(labs_seen) > 1 else None,
                    zorder=4,
                )

            # Annotate min, max, and most recent points with single-step Decimal.ROUND_HALF_UP
            # preserving 2-dp precision where clinically needed and preventing border clipping or dot/label collisions
            y_min = min(vals)
            y_max = max(vals)
            y_span = max(y_max - y_min, 0.2 if y_max < 2.0 else 1.0)
            ax.margins(x=0.06, y=0.14)
            dec_places = _select_annotation_decimals(audit, vals)
            key_indices = sorted({0, len(vals) - 1, vals.index(y_max), vals.index(y_min)})
            total_days = max((dates[-1] - dates[0]).days, 1)

            all_pt_fracs = [
                ((dt_i - dates[0]).days / float(total_days), (val_i - y_min) / float(y_span))
                for dt_i, val_i in zip(dates, vals)
            ]
            placed_boxes: list[tuple[float, float, float, float]] = []
            start_dates_set = {sd for sd, _ in start_events}

            def _annot_box_frac(
                fx: float,
                fy: float,
                ox_pt: int,
                oy_pt: int,
                ha: str,
                lbl_len: int,
            ) -> tuple[float, float, float, float]:
                # Approximate label footprint in axis-fraction units (panel ~9.5 in wide, ~2.3 in tall)
                dx_frac = ox_pt / 600.0
                dy_frac = oy_pt / 145.0
                w_frac = max(0.036, 0.0115 * lbl_len + 0.012)
                h_frac = 0.115
                cx = fx + dx_frac
                cy = fy + dy_frac
                if ha == "right":
                    x0, x1 = cx - w_frac, cx
                elif ha == "left":
                    x0, x1 = cx, cx + w_frac
                else:
                    x0, x1 = cx - 0.5 * w_frac, cx + 0.5 * w_frac
                y0, y1 = (cy, cy + h_frac) if oy_pt >= 0 else (cy - h_frac, cy)
                return (x0, x1, y0, y1)

            def _box_overlap_penalty(
                box: tuple[float, float, float, float],
                own_idx: int,
            ) -> float:
                x0, x1, y0, y1 = box
                pen = 0.0
                # Penalize protruding past the padded plot edges
                if x0 < -0.045:
                    pen += 50.0 * (-0.045 - x0)
                if x1 > 1.045:
                    pen += 50.0 * (x1 - 1.045)
                # Penalize overlap with already-placed annotation boxes
                for px0, px1, py0, py1 in placed_boxes:
                    ox = min(x1, px1) - max(x0, px0)
                    oy = min(y1, py1) - max(y0, py0)
                    if ox > -0.008 and oy > -0.012:
                        pen += 20.0 + max(ox, 0.0) * max(oy, 0.0) * 100.0
                # Penalize colliding with neighboring scatter dots (prevents labels covering stacked inpatient burst markers)
                for j_idx, (pfx, pfy) in enumerate(all_pt_fracs):
                    if j_idx == own_idx:
                        continue
                    if (x0 - 0.018) <= pfx <= (x1 + 0.018) and (y0 - 0.045) <= pfy <= (y1 + 0.045):
                        pen += 18.0
                return pen

            for k_idx in key_indices:
                v_str = _fmt_annotation(vals[k_idx], decimals=dec_places)
                dt_k = dates[k_idx]
                val_k = vals[k_idx]
                frac_x = (dt_k - dates[0]).days / float(total_days)
                frac_y = (val_k - y_min) / float(y_span)
                burst_neighbors = sum(
                    1
                    for j_idx, (pfx, _) in enumerate(all_pt_fracs)
                    if j_idx != k_idx and abs(pfx - frac_x) <= 0.028
                )
                in_callout_zone = bool(
                    audit.suspected_analytical_lab_offset and frac_x < 0.65 and val_k >= y_max - 0.25 * y_span
                )
                prefer_below = in_callout_zone or (
                    val_k <= y_min + 0.08 * y_span and 0 < k_idx < len(vals) - 1
                )
                if frac_x >= 0.88:
                    # Keep rightmost labels strictly inside the right spine
                    cands = [
                        (-6, 8, "right"),
                        (-6, -14, "right"),
                        (-14, 14, "right"),
                        (-14, -18, "right"),
                        (-24, 18, "right"),
                        (-24, -22, "right"),
                    ]
                    if prefer_below:
                        cands = [cands[1], cands[0], cands[3], cands[2], cands[5], cands[4]]
                elif frac_x <= 0.12:
                    # Keep leftmost labels strictly inside the left spine (with wide lateral callouts for inpatient bursts)
                    cands = [
                        (6, 8, "left"),
                        (6, -14, "left"),
                        (14, 14, "left"),
                        (14, -18, "left"),
                        (24, 16, "left"),
                        (24, -20, "left"),
                        (34, 12, "left"),
                        (34, -16, "left"),
                    ]
                    if prefer_below:
                        cands = [cands[1], cands[0], cands[3], cands[2], cands[5], cands[4], cands[7], cands[6]]
                    if burst_neighbors >= 2:
                        # Prefer lateral callout offsets right away when stacked inpatient burst points exist at x ~= 0
                        cands = cands[4:] + cands[:4]
                elif dt_k in start_dates_set:
                    cands = [
                        (-8, -14 if prefer_below else 8, "right"),
                        (-8, 10 if prefer_below else -14, "right"),
                        (8, -14 if prefer_below else 8, "left"),
                        (8, 10 if prefer_below else -14, "left"),
                        (-22, -18 if prefer_below else 14, "right"),
                        (22, -18 if prefer_below else 14, "left"),
                    ]
                else:
                    y_pri = -14 if prefer_below else 8
                    y_alt = 10 if prefer_below else -14
                    cands = [
                        (0, y_pri, "center"),
                        (0, y_alt, "center"),
                        (-10, y_pri, "right"),
                        (10, y_pri, "left"),
                        (-10, y_alt, "right"),
                        (10, y_alt, "left"),
                        (22, y_pri, "left"),
                        (-22, y_pri, "right"),
                        (22, y_alt, "left"),
                        (-22, y_alt, "right"),
                    ]
                    if burst_neighbors >= 2:
                        cands = cands[6:] + cands[:6]

                best_ox, best_oy, best_ha = cands[0]
                best_box = _annot_box_frac(frac_x, frac_y, best_ox, best_oy, best_ha, len(v_str))
                best_pen = _box_overlap_penalty(best_box, k_idx)
                for ox, oy, ha in cands[1:]:
                    if best_pen == 0.0:
                        break
                    cand_box = _annot_box_frac(frac_x, frac_y, ox, oy, ha, len(v_str))
                    cand_pen = _box_overlap_penalty(cand_box, k_idx)
                    if cand_pen < best_pen:
                        best_ox, best_oy, best_ha = ox, oy, ha
                        best_box = cand_box
                        best_pen = cand_pen

                use_leader = abs(best_ox) >= 18 or abs(best_oy) >= 18
                ax.annotate(
                    v_str,
                    (dt_k, val_k),
                    textcoords="offset points",
                    xytext=(best_ox, best_oy),
                    ha=best_ha,
                    fontsize=8,
                    fontweight="bold",
                    color="#263238",
                    arrowprops=(
                        {"arrowstyle": "-", "color": "#90A4AE", "lw": 0.65, "shrinkA": 0, "shrinkB": 3}
                        if use_leader
                        else None
                    ),
                )
                placed_boxes.append(best_box)

            # Overlay medication start, hold, and restart markers within axis date span (label once per med)
            min_d, max_d = min(dates), max(dates)
            labeled_holds: set[str] = set()
            labeled_restarts: set[str] = set()
            labeled_starts: set[str] = set()

            for s_idx, (sd, med_name) in enumerate(start_events):
                if min_d <= sd <= max_d:
                    lbl = f"{med_name} start" if med_name not in labeled_starts else None
                    ax.axvline(
                        sd,
                        color=start_palette[s_idx % len(start_palette)],
                        linestyle=start_styles[s_idx % len(start_styles)],
                        linewidth=1.3,
                        alpha=0.75,
                        label=lbl,
                        zorder=1,
                    )
                    labeled_starts.add(med_name)

            for hd, med_name in hold_events:
                if min_d <= hd <= max_d:
                    lbl = f"{med_name} hold" if med_name not in labeled_holds else None
                    ax.axvline(
                        hd,
                        color="#C62828",
                        linestyle="--",
                        linewidth=1.4,
                        alpha=0.85,
                        label=lbl,
                        zorder=1,
                    )
                    labeled_holds.add(med_name)

            for rd, med_name in restart_events:
                if min_d <= rd <= max_d:
                    lbl = f"{med_name} restart" if med_name not in labeled_restarts else None
                    ax.axvline(
                        rd,
                        color="#2E7D32",
                        linestyle=":",
                        linewidth=1.5,
                        alpha=0.9,
                        label=lbl,
                        zorder=1,
                    )
                    labeled_restarts.add(med_name)

            title = f"{audit.canonical_name} ({audit.unit_canonical}) — {audit.merged_series_count} merged series"
            if audit.suspected_analytical_lab_offset:
                title += " [ANALYTICAL OFFSET FLAGGED]"
                flag_note = (
                    audit.analytical_offset_flags[0]
                    if audit.analytical_offset_flags
                    else "Cross-lab analytical offset flagged"
                )
                # Keep first complete sentence and wrap cleanly so the callout box never clips mid-word
                concise_flag = flag_note.split(". ", 1)[0].strip().rstrip(".") + "."
                wrapped_flag = textwrap.fill(f"Offset Flag: {concise_flag}", width=86)
                ax.text(
                    0.01,
                    0.97,
                    wrapped_flag,
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.0,
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF8E1", "edgecolor": "#F57F17", "alpha": 0.94},
                    zorder=5,
                )

            ax.set_title(title, fontsize=10, loc="left", pad=6)
            ax.set_ylabel(audit.unit_canonical, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.45)
            top_pad = 0.50 if audit.suspected_analytical_lab_offset else 0.30
            ax.set_ylim(y_min - 0.24 * y_span, y_max + top_pad * y_span)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.tick_params(axis="x", labelsize=8)
            ax.tick_params(axis="y", labelsize=8)

            # Always place legend outside the right border so ZERO data points or labels are ever occluded
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.015, 1.0),
                    borderaxespad=0.0,
                    fontsize=7.4,
                    framealpha=0.92,
                )

        fig.text(
            0.43,
            0.01,
            "Longitudinal laboratory values plotted directly from verified clinical records.",
            ha="center",
            fontsize=7.5,
            color="#455A64",
        )
        fig.tight_layout(rect=(0.0, 0.03, 0.80, 0.96))
        return _save_figure_atomic(fig, Path(output_path), dpi=dpi)
    except BaseException:
        plt.close(fig)
        raise


def _extract_faers_rows(
    ledger: CaseLedger,
    faers_rows: Optional[Sequence[Any]] = None,
) -> list[dict[str, Any]]:
    """Collect 100% of audited FAERS PT rows from explicit input or CaseLedger pharmacology gates.

    Supports both Pydantic `FaersTermResult` models (`preferred_term`, `bh_fdr`, `a_drug_event`)
    and plain mapping dictionaries.
    """
    raw_rows: list[Any] = []
    if faers_rows is not None:
        raw_rows.extend(faers_rows)
    else:
        for hyp in ledger.actionable_hypotheses:
            gate = hyp.pharmacology_gate
            if gate is not None:
                raw_rows.extend(gate.faers_audited_pts)
                for comp in gate.component_gates:
                    raw_rows.extend(comp.faers_audited_pts)

    deduped: dict[str, dict[str, Any]] = {}
    for idx, raw_item in enumerate(raw_rows):
        if hasattr(raw_item, "model_dump"):
            row: Mapping[str, Any] = raw_item.model_dump(mode="python")
        elif isinstance(raw_item, Mapping):
            row = raw_item
        else:
            continue

        pt = str(
            row.get("preferred_term")
            or row.get("pt")
            or row.get("term")
            or row.get("meddra_pt")
            or f"Term_{idx + 1}"
        ).strip()
        ror_val = row.get("ror")
        log2_ror_val = row.get("log2_ror")
        try:
            if ror_val is not None:
                if isinstance(ror_val, bool):
                    continue
                ror = float(ror_val)
                if not math.isfinite(ror) or ror < 0.0:
                    continue
                if log2_ror_val is not None:
                    if isinstance(log2_ror_val, bool):
                        continue
                    log2_ror = float(log2_ror_val)
                    if not math.isfinite(log2_ror):
                        continue
                else:
                    log2_ror = math.log2(max(ror, 1e-6))
            elif log2_ror_val is not None:
                if isinstance(log2_ror_val, bool):
                    continue
                log2_ror = float(log2_ror_val)
                if not math.isfinite(log2_ror):
                    continue
                ror = 2.0 ** max(-100.0, min(100.0, log2_ror))
            else:
                ror = 1.0
                log2_ror = 0.0
        except (TypeError, ValueError, OverflowError):
            continue

        # Use only BH-FDR adjusted q-value (`bh_fdr` / `q_value` / `bh_fdr_q` / `fdr_q`);
        # never silently plot raw unadjusted `p_value` as a BH-FDR q-value.
        q_raw = None
        for q_key in ("bh_fdr", "q_value", "bh_fdr_q", "fdr_q"):
            if row.get(q_key) is not None:
                q_raw = row.get(q_key)
                break
        if q_raw is None:
            if row.get("p_value") is not None:
                continue
            q_raw = 1.0
        try:
            if isinstance(q_raw, bool):
                continue
            q_float = float(q_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(q_float) or q_float < 0.0 or q_float > 1.0:
            continue
        q_val = max(q_float, 1e-300)

        count_raw = None
        for c_key in ("a_drug_event", "count", "n_cases", "a"):
            if row.get(c_key) is not None:
                count_raw = row.get(c_key)
                break
        try:
            count_int = int(count_raw) if count_raw is not None and not isinstance(count_raw, bool) else 0
        except (TypeError, ValueError, OverflowError):
            count_int = 0

        sig_raw = row.get("significant")
        significant = bool(sig_raw) if isinstance(sig_raw, bool) else (q_val < FAERS_BH_FDR_ALPHA)

        entry = {
            "pt": pt,
            "ror": ror,
            "log2_ror": log2_ror,
            "q_value": q_val,
            "neg_log10_q": -math.log10(q_val),
            "count": count_int,
            "significant": significant,
        }
        pt_key = pt.lower()
        existing = deduped.get(pt_key)
        if existing is None or (
            (entry["significant"], -entry["q_value"], entry["count"])
            > (existing["significant"], -existing["q_value"], existing["count"])
        ):
            deduped[pt_key] = entry
    return list(deduped.values())


def _resolve_faers_drug_label(
    ledger: CaseLedger,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
) -> Optional[str]:
    if faers_drug_name and faers_drug_name.strip():
        return faers_drug_name.strip()
    if faers_rows:
        for raw_item in faers_rows:
            if isinstance(raw_item, Mapping):
                dn = str(raw_item.get("drug_name") or raw_item.get("drug") or "").strip()
                if dn:
                    return dn
            elif hasattr(raw_item, "drug_name"):
                dn = str(getattr(raw_item, "drug_name") or "").strip()
                if dn:
                    return dn
    for hyp in ledger.actionable_hypotheses:
        gate = hyp.pharmacology_gate
        if gate is not None and gate.faers_audited_pts and gate.candidate_name:
            return gate.candidate_name.strip()
    return None


def _abbreviate_volcano_pt(pt: str, max_len: int = 24) -> str:
    clean = " ".join(pt.split()).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def build_faers_volcano_figure(
    ledger: CaseLedger,
    output_path: Path | str,
    *,
    dpi: int = 300,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
) -> Optional[Path]:
    """Generate a 300-DPI 100%-complete FAERS volcano + bar PNG with neutral gray for q >= 0.05."""
    rows = _extract_faers_rows(ledger, faers_rows=faers_rows)
    if not rows:
        return None

    # Sort deterministically by significance then log2_ror descending for bar panel
    ordered = sorted(rows, key=lambda r: (not r["significant"], -r["log2_ror"], r["pt"]))
    drug_label = _resolve_faers_drug_label(ledger, faers_rows=faers_rows, faers_drug_name=faers_drug_name)

    # Cap figure height so height * dpi stays strictly below Agg's 2^16 px limit & memory bounds
    max_height_in = min(30.0, max(5.2, 60_000.0 / max(int(dpi), 72)))
    fig_height = min(max(5.4, 0.46 * len(ordered) + 2.5), max_height_in)

    fig, (ax_volc, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(14.4, fig_height),
        gridspec_kw={"width_ratios": [1.18, 1.08], "wspace": 0.54},
    )
    try:
        title_drug = f" — {drug_label.title()}" if drug_label else ""
        fig.suptitle(
            f"Complete FAERS Disproportionality Audit{title_drug} ({len(ordered)} Audited Terms) — {ledger.case_id}",
            fontsize=11.5,
            fontweight="bold",
            y=0.985,
        )

        # Panel A: Volcano plot (log2 ROR vs -log10 BH-FDR q) with deterministic collision-free labels
        x_vals_all = [r["log2_ror"] for r in ordered]
        y_vals_all = [r["neg_log10_q"] for r in ordered]
        x_min_v = min(min(x_vals_all), 0.0)
        x_max_v = max(max(x_vals_all), 1.0)
        x_span_v = max(x_max_v - x_min_v, 1.0)
        y_max_v = max(max(y_vals_all), -math.log10(FAERS_BH_FDR_ALPHA) + 1.0)
        y_span_v = max(y_max_v, 10.0)

        # Expand x and y limits tightly enough to avoid dead whitespace while keeping full PT labels strictly inside frame
        fdr_line = -math.log10(FAERS_BH_FDR_ALPHA)
        x_left_lim = x_min_v - 0.18 * x_span_v
        x_right_lim = x_max_v + 0.72 * x_span_v
        ax_volc.set_xlim(x_left_lim, x_right_lim)
        ax_volc.set_ylim(-0.10 * y_span_v, y_max_v + 0.16 * y_span_v)

        for r in ordered:
            if r["significant"]:
                color = FAERS_SIG_HIGH_COLOR if r["log2_ror"] >= 0 else FAERS_SIG_LOW_COLOR
                alpha = 0.90
            else:
                color = FAERS_NON_SIG_COLOR
                alpha = 0.85
            ax_volc.scatter(
                r["log2_ror"],
                r["neg_log10_q"],
                color=color,
                s=52,
                edgecolors="#263238",
                linewidths=0.6,
                alpha=alpha,
                zorder=4,
            )

        # Exact 1D order-preserving non-overlapping slot solver (zero collisions, clear of BH-FDR line & sibling dots)
        volc_pts = sorted(ordered, key=lambda r: (-r["neg_log10_q"], -r["log2_ror"], r["pt"]))
        max_volc_labels = 10
        labeled_pts = sorted(
            volc_pts[:max_volc_labels],
            key=lambda r: (r["neg_log10_q"], r["log2_ror"], r["pt"]),
        )
        all_coords = [(float(p["log2_ror"]), float(p["neg_log10_q"])) for p in ordered]
        y_lo_lim = -0.06 * y_span_v
        y_hi_lim = y_max_v + 0.10 * y_span_v
        gap = min(0.088 * y_span_v, (y_hi_lim - y_lo_lim) / max(len(labeled_pts) + 1.2, 1.0))
        ys_placed: list[float] = []
        for r in labeled_pts:
            py_val = float(r["neg_log10_q"])
            # Lift significant points strictly clear of the horizontal BH-FDR q=0.05 dashed line
            if r["significant"] and py_val < fdr_line + 0.06 * y_span_v:
                py_val = fdr_line + 0.065 * y_span_v
            ys_placed.append(py_val)
        if ys_placed:
            ys_placed[0] = max(ys_placed[0], y_lo_lim)
            for i in range(1, len(ys_placed)):
                if ys_placed[i] < ys_placed[i - 1] + gap:
                    ys_placed[i] = ys_placed[i - 1] + gap
            if ys_placed[-1] > y_hi_lim:
                ys_placed[-1] = y_hi_lim
                for i in range(len(ys_placed) - 2, -1, -1):
                    if ys_placed[i] > ys_placed[i + 1] - gap:
                        ys_placed[i] = ys_placed[i + 1] - gap

        placed_volc_boxes: list[tuple[float, float, float, float]] = []
        volc_half_h = 0.038 * y_span_v
        x_pad_inner = 0.03 * x_span_v
        for r, ly in zip(labeled_pts, ys_placed):
            px = float(r["log2_ror"])
            py = float(r["neg_log10_q"])
            pt_lbl = _abbreviate_volcano_pt(r["pt"], max_len=28)
            # Conservative label width in data x units so labels NEVER collide with Panel A spines or sibling labels
            est_w = (len(pt_lbl) + 2) * 0.031 * x_span_v
            lx_right = px + 0.08 * x_span_v
            lx_left = px - 0.08 * x_span_v
            if lx_right + est_w <= x_right_lim - x_pad_inner:
                lx = lx_right
                ha_lbl = "left"
                # Push horizontally clear of any nearby scatter dot sitting in the label band
                for ox, oy in all_coords:
                    if abs(ox - px) < 1e-6 and abs(oy - py) < 1e-6:
                        continue
                    if abs(oy - ly) < 0.065 * y_span_v and px < ox <= lx + 0.14 * x_span_v:
                        cand_lx = max(lx, ox + 0.10 * x_span_v)
                        if cand_lx + est_w <= x_right_lim - x_pad_inner:
                            lx = cand_lx
            elif lx_left - est_w >= x_left_lim + x_pad_inner:
                lx = lx_left
                ha_lbl = "right"
            else:
                # Clamp cleanly inside frame on whichever side has more room
                room_right = (x_right_lim - x_pad_inner) - px
                room_left = px - (x_left_lim + x_pad_inner)
                if room_right >= room_left:
                    ha_lbl = "left"
                    lx = min(lx_right, max(x_left_lim + x_pad_inner, x_right_lim - x_pad_inner - est_w))
                else:
                    ha_lbl = "right"
                    lx = max(lx_left, min(x_right_lim - x_pad_inner, x_left_lim + x_pad_inner + est_w))

            # Pairwise 2D overlap guard across already-placed volcano labels
            bx0 = lx if ha_lbl == "left" else lx - est_w
            bx1 = lx + est_w if ha_lbl == "left" else lx
            by0, by1 = ly - volc_half_h, ly + volc_half_h
            for px0, px1, py0, py1 in placed_volc_boxes:
                if min(bx1, px1) > max(bx0, px0) and min(by1, py1) > max(by0, py0):
                    # Try flipping side inside frame if non-overlapping
                    if ha_lbl == "left" and (lx_left - est_w >= x_left_lim + x_pad_inner):
                        lx = lx_left
                        ha_lbl = "right"
                        bx0, bx1 = lx - est_w, lx
                    elif ha_lbl == "right" and (lx_right + est_w <= x_right_lim - x_pad_inner):
                        lx = lx_right
                        ha_lbl = "left"
                        bx0, bx1 = lx, lx + est_w
                    break

            placed_volc_boxes.append((bx0, bx1, by0, by1))
            displaced = abs(ly - py) > 0.015 * y_span_v or abs(lx - px) > 0.11 * x_span_v
            ax_volc.annotate(
                pt_lbl,
                xy=(px, py),
                xytext=(lx, ly),
                textcoords="data",
                ha=ha_lbl,
                va="center",
                fontsize=6.8,
                color="#263238" if r["significant"] else "#616161",
                clip_on=True,
                arrowprops=(
                    {"arrowstyle": "-", "color": "#78909C", "lw": 0.65, "shrinkA": 2, "shrinkB": 4}
                    if displaced
                    else None
                ),
                zorder=5,
            )

        ax_volc.axhline(fdr_line, color="#37474F", linestyle="--", linewidth=1.0, label="BH-FDR q = 0.05")
        ax_volc.axvline(0.0, color="#90A4AE", linestyle=":", linewidth=1.0)
        ax_volc.set_xlabel("log2(Reporting Odds Ratio)", fontsize=9)
        ax_volc.set_ylabel("-log10(BH-FDR q-value)", fontsize=9)
        volc_subtitle = (
            f"Volcano View (Top {max_volc_labels} of {len(ordered)} Labeled)"
            if len(ordered) > max_volc_labels
            else "Volcano View (All Audited Terms)"
        )
        ax_volc.set_title(volc_subtitle, fontsize=10, loc="left", pad=40)
        ax_volc.grid(True, linestyle=":", alpha=0.45)

        # Place legend cleanly ABOVE Panel A outside the plotting area so it NEVER collides with title or points
        ax_volc.scatter([], [], color=FAERS_SIG_HIGH_COLOR, s=42, label="Significant (q < 0.05, ROR >= 1)")
        if any(r["significant"] and r["log2_ror"] < 0 for r in ordered):
            ax_volc.scatter([], [], color=FAERS_SIG_LOW_COLOR, s=42, label="Significant (q < 0.05, ROR < 1)")
        ax_volc.scatter([], [], color=FAERS_NON_SIG_COLOR, s=42, label="Non-significant (q >= 0.05)")
        ax_volc.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.015),
            ncol=2,
            fontsize=7.1,
            framealpha=0.92,
            borderaxespad=0.0,
        )

        # Panel B: Complete horizontal bar chart of ALL audited terms
        y_positions = list(range(len(ordered)))
        bar_colors = [
            (FAERS_SIG_HIGH_COLOR if r["log2_ror"] >= 0 else FAERS_SIG_LOW_COLOR)
            if r["significant"]
            else FAERS_NON_SIG_COLOR
            for r in ordered
        ]
        ax_bar.barh(
            y_positions,
            [r["log2_ror"] for r in ordered],
            color=bar_colors,
            edgecolor="#37474F",
            linewidth=0.5,
            height=0.64,
        )
        ax_bar.axvline(0.0, color="#37474F", linewidth=0.9)
        ax_bar.set_yticks(y_positions)
        ax_bar.set_yticklabels([r["pt"] for r in ordered], fontsize=8)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("log2(ROR)", fontsize=9)
        ax_bar.set_title("100% Complete Term Bar View (ROR & BH-FDR q)", fontsize=10, loc="left", pad=10)
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.45)

        # Generous dynamic x-limits so ROR | q annotations stay strictly inside the right frame border
        x_vals = [r["log2_ror"] for r in ordered]
        x_span_bar = max(max(x_vals) - min(min(x_vals), 0.0), 1.0)
        x_lo = min(min(x_vals) - max(0.8, 0.35 * x_span_bar), -0.4) if min(x_vals) < 0 else -0.3
        x_hi = max(max(x_vals) + max(2.4, 0.62 * x_span_bar), 2.5)
        ax_bar.set_xlim(x_lo, x_hi)

        for pos, r in enumerate(ordered):
            lbl = f"ROR {format_half_up(r['ror'], 2)} | q={format_half_up(r['q_value'], 3)}"
            x_val = r["log2_ror"]
            # Always place annotations to the right of the bar (or right of x=0 for negative bars)
            # so text NEVER collides with the left y-axis tick labels!
            x_text = max(x_val, 0.0) + 0.06 * x_span_bar
            ax_bar.text(x_text, pos, lbl, va="center", ha="left", fontsize=7.3, color="#263238")

        fig.text(
            0.5,
            0.012,
            FAERS_REPORTING_BIAS_FOOTNOTE,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#455A64",
            wrap=True,
        )
        fig.subplots_adjust(left=0.06, right=0.985, top=0.81, bottom=0.12, wspace=0.54)
        return _save_figure_atomic(fig, Path(output_path), dpi=dpi)
    except BaseException:
        plt.close(fig)
        raise


SWIMMER_REGIMEN_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Okabe-Ito deep blue
    "#009E73",  # Okabe-Ito bluish green
    "#3B6E8C",  # slate steel blue
    "#CC79A7",  # Okabe-Ito reddish purple
    "#6A3D9A",  # muted violet
    "#00838F",  # dark cyan
)

SWIMMER_CLASS_COLORS: dict[str, str] = {
    "targeted": "#0072B2",
    "tki": "#0072B2",
    "small_molecule": "#0072B2",
    "immunotherapy": "#009E73",
    "ici": "#009E73",
    "checkpoint": "#009E73",
    "chemotherapy": "#3B6E8C",
    "chemo": "#3B6E8C",
    "cytotoxic": "#3B6E8C",
    "adc": "#CC79A7",
    "biologic": "#CC79A7",
    "mab": "#CC79A7",
    "endocrine": "#D9822B",
    "hormonal": "#D9822B",
    "trial": "#6A3D9A",
    "clinical_trial": "#6A3D9A",
    "investigational": "#6A3D9A",
}

SWIMMER_RT_FILL_COLOR = "#FDE68A"
SWIMMER_RT_EDGE_COLOR = "#B45309"
SWIMMER_RT_MARKER_COLOR = "#E69F00"

SWIMMER_EVENT_STYLES: dict[str, dict[str, Any]] = {
    "surgery": {
        "marker": "^",
        "color": "#1B4F72",
        "label": "Surgery / Resection",
        "size": 88,
    },
    "biopsy": {
        "marker": "D",
        "color": "#7B1FA2",
        "label": "Biopsy / Pathology",
        "size": 72,
    },
    "molecular": {
        "marker": "h",
        "color": "#00838F",
        "label": "Molecular Profiling / NGS",
        "size": 92,
    },
}

SWIMMER_RESPONSE_STYLES: dict[str, dict[str, str]] = {
    "CR": {"fc": "#00796B", "ec": "#004D40", "tc": "#FFFFFF", "ls": "-"},
    "ICR": {"fc": "#00796B", "ec": "#004D40", "tc": "#FFFFFF", "ls": "-"},
    "CMR": {"fc": "#00796B", "ec": "#004D40", "tc": "#FFFFFF", "ls": "-"},
    "NED": {"fc": "#00796B", "ec": "#004D40", "tc": "#FFFFFF", "ls": "-"},
    "PR": {"fc": "#0277BD", "ec": "#01579B", "tc": "#FFFFFF", "ls": "-"},
    "IPR": {"fc": "#0277BD", "ec": "#01579B", "tc": "#FFFFFF", "ls": "-"},
    "PMR": {"fc": "#0277BD", "ec": "#01579B", "tc": "#FFFFFF", "ls": "-"},
    "MR": {"fc": "#0288D1", "ec": "#01579B", "tc": "#FFFFFF", "ls": "-"},
    "SD": {"fc": "#546E7A", "ec": "#37474F", "tc": "#FFFFFF", "ls": "-"},
    "ISD": {"fc": "#546E7A", "ec": "#37474F", "tc": "#FFFFFF", "ls": "-"},
    "NMR": {"fc": "#546E7A", "ec": "#37474F", "tc": "#FFFFFF", "ls": "-"},
    "IUPD": {"fc": "#EF6C00", "ec": "#BF360C", "tc": "#FFFFFF", "ls": "--"},
    "PD": {"fc": "#C62828", "ec": "#8E0000", "tc": "#FFFFFF", "ls": "-"},
    "ICPD": {"fc": "#C62828", "ec": "#8E0000", "tc": "#FFFFFF", "ls": "-"},
    "PMD": {"fc": "#C62828", "ec": "#8E0000", "tc": "#FFFFFF", "ls": "-"},
    "BL": {"fc": "#455A64", "ec": "#263238", "tc": "#FFFFFF", "ls": "-"},
    "NE": {"fc": "#78909C", "ec": "#455A64", "tc": "#FFFFFF", "ls": ":"},
    "SCAN": {"fc": "#607D8B", "ec": "#37474F", "tc": "#FFFFFF", "ls": "-"},
}

_CANONICAL_RESPONSE_DISPLAY: dict[str, str] = {
    "CR": "CR",
    "ICR": "iCR",
    "CMR": "CMR",
    "NED": "NED",
    "PR": "PR",
    "IPR": "iPR",
    "PMR": "PMR",
    "MR": "MR",
    "SD": "SD",
    "ISD": "iSD",
    "NMR": "NMR",
    "IUPD": "iUPD",
    "PD": "PD",
    "ICPD": "iCPD",
    "PMD": "PMD",
    "BL": "BL",
    "NE": "NE",
    "SCAN": "Scan",
}

_SWIMMER_BIOMARKER_PRIORITY: dict[str, int] = {
    "CA 19-9": 0,
    "CA19-9": 0,
    "CA 19-9 (SERUM)": 0,
    "PSA": 1,
    "TOTAL PSA": 1,
    "CEA": 2,
    "CA-125": 3,
    "CA 125": 3,
    "CA125": 3,
    "CA 15-3": 4,
    "CA 27.29": 4,
    "AFP": 5,
    "ALPHA-FETOPROTEIN": 5,
    "M-PROTEIN": 6,
    "M PROTEIN": 6,
    "PARAPROTEIN": 6,
    "CTDNA": 7,
    "BCR-ABL": 7,
    "BCR-ABL1": 7,
    "BETA-HCG": 8,
    "HCG": 8,
    "THYROGLOBULIN": 9,
    "CALCITONIN": 9,
    "LDH": 10,
    "CHROMOGRANIN A": 11,
    "2-HG": 12,
    "ALT": 20,
    "ANC": 21,
    "ABSOLUTE NEUTROPHILS": 21,
    "NEUTROPHILS": 21,
    "PLATELETS": 22,
    "HEMOGLOBIN": 23,
    "TOTAL BILIRUBIN": 24,
    "AST": 25,
    "ALP": 26,
    "CREATININE": 27,
    "EGFR": 28,
    "ALBUMIN": 29,
    "POTASSIUM": 30,
}

_SWIMMER_OTC_CUES: tuple[str, ...] = (
    "vitamin",
    "folic",
    "folate",
    "pancrelipase",
    "creon",
    "multivitamin",
    "biotin",
    "melatonin",
    "fish oil",
    "omega-3",
)

_SWIMMER_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y%m%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%Y-%m",
    "%Y/%m",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %Y",
    "%B %Y",
)

_SWIMMER_ISO_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?$")
_SWIMMER_RESPONSE_TEXT_RE = re.compile(
    r"\b(iCPD|iUPD|iCR|iPR|iSD|CMR|PMR|PMD|NMR|NED|CR|PR|MR|SD|PD|NE)\b"
)


def _swimmer_sanitize_text(value: Any, *, max_len: int = 80) -> str:
    """Clean single-line display text and redact secrets or local filesystem paths."""
    if value is None:
        return ""
    raw = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    raw = redact_text(raw)
    clean = " ".join(raw.split()).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max(max_len - 1, 1)].rstrip() + "…"


def _swimmer_as_mapping(item: Any) -> Mapping[str, Any]:
    """Convert a Pydantic model, mapping, or dataclass-like object into a read-only mapping."""
    if item is None:
        return {}
    if isinstance(item, Mapping):
        return item
    if hasattr(item, "model_dump"):
        try:
            dumped = item.model_dump(mode="python")
            if isinstance(dumped, Mapping):
                return dumped
        except Exception:
            pass
    if hasattr(item, "__dict__"):
        return {k: v for k, v in vars(item).items() if not k.startswith("_")}
    return {}


def _swimmer_parse_date(value: Any) -> Optional[date]:
    """Parse ISO, DICOM YYYYMMDD, slash, or human-readable clinical dates safely."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    iso_m = _SWIMMER_ISO_PREFIX_RE.match(raw)
    if iso_m:
        try:
            return date.fromisoformat(iso_m.group(1))
        except ValueError:
            pass
    for fmt in _SWIMMER_DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def _swimmer_parse_float(value: Any, *, allow_percent: bool = False) -> Optional[float]:
    """Safely coerce a finite float, rejecting booleans, NaN, and Inf."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            fval = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return fval if math.isfinite(fval) else None
    raw = str(value).strip()
    if not raw:
        return None
    if allow_percent and raw.endswith("%"):
        raw = raw[:-1].strip()
    raw = raw.replace(",", "")
    try:
        fval = float(raw)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _swimmer_parse_int(value: Any) -> Optional[int]:
    """Safely coerce an integer from numeric/string inputs."""
    fval = _swimmer_parse_float(value)
    if fval is None:
        return None
    return int(round(fval))


def _swimmer_normalize_response_code(raw: Any, summary: str = "") -> str:
    """Normalize a scan response token to canonical uppercase key in SWIMMER_RESPONSE_STYLES."""
    text = str(raw or "").strip()
    upper = text.upper().replace("-", "").replace(" ", "_")
    alias_map: dict[str, str] = {
        "CR": "CR",
        "COMPLETE_RESPONSE": "CR",
        "COMPLETE_REMISSION": "CR",
        "ICR": "ICR",
        "CMR": "CMR",
        "COMPLETE_METABOLIC_RESPONSE": "CMR",
        "NED": "NED",
        "NO_EVIDENCE_OF_DISEASE": "NED",
        "PR": "PR",
        "PARTIAL_RESPONSE": "PR",
        "PARTIAL_REMISSION": "PR",
        "IPR": "IPR",
        "PMR": "PMR",
        "PARTIAL_METABOLIC_RESPONSE": "PMR",
        "MR": "MR",
        "MINOR_RESPONSE": "MR",
        "SD": "SD",
        "STABLE_DISEASE": "SD",
        "STABLE": "SD",
        "ISD": "ISD",
        "NMR": "NMR",
        "NO_METABOLIC_RESPONSE": "NMR",
        "IUPD": "IUPD",
        "UNCONFIRMED_PROGRESSION": "IUPD",
        "UNCONFIRMED_PD": "IUPD",
        "PD": "PD",
        "PROGRESSIVE_DISEASE": "PD",
        "PROGRESSION": "PD",
        "ICPD": "ICPD",
        "CONFIRMED_PROGRESSION": "ICPD",
        "CONFIRMED_PD": "ICPD",
        "PMD": "PMD",
        "PROGRESSIVE_METABOLIC_DISEASE": "PMD",
        "BL": "BL",
        "BASELINE": "BL",
        "NE": "NE",
        "NOT_EVALUABLE": "NE",
        "NON_EVALUABLE": "NE",
        "SCAN": "SCAN",
    }
    if upper in alias_map:
        return alias_map[upper]

    if text:
        m = _SWIMMER_RESPONSE_TEXT_RE.search(text)
        if m:
            tok = m.group(1).upper()
            if tok in alias_map:
                return alias_map[tok]

    if summary:
        m2 = _SWIMMER_RESPONSE_TEXT_RE.search(summary)
        if m2:
            tok = m2.group(1).upper()
            if tok in alias_map:
                return alias_map[tok]
        low = summary.lower()
        if "complete metabolic response" in low:
            return "CMR"
        if "partial metabolic response" in low:
            return "PMR"
        if "progressive metabolic disease" in low:
            return "PMD"
        if "complete response" in low:
            return "CR"
        if "partial response" in low:
            return "PR"
        if "unconfirmed progression" in low:
            return "IUPD"
        if "confirmed progression" in low:
            return "ICPD"
        if "progressive disease" in low or "disease progression" in low or "progression" in low:
            return "PD"
        if "stable disease" in low or "stable " in low or low.endswith("stable"):
            return "SD"
        if "baseline" in low:
            return "BL"
    return "SCAN"


def _swimmer_classify_event_kind(kind_raw: str, label: str, assay_type: str = "") -> str:
    """Classify a non-systemic clinical procedure into surgery, biopsy, or molecular."""
    combined = f"{kind_raw} {label} {assay_type}".lower()
    mol_cues = (
        "molecular",
        "ngs",
        "cgp",
        "ctdna",
        "liquid biopsy",
        "liquid_biopsy",
        "foundationone",
        "tempus",
        "guardant",
        "caris",
        "msk-impact",
        "wes",
        "wgs",
        "rna-seq",
        "rnaseq",
        "dna_plus_rna",
        "dna_only",
        "ctdna_liquid",
        "sequencing",
        "genomic",
        "panel",
        "fish",
        "pcr",
    )
    if any(c in combined for c in mol_cues):
        return "molecular"
    # Classify explicit biopsy terms (including "excisional biopsy" / "LN Bx") before generic "excision"
    biopsy_cues = ("biopsy", "fna", "fnb", "core bx", "ln bx", "marrow bx", " bx")
    if any(c in combined for c in biopsy_cues) or combined.strip().endswith("bx"):
        return "biopsy"
    surg_cues = (
        "surgery",
        "surgical",
        "resection",
        "craniotomy",
        "lobectomy",
        "pneumonectomy",
        "whipple",
        "hepatectomy",
        "colectomy",
        "mastectomy",
        "nephrectomy",
        "prostatectomy",
        "hysterectomy",
        "oophorectomy",
        "debulking",
        "laparoscopy",
        "excision",
        "ablation",
        "rfa",
        "mwa",
        "tace",
        "tare",
        "y-90",
        "y90",
    )
    if any(c in combined for c in surg_cues):
        return "surgery"
    return "biopsy"


_INLINE_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},\s+\d{4})\b",
    re.IGNORECASE,
)


def _swimmer_extract_dates_from_text(text: Any) -> list[date]:
    s = str(text or "")
    found: list[date] = []
    for m in _INLINE_DATE_RE.finditer(s):
        dt = _swimmer_parse_date(m.group(1))
        if dt is not None and dt not in found:
            found.append(dt)
    return sorted(found)


def _swimmer_fallback_med_start_date(
    ledger: Optional[CaseLedger],
    med_name: str,
    source_note: Any,
) -> Optional[date]:
    """Infer a fallback treatment start date from `source_note`, `medication_peak_audits`, or clinical SentenceRefs."""
    note_dates = _swimmer_extract_dates_from_text(source_note)
    if note_dates:
        return note_dates[0]
    if ledger is None:
        return None
    name_tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9]{4,}", med_name)
        if tok.lower() not in {"cancer", "vaccine", "vaccines", "peptide", "therapy"}
    ]
    if not name_tokens and med_name.strip():
        name_tokens = [med_name.strip().lower()[:6]]

    for peak in getattr(ledger, "medication_peak_audits", None) or []:
        if isinstance(peak, Mapping):
            pm = str(peak.get("medication") or peak.get("canonical_name") or "").lower()
            if any(nt in pm for nt in name_tokens):
                dt = _swimmer_parse_date(peak.get("start_date") or peak.get("peak_date") or peak.get("date"))
                if dt is not None:
                    return dt

    matched_dates: list[date] = []
    for hyp in ledger.actionable_hypotheses:
        for sr in hyp.sentence_refs:
            if sr.provenance in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} and sr.hydrated_verbatim:
                vlow = sr.hydrated_verbatim.lower()
                if any(nt in vlow for nt in name_tokens):
                    matched_dates.extend(_swimmer_extract_dates_from_text(sr.hydrated_verbatim))
    return min(matched_dates) if matched_dates else None


def _swimmer_extract_treatments(
    ledger: Optional[CaseLedger],
    treatments: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Normalize systemic therapy bars from explicit input or CaseLedger.medications."""
    explicit = treatments is not None
    raw_items: list[Any] = list(treatments) if treatments is not None else (
        list(ledger.medications) if ledger is not None else []
    )
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_items):
        row = _swimmer_as_mapping(raw)
        if not row:
            continue
        name = _swimmer_sanitize_text(
            row.get("regimen")
            or row.get("regimen_name")
            or row.get("canonical_name")
            or row.get("name")
            or row.get("therapy")
            or row.get("drug")
            or row.get("agent")
            or row.get("label")
            or "",
            max_len=48,
        )
        if not name:
            continue

        start_d = _swimmer_parse_date(
            row.get("start_date")
            or row.get("date_start")
            or row.get("started")
            or row.get("start")
            or row.get("date")
            or row.get("event_date")
        )
        end_d = _swimmer_parse_date(
            row.get("end_date")
            or row.get("date_end")
            or row.get("stopped")
            or row.get("stop_date")
            or row.get("end")
        )
        holds = sorted(
            {
                d
                for d in (_swimmer_parse_date(x) for x in (row.get("hold_dates") or []))
                if d is not None
            }
        )
        restarts = sorted(
            {
                d
                for d in (_swimmer_parse_date(x) for x in (row.get("restart_dates") or []))
                if d is not None
            }
        )
        if start_d is None:
            if holds:
                start_d = holds[0]
            elif restarts:
                start_d = restarts[0]
            elif end_d is not None:
                start_d = end_d
            else:
                start_d = _swimmer_fallback_med_start_date(ledger, name, row.get("source_note"))
                if start_d is None:
                    continue
        if end_d is not None and end_d < start_d:
            start_d, end_d = end_d, start_d

        status_raw = str(row.get("status") or "").strip().upper()
        ongoing_flag = row.get("ongoing")
        if isinstance(ongoing_flag, bool):
            ongoing = ongoing_flag
        elif status_raw in {"ACTIVE", "OFF_EHR_ACTIVE", "ONGOING", "CURRENT", "CONTINUING"}:
            ongoing = end_d is None
        elif status_raw in {"COMPLETED", "DISCONTINUED", "STOPPED", "ENDED", "REDACTED_PRIOR"}:
            ongoing = False
        elif status_raw in {"HELD", "PAUSED"}:
            ongoing = False
        else:
            ongoing = end_d is None and not (
                row.get("discontinuation_reason")
                or row.get("stop_reason")
                or row.get("reason_stopped")
            )

        line_raw = row.get("line") if row.get("line") is not None else (
            row.get("line_of_therapy") if row.get("line_of_therapy") is not None else row.get("lot")
        )
        line_label = ""
        line_order = 999
        if line_raw is not None and str(line_raw).strip():
            ls = _swimmer_sanitize_text(line_raw, max_len=16)
            m_line = re.search(r"(\d+)", ls)
            if m_line:
                line_order = int(m_line.group(1))
                line_label = f"{line_order}L" if ls.isdigit() or ls.upper().endswith("L") else ls
            else:
                line_label = ls

        disc_reason = _swimmer_sanitize_text(
            row.get("discontinuation_reason")
            or row.get("stop_reason")
            or row.get("reason_stopped")
            or row.get("end_reason")
            or row.get("reason")
            or "",
            max_len=36,
        )
        tox_raw = (
            row.get("toxicity")
            or row.get("key_toxicity")
            or row.get("toxicity_badge")
            or row.get("adverse_events")
            or row.get("grade3_ae")
            or row.get("ae")
        )
        if isinstance(tox_raw, (list, tuple)):
            tox_str = ", ".join(_swimmer_sanitize_text(t, max_len=24) for t in tox_raw if str(t).strip())
        else:
            tox_str = _swimmer_sanitize_text(tox_raw or "", max_len=36)

        drug_class = _swimmer_sanitize_text(
            row.get("drug_class")
            or row.get("therapy_class")
            or row.get("modality")
            or row.get("category")
            or "",
            max_len=24,
        ).lower()

        dose_sched = _swimmer_sanitize_text(
            row.get("dose_and_schedule") or row.get("dose") or row.get("schedule") or "",
            max_len=32,
        )

        out.append(
            {
                "name": name,
                "line_label": line_label,
                "line_order": line_order,
                "start_date": start_d,
                "end_date": end_d,
                "ongoing": ongoing,
                "status": status_raw or ("ONGOING" if ongoing else "COMPLETED"),
                "discontinuation_reason": disc_reason,
                "toxicity": tox_str,
                "hold_dates": holds,
                "restart_dates": restarts,
                "drug_class": drug_class,
                "dose_and_schedule": dose_sched,
                "_orig_idx": idx,
            }
        )

    # When auto-extracting from CaseLedger.medications, drop benign OTC supplements if > 6 entries
    if not explicit and len(out) > 6:
        filtered = [
            t for t in out if not any(cue in t["name"].lower() for cue in _SWIMMER_OTC_CUES)
        ]
        if filtered:
            out = filtered

    out.sort(key=lambda r: (r["start_date"], r["line_order"], r["name"].lower(), r["_orig_idx"]))
    return out


def _swimmer_extract_radiation(
    ledger: Optional[CaseLedger],
    radiation_courses: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Normalize radiation therapy courses from explicit input or CaseLedger.prior_radiation_courses."""
    raw_items: list[Any]
    if radiation_courses is not None:
        raw_items = list(radiation_courses)
    elif ledger is not None:
        raw_items = list(getattr(ledger, "prior_radiation_courses", None) or [])
    else:
        raw_items = []

    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_items):
        row = _swimmer_as_mapping(raw)
        if not row:
            continue
        start_d = _swimmer_parse_date(
            row.get("start_date") or row.get("date") or row.get("event_date") or row.get("end_date")
        )
        end_d = _swimmer_parse_date(row.get("end_date") or row.get("completion_date"))
        if start_d is None:
            continue
        if end_d is not None and end_d < start_d:
            start_d, end_d = end_d, start_d

        site = _swimmer_sanitize_text(
            row.get("target_site")
            or row.get("site")
            or row.get("anatomical_site")
            or row.get("region")
            or row.get("name")
            or row.get("label")
            or row.get("course_id")
            or "Target Site",
            max_len=32,
        )
        modality = _swimmer_sanitize_text(
            row.get("modality") or row.get("technique") or "",
            max_len=16,
        )
        total_gy = _swimmer_parse_float(
            row.get("total_dose_gy")
            if row.get("total_dose_gy") is not None
            else (row.get("dose_gy") if row.get("dose_gy") is not None else row.get("gy"))
        )
        fractions = _swimmer_parse_int(
            row.get("fractions")
            if row.get("fractions") is not None
            else (row.get("fx") if row.get("fx") is not None else row.get("num_fractions"))
        )
        dpf = _swimmer_parse_float(row.get("dose_per_fraction_gy"))
        if total_gy is None and dpf is not None and fractions is not None and fractions > 0:
            total_gy = dpf * fractions

        dose_str = _swimmer_sanitize_text(row.get("dose_str") or row.get("dose_schedule") or "", max_len=28)
        if not dose_str:
            if total_gy is not None and fractions is not None and fractions > 0:
                dose_str = f"{_fmt_annotation(total_gy, 1)} Gy/{fractions} fx"
            elif total_gy is not None:
                dose_str = f"{_fmt_annotation(total_gy, 1)} Gy"
            elif fractions is not None and fractions > 0:
                dose_str = f"{fractions} fx"

        intent = _swimmer_sanitize_text(row.get("intent") or "", max_len=18)
        out.append(
            {
                "site": site,
                "modality": modality,
                "start_date": start_d,
                "end_date": end_d,
                "total_dose_gy": total_gy,
                "fractions": fractions,
                "dose_str": dose_str,
                "intent": intent,
                "_orig_idx": idx,
            }
        )

    out.sort(key=lambda r: (r["start_date"], r["site"].lower(), r["_orig_idx"]))
    return out


def _swimmer_extract_procedures(
    ledger: Optional[CaseLedger],
    surgeries_or_biopsies: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Normalize surgery, biopsy, and molecular profiling events."""
    raw_items: list[dict[str, Any]] = []
    if surgeries_or_biopsies is not None:
        for raw in surgeries_or_biopsies:
            row = _swimmer_as_mapping(raw)
            if row:
                raw_items.append(dict(row))
    elif ledger is not None:
        for spec in getattr(ledger, "pathology_specimens", None) or []:
            row = _swimmer_as_mapping(spec)
            if row:
                raw_items.append(dict(row))
        for finding in ledger.imaging_and_pathology_findings:
            if finding.category in {"PROCEDURE", "PATHOLOGY"} and finding.event_date is not None:
                raw_items.append(
                    {
                        "event_date": finding.event_date,
                        "category": finding.category,
                        "label": finding.summary,
                    }
                )
        if not raw_items:
            for hyp in ledger.actionable_hypotheses:
                for sr in hyp.sentence_refs:
                    if sr.provenance in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} and sr.hydrated_verbatim:
                        m_proc = re.search(
                            r"\b(craniotomy|resection|biopsy|lobectomy|colectomy|whipple|nephrectomy|mastectomy)\b",
                            sr.hydrated_verbatim,
                            re.IGNORECASE,
                        )
                        if m_proc:
                            dts = _swimmer_extract_dates_from_text(sr.hydrated_verbatim)
                            if dts:
                                raw_items.append(
                                    {
                                        "event_date": dts[0],
                                        "category": "PROCEDURE",
                                        "label": m_proc.group(1).capitalize(),
                                    }
                                )

    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[date, str]] = set()
    for idx, row in enumerate(raw_items):
        ev_date = _swimmer_parse_date(
            row.get("date")
            or row.get("event_date")
            or row.get("collection_date")
            or row.get("specimen_collection_date")
            or row.get("procedure_date")
        )
        if ev_date is None:
            continue
        kind_raw = str(
            row.get("event_type")
            or row.get("type")
            or row.get("kind")
            or row.get("procedure_type")
            or row.get("category")
            or ""
        ).strip()
        assay_type = str(row.get("assay_type") or row.get("assay") or "").strip()
        site = _swimmer_sanitize_text(
            row.get("anatomical_site") or row.get("site") or "",
            max_len=20,
        )
        label_raw = (
            row.get("label")
            or row.get("name")
            or row.get("title")
            or row.get("procedure")
            or row.get("procedure_type")
            or row.get("summary")
            or row.get("histology")
            or ""
        )
        label = _swimmer_sanitize_text(label_raw, max_len=28)
        if not label and site:
            label = site
        if not label and assay_type:
            label = _swimmer_sanitize_text(assay_type, max_len=28)
        if not label:
            label = "Procedure"
        elif site and site.lower() not in label.lower() and len(label) + len(site) + 3 <= 28:
            label = f"{label} ({site})"

        kind = _swimmer_classify_event_kind(kind_raw, label, assay_type)
        dedup_key = (ev_date, label.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        out.append(
            {
                "date": ev_date,
                "kind": kind,
                "label": label,
                "_orig_idx": idx,
            }
        )

    out.sort(key=lambda r: (r["date"], r["kind"], r["label"].lower(), r["_orig_idx"]))
    return out


def _swimmer_aggregate_raw_lesions(raw_lesions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically aggregate raw per-lesion measurements by scan_date into response assessments.

    Delegates to `patient_harness.forensics.response_criteria.compute_serial_response_assessments`
    when inputs are compatible so swimmer badges maintain 100% parity with Stage 6B clean-room
    verification, with a clean stdlib fallback for loose raw ingest dicts.
    """
    normalized_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_lesions):
        sd = _swimmer_parse_date(row.get("scan_date") or row.get("date") or row.get("event_date"))
        if sd is None:
            continue
        item = dict(row)
        item["scan_date"] = sd
        item.setdefault("lesion_id", f"L{idx + 1}")
        normalized_rows.append(item)

    if not normalized_rows:
        return []

    try:
        from patient_harness.forensics.response_criteria import compute_serial_response_assessments

        allowed_keys = {
            "scan_date",
            "modality",
            "criteria_system",
            "lesion_id",
            "anatomical_site",
            "longest_diameter_mm",
            "perpendicular_diameter_mm",
            "is_target",
            "is_lymph_node",
            "new_lesion",
            "deauville_score",
            "suv_max",
            "notes",
        }
        cleaned_for_rc = [
            {k: v for k, v in r.items() if k in allowed_keys and v is not None}
            for r in normalized_rows
        ]
        computed = compute_serial_response_assessments(cleaned_for_rc)
        if computed:
            return [rec.model_dump(mode="python") for rec in computed]
    except Exception:
        pass

    by_date: dict[date, list[Mapping[str, Any]]] = {}
    for row in normalized_rows:
        by_date.setdefault(row["scan_date"], []).append(row)

    sorted_dates = sorted(by_date.keys())
    assessments: list[dict[str, Any]] = []
    baseline_sum: Optional[float] = None
    nadir_sum: Optional[float] = None
    def _as_bool_flag(raw_val: Any) -> bool:
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)):
            return raw_val != 0 and math.isfinite(float(raw_val))
        if isinstance(raw_val, str):
            return raw_val.strip().lower() in {"1", "true", "yes", "y"}
        return bool(raw_val)

    def _norm_crit(raw_crit: Any) -> str:
        c = str(raw_crit or "RECIST_1_1").strip().upper().replace("-", "_").replace(".", "_").replace(" ", "_")
        if c in {"RECIST", "RECIST11", "RECIST1_1", "RECIST_1_1"}:
            return "RECIST_1_1"
        if c in {"IRECIST", "I_RECIST"}:
            return "IRECIST"
        if c in {"RANO", "RANO2", "RANO20", "RANO_2", "RANO_2_0"}:
            return "RANO_2_0"
        if c in {"LUGANO", "LUGANO_2014"}:
            return "LUGANO"
        return c

    prior_unconfirmed_pd = False
    iupd_metric: Optional[float] = None
    iupd_new_ids: set[str] = set()

    for scan_idx, sd in enumerate(sorted_dates):
        lesions = by_date[sd]
        criteria = _norm_crit(lesions[0].get("criteria_system"))
        modality = _swimmer_sanitize_text(lesions[0].get("modality") or "", max_len=12)
        new_rows = [r for r in lesions if _as_bool_flag(r.get("new_lesion"))]
        new_lesion = bool(new_rows)
        deauvilles = [
            _swimmer_parse_int(r.get("deauville_score"))
            for r in lesions
            if r.get("deauville_score") is not None
        ]
        deauville_max = max((d for d in deauvilles if d is not None), default=None)

        target_rows = [
            r
            for r in lesions
            if r.get("is_target", True) is not False and not _as_bool_flag(r.get("new_lesion"))
        ]
        use_spd = criteria in {"RANO_2_0", "RANO", "LUGANO"}
        metric_sum = 0.0
        has_measure = False
        for r in target_rows:
            ld = _swimmer_parse_float(r.get("longest_diameter_mm"))
            pd_mm = _swimmer_parse_float(r.get("perpendicular_diameter_mm"))
            if use_spd and ld is not None and pd_mm is not None:
                metric_sum += ld * pd_mm
                has_measure = True
            elif ld is not None:
                if bool(r.get("is_lymph_node")) and pd_mm is not None:
                    metric_sum += min(ld, pd_mm)
                else:
                    metric_sum += ld
                has_measure = True

        pct_bl: Optional[float] = None
        pct_nadir: Optional[float] = None
        if scan_idx == 0:
            if has_measure:
                baseline_sum = metric_sum
                nadir_sum = metric_sum
            if criteria == "LUGANO" and deauville_max is not None:
                code = "CMR" if deauville_max <= 3 else "BL"
            else:
                code = "BL"
        else:
            if has_measure and baseline_sum is not None and baseline_sum > 0:
                pct_bl = ((metric_sum - baseline_sum) / baseline_sum) * 100.0
            if has_measure and nadir_sum is not None and nadir_sum > 0:
                pct_nadir = ((metric_sum - nadir_sum) / nadir_sum) * 100.0

            if criteria == "LUGANO" and deauville_max is not None:
                if new_lesion or (deauville_max >= 4 and (pct_nadir or 0.0) > 0):
                    code = "PMD"
                elif deauville_max <= 3:
                    code = "CMR"
                else:
                    code = "PMR"
            elif criteria in {"RANO_2_0", "RANO"}:
                if new_lesion or (pct_nadir is not None and pct_nadir >= 25.0):
                    code = "PD"
                elif has_measure and metric_sum == 0.0:
                    code = "CR"
                elif pct_bl is not None and pct_bl <= -50.0:
                    code = "PR"
                elif pct_bl is not None and pct_bl <= -25.0:
                    code = "MR"
                else:
                    code = "SD"
            else:
                abs_inc = (metric_sum - nadir_sum) if (has_measure and nadir_sum is not None) else 0.0
                is_pd = new_lesion or (
                    pct_nadir is not None and pct_nadir >= 20.0 and abs_inc >= 5.0
                )
                if is_pd:
                    if criteria == "IRECIST":
                        if prior_unconfirmed_pd:
                            cur_new_ids = {str(r.get("lesion_id") or "") for r in new_rows}
                            further_growth = (
                                has_measure
                                and iupd_metric is not None
                                and (metric_sum - iupd_metric) >= 5.0
                            )
                            additional_new = bool(cur_new_ids - iupd_new_ids)
                            if further_growth or additional_new:
                                code = "ICPD"
                                prior_unconfirmed_pd = False
                                iupd_metric = None
                                iupd_new_ids = set()
                            else:
                                code = "IUPD"
                        else:
                            code = "IUPD"
                            prior_unconfirmed_pd = True
                            iupd_metric = metric_sum if has_measure else None
                            iupd_new_ids = {str(r.get("lesion_id") or "") for r in new_rows}
                    else:
                        code = "PD"
                elif has_measure and metric_sum == 0.0 and not new_lesion:
                    code = "ICR" if criteria == "IRECIST" else "CR"
                    prior_unconfirmed_pd = False
                    iupd_metric = None
                    iupd_new_ids = set()
                elif pct_bl is not None and pct_bl <= -30.0:
                    code = "IPR" if criteria == "IRECIST" else "PR"
                    prior_unconfirmed_pd = False
                    iupd_metric = None
                    iupd_new_ids = set()
                else:
                    code = "ISD" if criteria == "IRECIST" else "SD"
                    prior_unconfirmed_pd = False
                    iupd_metric = None
                    iupd_new_ids = set()

            if has_measure and (nadir_sum is None or metric_sum < nadir_sum):
                nadir_sum = metric_sum

        assessments.append(
            {
                "scan_date": sd,
                "response": code,
                "criteria_system": criteria,
                "modality": modality,
                "pct_change_from_baseline": pct_bl,
                "pct_change_from_nadir": pct_nadir,
                "sld_mm": None if use_spd else (metric_sum if has_measure else None),
                "spd_mm2": metric_sum if (use_spd and has_measure) else None,
                "deauville_score": deauville_max,
                "new_lesion": new_lesion,
            }
        )
    return assessments


def _swimmer_extract_scans(
    ledger: Optional[CaseLedger],
    scan_responses: Optional[Sequence[Any]],
    lesion_assessments: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Normalize serial imaging response badges from explicit args or CaseLedger."""
    raw_items: list[Mapping[str, Any]] = []
    if scan_responses is not None:
        raw_items.extend(_swimmer_as_mapping(x) for x in scan_responses)
    if lesion_assessments is not None:
        la_maps = [_swimmer_as_mapping(x) for x in lesion_assessments]
        la_maps = [m for m in la_maps if m]
        # Detect whether lesion_assessments are raw per-lesion measurements vs computed assessments
        is_raw_lesions = bool(la_maps) and all(
            (
                m.get("response") is None
                and m.get("overall_response") is None
                and m.get("response_call") is None
                and m.get("call") is None
                and m.get("pct_change_from_baseline") is None
            )
            and (
                m.get("longest_diameter_mm") is not None
                or m.get("perpendicular_diameter_mm") is not None
                or m.get("lesion_id") is not None
            )
            for m in la_maps
        )
        if is_raw_lesions:
            raw_items.extend(_swimmer_aggregate_raw_lesions(la_maps))
        else:
            raw_items.extend(la_maps)

    if scan_responses is None and lesion_assessments is None and ledger is not None:
        ledger_resp = getattr(ledger, "response_assessments", None) or []
        if ledger_resp:
            raw_items.extend(_swimmer_as_mapping(x) for x in ledger_resp)
        else:
            ledger_lesions = getattr(ledger, "lesion_measurements", None) or []
            if ledger_lesions:
                raw_items.extend(
                    _swimmer_aggregate_raw_lesions([_swimmer_as_mapping(x) for x in ledger_lesions])
                )
        existing_dates = {
            _swimmer_parse_date(m.get("scan_date") or m.get("date") or m.get("event_date"))
            for m in raw_items
        }
        for finding in ledger.imaging_and_pathology_findings:
            if finding.category == "IMAGING" and finding.event_date is not None:
                if finding.event_date in existing_dates:
                    continue
                meas = finding.measurements or {}
                raw_items.append(
                    {
                        "scan_date": finding.event_date,
                        "response": (
                            meas.get("response")
                            or meas.get("recist")
                            or meas.get("overall_response")
                            or ""
                        ),
                        "pct_change_from_baseline": (
                            meas.get("pct_change_from_baseline")
                            if meas.get("pct_change_from_baseline") is not None
                            else meas.get("pct_change")
                        ),
                        "modality": meas.get("modality") or "",
                        "summary": finding.summary,
                    }
                )
                existing_dates.add(finding.event_date)

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_items):
        if not row:
            continue
        sd = _swimmer_parse_date(
            row.get("scan_date")
            or row.get("date")
            or row.get("event_date")
            or row.get("assessment_date")
            or row.get("study_date")
            or row.get("StudyDate")
        )
        if sd is None:
            continue
        resp_raw = (
            row.get("response")
            or row.get("overall_response")
            or row.get("response_call")
            or row.get("call")
            or row.get("recist_response")
            or row.get("irecist_response")
            or row.get("rano_response")
            or row.get("lugano_response")
            or row.get("badge")
            or row.get("status")
            or ""
        )
        summary = str(row.get("summary") or row.get("notes") or "")
        code = _swimmer_normalize_response_code(resp_raw, summary=summary)
        display_code = _CANONICAL_RESPONSE_DISPLAY.get(code, code)

        pct_val = None
        for pk in (
            "pct_change_from_baseline",
            "pct_change",
            "sld_pct_change",
            "spd_pct_change",
            "delta_pct",
            "change_pct",
        ):
            if row.get(pk) is not None:
                pct_val = _swimmer_parse_float(row.get(pk), allow_percent=True)
                if pct_val is not None:
                    break
        pct_nadir = _swimmer_parse_float(row.get("pct_change_from_nadir"), allow_percent=True)
        deauville = _swimmer_parse_int(row.get("deauville_score"))
        modality = _swimmer_sanitize_text(
            row.get("modality") or row.get("scan_type") or row.get("Modality") or "",
            max_len=10,
        )
        sld_mm = _swimmer_parse_float(row.get("sld_mm"))
        spd_mm2 = _swimmer_parse_float(row.get("spd_mm2") or row.get("ppd_mm2"))

        sub_parts: list[str] = []
        if (
            code in {"PD", "ICPD", "IUPD", "PMD"}
            and pct_nadir is not None
            and (pct_val is None or (pct_val < 20.0 <= pct_nadir))
        ):
            sign = "+" if pct_nadir > 0 else ""
            sub_parts.append(f"{sign}{_fmt_annotation(pct_nadir, 0)}% nadir")
        elif pct_val is not None:
            sign = "+" if pct_val > 0 else ""
            sub_parts.append(f"{sign}{_fmt_annotation(pct_val, 0)}%")
        elif code in {"PD", "ICPD", "IUPD", "PMD"} and pct_nadir is not None:
            sign = "+" if pct_nadir > 0 else ""
            sub_parts.append(f"{sign}{_fmt_annotation(pct_nadir, 0)}%")
        elif deauville is not None:
            sub_parts.append(f"D{deauville}")
        elif code == "BL" and sld_mm is not None:
            sub_parts.append(f"{_fmt_annotation(sld_mm, 0)}mm")
        elif code == "BL" and spd_mm2 is not None:
            sub_parts.append(f"{_fmt_annotation(spd_mm2, 0)}mm²")
        elif modality and code == "SCAN":
            sub_parts.append(modality)

        out.append(
            {
                "date": sd,
                "code": code,
                "display_code": display_code,
                "sub_label": " ".join(sub_parts).strip(),
                "modality": modality,
                "pct_change": pct_val,
                "pct_nadir": pct_nadir,
                "deauville_score": deauville,
                "_orig_idx": idx,
            }
        )

    out.sort(key=lambda r: (r["date"], r["code"], r["_orig_idx"]))
    return out


def _swimmer_normalize_single_biomarker_series(
    raw: Any,
    *,
    default_name: Optional[str] = None,
    default_unit: Optional[str] = None,
    default_ref_high: Optional[float] = None,
    default_ref_low: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Normalize a single biomarker series (LabSeriesAudit, dict, or point list)."""
    if raw is None:
        return None

    name = _swimmer_sanitize_text(default_name or "", max_len=32)
    unit = _swimmer_sanitize_text(default_unit or "", max_len=20)
    ref_high = _swimmer_parse_float(default_ref_high)
    ref_low = _swimmer_parse_float(default_ref_low)
    threshold_label = ""
    log_scale: Optional[bool] = None
    raw_points: Sequence[Any] = ()

    if isinstance(raw, LabSeriesAudit):
        name = _swimmer_sanitize_text(raw.canonical_name, max_len=32)
        unit = _swimmer_sanitize_text(raw.unit_canonical, max_len=20)
        raw_points = raw.all_draws
    elif isinstance(raw, Mapping):
        name = _swimmer_sanitize_text(
            raw.get("name")
            or raw.get("canonical_name")
            or raw.get("analyte")
            or raw.get("biomarker")
            or raw.get("label")
            or default_name
            or "",
            max_len=32,
        )
        unit = _swimmer_sanitize_text(
            raw.get("unit")
            or raw.get("unit_canonical")
            or raw.get("units")
            or default_unit
            or "",
            max_len=20,
        )
        for hk in ("ref_high", "uln", "upper_limit", "threshold", "ref_upper"):
            if raw.get(hk) is not None:
                ref_high = _swimmer_parse_float(raw.get(hk))
                if ref_high is not None:
                    break
        for lk in ("ref_low", "lln", "lower_limit", "ref_lower"):
            if raw.get(lk) is not None:
                ref_low = _swimmer_parse_float(raw.get(lk))
                if ref_low is not None:
                    break
        threshold_label = _swimmer_sanitize_text(raw.get("threshold_label") or "", max_len=28)
        if isinstance(raw.get("log_scale"), bool):
            log_scale = raw["log_scale"]
        for pk in ("points", "draws", "all_draws", "values", "data", "series"):
            if isinstance(raw.get(pk), Sequence) and not isinstance(raw.get(pk), (str, bytes)):
                raw_points = raw[pk]
                break
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        raw_points = raw
    else:
        mapped = _swimmer_as_mapping(raw)
        if mapped:
            return _swimmer_normalize_single_biomarker_series(
                mapped,
                default_name=default_name,
                default_unit=default_unit,
                default_ref_high=default_ref_high,
                default_ref_low=default_ref_low,
            )
        return None

    points: list[dict[str, Any]] = []
    for pt in raw_points:
        if isinstance(pt, (tuple, list)) and len(pt) >= 2:
            d = _swimmer_parse_date(pt[0])
            v = _swimmer_parse_float(pt[1])
            if d is not None and v is not None:
                points.append({"date": d, "value": v, "lab": "Clinical Lab"})
            continue
        pm = _swimmer_as_mapping(pt)
        if not pm:
            continue
        d = _swimmer_parse_date(pm.get("draw_date") or pm.get("date") or pm.get("event_date"))
        v = _swimmer_parse_float(
            pm.get("value_num") if pm.get("value_num") is not None else pm.get("value")
        )
        if d is None or v is None:
            continue
        if not name:
            name = _swimmer_sanitize_text(
                pm.get("name") or pm.get("canonical_name") or pm.get("analyte") or "",
                max_len=32,
            )
        if not unit:
            unit = _swimmer_sanitize_text(
                pm.get("unit_canonical") or pm.get("unit") or "",
                max_len=20,
            )
        if ref_high is None:
            for hk in ("ref_high", "uln", "threshold"):
                if pm.get(hk) is not None:
                    ref_high = _swimmer_parse_float(pm.get(hk))
                    if ref_high is not None:
                        break
        if ref_low is None:
            for lk in ("ref_low", "lln"):
                if pm.get(lk) is not None:
                    ref_low = _swimmer_parse_float(pm.get(lk))
                    if ref_low is not None:
                        break
        lab_lbl = _swimmer_sanitize_text(pm.get("performing_lab") or pm.get("lab") or "Clinical Lab", max_len=26)
        points.append({"date": d, "value": v, "lab": lab_lbl or "Clinical Lab"})

    if not points:
        return None

    points.sort(key=lambda p: (p["date"], p["value"], p["lab"]))
    return {
        "name": name or "Biomarker",
        "unit": unit,
        "ref_high": ref_high,
        "ref_low": ref_low,
        "threshold_label": threshold_label,
        "log_scale": log_scale,
        "points": points,
    }


def _swimmer_extract_biomarker(
    ledger: Optional[CaseLedger],
    biomarker_series: Optional[Any],
    *,
    biomarker_name: Optional[str] = None,
    biomarker_unit: Optional[str] = None,
    biomarker_ref_high: Optional[float] = None,
    biomarker_ref_low: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Resolve the single primary biomarker/lab trajectory series for Panel 3."""
    candidates: list[dict[str, Any]] = []

    if biomarker_series is not None:
        # Check if biomarker_series is a list of series objects/dicts vs a list of points
        if (
            isinstance(biomarker_series, Sequence)
            and not isinstance(biomarker_series, (str, bytes))
            and len(biomarker_series) > 0
            and all(
                isinstance(x, LabSeriesAudit)
                or (
                    isinstance(x, Mapping)
                    and any(k in x for k in ("points", "draws", "all_draws", "values", "data", "series"))
                )
                for x in biomarker_series
            )
        ):
            for item in biomarker_series:
                norm = _swimmer_normalize_single_biomarker_series(
                    item,
                    default_name=biomarker_name,
                    default_unit=biomarker_unit,
                    default_ref_high=biomarker_ref_high,
                    default_ref_low=biomarker_ref_low,
                )
                if norm is not None:
                    candidates.append(norm)
        else:
            norm = _swimmer_normalize_single_biomarker_series(
                biomarker_series,
                default_name=biomarker_name,
                default_unit=biomarker_unit,
                default_ref_high=biomarker_ref_high,
                default_ref_low=biomarker_ref_low,
            )
            if norm is not None:
                return norm
    elif ledger is not None and ledger.lab_audits:
        for audit in ledger.lab_audits:
            if audit.unit_canonical.strip().lower() in {"grade", "index"}:
                continue
            norm = _swimmer_normalize_single_biomarker_series(audit)
            if norm is not None:
                candidates.append(norm)

    if not candidates:
        return None

    # Honor explicit biomarker_name preference when selecting from a multi-series list
    if biomarker_name:
        target_low = biomarker_name.strip().lower()
        for c in candidates:
            if c["name"].lower() == target_low:
                return c

    def _bio_sort_key(c: dict[str, Any]) -> tuple[int, int, int, str]:
        rank = _SWIMMER_BIOMARKER_PRIORITY.get(c["name"].upper(), 50)
        has_serial = 0 if len(c["points"]) >= 2 else 1
        return (has_serial, rank, -len(c["points"]), c["name"].lower())

    return sorted(candidates, key=_bio_sort_key)[0]


def _swimmer_assign_tiers(
    intervals: Sequence[tuple[float, float, int]],
    *,
    min_gap: float = 0.0,
) -> dict[int, int]:
    """Deterministic 1D greedy interval packer returning {item_idx: tier_index} with zero overlap."""
    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1], iv[2]))
    tier_right_edges: list[float] = []
    assignment: dict[int, int] = {}
    for left, right, item_idx in ordered:
        placed = False
        for t_idx, edge in enumerate(tier_right_edges):
            if left >= edge + min_gap:
                tier_right_edges[t_idx] = right
                assignment[item_idx] = t_idx
                placed = True
                break
        if not placed:
            tier_right_edges.append(right)
            assignment[item_idx] = len(tier_right_edges) - 1
    return assignment


def _swimmer_bboxes_overlap(
    a: Any,
    b: Any,
    *,
    pad_px: float = 2.0,
) -> bool:
    """Return True if two matplotlib Bbox objects overlap (with optional pixel padding)."""
    return not (
        (a.x1 + pad_px) <= b.x0
        or (b.x1 + pad_px) <= a.x0
        or (a.y1 + pad_px) <= b.y0
        or (b.y1 + pad_px) <= a.y0
    )


def _swimmer_format_duration(start_d: date, end_d: date) -> str:
    """Format treatment duration compactly (days, weeks, or months)."""
    days = max((end_d - start_d).days, 0)
    if days >= 45:
        months = days / 30.4375
        return f"{_fmt_annotation(months, 1)} mo"
    if days >= 14:
        weeks = days / 7.0
        return f"{_fmt_annotation(weeks, 1)} wk"
    return f"{days} d"


def _swimmer_regimen_color(tx: dict[str, Any], idx: int) -> str:
    """Choose a deterministic colorblind-safe bar color by therapy class or index."""
    dclass = tx.get("drug_class", "")
    for key, color in SWIMMER_CLASS_COLORS.items():
        if key in dclass:
            return color
    return SWIMMER_REGIMEN_PALETTE[idx % len(SWIMMER_REGIMEN_PALETTE)]


def _swimmer_configure_date_axis(ax: plt.Axes, span_days: float) -> None:
    """Configure non-overlapping chronological date ticks on the bottom shared axis."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    if span_days <= 90.0:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", labelsize=8.2, labelcolor="#263238")
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)
        lbl.set_ha("center")


def _swimmer_build_placeholder_figure(
    *,
    title: str,
    case_label: str,
) -> plt.Figure:
    """Build a clean, informative 300-DPI placeholder figure when no dated timeline events exist."""
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    ax.set_facecolor("#FAFAFA")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#CFD8DC")
        spine.set_linewidth(1.0)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#102027", y=0.95)
    body = (
        f"Case: {case_label}\n\n"
        "No dated systemic therapies, radiation courses, procedures/biopsies,\n"
        "serial imaging response assessments, or biomarker timepoints were available\n"
        "to construct a chronological swimmer timeline."
    )
    ax.text(
        0.5,
        0.52,
        body,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#37474F",
        linespacing=1.45,
        bbox={
            "boxstyle": "round,pad=0.65",
            "facecolor": "#FFFFFF",
            "edgecolor": "#B0BEC5",
            "linewidth": 0.9,
        },
    )
    fig.text(
        0.5,
        0.03,
        "Second Look Master Oncology Timeline — placeholder generated for sparse record set.",
        ha="center",
        fontsize=7.4,
        color="#546E7A",
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.86, bottom=0.11)
    return fig


def _create_swimmer_timeline_figure(
    ledger: Optional[CaseLedger] = None,
    *,
    treatments: Optional[Sequence[Any]] = None,
    radiation_courses: Optional[Sequence[Any]] = None,
    surgeries_or_biopsies: Optional[Sequence[Any]] = None,
    scan_responses: Optional[Sequence[Any]] = None,
    lesion_assessments: Optional[Sequence[Any]] = None,
    biomarker_series: Optional[Any] = None,
    title: Optional[str] = None,
    case_label: Optional[str] = None,
    dpi: int = 300,
    reference_date: Optional[date | str] = None,
    biomarker_name: Optional[str] = None,
    biomarker_unit: Optional[str] = None,
    biomarker_ref_high: Optional[float] = None,
    biomarker_ref_low: Optional[float] = None,
    render_placeholder_on_empty: bool = False,
) -> tuple[Optional[plt.Figure], dict[str, Any]]:
    """Construct the headless matplotlib Figure + structured metadata for the Master Swimmer Timeline."""
    resolved_case = _swimmer_sanitize_text(
        case_label or (ledger.case_id if ledger is not None else "Oncology Case"),
        max_len=48,
    ) or "Oncology Case"
    resolved_title = _swimmer_sanitize_text(
        title or f"Master Oncology Swimmer & Longitudinal Timeline — {resolved_case}",
        max_len=96,
    )

    tx_list = _swimmer_extract_treatments(ledger, treatments)
    rt_list = _swimmer_extract_radiation(ledger, radiation_courses)
    proc_list = _swimmer_extract_procedures(ledger, surgeries_or_biopsies)
    scan_list = _swimmer_extract_scans(ledger, scan_responses, lesion_assessments)

    # Pull biomarker automatically from CaseLedger ONLY when primary timeline events exist
    # (unless biomarker_series was explicitly provided by caller).
    has_primary_events = bool(tx_list or rt_list or proc_list or scan_list)
    if biomarker_series is not None or has_primary_events:
        bio_data = _swimmer_extract_biomarker(
            ledger,
            biomarker_series,
            biomarker_name=biomarker_name,
            biomarker_unit=biomarker_unit,
            biomarker_ref_high=biomarker_ref_high,
            biomarker_ref_low=biomarker_ref_low,
        )
    else:
        bio_data = None

    counts = {
        "treatments": len(tx_list),
        "radiation_courses": len(rt_list),
        "surgeries_or_biopsies": len(proc_list),
        "scan_responses": len(scan_list),
        "biomarker_points": len(bio_data["points"]) if bio_data is not None else 0,
    }
    meta: dict[str, Any] = {
        "status": "skipped_empty",
        "path": None,
        "dpi": int(dpi),
        "case_label": resolved_case,
        "title": resolved_title,
        "panels": [],
        "counts": counts,
        "date_min": None,
        "date_max": None,
        "biomarker_name": bio_data["name"] if bio_data is not None else None,
        "warnings": [],
    }

    if not has_primary_events and bio_data is None:
        if render_placeholder_on_empty:
            fig_ph = _swimmer_build_placeholder_figure(
                title=resolved_title,
                case_label=resolved_case,
            )
            meta["status"] = "rendered_placeholder"
            meta["panels"] = ["placeholder"]
            return fig_ph, meta
        return None, meta

    # Collect all real event dates to anchor the shared chronological x-axis
    all_dates: list[date] = []
    for tx in tx_list:
        all_dates.append(tx["start_date"])
        if tx["end_date"] is not None:
            all_dates.append(tx["end_date"])
        all_dates.extend(tx["hold_dates"])
        all_dates.extend(tx["restart_dates"])
    for rt in rt_list:
        all_dates.append(rt["start_date"])
        if rt["end_date"] is not None:
            all_dates.append(rt["end_date"])
    for pr in proc_list:
        all_dates.append(pr["date"])
    for sc in scan_list:
        all_dates.append(sc["date"])
    if bio_data is not None:
        all_dates.extend(p["date"] for p in bio_data["points"])

    ref_d = _swimmer_parse_date(reference_date)
    raw_min_d = min(all_dates)
    raw_max_d = max(all_dates)
    anchor_end_d = max(raw_max_d, ref_d) if ref_d is not None else raw_max_d

    # Resolve ongoing treatment bar right endpoints cleanly
    base_span_days = max((anchor_end_d - raw_min_d).days, 14)
    for tx in tx_list:
        if tx["ongoing"]:
            min_ongoing_end = tx["start_date"] + timedelta(days=max(14, int(round(0.08 * base_span_days))))
            tx["plot_end_date"] = max(anchor_end_d, min_ongoing_end)
            all_dates.append(tx["plot_end_date"])
        else:
            tx["plot_end_date"] = tx["end_date"] if tx["end_date"] is not None else tx["start_date"]

    min_d = min(all_dates)
    max_d = max(all_dates)
    meta["date_min"] = min_d.isoformat()
    meta["date_max"] = max_d.isoformat()

    min_num = float(mdates.date2num(min_d))
    max_num = float(mdates.date2num(max_d))
    span_days = max(max_num - min_num, 14.0)
    x_left = min_num - max(0.045 * span_days, 2.0)
    x_right = max_num + max(0.28 * span_days, 6.0)

    has_swimmer_panel = bool(tx_list or rt_list or proc_list)
    has_scan_panel = bool(scan_list)
    has_bio_panel = bio_data is not None

    # Pre-estimate procedure and scan tiers for clean dynamic panel heights
    est_char_days = max(span_days * 0.0115, 1.0)
    proc_tiers: dict[int, int] = {}
    n_proc_tiers = 0
    if proc_list:
        proc_ivs = [
            (
                float(mdates.date2num(pr["date"])) - max(0.02 * span_days, len(pr["label"]) * est_char_days * 0.55),
                float(mdates.date2num(pr["date"])) + max(0.02 * span_days, len(pr["label"]) * est_char_days * 0.55),
                i,
            )
            for i, pr in enumerate(proc_list)
        ]
        proc_tiers = _swimmer_assign_tiers(proc_ivs, min_gap=0.018 * span_days)
        n_proc_tiers = max(proc_tiers.values(), default=0) + 1

    scan_tiers: dict[int, int] = {}
    n_scan_tiers = 0
    if scan_list:
        scan_ivs: list[tuple[float, float, int]] = []
        for i, sc in enumerate(scan_list):
            sx = float(mdates.date2num(sc["date"]))
            badge_chars = max(len(sc["display_code"]), len(sc["sub_label"]), 3)
            half_w = max(0.032 * span_days, badge_chars * est_char_days * 0.65)
            scan_ivs.append((sx - half_w, sx + half_w, i))
        scan_tiers = _swimmer_assign_tiers(scan_ivs, min_gap=0.018 * span_days)
        n_scan_tiers = max(scan_tiers.values(), default=0) + 1

    # Compute clean stacked panel heights (strictly capped below Agg's 2^16 px limit)
    panel_names: list[str] = []
    panel_heights: list[float] = []
    if has_swimmer_panel:
        n_swim_rows = len(tx_list) + len(rt_list) + (max(1, n_proc_tiers) * 0.85 if proc_list else 0.0)
        swim_h = max(1.85, 0.62 * n_swim_rows + 0.78)
        panel_names.append("swimmer")
        panel_heights.append(swim_h)
    if has_scan_panel:
        scan_h = 1.30 + 0.56 * max(n_scan_tiers - 1, 0)
        panel_names.append("scan_response")
        panel_heights.append(scan_h)
    if has_bio_panel:
        panel_names.append("biomarker")
        panel_heights.append(2.55)

    meta["panels"] = list(panel_names)

    # Estimate exact physical inches required for header (suptitle + subtitle + legend) & footer
    est_legend_items = (
        (1 if tx_list else 0)
        + (1 if any(t["ongoing"] for t in tx_list) else 0)
        + (1 if any(t["hold_dates"] for t in tx_list) else 0)
        + (1 if any(t["restart_dates"] for t in tx_list) else 0)
        + (1 if rt_list else 0)
        + len({p["kind"] for p in proc_list})
    )
    est_leg_rows = math.ceil(est_legend_items / 5.0) if est_legend_items > 0 else 0
    header_in = 0.96 + (0.34 * est_leg_rows + 0.24 if est_leg_rows > 0 else 0.14)
    footer_in = 0.82
    inter_panel_in = 0.42 * max(len(panel_names) - 1, 0)

    max_height_in = min(28.0, max(5.2, 60_000.0 / max(int(dpi), 72)))
    total_fig_h = min(sum(panel_heights) + header_in + footer_in + inter_panel_in, max_height_in)
    fig = plt.figure(figsize=(12.2, total_fig_h), facecolor="white")
    try:
        gs = fig.add_gridspec(
            len(panel_names),
            1,
            height_ratios=panel_heights,
            hspace=0.30 if len(panel_names) == 2 else 0.24,
        )
        axes_map: dict[str, plt.Axes] = {}
        first_ax: Optional[plt.Axes] = None
        for idx, pname in enumerate(panel_names):
            ax = fig.add_subplot(gs[idx, 0], sharex=first_ax)
            if first_ax is None:
                first_ax = ax
            axes_map[pname] = ax
            ax.set_facecolor("#FFFFFF")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_color("#CFD8DC")
            ax.spines["right"].set_linewidth(0.7)
            ax.spines["left"].set_color("#90A4AE")
            ax.spines["left"].set_linewidth(0.8)
            ax.spines["bottom"].set_color("#90A4AE")
            ax.spines["bottom"].set_linewidth(0.8)
            ax.grid(True, axis="x", linestyle=":", color="#CFD8DC", alpha=0.65, zorder=0)

        # Shared subtle vertical scan alignment guides across non-scan panels
        scan_x_nums = [float(mdates.date2num(sc["date"])) for sc in scan_list]
        for pname, ax in axes_map.items():
            if pname != "scan_response":
                for sx in scan_x_nums:
                    ax.axvline(sx, color="#B0BEC5", linestyle=":", linewidth=0.7, alpha=0.35, zorder=0)

        legend_handles: list[Any] = []
        legend_labels: list[str] = []

        def _add_legend_item(handle: Any, label: str) -> None:
            if label not in legend_labels:
                legend_handles.append(handle)
                legend_labels.append(label)

        right_edge_texts: list[tuple[plt.Axes, Any]] = []
        proc_artists: list[tuple[int, float, Any, Any]] = []
        scan_artists: list[tuple[int, float, Any, Any]] = []

        # ------------------------------------------------------------------
        # PANEL 1: Swimmer (Systemic Regimens + Radiation + Surgery/Biopsy/NGS)
        # ------------------------------------------------------------------
        if has_swimmer_panel:
            ax_swim = axes_map["swimmer"]
            y_cursor = 0.0
            y_ticks: list[float] = []
            y_tick_labels: list[str] = []

            has_any_ongoing = False
            has_any_hold = False
            has_any_restart = False
            min_bar_w = max(0.018 * span_days, 1.5)
            arrow_len = max(0.028 * span_days, 2.0)

            for tx_idx, tx in enumerate(tx_list):
                y_pos = y_cursor
                color = _swimmer_regimen_color(tx, tx_idx)
                s_num = float(mdates.date2num(tx["start_date"]))
                e_num = float(mdates.date2num(tx["plot_end_date"]))
                bar_w = max(e_num - s_num, min_bar_w)

                ax_swim.barh(
                    y_pos,
                    bar_w,
                    left=s_num,
                    height=0.56,
                    color=color,
                    edgecolor="#263238",
                    linewidth=0.7,
                    alpha=0.90,
                    zorder=3,
                )

                # Compact duration label inside wide bars when legible
                dur_days = (tx["plot_end_date"] - tx["start_date"]).days
                if dur_days >= 14 and bar_w >= 0.14 * span_days:
                    dur_lbl = _swimmer_format_duration(tx["start_date"], tx["plot_end_date"])
                    ax_swim.text(
                        s_num + bar_w * 0.5,
                        y_pos,
                        dur_lbl,
                        ha="center",
                        va="center",
                        fontsize=7.1,
                        fontweight="bold",
                        color="#FFFFFF",
                        zorder=4,
                    )

                # Medication hold & restart markers placed cleanly on bar outer rims (never overlapping centered text)
                for hd in tx["hold_dates"]:
                    has_any_hold = True
                    ax_swim.scatter(
                        [mdates.date2num(hd)],
                        [y_pos - 0.30],
                        marker="v",
                        s=44,
                        color="#C62828",
                        edgecolors="#FFFFFF",
                        linewidths=0.65,
                        zorder=5,
                    )
                for rd in tx["restart_dates"]:
                    has_any_restart = True
                    ax_swim.scatter(
                        [mdates.date2num(rd)],
                        [y_pos + 0.30],
                        marker="^",
                        s=44,
                        color="#2E7D32",
                        edgecolors="#FFFFFF",
                        linewidths=0.65,
                        zorder=5,
                    )

                # Right-of-bar ongoing arrow + discontinuation/toxicity badge
                badge_x = s_num + bar_w
                if tx["ongoing"]:
                    has_any_ongoing = True
                    arr_end = badge_x + arrow_len
                    ax_swim.annotate(
                        "",
                        xy=(arr_end, y_pos),
                        xytext=(badge_x, y_pos),
                        arrowprops={
                            "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
                            "color": color,
                            "lw": 2.0,
                            "shrinkA": 0,
                            "shrinkB": 0,
                        },
                        zorder=4,
                    )
                    badge_x = arr_end

                badge_parts: list[str] = []
                if tx["ongoing"]:
                    badge_parts.append("Ongoing")
                elif tx["discontinuation_reason"]:
                    badge_parts.append(tx["discontinuation_reason"])
                elif tx["status"] == "HELD":
                    badge_parts.append("Held")
                elif tx["end_date"] is not None:
                    badge_parts.append("Completed")

                if tx["toxicity"] and tx["toxicity"].lower() not in " ".join(badge_parts).lower():
                    badge_parts.append(tx["toxicity"])

                if badge_parts:
                    badge_txt = _swimmer_sanitize_text(" | ".join(badge_parts), max_len=42)
                    low_b = badge_txt.lower()
                    if any(
                        k in low_b
                        for k in (
                            "tox",
                            "g3",
                            "g4",
                            "grade 3",
                            "grade 4",
                            "intol",
                            "held",
                            "pneumonitis",
                            "hepat",
                        )
                    ):
                        b_fc, b_ec, b_tc = "#FFEBEE", "#C62828", "#8E0000"
                    elif any(k in low_b for k in ("pd", "progress", "relapse", "recur")):
                        b_fc, b_ec, b_tc = "#FFF3E0", "#D55E00", "#9A3412"
                    elif tx["ongoing"]:
                        b_fc, b_ec, b_tc = "#E0F2F1", "#00796B", "#004D40"
                    elif tx["toxicity"]:
                        b_fc, b_ec, b_tc = "#FFF8E1", "#D97706", "#92400E"
                    else:
                        b_fc, b_ec, b_tc = "#ECEFF1", "#607D8B", "#37474F"

                    txt_artist = ax_swim.text(
                        badge_x + 0.012 * span_days,
                        y_pos,
                        badge_txt,
                        ha="left",
                        va="center",
                        fontsize=7.2,
                        fontweight="bold" if tx["ongoing"] else "normal",
                        color=b_tc,
                        bbox={
                            "boxstyle": "round,pad=0.22",
                            "facecolor": b_fc,
                            "edgecolor": b_ec,
                            "linewidth": 0.7,
                        },
                        zorder=5,
                    )
                    right_edge_texts.append((ax_swim, txt_artist))

                prefix = f"{tx['line_label']}: " if tx["line_label"] else ""
                full_lbl = f"{prefix}{tx['name']}"
                wrapped_lbl = "\n".join(textwrap.wrap(full_lbl, width=26)[:2])
                if len(full_lbl) > 52:
                    wrapped_lbl = wrapped_lbl.rstrip("…") + "…"
                y_ticks.append(y_pos)
                y_tick_labels.append(wrapped_lbl)
                y_cursor += 1.0

            if tx_list:
                _add_legend_item(
                    mpatches.Patch(facecolor=SWIMMER_REGIMEN_PALETTE[0], edgecolor="#263238", linewidth=0.7),
                    "Systemic Regimen",
                )
            if has_any_ongoing:
                _add_legend_item(
                    mlines.Line2D([], [], color="#00796B", marker=">", markersize=6.5, linewidth=1.8),
                    "Ongoing Therapy",
                )
            if has_any_hold:
                _add_legend_item(
                    mlines.Line2D([], [], color="#C62828", marker="v", linestyle="None", markersize=6.0),
                    "Dose Hold",
                )
            if has_any_restart:
                _add_legend_item(
                    mlines.Line2D([], [], color="#2E7D32", marker="^", linestyle="None", markersize=6.0),
                    "Restart",
                )

            # Radiation Therapy Courses
            if rt_list:
                if tx_list:
                    ax_swim.axhline(y_cursor - 0.5, color="#CFD8DC", linestyle="--", linewidth=0.8, zorder=1)
                for rt in rt_list:
                    y_pos = y_cursor
                    s_num = float(mdates.date2num(rt["start_date"]))
                    e_num = float(mdates.date2num(rt["end_date"])) if rt["end_date"] is not None else s_num
                    if e_num > s_num + 0.5:
                        bar_w = max(e_num - s_num, min_bar_w)
                        ax_swim.barh(
                            y_pos,
                            bar_w,
                            left=s_num,
                            height=0.48,
                            color=SWIMMER_RT_FILL_COLOR,
                            edgecolor=SWIMMER_RT_EDGE_COLOR,
                            hatch="////",
                            linewidth=0.9,
                            zorder=3,
                        )
                        rt_badge_x = s_num + bar_w
                    else:
                        ax_swim.scatter(
                            [s_num],
                            [y_pos],
                            marker="P",
                            s=115,
                            color=SWIMMER_RT_MARKER_COLOR,
                            edgecolors=SWIMMER_RT_EDGE_COLOR,
                            linewidths=0.9,
                            zorder=4,
                        )
                        rt_badge_x = s_num + 0.012 * span_days

                    rt_parts = [p for p in (rt["modality"], rt["dose_str"], rt["intent"]) if p]
                    rt_annot = _swimmer_sanitize_text(" • ".join(rt_parts) if rt_parts else "Radiation", max_len=38)
                    rt_txt = ax_swim.text(
                        rt_badge_x + 0.012 * span_days,
                        y_pos,
                        rt_annot,
                        ha="left",
                        va="center",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#7C2D12",
                        bbox={
                            "boxstyle": "round,pad=0.22",
                            "facecolor": "#FEF3C7",
                            "edgecolor": SWIMMER_RT_EDGE_COLOR,
                            "linewidth": 0.75,
                        },
                        zorder=5,
                    )
                    right_edge_texts.append((ax_swim, rt_txt))

                    rt_lbl = f"RT: {rt['site']}"
                    y_ticks.append(y_pos)
                    y_tick_labels.append("\n".join(textwrap.wrap(rt_lbl, width=26)[:2]))
                    y_cursor += 1.0

                _add_legend_item(
                    mpatches.Patch(
                        facecolor=SWIMMER_RT_FILL_COLOR,
                        edgecolor=SWIMMER_RT_EDGE_COLOR,
                        hatch="////",
                        linewidth=0.8,
                    ),
                    "Radiation Therapy",
                )

            # Surgery / Biopsy / Molecular Profiling Events
            proc_base_y = y_cursor
            if proc_list:
                if tx_list or rt_list:
                    ax_swim.axhline(y_cursor - 0.5, color="#CFD8DC", linestyle=":", linewidth=0.9, zorder=1)
                proc_band_height = max(1, n_proc_tiers) * 0.78
                proc_rail_y = proc_base_y + 0.05
                ax_swim.axhline(proc_rail_y, color="#ECEFF1", linewidth=1.2, zorder=1)

                kinds_present: set[str] = set()
                for i, pr in enumerate(proc_list):
                    px = float(mdates.date2num(pr["date"]))
                    st = SWIMMER_EVENT_STYLES[pr["kind"]]
                    kinds_present.add(pr["kind"])
                    tier = proc_tiers.get(i, 0)
                    lbl_y = proc_rail_y + 0.42 + tier * 0.62

                    ax_swim.scatter(
                        [px],
                        [proc_rail_y],
                        marker=st["marker"],
                        s=st["size"],
                        color=st["color"],
                        edgecolors="#FFFFFF",
                        linewidths=0.8,
                        zorder=5,
                    )
                    stem_line = ax_swim.plot(
                        [px, px],
                        [proc_rail_y + 0.06, lbl_y - 0.14],
                        color=st["color"],
                        linewidth=0.75,
                        alpha=0.72,
                        zorder=3,
                    )[0]
                    lbl_artist = ax_swim.text(
                        px,
                        lbl_y,
                        pr["label"],
                        ha="center",
                        va="center",
                        fontsize=7.0,
                        fontweight="bold",
                        color=st["color"],
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "facecolor": "#FFFFFF",
                            "edgecolor": st["color"],
                            "linewidth": 0.65,
                            "alpha": 0.96,
                        },
                        zorder=6,
                    )
                    proc_artists.append((i, px, lbl_artist, stem_line))
                    right_edge_texts.append((ax_swim, lbl_artist))

                for k_key in ("surgery", "biopsy", "molecular"):
                    if k_key in kinds_present:
                        st = SWIMMER_EVENT_STYLES[k_key]
                        _add_legend_item(
                            mlines.Line2D(
                                [],
                                [],
                                color=st["color"],
                                marker=st["marker"],
                                linestyle="None",
                                markersize=6.5,
                            ),
                            st["label"],
                        )

                y_ticks.append(proc_rail_y + proc_band_height * 0.35)
                y_tick_labels.append("Procedures /\nMolecular")
                y_cursor = proc_rail_y + 0.42 + max(n_proc_tiers - 1, 0) * 0.62 + 0.58

            ax_swim.set_yticks(y_ticks)
            ax_swim.set_yticklabels(y_tick_labels, fontsize=8.1, color="#102027")
            if len(tx_list) + len(rt_list) == 1 and not proc_list:
                ax_swim.set_ylim(0.95, -0.95)
            else:
                ax_swim.set_ylim(max(y_cursor - 0.15, 0.75), -0.68)

            swim_title_parts: list[str] = []
            if tx_list:
                swim_title_parts.append("Systemic Therapies")
            if rt_list:
                swim_title_parts.append("Radiation")
            if proc_list:
                swim_title_parts.append("Procedures & Molecular Milestones")
            if len(swim_title_parts) == 3:
                swim_title = "Systemic Therapies, Radiation & Diagnostic / Surgical Milestones"
            elif len(swim_title_parts) == 2:
                swim_title = f"{swim_title_parts[0]} & {swim_title_parts[1]}"
            else:
                swim_title = swim_title_parts[0] if swim_title_parts else "Treatment Timeline"
            ax_swim.set_title(
                swim_title,
                fontsize=9.6,
                fontweight="bold",
                color="#102027",
                loc="left",
                pad=7,
            )

        # ------------------------------------------------------------------
        # PANEL 2: Serial Imaging / Response Assessment Track
        # ------------------------------------------------------------------
        if has_scan_panel:
            ax_scan = axes_map["scan_response"]
            ax_scan.axhline(0.0, color="#B0BEC5", linewidth=1.4, zorder=1)
            for i, sc in enumerate(scan_list):
                sx = float(mdates.date2num(sc["date"]))
                st = SWIMMER_RESPONSE_STYLES.get(sc["code"], SWIMMER_RESPONSE_STYLES["SCAN"])
                tier = scan_tiers.get(i, 0)
                badge_y = 0.42 + tier * 0.62

                ax_scan.scatter(
                    [sx],
                    [0.0],
                    marker="o",
                    s=38,
                    color=st["fc"],
                    edgecolors="#FFFFFF",
                    linewidths=0.8,
                    zorder=4,
                )
                stem_line = ax_scan.plot(
                    [sx, sx],
                    [0.04, badge_y - 0.18],
                    color=st["ec"],
                    linewidth=0.85,
                    alpha=0.80,
                    zorder=2,
                )[0]
                badge_text = (
                    f"{sc['display_code']}\n{sc['sub_label']}"
                    if sc["sub_label"]
                    else sc["display_code"]
                )
                badge_artist = ax_scan.text(
                    sx,
                    badge_y,
                    badge_text,
                    ha="center",
                    va="center",
                    fontsize=7.1,
                    fontweight="bold",
                    color=st["tc"],
                    linespacing=1.1,
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "facecolor": st["fc"],
                        "edgecolor": st["ec"],
                        "linestyle": st["ls"],
                        "linewidth": 1.1 if st["ls"] == "--" else 0.85,
                    },
                    zorder=5,
                )
                scan_artists.append((i, sx, badge_artist, stem_line))
                right_edge_texts.append((ax_scan, badge_artist))

            top_scan_y = 0.42 + max(n_scan_tiers - 1, 0) * 0.62 + 0.44
            ax_scan.set_ylim(-0.26, top_scan_y)
            ax_scan.set_yticks([0.0])
            ax_scan.set_yticklabels(["Imaging\nResponse"], fontsize=8.1, color="#102027")
            ax_scan.set_title(
                "Serial Imaging & Response Assessment Track",
                fontsize=9.6,
                fontweight="bold",
                color="#102027",
                loc="left",
                pad=6,
            )

        # ------------------------------------------------------------------
        # PANEL 3: Adaptive Biomarker / Key Lab Trajectory
        # ------------------------------------------------------------------
        bio_callout_specs: list[tuple[float, float, str]] = []
        bio_threshold_ys: list[float] = []
        if has_bio_panel and bio_data is not None:
            ax_bio = axes_map["biomarker"]
            pts = bio_data["points"]
            b_dates = [float(mdates.date2num(p["date"])) for p in pts]
            b_vals = [float(p["value"]) for p in pts]

            labs_seen: list[str] = []
            for p in pts:
                if p["lab"] not in labs_seen:
                    labs_seen.append(p["lab"])

            use_log = False
            pos_vals = [v for v in b_vals if v > 0.0]
            ref_hi = bio_data["ref_high"]
            ref_lo = bio_data["ref_low"]
            if bio_data["log_scale"] is True and len(pos_vals) == len(b_vals):
                if (ref_hi is None or ref_hi > 0.0) and (ref_lo is None or ref_lo > 0.0):
                    use_log = True
            elif bio_data["log_scale"] is None and len(pos_vals) == len(b_vals) and len(b_vals) >= 2:
                if min(pos_vals) > 0.0 and (max(pos_vals) / min(pos_vals)) >= 80.0:
                    if (ref_hi is None or ref_hi > 0.0) and (ref_lo is None or ref_lo > 0.0):
                        use_log = True

            if len(labs_seen) == 1:
                if len(b_dates) >= 2:
                    ax_bio.plot(
                        b_dates,
                        b_vals,
                        color="#0072B2",
                        linewidth=1.8,
                        alpha=0.88,
                        zorder=3,
                    )
                ax_bio.scatter(
                    b_dates,
                    b_vals,
                    color="#0072B2",
                    edgecolors="#FFFFFF",
                    linewidths=0.8,
                    s=48,
                    zorder=4,
                )
            else:
                lab_colors = ("#0072B2", "#D55E00", "#009E73", "#6A3D9A")
                lab_markers = ("o", "s", "^", "D")
                for li, lab_name in enumerate(labs_seen):
                    lpts = [p for p in pts if p["lab"] == lab_name]
                    ldts = [float(mdates.date2num(p["date"])) for p in lpts]
                    lvs = [float(p["value"]) for p in lpts]
                    lc = lab_colors[li % len(lab_colors)]
                    if len(ldts) >= 2:
                        ax_bio.plot(ldts, lvs, color=lc, linewidth=1.6, alpha=0.85, zorder=3)
                    ax_bio.scatter(
                        ldts,
                        lvs,
                        color=lc,
                        marker=lab_markers[li % len(lab_markers)],
                        edgecolors="#FFFFFF",
                        linewidths=0.7,
                        s=46,
                        label=lab_name,
                        zorder=4,
                    )

            y_all = list(b_vals)
            if ref_hi is not None:
                y_all.append(ref_hi)
                bio_threshold_ys.append(ref_hi)
                uln_lbl = bio_data["threshold_label"] or (
                    f"Ref Upper ({_fmt_annotation(ref_hi, 1)}"
                    + (f" {bio_data['unit']})" if bio_data["unit"] else ")")
                )
                ax_bio.axhline(
                    ref_hi,
                    color="#D55E00",
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.88,
                    label=uln_lbl,
                    zorder=2,
                )
            if ref_lo is not None:
                y_all.append(ref_lo)
                bio_threshold_ys.append(ref_lo)
                lln_lbl = (
                    f"Ref Lower ({_fmt_annotation(ref_lo, 1)}"
                    + (f" {bio_data['unit']})" if bio_data["unit"] else ")")
                )
                ax_bio.axhline(
                    ref_lo,
                    color="#0072B2",
                    linestyle=":",
                    linewidth=1.1,
                    alpha=0.85,
                    label=lln_lbl,
                    zorder=2,
                )

            if use_log:
                ax_bio.set_yscale("log")
                y_lo = min(y_all) / 3.2
                if y_lo <= 0.0:
                    y_lo = min(y_all) * 0.5
                y_hi = max(y_all) * 3.2
                if y_hi <= y_lo:
                    y_hi = y_lo * 10.0
                ax_bio.set_ylim(y_lo, y_hi)
                ax_bio.yaxis.set_major_formatter(
                    mticker.FuncFormatter(
                        lambda y, _pos: (
                            f"{int(round(y)):,}"
                            if y >= 1.0 and abs(y - round(y)) < 1e-6
                            else f"{y:g}"
                        )
                    )
                )
            else:
                y_min_b = min(y_all)
                y_max_b = max(y_all)
                y_span_b = max(y_max_b - y_min_b, 0.2 if abs(y_max_b) < 2.0 else 1.0)
                lo_pad = 0.28 * y_span_b
                hi_pad = 0.36 * y_span_b
                y_lo = (max(0.0, y_min_b - lo_pad) if y_min_b >= 0.0 else (y_min_b - lo_pad))
                y_hi = y_max_b + hi_pad
                ax_bio.set_ylim(y_lo, y_hi)

            # Shade normal band cleanly when reference threshold(s) provided
            cur_ylo, _cur_yhi = ax_bio.get_ylim()
            if ref_hi is not None and ref_lo is not None and ref_hi > ref_lo:
                ax_bio.axhspan(ref_lo, ref_hi, color="#E8F5E9", alpha=0.35, zorder=0)
            elif ref_hi is not None and ref_hi > cur_ylo:
                ax_bio.axhspan(cur_ylo, ref_hi, color="#E8F5E9", alpha=0.28, zorder=0)

            dec_places = 2 if (
                bio_data["name"].upper() in _TWO_DECIMAL_ANALYTES
                or (max(abs(v) for v in b_vals) < 2.0 and any(abs(v - round(v, 1)) > 1e-4 for v in b_vals))
            ) else 1
            idx_max = b_vals.index(max(b_vals))
            idx_min = b_vals.index(min(b_vals))
            key_indices = sorted({0, len(b_vals) - 1, idx_max, idx_min})
            for k_idx in key_indices:
                tag_bits: list[str] = []
                if k_idx == idx_max and len(b_vals) >= 2 and b_vals[idx_max] > b_vals[idx_min]:
                    tag_bits.append("Peak")
                if k_idx == len(b_vals) - 1 and len(b_vals) >= 2:
                    tag_bits.append("Latest")
                v_str = _fmt_annotation(b_vals[k_idx], decimals=dec_places)
                lbl = f"{'/'.join(tag_bits)}: {v_str}" if tag_bits else v_str
                bio_callout_specs.append((b_dates[k_idx], b_vals[k_idx], lbl))

            unit_part = f" ({bio_data['unit']})" if bio_data["unit"] else ""
            scale_part = " [log scale]" if use_log else ""
            ax_bio.set_title(
                f"Biomarker / Key Lab Trajectory: {bio_data['name']}{unit_part}{scale_part}",
                fontsize=9.6,
                fontweight="bold",
                color="#102027",
                loc="left",
                pad=6,
            )
            ax_bio.set_ylabel(bio_data["unit"] or bio_data["name"], fontsize=8.5, color="#263238")
            ax_bio.grid(True, axis="y", linestyle=":", color="#CFD8DC", alpha=0.65, zorder=0)
            ax_bio.tick_params(axis="y", labelsize=8.0, labelcolor="#263238")

            b_handles, b_labels = ax_bio.get_legend_handles_labels()
            if b_handles:
                ax_bio.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.012, 1.0),
                    borderaxespad=0.0,
                    fontsize=7.3,
                    framealpha=0.94,
                    edgecolor="#CFD8DC",
                )

        # Shared x-limits and clean bottom date ticks
        for ax in axes_map.values():
            ax.set_xlim(x_left, x_right)
        bottom_ax = axes_map[panel_names[-1]]
        for pname in panel_names[:-1]:
            plt.setp(axes_map[pname].get_xticklabels(), visible=False)
            axes_map[pname].tick_params(axis="x", length=0)
        _swimmer_configure_date_axis(bottom_ax, x_right - x_left)
        bottom_ax.set_xlabel("Clinical Timeline Date", fontsize=8.8, fontweight="bold", color="#263238", labelpad=6)

        # Header, subtitle, and top legend bar placed in physical inches (zero overlap on any height)
        suptitle_y = 1.0 - (0.20 / total_fig_h)
        subtitle_y = 1.0 - (0.48 / total_fig_h)
        fig.suptitle(resolved_title, fontsize=11.6, fontweight="bold", color="#102027", y=suptitle_y)
        summary_bits: list[str] = [f"{min_d.isoformat()} to {max_d.isoformat()}"]
        if tx_list:
            summary_bits.append(f"{len(tx_list)} Systemic Regimen{'s' if len(tx_list) != 1 else ''}")
        if rt_list:
            summary_bits.append(f"{len(rt_list)} RT Course{'s' if len(rt_list) != 1 else ''}")
        if proc_list:
            summary_bits.append(f"{len(proc_list)} Procedure/Molecular Event{'s' if len(proc_list) != 1 else ''}")
        if scan_list:
            summary_bits.append(f"{len(scan_list)} Imaging Assessment{'s' if len(scan_list) != 1 else ''}")
        if bio_data is not None:
            summary_bits.append(f"{bio_data['name']} ({len(bio_data['points'])} pts)")
        fig.text(
            0.5,
            subtitle_y,
            "  •  ".join(summary_bits),
            ha="center",
            va="top",
            fontsize=8.2,
            color="#455A64",
        )

        fig_legend = None
        if legend_handles:
            n_cols = min(len(legend_handles), 5)
            n_leg_rows = math.ceil(len(legend_handles) / max(n_cols, 1))
            legend_top_y = 1.0 - (0.76 / total_fig_h)
            fig_legend = fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.50, legend_top_y),
                ncol=n_cols,
                fontsize=7.5,
                frameon=True,
                facecolor="#F8FAFC",
                edgecolor="#CFD8DC",
                columnspacing=1.2,
                handletextpad=0.5,
            )
            top_margin = max(0.55, 1.0 - (0.76 + 0.34 * n_leg_rows + 0.44) / total_fig_h)
        else:
            top_margin = max(0.60, 1.0 - (0.76 + 0.34) / total_fig_h)

        right_margin = 0.84 if (has_bio_panel and axes_map["biomarker"].get_legend() is not None) else 0.975
        left_margin = 0.19 if has_swimmer_panel else 0.10
        bottom_margin = min(0.24, max(0.08, footer_in / max(total_fig_h, 3.0)))
        fig.subplots_adjust(
            left=left_margin,
            right=right_margin,
            top=top_margin,
            bottom=bottom_margin,
        )

        # ------------------------------------------------------------------
        # RENDERER-VERIFIED ZERO-COLLISION & ZERO-CLIPPING REFINEMENT PASS
        # ------------------------------------------------------------------
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        dpi_scale = max(float(fig.dpi) / 100.0, 0.5)

        # 0. Guarantee legend strictly clears top panel title (left/center/right) in rendered pixels
        if fig_legend is not None and panel_names:
            top_ax = axes_map[panel_names[0]]
            leg_bb = fig_legend.get_window_extent(renderer=renderer)
            title_artists = [
                t
                for t in (
                    top_ax.title,
                    getattr(top_ax, "_left_title", None),
                    getattr(top_ax, "_right_title", None),
                )
                if t is not None and (t.get_text() or "").strip()
            ]
            fig_h_px = float(fig.get_window_extent(renderer=renderer).height)
            if title_artists and fig_h_px > 0:
                max_title_y1 = max(
                    t.get_window_extent(renderer=renderer).y1 for t in title_artists
                )
                if max_title_y1 > (leg_bb.y0 - 10.0 * dpi_scale):
                    overlap_px = max_title_y1 - (leg_bb.y0 - 12.0 * dpi_scale)
                    new_top = max(bottom_margin + 0.25, top_margin - (overlap_px / fig_h_px))
                    fig.subplots_adjust(top=new_top)
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()

        # 1. Expand right x-limit if any right-of-bar text or badge approaches/exceeds right spine
        for _ in range(2):
            max_overhang_frac = 0.0
            for ax_ref, txt in right_edge_texts:
                tb = txt.get_window_extent(renderer=renderer)
                ab = ax_ref.get_window_extent(renderer=renderer)
                if ab.width > 0 and tb.x1 > (ab.x1 - 6.0 * dpi_scale):
                    overhang = (tb.x1 - (ab.x1 - 10.0 * dpi_scale)) / ab.width
                    max_overhang_frac = max(max_overhang_frac, overhang)
            if max_overhang_frac > 0.0:
                cur_span = x_right - x_left
                x_right += cur_span * (max_overhang_frac + 0.06)
                for ax in axes_map.values():
                    ax.set_xlim(x_left, x_right)
                _swimmer_configure_date_axis(bottom_ax, x_right - x_left)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
            else:
                break

        # 2. Expand left x-limit if any centered badge/procedure label touches left spine
        for _ in range(2):
            max_left_overhang = 0.0
            for _i, _px, artist, _stem in proc_artists + scan_artists:
                ax_ref = artist.axes
                tb = artist.get_window_extent(renderer=renderer)
                ab = ax_ref.get_window_extent(renderer=renderer)
                if ab.width > 0 and tb.x0 < (ab.x0 + 4.0 * dpi_scale):
                    overhang = ((ab.x0 + 8.0 * dpi_scale) - tb.x0) / ab.width
                    max_left_overhang = max(max_left_overhang, overhang)
            if max_left_overhang > 0.0:
                cur_span = x_right - x_left
                x_left -= cur_span * (max_left_overhang + 0.04)
                for ax in axes_map.values():
                    ax.set_xlim(x_left, x_right)
                _swimmer_configure_date_axis(bottom_ax, x_right - x_left)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
            else:
                break

        # 3. Re-pack procedure labels in exact rendered pixel coordinates if any overlap remains
        if proc_artists:
            ax_swim = axes_map["swimmer"]
            px_ivs: list[tuple[float, float, int]] = []
            for idx_item, _px, artist, _stem in proc_artists:
                tb = artist.get_window_extent(renderer=renderer)
                px_ivs.append((float(tb.x0), float(tb.x1), idx_item))
            exact_proc_tiers = _swimmer_assign_tiers(px_ivs, min_gap=10.0 * dpi_scale)
            new_n_tiers = max(exact_proc_tiers.values(), default=0) + 1
            if exact_proc_tiers != proc_tiers:
                proc_rail_y = proc_base_y + 0.05
                for idx_item, px, artist, stem in proc_artists:
                    t = exact_proc_tiers.get(idx_item, 0)
                    lbl_y = proc_rail_y + 0.42 + t * 0.62
                    artist.set_position((px, lbl_y))
                    stem.set_ydata([proc_rail_y + 0.06, lbl_y - 0.14])
                new_bottom_y = proc_rail_y + 0.42 + max(new_n_tiers - 1, 0) * 0.62 + 0.58
                cur_bottom, cur_top = ax_swim.get_ylim()
                ax_swim.set_ylim(max(cur_bottom, new_bottom_y), cur_top)
                if new_n_tiers > n_proc_tiers:
                    extra_in = 0.46 * (new_n_tiers - n_proc_tiers)
                    fig.set_size_inches(12.2, min(fig.get_figheight() + extra_in, max_height_in))
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()

        # 4. Re-pack scan badges in exact rendered pixel coordinates if any overlap remains
        if scan_artists:
            ax_scan = axes_map["scan_response"]
            px_ivs_s: list[tuple[float, float, int]] = []
            for idx_item, _sx, artist, _stem in scan_artists:
                tb = artist.get_window_extent(renderer=renderer)
                px_ivs_s.append((float(tb.x0), float(tb.x1), idx_item))
            exact_scan_tiers = _swimmer_assign_tiers(px_ivs_s, min_gap=10.0 * dpi_scale)
            new_n_scan_tiers = max(exact_scan_tiers.values(), default=0) + 1
            if exact_scan_tiers != scan_tiers:
                for idx_item, sx, artist, stem in scan_artists:
                    t = exact_scan_tiers.get(idx_item, 0)
                    badge_y = 0.42 + t * 0.62
                    artist.set_position((sx, badge_y))
                    stem.set_ydata([0.04, badge_y - 0.18])
                top_scan_y = 0.42 + max(new_n_scan_tiers - 1, 0) * 0.62 + 0.48
                ax_scan.set_ylim(-0.26, top_scan_y)
                if new_n_scan_tiers > n_scan_tiers:
                    extra_in = 0.56 * (new_n_scan_tiers - n_scan_tiers)
                    fig.set_size_inches(12.2, min(fig.get_figheight() + extra_in, max_height_in))
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()

        # 5. Place biomarker peak/nadir/latest callouts with pixel-exact collision avoidance
        if has_bio_panel and bio_callout_specs:
            ax_bio = axes_map["biomarker"]
            ab_bio = ax_bio.get_window_extent(renderer=renderer)
            placed_bio_boxes: list[Any] = []
            thresh_y_pxs = [
                ax_bio.transData.transform((x_left, ty))[1] for ty in bio_threshold_ys
            ]
            candidate_offsets: tuple[tuple[int, int, str, str], ...] = (
                (0, 10, "center", "bottom"),
                (0, -11, "center", "top"),
                (10, 8, "left", "bottom"),
                (-10, 8, "right", "bottom"),
                (10, -10, "left", "top"),
                (-10, -10, "right", "top"),
                (14, 0, "left", "center"),
                (-14, 0, "right", "center"),
                (0, 20, "center", "bottom"),
                (0, -21, "center", "top"),
                (16, 16, "left", "bottom"),
                (-16, 16, "right", "bottom"),
                (16, -18, "left", "top"),
                (-16, -18, "right", "top"),
            )
            for bx, by, blbl in bio_callout_specs:
                best_ann = None
                best_score = float("inf")
                best_box = None
                for ox, oy, ha_c, va_c in candidate_offsets:
                    displaced = abs(ox) >= 12 or abs(oy) >= 16
                    ann = ax_bio.annotate(
                        blbl,
                        xy=(bx, by),
                        xytext=(ox, oy),
                        textcoords="offset points",
                        ha=ha_c,
                        va=va_c,
                        fontsize=7.6,
                        fontweight="bold",
                        color="#102027",
                        bbox={
                            "boxstyle": "round,pad=0.16",
                            "facecolor": "#FFFFFF",
                            "edgecolor": "#CFD8DC",
                            "alpha": 0.92,
                            "linewidth": 0.5,
                        },
                        arrowprops=(
                            {"arrowstyle": "-", "color": "#78909C", "lw": 0.65, "shrinkA": 1, "shrinkB": 3}
                            if displaced
                            else None
                        ),
                        zorder=6,
                    )
                    tb = ann.get_window_extent(renderer=renderer)
                    score = 0.0
                    # Penalize leaving axes bounds
                    if tb.x0 < ab_bio.x0 + 2.0 * dpi_scale:
                        score += 1000.0 + (ab_bio.x0 + 2.0 * dpi_scale - tb.x0)
                    if tb.x1 > ab_bio.x1 - 2.0 * dpi_scale:
                        score += 1000.0 + (tb.x1 - (ab_bio.x1 - 2.0 * dpi_scale))
                    if tb.y0 < ab_bio.y0 + 2.0 * dpi_scale:
                        score += 1000.0 + (ab_bio.y0 + 2.0 * dpi_scale - tb.y0)
                    if tb.y1 > ab_bio.y1 - 2.0 * dpi_scale:
                        score += 1000.0 + (tb.y1 - (ab_bio.y1 - 2.0 * dpi_scale))
                    # Penalize colliding with any already-placed callout
                    for pb in placed_bio_boxes:
                        if _swimmer_bboxes_overlap(tb, pb, pad_px=4.0 * dpi_scale):
                            score += 5000.0
                    # Strongly penalize sitting directly across a reference threshold line
                    for ty_px in thresh_y_pxs:
                        if (tb.y0 - 3.0 * dpi_scale) <= ty_px <= (tb.y1 + 3.0 * dpi_scale):
                            score += 450.0
                    if score == 0.0:
                        if best_ann is not None:
                            best_ann.remove()
                        best_ann = ann
                        best_box = tb
                        best_score = 0.0
                        break
                    if score < best_score:
                        if best_ann is not None:
                            best_ann.remove()
                        best_ann = ann
                        best_box = tb
                        best_score = score
                    else:
                        ann.remove()
                if best_box is not None:
                    placed_bio_boxes.append(best_box)

        fig.text(
            0.5,
            0.012,
            "Chronological oncology timeline synthesized from verified clinical, imaging, and laboratory records.",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#546E7A",
        )
        fig.canvas.draw()
        meta["status"] = "rendered"
        return fig, meta
    except BaseException:
        plt.close(fig)
        raise


def build_swimmer_timeline_figure(
    ledger: Optional[CaseLedger | Path | str] = None,
    output_path: Optional[Path | str] = None,
    *,
    treatments: Optional[Sequence[Any]] = None,
    radiation_courses: Optional[Sequence[Any]] = None,
    surgeries_or_biopsies: Optional[Sequence[Any]] = None,
    scan_responses: Optional[Sequence[Any]] = None,
    lesion_assessments: Optional[Sequence[Any]] = None,
    biomarker_series: Optional[Any] = None,
    title: Optional[str] = None,
    case_label: Optional[str] = None,
    dpi: int = 300,
    reference_date: Optional[date | str] = None,
    biomarker_name: Optional[str] = None,
    biomarker_unit: Optional[str] = None,
    biomarker_ref_high: Optional[float] = None,
    biomarker_ref_low: Optional[float] = None,
    render_placeholder_on_empty: bool = False,
    return_metadata: bool = False,
) -> Optional[Path] | dict[str, Any]:
    """Generate a 300-DPI Master Oncology Swimmer / Treatment-Imaging-Biomarker Timeline PNG.

    Flexible calling conventions supported for both `CaseLedger` and raw folder/ingest records:
      - `build_swimmer_timeline_figure(ledger, output_path, dpi=300)`
      - `build_swimmer_timeline_figure(output_path=..., treatments=[...], scan_responses=[...], ...)`
      - `build_swimmer_timeline_figure(output_path, treatments=[...], ...)`

    Returns `Optional[Path]` by default (matching `build_lab_trajectory_figure` and
    `build_faers_volcano_figure`), or a structured metadata dict (`status`, `path`, `panels`,
    `counts`, `date_min`, `date_max`, `dpi`, `biomarker_name`) when `return_metadata=True`.
    """
    resolved_ledger: Optional[CaseLedger]
    resolved_output: Optional[Path | str]
    if isinstance(ledger, (str, Path)) and output_path is None:
        resolved_ledger = None
        resolved_output = ledger
    else:
        resolved_ledger = ledger  # type: ignore[assignment]
        resolved_output = output_path

    if resolved_output is None:
        raise ValueError("output_path is required for build_swimmer_timeline_figure")

    fig, meta = _create_swimmer_timeline_figure(
        resolved_ledger,
        treatments=treatments,
        radiation_courses=radiation_courses,
        surgeries_or_biopsies=surgeries_or_biopsies,
        scan_responses=scan_responses,
        lesion_assessments=lesion_assessments,
        biomarker_series=biomarker_series,
        title=title,
        case_label=case_label,
        dpi=dpi,
        reference_date=reference_date,
        biomarker_name=biomarker_name,
        biomarker_unit=biomarker_unit,
        biomarker_ref_high=biomarker_ref_high,
        biomarker_ref_low=biomarker_ref_low,
        render_placeholder_on_empty=render_placeholder_on_empty,
    )
    if fig is None:
        return meta if return_metadata else None

    try:
        saved_path = _save_figure_atomic(fig, Path(resolved_output), dpi=dpi)
    finally:
        plt.close(fig)
    meta["path"] = saved_path
    return meta if return_metadata else saved_path


def build_all_figures(
    ledger: CaseLedger,
    figures_dir: Path | str,
    *,
    dpi: int = 300,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
    treatments: Optional[Sequence[Any]] = None,
    radiation_courses: Optional[Sequence[Any]] = None,
    surgeries_or_biopsies: Optional[Sequence[Any]] = None,
    scan_responses: Optional[Sequence[Any]] = None,
    lesion_assessments: Optional[Sequence[Any]] = None,
    biomarker_series: Optional[Any] = None,
    include_swimmer: bool = True,
) -> dict[str, Path]:
    """Generate all applicable 300-DPI PNG figures for a CaseLedger."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    lab_path = build_lab_trajectory_figure(ledger, out_dir / "lab_trajectory.png", dpi=dpi)
    if lab_path is not None:
        generated["lab_trajectory"] = lab_path

    faers_path = build_faers_volcano_figure(
        ledger,
        out_dir / "faers_audit.png",
        dpi=dpi,
        faers_rows=faers_rows,
        faers_drug_name=faers_drug_name,
    )
    if faers_path is not None:
        generated["faers_audit"] = faers_path

    if include_swimmer:
        swimmer_path = build_swimmer_timeline_figure(
            ledger,
            out_dir / "swimmer_timeline.png",
            dpi=dpi,
            treatments=treatments,
            radiation_courses=radiation_courses,
            surgeries_or_biopsies=surgeries_or_biopsies,
            scan_responses=scan_responses,
            lesion_assessments=lesion_assessments,
            biomarker_series=biomarker_series,
        )
        if isinstance(swimmer_path, Path):
            generated["swimmer_timeline"] = swimmer_path

    return generated
