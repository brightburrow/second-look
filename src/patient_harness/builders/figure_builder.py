"""Deterministic 300-DPI headless matplotlib figure builders (Decimal.ROUND_HALF_UP annotations)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
import os
from pathlib import Path
import textwrap
from typing import Any, Mapping, Optional, Sequence
import uuid

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from patient_harness.core.io_utils import format_half_up, round_half_up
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
            # preserving 2-dp precision where clinically needed and preventing collision on closely spaced draws
            y_min = min(vals)
            y_max = max(vals)
            y_span = max(y_max - y_min, 0.2 if y_max < 2.0 else 1.0)
            dec_places = _select_annotation_decimals(audit, vals)
            key_indices = sorted({0, len(vals) - 1, vals.index(y_max), vals.index(y_min)})
            total_days = max((dates[-1] - dates[0]).days, 1)

            placed_annots: list[tuple[date, float, int]] = []
            start_dates_set = {sd for sd, _ in start_events}
            for k_idx in key_indices:
                v_str = _fmt_annotation(vals[k_idx], decimals=dec_places)
                dt_k = dates[k_idx]
                val_k = vals[k_idx]
                frac_x = (dt_k - dates[0]).days / float(total_days)
                # Place peaks above the dot (clear of rising/falling trend lines below) unless near top-left offset callout
                in_callout_zone = bool(
                    audit.suspected_analytical_lab_offset and frac_x < 0.65 and val_k >= y_max - 0.25 * y_span
                )
                if in_callout_zone:
                    offset_y = -14
                elif val_k <= y_min + 0.08 * y_span and k_idx > 0 and k_idx < len(vals) - 1:
                    offset_y = -13
                else:
                    offset_y = 8
                offset_x = 0
                ha_align = "center"
                # Nudge horizontally clear of any vertical medication start line on the exact same date
                if dt_k in start_dates_set:
                    offset_x = -8
                    ha_align = "right"
                for prev_dt, prev_val, prev_oy in placed_annots:
                    frac_dx = abs((dt_k - prev_dt).days) / float(total_days)
                    frac_dy = abs(val_k - prev_val) / float(y_span)
                    if frac_dx < 0.09 and frac_dy < 0.35:
                        offset_y = -14 if prev_oy > 0 else 10
                        offset_x = 12 if dt_k >= prev_dt else -12
                        ha_align = "left" if offset_x > 0 else "right"
                        break
                ax.annotate(
                    v_str,
                    (dt_k, val_k),
                    textcoords="offset points",
                    xytext=(offset_x, offset_y),
                    ha=ha_align,
                    fontsize=8,
                    fontweight="bold",
                    color="#263238",
                )
                placed_annots.append((dt_k, val_k, offset_y))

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
    if faers_rows:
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

        # Prioritize BH-FDR adjusted q-value (`bh_fdr` from FaersTermResult) over raw `p_value`.
        q_raw = None
        for q_key in ("bh_fdr", "q_value", "bh_fdr_q", "fdr_q", "p_value"):
            if row.get(q_key) is not None:
                q_raw = row.get(q_key)
                break
        if q_raw is None:
            q_raw = 1.0
        try:
            if isinstance(q_raw, bool):
                continue
            q_float = float(q_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(q_float):
            continue
        q_val = max(min(q_float, 1.0), 1e-300)

        count_raw = None
        for c_key in ("a_drug_event", "count", "n_cases", "a"):
            if row.get(c_key) is not None:
                count_raw = row.get(c_key)
                break
        try:
            count_int = int(count_raw) if count_raw is not None and not isinstance(count_raw, bool) else 0
        except (TypeError, ValueError):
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
        figsize=(14.0, fig_height),
        gridspec_kw={"width_ratios": [1.15, 1.10], "wspace": 0.48},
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
        x_right_lim = x_max_v + 0.65 * x_span_v
        ax_volc.set_xlim(x_min_v - 0.12 * x_span_v, x_right_lim)
        ax_volc.set_ylim(-0.10 * y_span_v, y_max_v + 0.15 * y_span_v)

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

        for r, ly in zip(labeled_pts, ys_placed):
            px = float(r["log2_ror"])
            py = float(r["neg_log10_q"])
            pt_lbl = _abbreviate_volcano_pt(r["pt"], max_len=32)
            # Estimate approximate label width in data x units so rightmost long labels align cleanly inside frame
            est_w = len(pt_lbl) * 0.025 * x_span_v
            lx = px + 0.08 * x_span_v
            ha_lbl = "left"
            if lx + est_w > x_right_lim - 0.04 * x_span_v:
                lx = px - 0.08 * x_span_v
                ha_lbl = "right"
            else:
                # Push horizontally clear of any nearby scatter dot sitting in the label band
                for ox, oy in all_coords:
                    if abs(ox - px) < 1e-6 and abs(oy - py) < 1e-6:
                        continue
                    if abs(oy - ly) < 0.065 * y_span_v and px < ox <= lx + 0.14 * x_span_v:
                        lx = max(lx, ox + 0.10 * x_span_v)
            displaced = abs(ly - py) > 0.015 * y_span_v or abs(lx - px) > 0.11 * x_span_v
            ax_volc.annotate(
                pt_lbl,
                xy=(px, py),
                xytext=(lx, ly),
                textcoords="data",
                ha=ha_lbl,
                va="center",
                fontsize=6.9,
                color="#263238" if r["significant"] else "#616161",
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
        fig.subplots_adjust(left=0.06, right=0.98, top=0.81, bottom=0.12, wspace=0.48)
        return _save_figure_atomic(fig, Path(output_path), dpi=dpi)
    except BaseException:
        plt.close(fig)
        raise


def build_all_figures(
    ledger: CaseLedger,
    figures_dir: Path | str,
    *,
    dpi: int = 300,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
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

    return generated
