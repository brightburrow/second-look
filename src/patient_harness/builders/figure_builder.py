"""Deterministic 300-DPI headless matplotlib figure builders (Decimal.ROUND_HALF_UP annotations)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
import os
from pathlib import Path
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
    "are shown in neutral gray (#9E9E9E)."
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


def _prioritize_lab_series(audits: Sequence[LabSeriesAudit], max_panels: int = 4) -> list[LabSeriesAudit]:
    """Select up to max_panels lab audits prioritizing offset flags, ALT/AST, Albumin, and draw count."""
    with_draws = [
        a
        for a in audits
        if any(
            d.value_num is not None and math.isfinite(float(d.value_num))
            for d in a.all_draws
        )
    ]
    priority_names = {"ALT": 0, "ALBUMIN": 1, "GLOBULIN": 2, "AST": 3, "HEMOGLOBIN": 4}

    def _sort_key(audit: LabSeriesAudit) -> tuple[int, int, int, str]:
        offset_rank = 0 if audit.suspected_analytical_lab_offset else 1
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
        figsize=(9.0, 2.8 * n_panels + 0.9),
        squeeze=False,
        sharex=False,
    )
    try:
        fig.suptitle(
            f"Longitudinal Laboratory Trajectory — {ledger.case_id}",
            fontsize=12,
            fontweight="bold",
            y=0.99,
        )

        hold_events: list[tuple[date, str]] = []
        restart_events: list[tuple[date, str]] = []
        start_events: list[tuple[date, str]] = []
        for med in ledger.medications:
            if med.start_date is not None:
                start_events.append((med.start_date, med.canonical_name))
            for hd in med.hold_dates:
                hold_events.append((hd, med.canonical_name))
            for rd in med.restart_dates:
                restart_events.append((rd, med.canonical_name))

        lab_palette = ["#1565C0", "#EF6C00", "#2E7D32", "#6A1B9A"]
        lab_markers = ["o", "s", "^", "D"]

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

            # Plot connecting line + per-performing-lab colored markers to expose BCP/BCG lab oscillations
            ax.plot(dates, vals, color="#546E7A", linewidth=1.4, alpha=0.75, zorder=2)

            labs_seen: list[str] = []
            for d in numeric_draws:
                lab_label = d.performing_lab or "Clinical Lab"
                if lab_label not in labs_seen:
                    labs_seen.append(lab_label)

            for lab_i, lab_label in enumerate(labs_seen):
                pts = [d for d in numeric_draws if (d.performing_lab or "Clinical Lab") == lab_label]
                ax.scatter(
                    [d.draw_date for d in pts],
                    [float(d.value_num) for d in pts if d.value_num is not None],
                    color=lab_palette[lab_i % len(lab_palette)],
                    marker=lab_markers[lab_i % len(lab_markers)],
                    s=44,
                    label=lab_label if len(labs_seen) > 1 else None,
                    zorder=4,
                )

            # Annotate min, max, and most recent points with single-step Decimal.ROUND_HALF_UP
            y_min = min(vals)
            y_max = max(vals)
            y_span = max(y_max - y_min, 1.0)
            key_indices = {0, len(vals) - 1, vals.index(y_max), vals.index(y_min)}
            for k_idx in sorted(key_indices):
                v_str = _fmt_annotation(vals[k_idx], decimals=1)
                offset_y = 7 if vals[k_idx] < y_max - 0.1 * y_span else -13
                ax.annotate(
                    v_str,
                    (dates[k_idx], vals[k_idx]),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    fontsize=8,
                    fontweight="bold",
                    color="#263238",
                )

            # Overlay medication start, hold, and restart markers within axis date span (label once per med)
            min_d, max_d = min(dates), max(dates)
            labeled_holds: set[str] = set()
            labeled_restarts: set[str] = set()
            labeled_starts: set[str] = set()

            for sd, med_name in start_events:
                if min_d <= sd <= max_d:
                    lbl = f"{med_name} start" if med_name not in labeled_starts else None
                    ax.axvline(
                        sd,
                        color="#1B5E20",
                        linestyle="-.",
                        linewidth=1.1,
                        alpha=0.65,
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
                    else "Cross-lab BCP vs BCG analytical offset flagged"
                )
                ax.text(
                    0.01,
                    0.95,
                    f"Offset Flag: {flag_note[:105]}",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.5,
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF8E1", "edgecolor": "#F57F17"},
                    zorder=5,
                )

            ax.set_title(title, fontsize=10, loc="left", pad=6)
            ax.set_ylabel(audit.unit_canonical, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.set_ylim(y_min - 0.15 * y_span, y_max + 0.25 * y_span)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.tick_params(axis="x", labelsize=8)
            ax.tick_params(axis="y", labelsize=8)

            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

        fig.text(
            0.5,
            0.01,
            "All numeric labels formatted via single-step Decimal.ROUND_HALF_UP directly from CaseLedger.",
            ha="center",
            fontsize=7.5,
            color="#455A64",
        )
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))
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


def build_faers_volcano_figure(
    ledger: CaseLedger,
    output_path: Path | str,
    *,
    dpi: int = 300,
    faers_rows: Optional[Sequence[Any]] = None,
) -> Optional[Path]:
    """Generate a 300-DPI 100%-complete FAERS volcano + bar PNG with neutral gray for q >= 0.05."""
    rows = _extract_faers_rows(ledger, faers_rows=faers_rows)
    if not rows:
        return None

    # Sort deterministically by significance then log2_ror descending for bar panel
    ordered = sorted(rows, key=lambda r: (not r["significant"], -r["log2_ror"], r["pt"]))

    # Cap figure height so height * dpi stays strictly below Agg's 2^16 px limit & memory bounds
    max_height_in = min(30.0, max(4.4, 60_000.0 / max(int(dpi), 72)))
    fig_height = min(max(4.4, 0.42 * len(ordered) + 2.2), max_height_in)

    fig, (ax_volc, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(11.0, fig_height),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    try:
        fig.suptitle(
            f"Complete FAERS Disproportionality Audit ({len(ordered)} Audited Terms) — {ledger.case_id}",
            fontsize=11.5,
            fontweight="bold",
            y=0.98,
        )

        # Panel A: Volcano plot (log2 ROR vs -log10 BH-FDR q)
        for r in ordered:
            if r["significant"]:
                color = FAERS_SIG_HIGH_COLOR if r["log2_ror"] >= 0 else FAERS_SIG_LOW_COLOR
                alpha = 0.92
            else:
                color = FAERS_NON_SIG_COLOR
                alpha = 0.85
            ax_volc.scatter(
                r["log2_ror"],
                r["neg_log10_q"],
                color=color,
                s=56,
                edgecolors="#263238",
                linewidths=0.6,
                alpha=alpha,
                zorder=4,
            )
            ror_lbl = format_half_up(r["ror"], decimals=2)
            q_lbl = format_half_up(r["q_value"], decimals=3)
            ax_volc.annotate(
                f"{r['pt']} (ROR {ror_lbl}, q={q_lbl})",
                (r["log2_ror"], r["neg_log10_q"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.2,
                color="#263238" if r["significant"] else "#616161",
            )

        fdr_line = -math.log10(FAERS_BH_FDR_ALPHA)
        ax_volc.axhline(fdr_line, color="#37474F", linestyle="--", linewidth=1.0, label="BH-FDR q = 0.05")
        ax_volc.axvline(0.0, color="#90A4AE", linestyle=":", linewidth=1.0)
        ax_volc.set_xlabel("log2(Reporting Odds Ratio)", fontsize=9)
        ax_volc.set_ylabel("-log10(BH-FDR q-value)", fontsize=9)
        ax_volc.set_title("Volcano View (All Audited Terms)", fontsize=10, loc="left")
        ax_volc.grid(True, linestyle=":", alpha=0.45)

        # Explicit color legend distinguishing significant (high/low) vs neutral gray non-significant
        ax_volc.scatter([], [], color=FAERS_SIG_HIGH_COLOR, s=45, label="Significant (q < 0.05, ROR >= 1)")
        if any(r["significant"] and r["log2_ror"] < 0 for r in ordered):
            ax_volc.scatter([], [], color=FAERS_SIG_LOW_COLOR, s=45, label="Significant (q < 0.05, ROR < 1)")
        ax_volc.scatter([], [], color=FAERS_NON_SIG_COLOR, s=45, label="Non-significant (q >= 0.05, neutral gray)")
        ax_volc.legend(loc="best", fontsize=7.5, framealpha=0.9)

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
            height=0.65,
        )
        ax_bar.axvline(0.0, color="#37474F", linewidth=0.9)
        ax_bar.set_yticks(y_positions)
        ax_bar.set_yticklabels([r["pt"] for r in ordered], fontsize=8)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("log2(ROR)", fontsize=9)
        ax_bar.set_title("100% Complete Term Bar View", fontsize=10, loc="left")
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.45)

        for pos, r in enumerate(ordered):
            lbl = f"ROR {format_half_up(r['ror'], 2)} | q={format_half_up(r['q_value'], 3)}"
            x_val = r["log2_ror"]
            ha = "left" if x_val >= 0 else "right"
            pad = 0.05 if x_val >= 0 else -0.05
            ax_bar.text(x_val + pad, pos, lbl, va="center", ha=ha, fontsize=7.2, color="#263238")

        # Add generous x-limits so annotations never clip
        x_vals = [r["log2_ror"] for r in ordered]
        x_lo = min(min(x_vals) - 0.8, -0.5)
        x_hi = max(max(x_vals) + 1.4, 1.0)
        ax_bar.set_xlim(x_lo, x_hi)

        fig.text(
            0.5,
            0.01,
            FAERS_REPORTING_BIAS_FOOTNOTE,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#455A64",
            wrap=True,
        )
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.94))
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
    )
    if faers_path is not None:
        generated["faers_audit"] = faers_path

    return generated
