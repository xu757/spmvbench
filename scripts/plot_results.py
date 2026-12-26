#!/usr/bin/env python3
"""Plot speedup, OpenMP scaling and Roofline charts from ``results/raw.csv``.

Outputs (default ``--out ../spmvbench-docs/figures``):
  * fig_speedup.png   grouped bars: speedup of L1/L2/ELL/SELL/BCSR/L3@NT vs L0
  * fig_scaling.png   lines: L3 speedup (left axis) and bandwidth (right axis)
                      as a function of thread count, plus an ideal linear line
  * fig_roofline.png  arithmetic intensity vs measured GFLOP/s with the
                      memory-bandwidth roof and (optionally) a compute roof

All labels are English so the figures do not depend on CJK fonts. Error rows
(``status != "ok"``) are left blank and annotated instead of being dropped
silently; the exact numbers remain in ``raw.csv``.

Example:
    python scripts/plot_results.py --raw ../spmvbench-docs/results/raw.csv \\
        --out ../spmvbench-docs/figures --stream-gbs 41.749 --peak-gflops 235.1
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MATRIX_COLORS = [
    "#1F5FA8",  # blue
    "#D1495B",  # red
    "#2A9D8F",  # teal
    "#E9A23B",  # amber
    "#7B5EA7",  # purple
    "#5C8A3A",  # green
]

# (series label, config, threads or None for "max available L3 threads")
SPEEDUP_SERIES = [
    ("L1", "L1", 1),
    ("L2", "L2", 1),
    ("ELL", "ELL", 1),
    ("SELL", "SELL", 1),
    ("BCSR", "BCSR", 1),
]
SERIES_COLORS = {
    "L1": "#4E79A7",
    "L2": "#F28E2B",
    "ELL": "#E15759",
    "SELL": "#76B7B2",
    "BCSR": "#59A14F",
    "L3": "#B07AA1",
}
CONFIG_MARKERS = {
    "L0": "o",
    "L1": "s",
    "L2": "^",
    "L3": "D",
    "ELL": "v",
    "SELL": "P",
    "BCSR": "X",
}


def load_raw(path: Path) -> List[dict]:
    """Read raw.csv, skipping leading ``#`` comment lines."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        lines = [
            line for line in fh if line.strip() and not line.lstrip().startswith("#")
        ]
    if not lines:
        raise SystemExit("plot_results: empty raw file: %s" % path)
    reader = csv.DictReader(lines)
    required = {"matrix_id", "config", "threads", "status", "median_ms"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise SystemExit(
            "plot_results: %s is missing column(s): %s" % (path, ", ".join(sorted(missing)))
        )
    rows: List[dict] = []
    for rec in reader:
        row = {str(k).strip(): (v or "").strip() for k, v in rec.items() if k}
        try:
            row["threads"] = int(row["threads"])
        except (KeyError, ValueError):
            continue
        for key in (
            "n",
            "m",
            "nnz",
            "bytes_moved",
            "median_ms",
            "p95_ms",
            "std_rel_pct",
            "gflops",
            "bw_gbs",
            "max_rel_err",
            "convert_ms",
            "fill_ratio_pct",
        ):
            text = row.get(key, "")
            if text == "":
                row[key] = None
            else:
                try:
                    row[key] = float(text)
                except ValueError:
                    row[key] = None
        row["ok"] = row.get("status") == "ok" and row.get("median_ms") is not None
        rows.append(row)
    return rows


def ordered_unique(values: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def matrix_colors(matrices: Sequence[str]) -> Dict[str, str]:
    return {
        m: MATRIX_COLORS[i % len(MATRIX_COLORS)] for i, m in enumerate(matrices)
    }


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.35,
            "legend.frameon": False,
        }
    )


def lookup(
    rows: Sequence[dict], matrix: str, config: str, threads: int
) -> Optional[dict]:
    for row in rows:
        if (
            row["matrix_id"] == matrix
            and row["config"] == config
            and row["threads"] == threads
        ):
            return row
    return None


def l3_threads_for(rows: Sequence[dict]) -> List[int]:
    return sorted({r["threads"] for r in rows if r["config"] == "L3"})


def l0_baseline(rows: Sequence[dict], matrix: str) -> Optional[float]:
    row = lookup(rows, matrix, "L0", 1)
    if row and row["ok"] and row["median_ms"] and row["median_ms"] > 0:
        return float(row["median_ms"])
    return None


def plot_speedup(rows: Sequence[dict], out_path: Path, dpi: int, log_y: bool) -> dict:
    matrices = ordered_unique([r["matrix_id"] for r in rows])
    l3_threads = l3_threads_for(rows)
    l3_max = max(l3_threads) if l3_threads else 1
    series = list(SPEEDUP_SERIES) + [("L3@%dT" % l3_max, "L3", l3_max)]

    n_mat = len(matrices)
    n_ser = len(series)
    width = 0.82 / n_ser

    values: Dict[Tuple[str, str], Optional[float]] = {}
    states: Dict[Tuple[str, str], str] = {}
    for m in matrices:
        base = l0_baseline(rows, m)
        for label, cfg, threads in series:
            row = lookup(rows, m, cfg, threads)
            if row is None:
                values[(m, label)] = None
                states[(m, label)] = "missing"
            elif not row["ok"]:
                values[(m, label)] = None
                states[(m, label)] = "error"
            elif base is None or not row["median_ms"] or row["median_ms"] <= 0:
                values[(m, label)] = None
                states[(m, label)] = "missing"
            else:
                values[(m, label)] = base / row["median_ms"]
                states[(m, label)] = "ok"

    all_vals = [v for v in values.values() if v is not None and v > 0]
    max_val = max(all_vals) if all_vals else 1.0
    min_val = min(all_vals) if all_vals else 1.0

    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    xs = np.arange(n_mat, dtype=float)
    floor = 0.0
    if log_y:
        floor = max(min_val * 0.45, 1e-3)
        ax.set_yscale("log")
        ax.set_ylim(floor, max_val * 1.45)
    else:
        ax.set_ylim(0.0, max_val * 1.30)

    for j, (label, cfg, _threads) in enumerate(series):
        offset = (j - (n_ser - 1) / 2.0) * width
        heights = []
        bottoms = []
        for m in matrices:
            v = values[(m, label)]
            if v is None:
                heights.append(0.0)
                bottoms.append(floor if log_y else 0.0)
            else:
                if log_y:
                    vv = max(v, floor * 1.01)
                    heights.append(vv - floor)
                    bottoms.append(floor)
                else:
                    heights.append(v)
                    bottoms.append(0.0)
        color = SERIES_COLORS.get(cfg, "#888888")
        ax.bar(
            xs + offset,
            heights,
            width=width * 0.92,
            bottom=bottoms,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            label=label,
            zorder=2,
        )
        for i, m in enumerate(matrices):
            v = values[(m, label)]
            xpos = xs[i] + offset
            if v is None:
                if states[(m, label)] == "error":
                    y = floor * 1.12 if log_y else max_val * 0.015
                    ax.text(
                        xpos,
                        y,
                        "ERR",
                        rotation=90,
                        fontsize=5.6,
                        color="#B22222",
                        ha="center",
                        va="bottom",
                        fontweight="bold",
                    )
                continue
            if log_y:
                y_text = max(v, floor * 1.01) * 1.03
                va = "bottom"
            else:
                y_text = v + max_val * 0.012
                va = "bottom"
            ax.text(
                xpos,
                y_text,
                "%.2f" % v,
                rotation=90,
                fontsize=5.7,
                color="#333333",
                ha="center",
                va=va,
            )

    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(matrices, fontsize=9)
    ax.set_xlabel("Matrix")
    ylabel = "Speedup vs L0 (median_ms_L0 / median_ms_config)"
    ax.set_ylabel(ylabel + (" - log scale" if log_y else ""))
    ax.set_title("")
    ax.grid(axis="x", visible=False)
    ax.legend(
        ncol=n_ser,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        fontsize=8.2,
        columnspacing=1.1,
        handlelength=1.4,
    )

    n_err = sum(1 for s in states.values() if s == "error")
    note = (
        "Speedup = t_L0 / t_config (medians of repeated runs). "
        "Dashed line = L0 baseline (1.0). "
        + (
            "ERR = driver returned status error; the bar is omitted."
            if n_err
            else "No error rows in this dataset."
        )
    )
    fig.suptitle(
        "SpMV speedup relative to L0 baseline (single thread; L3 at %d threads)" % l3_max,
        y=0.975,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.14)
    fig.text(0.008, 0.012, note, fontsize=7.2, color="#444444", ha="left", va="bottom")
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return {
        "matrices": matrices,
        "series": [s[0] for s in series],
        "errors": n_err,
        "max_speedup": max_val,
    }


def plot_scaling(rows: Sequence[dict], out_path: Path, dpi: int) -> dict:
    matrices = ordered_unique([r["matrix_id"] for r in rows])
    threads_all = l3_threads_for(rows)
    if not threads_all:
        raise SystemExit("plot_results: no L3 rows to plot thread scaling")
    colors = matrix_colors(matrices)
    x_pos = np.arange(len(threads_all), dtype=float)

    fig, ax_left = plt.subplots(figsize=(10.8, 6.2))
    ax_right = ax_left.twinx()
    ax_right.spines["top"].set_visible(False)
    ax_right.grid(False)

    max_speedup = 0.0
    max_bw = 0.0
    drawn = 0
    for m in matrices:
        base = l0_baseline(rows, m)
        sp_threads: List[int] = []
        sp_vals: List[float] = []
        bw_threads: List[int] = []
        bw_vals: List[float] = []
        for t in threads_all:
            row = lookup(rows, m, "L3", t)
            if row and row["ok"] and row["median_ms"] and row["median_ms"] > 0:
                if base is not None:
                    sp_threads.append(t)
                    sp_vals.append(base / row["median_ms"])
                if row["bw_gbs"] is not None:
                    bw_threads.append(t)
                    bw_vals.append(row["bw_gbs"])
        if not sp_threads and not bw_threads:
            continue
        drawn += 1
        color = colors[m]
        if sp_threads:
            x = [threads_all.index(t) for t in sp_threads]
            ax_left.plot(
                x,
                sp_vals,
                color=color,
                marker="o",
                markersize=5.0,
                linewidth=1.7,
                label=m,
                zorder=4,
            )
            max_speedup = max(max_speedup, max(sp_vals))
        if bw_threads:
            x = [threads_all.index(t) for t in bw_threads]
            ax_right.plot(
                x,
                bw_vals,
                color=color,
                marker="s",
                markersize=4.2,
                markerfacecolor="none",
                linestyle=":",
                linewidth=1.2,
                alpha=0.85,
                zorder=3,
            )
            max_bw = max(max_bw, max(bw_vals))

    if drawn == 0:
        raise SystemExit("plot_results: no valid L3 measurements for the scaling chart")
    if max_speedup <= 0:
        max_speedup = float(max(threads_all))

    # Ideal linear scaling reference: S = T (1x at one thread).
    ideal = np.array(threads_all, dtype=float)
    ax_left.plot(
        x_pos,
        ideal,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label="Ideal linear (S = T)",
        zorder=1,
    )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([str(t) for t in threads_all])
    ax_left.set_xlabel("OpenMP threads (L3)")
    ax_left.set_ylabel("Speedup vs L0 (left axis)")
    ax_right.set_ylabel("Effective bandwidth (GB/s, right axis)")
    ax_left.set_ylim(0.0, max(max_speedup * 1.18, 1.2))
    ax_right.set_ylim(0.0, max(max_bw * 1.18, 1.0))
    ax_left.set_title("OpenMP thread scaling of L3: speedup and effective bandwidth")

    matrix_handles = [
        Line2D([0], [0], color=colors[m], marker="o", markersize=4.5, linewidth=1.6, label=m)
        for m in matrices
        if any(lookup(rows, m, "L3", t) for t in threads_all)
    ]
    style_handles = [
        Line2D([0], [0], color="#444444", linewidth=1.6, label="Speedup (solid, left)"),
        Line2D(
            [0],
            [0],
            color="#444444",
            linestyle=":",
            marker="s",
            markerfacecolor="none",
            linewidth=1.2,
            label="Bandwidth (dotted, right)",
        ),
        Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.2, label="Ideal linear (S = T)"),
    ]
    fig.legend(
        handles=matrix_handles + style_handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.085),
        fontsize=7.6,
        columnspacing=1.0,
        handlelength=1.6,
    )
    note = (
        "Medians of repeated runs from raw.csv. Speedup is relative to the same matrix's "
        "single-thread L0; bandwidth uses the driver's bytes_moved model."
    )
    fig.text(0.008, 0.012, note, fontsize=7.2, color="#444444", ha="left", va="bottom")
    fig.subplots_adjust(left=0.085, right=0.915, top=0.90, bottom=0.31)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return {"threads": threads_all, "max_speedup": max_speedup, "max_bw_gbs": max_bw}


def plot_roofline(
    rows: Sequence[dict],
    out_path: Path,
    dpi: int,
    stream_gbs: Optional[float],
    peak_gflops: Optional[float],
) -> dict:
    matrices = ordered_unique([r["matrix_id"] for r in rows])
    colors = matrix_colors(matrices)
    l3_max = max(l3_threads_for(rows)) if l3_threads_for(rows) else 1

    points = []
    for row in rows:
        if not row["ok"]:
            continue
        nnz = row.get("nnz")
        bytes_moved = row.get("bytes_moved")
        gflops = row.get("gflops")
        if not nnz or not bytes_moved or gflops is None:
            continue
        ai = 2.0 * nnz / bytes_moved
        if ai <= 0 or gflops <= 0:
            continue
        points.append(
            {
                "matrix": row["matrix_id"],
                "config": row["config"],
                "threads": row["threads"],
                "ai": ai,
                "gflops": gflops,
                "bw_gbs": row.get("bw_gbs"),
            }
        )
    if not points:
        raise SystemExit("plot_results: no valid points for the Roofline chart")

    if stream_gbs is not None and stream_gbs > 0:
        bw_ceiling = float(stream_gbs)
        bw_source = "STREAM measured bandwidth"
    else:
        candidates = [p for p in points if p["config"] == "L3" and p["threads"] == l3_max]
        if not candidates:
            candidates = points
        best = max(candidates, key=lambda p: p["bw_gbs"] or 0.0)
        bw_ceiling = float(best["bw_gbs"] or 0.0)
        bw_source = "L3@%dT max measured BW (%s), STREAM proxy" % (l3_max, best["matrix"])
    if bw_ceiling <= 0:
        raise SystemExit("plot_results: could not determine a memory-bandwidth ceiling")

    xs = [p["ai"] for p in points]
    ys = [p["gflops"] for p in points]
    x_min, x_max = min(xs) * 0.7, max(xs) * 1.45
    y_min, y_max = min(ys) * 0.65, max(ys) * 2.2
    if peak_gflops:
        y_max = max(y_max, peak_gflops * 2.0)

    fig, ax = plt.subplots(figsize=(10.2, 6.6))
    ax.set_xscale("log")
    ax.set_yscale("log")

    for p in points:
        ax.scatter(
            p["ai"],
            p["gflops"],
            s=34,
            color=colors[p["matrix"]],
            marker=CONFIG_MARKERS.get(p["config"], "o"),
            edgecolors="white",
            linewidths=0.5,
            alpha=0.92,
            zorder=3,
        )

    x_grid = np.logspace(np.log10(x_min), np.log10(x_max), 200)
    ax.plot(
        x_grid,
        bw_ceiling * x_grid,
        color="#111111",
        linewidth=1.8,
        label="Memory roof: %.2f GB/s x AI (%s)" % (bw_ceiling, bw_source),
        zorder=2,
    )

    if peak_gflops:
        ax.axhline(
            peak_gflops,
            color="#8B1A1A",
            linestyle="--",
            linewidth=1.4,
            label="Compute roof: %.1f GFLOP/s (measured FMA)" % peak_gflops,
            zorder=2,
        )
        ridge = peak_gflops / bw_ceiling
        ax.axvline(ridge, color="#8B1A1A", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
        if x_min < ridge < x_max:
            ax.text(
                ridge * 1.08,
                y_min * 3.0,
                "ridge\n%.1f FLOP/B" % ridge,
                fontsize=7.2,
                color="#8B1A1A",
                ha="left",
                va="bottom",
            )
        else:
            ax.text(
                0.985,
                0.80,
                "ridge = P/B ~ %.1f FLOP/byte\n(well to the right of this axis)" % ridge,
                transform=ax.transAxes,
                fontsize=7.2,
                color="#8B1A1A",
                ha="right",
                va="top",
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte) = 2 x nnz / bytes_moved")
    ax.set_ylabel("Measured throughput (GFLOP/s)")
    ax.set_title("Roofline: measured SpMV throughput vs arithmetic intensity")

    matrix_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors[m],
            markeredgecolor="white",
            markersize=8,
            label=m,
        )
        for m in matrices
        if any(p["matrix"] == m for p in points)
    ]
    legend1 = ax.legend(
        handles=matrix_handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.80),
        title="Matrix (colour)",
        fontsize=7.4,
        title_fontsize=7.8,
        handletextpad=0.4,
        borderpad=0.5,
    )
    ax.add_artist(legend1)

    config_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="#666666",
            markeredgecolor="white",
            markersize=7,
            label=cfg,
        )
        for cfg, marker in CONFIG_MARKERS.items()
        if any(p["config"] == cfg for p in points)
    ]
    roof_handles = [
        Line2D([0], [0], color="#111111", linewidth=1.8, label="Memory roof"),
    ]
    if peak_gflops:
        roof_handles.append(
            Line2D(
                [0],
                [0],
                color="#8B1A1A",
                linestyle="--",
                linewidth=1.4,
                label="Compute roof",
            )
        )
    legend2 = ax.legend(
        handles=config_handles + roof_handles,
        loc="lower right",
        title="Config (marker) and roofs",
        fontsize=7.2,
        title_fontsize=7.6,
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.4,
        borderpad=0.5,
    )
    legend2.set_zorder(5)

    note_line1 = "Memory roof: %.2f GB/s x AI (%s)." % (bw_ceiling, bw_source)
    if peak_gflops:
        note_line1 += " Compute roof: %.1f GFLOP/s (measured 4-thread FMA)." % peak_gflops
    note = (
        note_line1
        + "\nPoints: every ok row of raw.csv (L3 once per thread count); "
        "M1 is cache-resident, so its points can lie above the DRAM roof."
    )
    fig.text(0.008, 0.012, note, fontsize=6.9, color="#444444", ha="left", va="bottom")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.155)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return {
        "points": len(points),
        "bw_ceiling_gbs": bw_ceiling,
        "bw_source": bw_source,
        "peak_gflops": peak_gflops,
        "ai_range": (min(xs), max(xs)),
        "gflops_range": (min(ys), max(ys)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot speedup, thread-scaling and Roofline charts from raw.csv"
    )
    parser.add_argument(
        "--raw",
        default="../spmvbench-docs/results/raw.csv",
        help="raw measurement CSV (default: ../spmvbench-docs/results/raw.csv)",
    )
    parser.add_argument(
        "--out",
        default="../spmvbench-docs/figures",
        help="output directory for PNG files (default: ../spmvbench-docs/figures)",
    )
    parser.add_argument(
        "--stream-gbs",
        type=float,
        default=None,
        help="measured STREAM bandwidth ceiling in GB/s; if omitted, use the "
        "highest measured L3@max-threads bandwidth as a proxy",
    )
    parser.add_argument(
        "--peak-gflops",
        type=float,
        default=None,
        help="optional measured FMA compute ceiling in GFLOP/s for the Roofline",
    )
    parser.add_argument(
        "--log-y",
        action="store_true",
        help="use a logarithmic y axis in fig_speedup.png",
    )
    parser.add_argument("--dpi", type=int, default=150, help="PNG resolution (default: 150)")
    args = parser.parse_args(argv)

    raw_path = Path(args.raw)
    if not raw_path.is_file():
        raise SystemExit("plot_results: raw CSV not found: %s" % raw_path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_raw(raw_path)
    if not any(r["ok"] for r in rows):
        raise SystemExit("plot_results: no rows with status=ok in %s" % raw_path)

    apply_style()
    speedup_info = plot_speedup(rows, out_dir / "fig_speedup.png", args.dpi, args.log_y)
    scaling_info = plot_scaling(rows, out_dir / "fig_scaling.png", args.dpi)
    roofline_info = plot_roofline(
        rows, out_dir / "fig_roofline.png", args.dpi, args.stream_gbs, args.peak_gflops
    )

    print("read %d rows from %s" % (len(rows), raw_path))
    print(
        "fig_speedup.png : matrices=%s series=%s max_speedup=%.3f errors=%d"
        % (
            ",".join(speedup_info["matrices"]),
            ",".join(speedup_info["series"]),
            speedup_info["max_speedup"],
            speedup_info["errors"],
        )
    )
    print(
        "fig_scaling.png : threads=%s max_speedup=%.3f max_bw=%.1f GB/s"
        % (
            ",".join(str(t) for t in scaling_info["threads"]),
            scaling_info["max_speedup"],
            scaling_info["max_bw_gbs"],
        )
    )
    print(
        "fig_roofline.png: points=%d bw_ceiling=%.2f GB/s (%s) peak=%s AI=[%.4f, %.4f] "
        "GFLOP/s=[%.3f, %.3f]"
        % (
            roofline_info["points"],
            roofline_info["bw_ceiling_gbs"],
            roofline_info["bw_source"],
            ("%.1f" % roofline_info["peak_gflops"]) if roofline_info["peak_gflops"] else "none",
            roofline_info["ai_range"][0],
            roofline_info["ai_range"][1],
            roofline_info["gflops_range"][0],
            roofline_info["gflops_range"][1],
        )
    )
    print("written to %s" % out_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("plot_results: interrupted", file=sys.stderr)
        sys.exit(130)
