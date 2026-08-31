#!/usr/bin/env python3
"""Render the LibFWHT CPU, OpenMP, and GPU latency-scaling figure as a PDF."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CPU_OPENMP = ROOT / "bench" / "m4_macos_20260717" / "fwht_cpu_openmp_macos_m4_20260717.csv"
DEFAULT_GPU = ROOT / "bench" / "h200_epyc9554_20260829" / "gpu_h200.csv"
DEFAULT_OUTPUT = ROOT / "draft" / "paper" / "figures" / "fwht_backend_latency_scaling.pdf"

COLORS = {
    "cpu": "#2F5D7E",
    "openmp": "#4E726A",
    "gpu": "#8A6B3F",
    "gpu_e2e": "#7A5058",
    "note": "#5F6B76",
    "grid": "#D8DEE3",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require_columns(rows: list[dict[str, str]], columns: set[str], path: Path) -> None:
    if not rows:
        raise ValueError(f"{path} contains no benchmark rows")
    missing = columns - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-openmp-csv", type=Path, default=DEFAULT_CPU_OPENMP)
    parser.add_argument("--gpu-csv", type=Path, default=DEFAULT_GPU)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cpu_openmp_rows = read_csv(args.cpu_openmp_csv)
    gpu_rows = read_csv(args.gpu_csv)
    require_columns(
        cpu_openmp_rows,
        {"exponent", "cpu_median_us", "openmp_median_us"},
        args.cpu_openmp_csv,
    )
    require_columns(
        gpu_rows,
        {"log2_n", "libfwht_gpu_kernel_median_us_per_transform"},
        args.gpu_csv,
    )

    cpu_x = [int(row["exponent"]) for row in cpu_openmp_rows]
    cpu_y = [float(row["cpu_median_us"]) for row in cpu_openmp_rows]
    openmp_y = [float(row["openmp_median_us"]) for row in cpu_openmp_rows]
    gpu_x = [int(row["log2_n"]) for row in gpu_rows]
    gpu_y = [float(row["libfwht_gpu_kernel_median_us_per_transform"]) for row in gpu_rows]
    end_to_end_column = "libfwht_gpu_end_to_end_median_us_per_transform"
    has_end_to_end = all(end_to_end_column in row and row[end_to_end_column] for row in gpu_rows)
    gpu_end_to_end_y = [float(row[end_to_end_column]) for row in gpu_rows] if has_end_to_end else []

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(6.8, 3.85), layout="constrained")
    figure.set_facecolor("white")
    axis.set_facecolor("white")

    axis.plot(
        cpu_x,
        cpu_y,
        color=COLORS["cpu"],
        linewidth=2.0,
        marker="o",
        markersize=4.4,
        markerfacecolor="white",
        markeredgewidth=1.35,
        label="CPU, 1 core (Apple M4)",
        zorder=3,
    )
    axis.plot(
        cpu_x,
        openmp_y,
        color=COLORS["openmp"],
        linewidth=2.0,
        marker="s",
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=1.25,
        label="OpenMP, 10 workers (Apple M4)",
        zorder=3,
    )
    axis.plot(
        gpu_x,
        gpu_y,
        color=COLORS["gpu"],
        linewidth=2.1,
        marker="^",
        markersize=4.8,
        markerfacecolor="white",
        markeredgewidth=1.3,
        label="GPU kernel (NVIDIA H200)",
        zorder=4,
    )
    if has_end_to_end:
        axis.plot(
            gpu_x,
            gpu_end_to_end_y,
            color=COLORS["gpu_e2e"],
            linewidth=1.9,
            linestyle="--",
            marker="v",
            markersize=4.8,
            markerfacecolor="white",
            markeredgewidth=1.3,
            label="GPU H2D + kernel + D2H (NVIDIA H200)",
            zorder=4,
        )

    axis.set_yscale("log")
    axis.set_xlim(9.7, 30.3)
    axis.set_ylim(0.7, 5_000_000)
    axis.set_xticks(range(10, 31, 2))
    axis.set_xlabel(r"Transform size exponent $\log_2 N$", labelpad=5)
    axis.set_ylabel(r"Median latency per transform ($\mu$s)", labelpad=6)
    axis.grid(axis="y", which="major", color=COLORS["grid"], linewidth=0.7)
    axis.grid(axis="y", which="minor", color=COLORS["grid"], linewidth=0.35, alpha=0.65)
    axis.yaxis.set_minor_locator(LogLocator(base=10.0, subs=range(2, 10)))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(axis="both", which="major", direction="out", length=3.5, width=0.8)
    axis.tick_params(axis="y", which="minor", direction="out", length=2.0, width=0.55)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(COLORS["note"])
    axis.spines["bottom"].set_color(COLORS["note"])

    legend = axis.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.1,
        handlelength=2.7,
        labelspacing=0.45,
        borderaxespad=0.5,
    )
    for handle in legend.legend_handles:
        handle.set_linewidth(2.0)

    gpu_scope = (
        "GPU: kernel and H2D + kernel + D2H, NVIDIA H200"
        if has_end_to_end
        else "GPU: device-resident kernel, NVIDIA H200"
    )
    axis.text(
        0.985,
        0.035,
        f"CPU/OpenMP: host-resident, Apple M4\n{gpu_scope}",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=COLORS["note"],
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#F5F7F8", "edgecolor": "#C8D0D6", "linewidth": 0.6},
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(figure)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()