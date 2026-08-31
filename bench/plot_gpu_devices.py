#!/usr/bin/env python3
"""Render the two-device GPU throughput comparison as a PDF.

Both devices run the identical int32 sweep, so the curves are directly
comparable. Throughput uses the n*N operation convention of the paper.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_H200 = ROOT / "bench" / "h200_epyc9554_20260829" / "gpu_h200.csv"
DEFAULT_BLACKWELL = ROOT / "bench" / "rtxpro6000_epyc9534_20260830" / "gpu_rtxpro6000.csv"
DEFAULT_OUTPUT = ROOT / "draft" / "paper" / "figures" / "gpu_device_throughput.pdf"

# Same palette as the backend-scaling figure, so colour meaning stays stable.
COLORS = {"h200": "#8A6B3F", "blackwell": "#7A5058", "note": "#5F6B76", "grid": "#D8DEE3"}


def throughput(path: Path) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            exponent = int(row["log2_n"])
            seconds = float(row["libfwht_gpu_kernel_median_us_per_transform"]) * 1e-6
            xs.append(exponent)
            ys.append((exponent * (1 << exponent)) / seconds / 1e9)
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h200-csv", type=Path, default=DEFAULT_H200)
    parser.add_argument("--blackwell-csv", type=Path, default=DEFAULT_BLACKWELL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    h_x, h_y = throughput(args.h200_csv)
    b_x, b_y = throughput(args.blackwell_csv)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    figure.set_facecolor("white")
    axis.set_facecolor("white")

    # Mark the size at which the ordering reverses.
    crossover = next(e for e in h_x if dict(zip(b_x, b_y))[e] < dict(zip(h_x, h_y))[e] and e >= 20)
    axis.axvline(crossover, color=COLORS["note"], linewidth=0.8, linestyle=":", zorder=1)
    axis.annotate(
        f"ordering reverses\nat $2^{{{crossover}}}$",
        xy=(crossover, 60),
        xytext=(crossover - 5.6, 34),
        fontsize=7.6,
        color=COLORS["note"],
        ha="left",
        arrowprops={"arrowstyle": "-", "color": COLORS["note"], "linewidth": 0.7},
    )

    axis.plot(b_x, b_y, color=COLORS["blackwell"], linewidth=2.0, linestyle="--",
              marker="v", markersize=4.6, markerfacecolor="white", markeredgewidth=1.25,
              label="RTX PRO 6000 Blackwell (GDDR7)", zorder=3)
    axis.plot(h_x, h_y, color=COLORS["h200"], linewidth=2.1, linestyle="-",
              marker="^", markersize=4.6, markerfacecolor="white", markeredgewidth=1.3,
              label="NVIDIA H200 (HBM3e)", zorder=4)

    axis.set_yscale("log")
    axis.set_xlim(9.7, 30.3)
    axis.set_xticks(range(10, 31, 2))
    axis.set_xlabel(r"Transform size exponent $\log_2 N$", labelpad=5)
    axis.set_ylabel(r"Device-resident throughput (GOps/s)", labelpad=6)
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

    legend = axis.legend(loc="upper left", frameon=False, fontsize=8.1,
                         handlelength=2.7, labelspacing=0.45, borderaxespad=0.5)
    for handle in legend.legend_handles:
        handle.set_linewidth(2.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(figure)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
