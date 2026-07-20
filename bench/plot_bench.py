#!/usr/bin/env python3
"""Summarize or plot paired scalar upstream-sboxU benchmark results.

The accepted schema is emitted by bench/compare_sboxu_fwht.cpp in --mode scalar.
GPU-only CSV files are intentionally rejected because sboxU has no GPU backend
and therefore cannot support a direct speedup plot.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib


REQUIRED_COLUMNS = {
    "n",
    "log2_n",
    "iterations",
    "samples",
    "sboxu_first_samples",
    "timing_method",
    "sboxu_scalar_median_s",
    "sboxu_scalar_min_s",
    "sboxu_scalar_max_s",
    "libfwht_cpu_median_s",
    "libfwht_cpu_min_s",
    "libfwht_cpu_max_s",
    "sboxu_scalar_median_us_per_transform",
    "libfwht_cpu_median_us_per_transform",
    "libfwht_speed_ratio_median",
    "libfwht_speed_ratio_min",
    "libfwht_speed_ratio_max",
    "sboxu_commit",
    "correctness",
}


def read_rows(csv_path: pathlib.Path) -> list[dict[str, object]]:
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fieldnames
        if missing:
            if "libfwht_gpu_packed_us_per_transform" in fieldnames:
                raise ValueError(
                    "GPU-only CSV files cannot be plotted against sboxU; "
                    "run --mode scalar for a direct CPU comparison"
                )
            missing_text = ", ".join(sorted(missing))
            raise ValueError(
                f"CSV uses an unsupported schema; missing: {missing_text}. "
                "Rerun compare_sboxu_fwht with --mode scalar."
            )

        rows = []
        for row in reader:
            rows.append(
                {
                    "n": int(row["n"]),
                    "log2_n": int(row["log2_n"]),
                    "iterations": int(row["iterations"]),
                    "samples": int(row["samples"]),
                    "sboxu_first_samples": int(row["sboxu_first_samples"]),
                    "sboxu_us": float(row["sboxu_scalar_median_us_per_transform"]),
                    "sboxu_min_us": 1e6 * float(row["sboxu_scalar_min_s"])
                    / int(row["iterations"]),
                    "sboxu_max_us": 1e6 * float(row["sboxu_scalar_max_s"])
                    / int(row["iterations"]),
                    "libfwht_us": float(row["libfwht_cpu_median_us_per_transform"]),
                    "libfwht_min_us": 1e6 * float(row["libfwht_cpu_min_s"])
                    / int(row["iterations"]),
                    "libfwht_max_us": 1e6 * float(row["libfwht_cpu_max_s"])
                    / int(row["iterations"]),
                    "speedup": float(row["libfwht_speed_ratio_median"]),
                    "speedup_min": float(row["libfwht_speed_ratio_min"]),
                    "speedup_max": float(row["libfwht_speed_ratio_max"]),
                    "commit": row["sboxu_commit"],
                    "correctness": row["correctness"],
                }
            )
    return sorted(rows, key=lambda row: int(row["n"]))


def print_table(rows: list[dict[str, object]]) -> None:
    if not rows:
        print("No rows available.")
        return

    commits = sorted({str(row["commit"]) for row in rows})
    print(f"sboxU commit: {', '.join(commits)}")
    header = (
        f"{'n':>10} {'log2(n)':>8} {'iters':>8} {'samples':>8} "
        f"{'sboxU median us/transform':>27} "
        f"{'LibFWHT median us/transform':>29} "
        f"{'paired throughput ratio':>29} {'check':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{int(row['n']):>10} {int(row['log2_n']):>8} "
            f"{int(row['iterations']):>8} {int(row['samples']):>8} "
            f"{float(row['sboxu_us']):>27.3f} "
            f"{float(row['libfwht_us']):>29.3f} "
            f"{float(row['speedup']):>9.2f} "
            f"[{float(row['speedup_min']):.2f}, {float(row['speedup_max']):.2f}] "
            f"{str(row['correctness']):>8}"
        )


def plot(rows: list[dict[str, object]], output: pathlib.Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; install it to enable plotting.")
        return

    if not rows:
        print("No rows available for plotting.")
        return

    sizes = [int(row["n"]) for row in rows]
    sboxu_times = [float(row["sboxu_us"]) for row in rows]
    libfwht_times = [float(row["libfwht_us"]) for row in rows]
    sboxu_errors = [
        [float(row["sboxu_us"]) - float(row["sboxu_min_us"]) for row in rows],
        [float(row["sboxu_max_us"]) - float(row["sboxu_us"]) for row in rows],
    ]
    libfwht_errors = [
        [float(row["libfwht_us"]) - float(row["libfwht_min_us"]) for row in rows],
        [float(row["libfwht_max_us"]) - float(row["libfwht_us"]) for row in rows],
    ]
    speedups = [float(row["speedup"]) for row in rows]
    speedups_min = [float(row["speedup_min"]) for row in rows]
    speedups_max = [float(row["speedup_max"]) for row in rows]

    figure, (time_axis, speedup_axis) = plt.subplots(
        2,
        1,
        figsize=(8, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.14},
    )
    time_axis.errorbar(
        sizes,
        sboxu_times,
        yerr=sboxu_errors,
        marker="o",
        capsize=3,
        label="sboxU scalar median/range",
    )
    time_axis.errorbar(
        sizes,
        libfwht_times,
        yerr=libfwht_errors,
        marker="s",
        linestyle="--",
        capsize=3,
        label="LibFWHT CPU median/range",
    )
    time_axis.set_ylabel("Time (microseconds/transform)")
    time_axis.set_title("Paired scalar Boolean WHT runtime - lower is better")
    time_axis.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    time_axis.legend()

    speedup_axis.fill_between(
        sizes,
        speedups_min,
        speedups_max,
        color="tab:green",
        alpha=0.2,
        label="observed paired range",
    )
    speedup_axis.plot(sizes, speedups, marker="o", color="tab:green", label="paired median")
    speedup_axis.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    speedup_axis.set_ylabel("Paired ratio: LibFWHT / sboxU")
    speedup_axis.set_xlabel("Transform size")
    speedup_axis.set_yscale("log")
    speedup_axis.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)

    speedup_axis.set_xticks(sizes)
    speedup_axis.set_xticklabels(
        [f"2^{int(math.log2(size))}" for size in sizes]
    )
    speedup_axis.legend()

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output)
    print(f"Wrote plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=pathlib.Path,
        default=pathlib.Path("build/compare_sboxu_fwht_scalar.csv"),
        help="Scalar benchmark CSV (default: build/compare_sboxu_fwht_scalar.csv)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("build/compare_sboxu_fwht_scalar.pdf"),
        help="Plot output path (default: build/compare_sboxu_fwht_scalar.pdf)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Print the summary without generating a plot.",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        parser.error(f"CSV file does not exist: {args.csv}")

    try:
        rows = read_rows(args.csv)
    except ValueError as error:
        parser.error(str(error))

    print_table(rows)
    if not args.no_plot:
        plot(rows, args.output)


if __name__ == "__main__":
    main()
