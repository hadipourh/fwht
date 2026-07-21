#!/usr/bin/env python3
"""Render a Markdown table from fair host and LibFWHT-only GPU sboxU benchmarks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


HOST_COLUMNS = {
    "n",
    "log2_n",
    "batches_per_sample",
    "samples",
    "batch_size",
    "threads",
    "host_strategy",
    "timing_method",
    "sboxu_median_us_per_transform",
    "libfwht_median_us_per_transform",
    "libfwht_speed_ratio_median",
    "libfwht_speed_ratio_min",
    "libfwht_speed_ratio_max",
    "sboxu_commit",
    "correctness",
}

GPU_COLUMNS = {
    "n",
    "log2_n",
    "samples",
    "timing_method",
    "libfwht_gpu_kernel_median_us_per_transform",
    "sboxu_commit",
    "correctness",
}


def read_csv(path: Path, required_columns: set[str]) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"{path} is missing required columns: {missing_text}")
        return list(reader)


def render_table(host_rows: list[dict[str, str]], gpu_rows: list[dict[str, str]]) -> str:
    gpu_by_size = {int(row["n"]): row for row in gpu_rows}
    lines = [
        "| n | Host strategy | Workers | Batch | Samples | sboxU host median (us/transform) | LibFWHT host median (us/transform) | LibFWHT / sboxU paired throughput | LibFWHT GPU kernel median (us/transform) | LibFWHT GPU e2e median (us/transform) | Check |",
        "| --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | :-- |",
    ]

    for host in sorted(host_rows, key=lambda row: int(row["n"])):
        n = int(host["n"])
        gpu = gpu_by_size.get(n)
        gpu_time = "-"
        gpu_end_to_end_time = "-"
        gpu_check = "PASS"
        if gpu is not None:
            gpu_us = float(gpu["libfwht_gpu_kernel_median_us_per_transform"])
            gpu_time = f"{gpu_us:.3f}"
            end_to_end_us = gpu.get("libfwht_gpu_end_to_end_median_us_per_transform")
            if end_to_end_us:
                gpu_end_to_end_time = f"{float(end_to_end_us):.3f}"
            gpu_check = gpu["correctness"]

        check = "PASS" if host["correctness"] == "PASS" and gpu_check == "PASS" else "FAIL"
        speed_ratio = (
            f"{float(host['libfwht_speed_ratio_median']):.2f}x "
            f"[{float(host['libfwht_speed_ratio_min']):.2f}, "
            f"{float(host['libfwht_speed_ratio_max']):.2f}]"
        )
        lines.append(
            "| "
            f"$2^{{{host['log2_n']}}}$ | "
            f"{host['host_strategy']} | "
            f"{host['threads']} | "
            f"{host['batch_size']} | "
            f"{host['samples']} | "
            f"{float(host['sboxu_median_us_per_transform']):.3f} | "
            f"{float(host['libfwht_median_us_per_transform']):.3f} | "
            f"{speed_ratio} | "
            f"{gpu_time} | {gpu_end_to_end_time} | {check} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-csv", required=True, type=Path)
    parser.add_argument("--gpu-csv", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the Markdown table to this path instead of standard output.",
    )
    args = parser.parse_args()

    try:
        host_rows = read_csv(args.host_csv, HOST_COLUMNS)
        gpu_rows = read_csv(args.gpu_csv, GPU_COLUMNS)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    table = render_table(host_rows, gpu_rows)
    if args.output is None:
        print(table, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()