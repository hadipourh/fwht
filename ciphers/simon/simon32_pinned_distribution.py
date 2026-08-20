#!/usr/bin/env python3
"""Sample and plot the best SIMON32 linear or DL sweep result over fresh keys."""

import argparse
import csv
import re
import shlex
import subprocess
import sys
from pathlib import Path


POWER_OF_TWO_RE = re.compile(r"^([+-]?)(?:2\^\(([-+]?\d+(?:\.\d+)?)\))$")


def parse_int(value: str) -> int:
    return int(value, 0)


def parse_metric(value: str) -> float:
    value = value.strip()
    if value == "0":
        return 0.0
    match = POWER_OF_TWO_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"expected a power-of-two metric, got {value!r}")
    magnitude = 2.0 ** float(match.group(2))
    return -magnitude if match.group(1) == "-" else magnitude


def infer_selection_mode(row: dict[str, str]) -> str:
    mode = row.get("discovery_mode", "")
    if mode in ("rms", "stable", "lower-tail"):
        return mode
    if row.get("metric_name") == "mean_abs_minus_stddev":
        return "stable"
    if row.get("metric_name") == "rms":
        return "rms"
    if row.get("metric_name") == "lower_tail_mean_abs":
        return "lower-tail"
    raise ValueError("sweep CSV does not contain a stable, RMS, or lower-tail ranking")


def select_best_row(path: Path, requested_mode: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("sweep CSV has no header")
        fields = set(reader.fieldnames)

        if {"fixed_side", "fixed_mask_hex", "free_mask_hex"}.issubset(fields):
            kind = "linear"
            required = {
                "rounds", "fixed_side", "fixed_mask_hex", "free_mask_hex",
                "metric_name", "metric_pow2",
            }
        elif {"fixed_input_difference_hex", "output_mask_hex"}.issubset(fields):
            kind = "dl"
            required = {
                "rounds", "fixed_input_difference_hex", "output_mask_hex",
                "metric_name", "metric_pow2",
            }
        else:
            raise ValueError("CSV is not a SIMON32 linear or differential-linear ranking")

        missing = required - fields
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

        candidates: list[tuple[float, int, dict[str, str]]] = []
        selected_mode: str | None = None
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            mode = infer_selection_mode(row)
            if requested_mode != "auto" and mode != requested_mode:
                continue
            if selected_mode is None:
                selected_mode = mode
            elif selected_mode != mode:
                raise ValueError("sweep CSV mixes discovery ranking modes")
            if mode == "stable" and row["metric_name"] != "mean_abs_minus_stddev":
                raise ValueError("stable row does not use mean_abs_minus_stddev")
            if mode == "rms" and row["metric_name"] != "rms":
                raise ValueError("RMS row does not use rms")
            if mode == "lower-tail" and row["metric_name"] != "lower_tail_mean_abs":
                raise ValueError("lower-tail row does not use lower_tail_mean_abs")
            if kind == "dl" and parse_int(row["output_mask_hex"]) == 0:
                continue
            try:
                score = parse_metric(row["metric_pow2"])
            except ValueError:
                continue
            candidates.append((score, line_number, row))

    if not candidates:
        expected = requested_mode if requested_mode != "auto" else "stable, RMS, or lower-tail"
        raise ValueError(f"sweep CSV has no usable {expected} result rows")

    _, _, selected = max(candidates, key=lambda item: (item[0], -item[1]))
    selected["_kind"] = kind
    selected["_selection_mode"] = infer_selection_mode(selected)
    return selected


def selected_masks(selected: dict[str, str]) -> tuple[str, str]:
    if selected["_kind"] == "dl":
        return selected["fixed_input_difference_hex"], selected["output_mask_hex"]
    if selected["fixed_side"] == "input":
        return selected["fixed_mask_hex"], selected["free_mask_hex"]
    return selected["free_mask_hex"], selected["fixed_mask_hex"]


def build_sample_command(root: Path,
                         selected: dict[str, str],
                         key_count: int,
                         seed: int,
                         gpu_device: int,
                         output_path: Path,
                         verbose: bool) -> list[str]:
    input_value, output_mask = selected_masks(selected)
    common = [
        "--rounds", selected["rounds"],
        "--num-keys", str(key_count),
        "--seed", f"0x{seed:016x}",
        "--gpu-device", str(gpu_device),
        "--csv-out", str(output_path),
    ]

    if selected["_kind"] == "linear":
        command = [
            str(root / "build" / "simon32_linear"),
            *common,
            "--input-mask", input_value,
            "--output-mask", output_mask,
            "--allow-any-mask",
        ]
    else:
        command = [
            str(root / "build" / "simon32_dl"),
            *common,
            "--input-difference", input_value,
            "--output-mask", output_mask,
            "--backend", "gpu",
            "--allow-any-difference",
        ]
    if verbose:
        command.append("--verbose")
    return command


def add_selection_metadata(path: Path, selected: dict[str, str], sweep_csv: Path) -> None:
    existing = path.read_text(encoding="utf-8")
    tail_metadata = ""

    if selected["_selection_mode"] == "lower-tail":
        tail_metadata = (
            f" selection_tail_fraction={selected.get('tail_fraction', '?')}"
            f" selection_tail_key_count={selected.get('tail_key_count', '?')}"
        )
    metadata = (
        f"# selection_mode={selected['_selection_mode']} "
        f"selection_metric={selected['metric_name']} "
        f"selection_score={selected['metric_pow2']} "
        f"selection_rank={selected.get('rank', '?')} "
        f"selection_sweep_csv={sweep_csv.name}{tail_metadata}\n"
    )
    path.write_text(metadata + existing, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Select the strongest stable, RMS, or lower-tail SIMON32 sweep row, sample the pinned "
            "pair over fresh GPU keys, and generate its distribution figure."
        )
    )
    parser.add_argument("--sweep-csv", required=True, type=Path)
    parser.add_argument("--selection-mode",
                        choices=("auto", "stable", "rms", "lower-tail"),
                        default="auto")
    parser.add_argument("--num-keys", type=int, default=10000)
    parser.add_argument("--seed", required=True, type=parse_int)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--figure-out", type=Path,
                        help="output figure base path, without an extension")
    parser.add_argument("--bins", type=int, default=45)
    parser.add_argument("--no-kde", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.num_keys <= 1:
        parser.error("--num-keys must be greater than one for a distribution")
    if not 0 <= args.seed <= (1 << 64) - 1:
        parser.error("--seed must fit in 64 bits")
    if args.gpu_device < 0:
        parser.error("--gpu-device must be non-negative")
    if args.bins <= 0:
        parser.error("--bins must be positive")

    sweep_csv = args.sweep_csv.resolve()
    if not sweep_csv.is_file():
        parser.error(f"missing sweep CSV: {sweep_csv}")
    try:
        selected = select_best_row(sweep_csv, args.selection_mode)
    except ValueError as error:
        parser.error(str(error))

    root = Path(__file__).resolve().parents[2]
    output_path = (args.csv_out or sweep_csv.with_name(
        f"{sweep_csv.stem}_{selected['_kind']}_distribution_"
        f"{args.num_keys}keys_seed_{args.seed:016x}.csv"
    )).resolve()
    figure_base = (args.figure_out or output_path.with_suffix("")).resolve()
    sample_command = build_sample_command(root, selected, args.num_keys, args.seed,
                                          args.gpu_device, output_path, args.verbose)
    plot_command = [
        sys.executable,
        str(root / "tools" / "plot_pinned_distribution.py"),
        str(output_path),
        "--out", str(figure_base),
        "--bins", str(args.bins),
    ]
    if args.no_kde:
        plot_command.append("--no-kde")

    input_value, output_mask = selected_masks(selected)
    print(f"Selected {selected['_kind']} {selected['_selection_mode']} row:")
    print(f"  rounds:           {selected['rounds']}")
    print(f"  input selector:   {input_value}")
    print(f"  output mask:      {output_mask}")
    print(f"  selection metric: {selected['metric_name']} = {selected['metric_pow2']}")
    if selected["_selection_mode"] == "lower-tail":
        print(f"  tail fraction:    {selected.get('tail_fraction', '?')}")
        print(f"  retained keys:    {selected.get('tail_key_count', '?')}")
    print(f"  sample CSV:       {output_path}")
    if not args.no_plot:
        print(f"  figure base:      {figure_base}")
    print("Sample command:")
    print(f"  {shlex.join(sample_command)}")
    if not args.no_plot:
        print("Plot command:")
        print(f"  {shlex.join(plot_command)}")

    if args.dry_run:
        return 0
    if not Path(sample_command[0]).is_file():
        target = "simon32-linear" if selected["_kind"] == "linear" else "simon32-dl"
        parser.error(f"missing {sample_command[0]}; rebuild with: make {target}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(sample_command, cwd=root, check=True)
        add_selection_metadata(output_path, selected, sweep_csv)
        if not args.no_plot:
            subprocess.run(plot_command, cwd=root, check=True)
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())