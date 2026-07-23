#!/usr/bin/env python3
"""Select a KATAN32 sweep result and sample its pinned coefficient over random keys."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


POWER_OF_TWO_RE = re.compile(r"^2\^\(([-+]?\d+(?:\.\d+)?)\)$")


def parse_int(value: str) -> int:
    return int(value, 0)


def parse_power_of_two(value: str) -> float:
    match = POWER_OF_TWO_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"expected a nonzero power-of-two value, got {value!r}")
    return float(match.group(1))


def select_strongest_row(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("sweep CSV has no result rows")
    fields = set(rows[0])
    if "fixed_input_difference_hex" in fields and "output_mask_hex" in fields:
        kind = "dl"
        required = {
            "rounds",
            "start_round",
            "fixed_input_difference_hex",
            "output_mask_hex",
            "abs_metric_pow2",
        }
    elif {"fixed_side", "fixed_mask_hex", "free_mask_hex"}.issubset(fields):
        kind = "linear"
        required = {
            "rounds",
            "start_round",
            "fixed_side",
            "fixed_mask_hex",
            "free_mask_hex",
            "abs_metric_pow2",
        }
    else:
        raise ValueError("CSV is not a KATAN32 linear or differential-linear sweep result")
    missing = required - fields
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    candidates: list[tuple[float, int, dict[str, str]]] = []
    for index, row in enumerate(rows, start=2):
        try:
            exponent = parse_power_of_two(row["abs_metric_pow2"])
        except ValueError:
            continue
        if kind == "dl" and parse_int(row["output_mask_hex"]) == 0:
            continue
        candidates.append((exponent, -index, row))
    if not candidates:
        raise ValueError("sweep CSV contains no usable nontrivial result rows")

    _, _, selected = max(candidates)
    selected["_kind"] = kind
    return selected


def default_output_path(sweep_csv: Path, key_count: int, seed: int) -> Path:
    return sweep_csv.with_name(
        f"{sweep_csv.stem}_distribution_{key_count}keys_seed_{seed:016x}.csv"
    )


def build_command(root: Path,
                  selected: dict[str, str],
                  key_count: int,
                  seed: int,
                  backend: str,
                  output: Path,
                  verbose: bool) -> list[str]:
    kind = selected["_kind"]
    binary = root / "build" / ("katan32_dl" if kind == "dl" else "katan32_linear")
    command = [
        str(binary),
        "--rounds", selected["rounds"],
        "--start-round", selected["start_round"],
        "--num-keys", str(key_count),
        "--seed", f"0x{seed:016x}",
        "--backend", backend,
        "--csv-out", str(output),
        "--allow-any-mask",
    ]
    if kind == "dl":
        command.extend([
            "--input-difference", selected["fixed_input_difference_hex"],
            "--output-mask", selected["output_mask_hex"],
        ])
    elif selected["fixed_side"] == "input":
        command.extend([
            "--input-mask", selected["fixed_mask_hex"],
            "--output-mask", selected["free_mask_hex"],
        ])
    else:
        command.extend([
            "--input-mask", selected["free_mask_hex"],
            "--output-mask", selected["fixed_mask_hex"],
        ])
    if verbose:
        command.append("--verbose")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select the strongest KATAN32 sweep row and generate a per-key pinned distribution CSV."
    )
    parser.add_argument("--sweep-csv", required=True, type=Path)
    parser.add_argument("--num-keys", type=int, default=10000)
    parser.add_argument("--seed", required=True, type=parse_int)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--backend", choices=("auto", "cpu", "openmp", "gpu"), default="gpu")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.num_keys <= 0:
        parser.error("--num-keys must be positive")
    if args.seed < 0 or args.seed > (1 << 64) - 1:
        parser.error("--seed must fit in 64 bits")
    if not args.sweep_csv.is_file():
        parser.error(f"missing sweep CSV: {args.sweep_csv}")

    try:
        selected = select_strongest_row(args.sweep_csv)
    except ValueError as error:
        parser.error(str(error))

    root = Path(__file__).resolve().parents[2]
    output = args.csv_out or default_output_path(args.sweep_csv, args.num_keys, args.seed)
    command = build_command(root,
                            selected,
                            args.num_keys,
                            args.seed,
                            args.backend,
                            output,
                            args.verbose)
    print(f"Selected {selected['_kind']} row:")
    if selected["_kind"] == "dl":
        print(f"  input difference: {selected['fixed_input_difference_hex']}")
        print(f"  output mask:      {selected['output_mask_hex']}")
    else:
        print(f"  fixed side:       {selected['fixed_side']}")
        print(f"  fixed mask:       {selected['fixed_mask_hex']}")
        print(f"  free mask:        {selected['free_mask_hex']}")
    print(f"  magnitude:        {selected['abs_metric_pow2']}")
    print(f"  output CSV:       {output}")
    print("Command:")
    print("  " + " ".join(command))

    if args.dry_run:
        return 0
    if not Path(command[0]).is_file():
        parser.error(f"missing {command[0]}; rebuild with: make katan32-{selected['_kind']}")
    try:
        subprocess.run(command, cwd=root, check=True)
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())