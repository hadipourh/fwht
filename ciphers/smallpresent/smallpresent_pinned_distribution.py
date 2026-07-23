#!/usr/bin/env python3
"""Select a SmallPRESENT sweep result and sample its pinned coefficient over random keys."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


POWER_OF_TWO_RE = re.compile(r"^\+?2\^\(([-+]?\d+(?:\.\d+)?)\)$")


def parse_int(value: str) -> int:
    return int(value, 0)


def parse_power_of_two(value: str) -> float:
    match = POWER_OF_TWO_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"expected a positive power-of-two value, got {value!r}")
    return float(match.group(1))


def select_strongest_row(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("sweep CSV has no result rows")
    required = {
        "ns",
        "rounds",
        "fixed_side",
        "fixed_mask_hex",
        "free_mask_hex",
        "metric_pow2",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    candidates: list[tuple[float, int, dict[str, str]]] = []
    for index, row in enumerate(rows, start=2):
        try:
            exponent = parse_power_of_two(row["metric_pow2"])
        except ValueError:
            continue
        if parse_int(row["fixed_mask_hex"]) == 0 or parse_int(row["free_mask_hex"]) == 0:
            continue
        candidates.append((exponent, -index, row))
    if not candidates:
        raise ValueError("sweep CSV contains no usable nontrivial result rows")

    _, _, selected = max(candidates)
    return selected


def default_output_path(sweep_csv: Path, key_count: int, seed: int) -> Path:
    return sweep_csv.with_name(
        f"{sweep_csv.stem}_distribution_{key_count}keys_seed_{seed:016x}.csv"
    )


def build_command(root: Path,
                  selected: dict[str, str],
                  key_count: int,
                  seed: int,
                  threads: int,
                  output: Path) -> list[str]:
    if selected["fixed_side"] == "input":
        input_mask = selected["fixed_mask_hex"]
        output_mask = selected["free_mask_hex"]
    elif selected["fixed_side"] == "output":
        input_mask = selected["free_mask_hex"]
        output_mask = selected["fixed_mask_hex"]
    else:
        raise ValueError(f"unsupported fixed_side: {selected['fixed_side']!r}")

    return [
        str(root / "build" / "smallpresent_linear"),
        "--ns", selected["ns"],
        "--rounds", selected["rounds"],
        "--input-mask", input_mask,
        "--output-mask", output_mask,
        "--num-keys", str(key_count),
        "--seed", f"0x{seed:016x}",
        "--threads", str(threads),
        "--csv-output", str(output),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select the strongest SmallPRESENT discovery row and generate a per-key pinned distribution CSV."
    )
    parser.add_argument("--sweep-csv", required=True, type=Path)
    parser.add_argument("--num-keys", type=int, default=100)
    parser.add_argument("--seed", required=True, type=parse_int)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.num_keys <= 0:
        parser.error("--num-keys must be positive")
    if args.seed < 0 or args.seed > (1 << 64) - 1:
        parser.error("--seed must fit in 64 bits")
    if args.threads < 0:
        parser.error("--threads must be non-negative")
    if not args.sweep_csv.is_file():
        parser.error(f"missing sweep CSV: {args.sweep_csv}")

    try:
        selected = select_strongest_row(args.sweep_csv)
        root = Path(__file__).resolve().parents[2]
        output = args.csv_out or default_output_path(args.sweep_csv, args.num_keys, args.seed)
        command = build_command(root,
                                selected,
                                args.num_keys,
                                args.seed,
                                args.threads,
                                output)
    except ValueError as error:
        parser.error(str(error))

    print("Selected linear row:")
    print(f"  ns:              {selected['ns']}")
    print(f"  rounds:          {selected['rounds']}")
    print(f"  fixed side:      {selected['fixed_side']}")
    print(f"  fixed mask:      {selected['fixed_mask_hex']}")
    print(f"  free mask:       {selected['free_mask_hex']}")
    print(f"  discovery mode:  {selected['discovery_mode']}")
    print(f"  metric:          {selected['metric_name']} = {selected['metric_pow2']}")
    print(f"  output CSV:      {output}")
    print("Command:")
    print("  " + " ".join(command))

    if args.dry_run:
        return 0
    if not Path(command[0]).is_file():
        parser.error("missing build/smallpresent_linear; rebuild with: make NO_CUDA=1 smallpresent-linear")
    try:
        subprocess.run(command, cwd=root, check=True)
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())