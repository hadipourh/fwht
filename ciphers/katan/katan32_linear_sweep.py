#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path


MAX_KEY = (1 << 80) - 1


def parse_integer(value: str) -> int:
    return int(value, 0)


def validate_key(value: int) -> int:
    if value < 0 or value > MAX_KEY:
        raise argparse.ArgumentTypeError("key must fit in 80 bits")
    return value


def key_arguments(args: argparse.Namespace) -> list[str]:
    if args.key is not None:
        return ["--key", f"0x{args.key:020x}"]
    return ["--num-keys", str(args.num_keys), "--seed", f"0x{args.seed:016x}"]


def output_name(args: argparse.Namespace, fixed_side: str) -> str:
    key_part = f"key_{args.key:020x}" if args.key is not None else f"{args.num_keys}keys_seed_{args.seed:016x}"
    selector_part = "_hw1" if args.selector_weight == "1" else ""
    return f"katan32_sr{args.start_round}_{args.rounds}r_{key_part}_linear_fixed_{fixed_side}{selector_part}_masks_top{args.top_k}.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run KATAN32 HW1/HW2 exact linear sweeps through libfwht.")
    parser.add_argument("--rounds", required=True, type=int)
    parser.add_argument("--start-round", type=int, default=0)
    parser.add_argument("--key", type=lambda value: validate_key(parse_integer(value)))
    parser.add_argument("--num-keys", type=int)
    parser.add_argument("--seed", type=parse_integer)
    parser.add_argument("--selector-weight", choices=("1", "1-2"), default="1-2")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--codebook", action="store_true")
    parser.add_argument("--backend", choices=("auto", "cpu", "openmp", "gpu"), default="auto")
    parser.add_argument("--unsafe-memory", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.rounds <= 254 or not 0 <= args.start_round <= 253 or args.start_round + args.rounds > 254:
        parser.error("start-round + rounds must be in [1, 254]")
    if args.top_k <= 0 or args.chunk_size <= 0 or args.threads < 0:
        parser.error("top-k and chunk-size must be positive; threads must be non-negative")
    if (args.key is None) == (args.num_keys is None):
        parser.error("choose exactly one of --key or --num-keys")
    if args.num_keys is not None:
        if args.num_keys <= 0:
            parser.error("num-keys must be positive")
        if args.seed is None:
            parser.error("--seed is required with --num-keys")
        if args.seed < 0 or args.seed > (1 << 64) - 1:
            parser.error("seed must fit in 64 bits")
    elif args.seed is not None:
        parser.error("--seed requires --num-keys")

    fwht_root = Path(__file__).resolve().parents[2]
    binary = fwht_root / "build" / "katan32_linear_sweep"
    if not binary.is_file():
        parser.error("missing build/katan32_linear_sweep; run: make katan32-linear-sweep NO_CUDA=1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fixed_side in ("input", "output"):
        output = args.output_dir / output_name(args, fixed_side)
        command = [
            str(binary),
            "--rounds", str(args.rounds),
            "--start-round", str(args.start_round),
            *key_arguments(args),
            "--fixed-side", fixed_side,
            "--selector-weight", args.selector_weight,
            "--csv-output", str(output),
            "--top", str(args.top_k),
            "--chunk-size", str(args.chunk_size),
            "--threads", str(args.threads),
            "--backend", args.backend,
        ]
        if args.codebook:
            command.append("--codebook")
        if args.unsafe_memory:
            command.append("--unsafe-memory")
        if args.dry_run:
            command.append("--dry-run")
        else:
            command.append("--force")
        subprocess.run(command, cwd=fwht_root, check=True)
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        print(f"KATAN32 linear sweep failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode)