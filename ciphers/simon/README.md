# Simon32 Exact Tools

This folder has the exact Simon32/64 code for libfwht.

Files:

- `simon32_exact.h`: public API
- `simon32_exact.c`: exact linear and differential-linear core
- `test_simon32_exact.c`: self-test
- `simon32_linear_sweep.py`: sweep fixed input masks, fixed output masks, or one selected side
- `simon32_dl_sweep.py`: sweep fixed input differences

## Cipher

SIMON 32/64 is a 32-bit block cipher with a 64-bit key from the SIMON/SPECK family (Beaulieu et al., NSA 2013).

- Block: 32 bits (two 16-bit words x, y)
- Key: 64 bits (four 16-bit key words, loaded little-endian)
- Rounds: 32
- Round function: (x, y) → (y ⊕ f(x) ⊕ k_i, x), where f(x) = (S¹x ∧ S⁸x) ⊕ S²x
- Key schedule: z_0 sequence, key constant c = 0xFFFC

Test vector (from the original paper):

```
Key:        1918 1110 0908 0100
Plaintext:  6565 6877
Ciphertext: c69b e9bb
```

## Build

From `code/fwht`:

```bash
make test-simon32 NO_CUDA=1
make simon32-linear NO_CUDA=1
make simon32-dl NO_CUDA=1
```

For CUDA-enabled builds:

```bash
make simon32-linear USE_CUDA=1
make simon32-dl USE_CUDA=1
```

The `simon32-linear` target also builds `build/simon32_linear_sweep`, and `simon32-dl`
also builds `build/simon32_dl_sweep`.

When a GPU-capable backend is selected together with `--codebook`, the requested
forward or inverse Simon32 codebook is constructed by a CUDA grid-stride kernel
from the regular expanded round keys, then copied into the existing exact-analysis
buffer. The truth-table/histogram routines remain the standalone C implementation.

## Self-Test

```bash
./build/test_simon32_exact
```

## Linear Tool

Show the plan only:

```bash
./build/simon32_linear \
  --rounds 5 \
  --key 0x1918111009080100 \
  --output-mask 0x00000003 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random master keys:

```bash
./build/simon32_linear \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --output-mask 0x00000003 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/simon32_linear \
  --rounds 5 \
  --key 0x1918111009080100 \
  --output-mask 0x00000003 \
  --top 8 \
  --force
```

## DL Tool

Show the plan only:

```bash
./build/simon32_dl \
  --rounds 5 \
  --key 0x1918111009080100 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random master keys:

```bash
./build/simon32_dl \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/simon32_dl \
  --rounds 5 \
  --key 0x1918111009080100 \
  --input-difference 0x00000001 \
  --top 8 \
  --force
```

## Sweep Scripts

The Python sweep drivers now prefer the shared-process backends when they are available:

- `build/simon32_linear_sweep`
- `build/simon32_dl_sweep`

Those backends keep a small chunk of full `2^32` spectra in one process so that key
schedules and optional forward codebooks can be reused across several selectors. The old
single-query binaries are still used as a fallback when the sweep backend is missing.

Use `--chunk-size` on the Python drivers if you want to override the backend's automatic
chunk selection.

Linear sweep:

```bash
python3 ciphers/simon/simon32_linear_sweep.py \
  --rounds 5 \
  --key 0x1918111009080100 \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

By default this runs both the fixed-input-mask sweep and the fixed-output-mask sweep.
Each CSV row is one top result for one fixed mask. This writes:

- `simon32_5r_key_1918111009080100_linear_fixed_input_masks_top5.csv`
- `simon32_5r_key_1918111009080100_linear_fixed_output_masks_top5.csv`

If you only want one side, add `--fixed-side input` or `--fixed-side output`.
For example, this runs only the fixed-output-mask sweep:

```bash
python3 ciphers/simon/simon32_linear_sweep.py \
  --rounds 5 \
  --key 0x1918111009080100 \
  --fixed-side output \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

Many-key linear sweep:

```bash
python3 ciphers/simon/simon32_linear_sweep.py \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

This uses the same random key sample for every fixed mask in the sweep. By default it writes both:

- `simon32_5r_256keys_seed_0000000000001234_linear_fixed_input_masks_top5.csv`
- `simon32_5r_256keys_seed_0000000000001234_linear_fixed_output_masks_top5.csv`

DL sweep:

```bash
python3 ciphers/simon/simon32_dl_sweep.py \
  --rounds 5 \
  --key 0x1918111009080100 \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

Each CSV row is one top nontrivial output-mask result for one fixed input difference.
The zero output mask is excluded because its differential-linear coefficient is identically one.
This writes:

- `simon32_5r_key_1918111009080100_dl_fixed_input_differences_top5.csv`

Many-key DL sweep:

```bash
python3 ciphers/simon/simon32_dl_sweep.py \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

This uses the same random key sample for every fixed input difference in the sweep. It writes:

- `simon32_5r_256keys_seed_0000000000001234_dl_fixed_input_differences_top5.csv`

## GPU Backend Notes

- The Simon GPU tools currently run on CUDA device 0 (fixed).
- The `--gpu-device` option was removed from `build/simon32_dl`, `build/simon32_dl_sweep`, and `build/simon32_linear_sweep`.
- If you need a different physical GPU, use process-level isolation such as `CUDA_VISIBLE_DEVICES`.
- The exact DL GPU sweep path builds derivative histograms as pair counts in `uint32`, then expands to `double` before FWHT. This keeps the result exact while reducing histogram atomic bandwidth.
- In many-key RMS mode, scaling is applied once in the final RMS kernel; this is algebraically equivalent to scaling each key before accumulation.

Direct GPU sweep examples:

```bash
./build/simon32_dl_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --backend gpu \
  --chunk-size 1 \
  --top 5 \
  --csv-output ciphers/simon/results/dl_r10_gpu.csv \
  --force
```

```bash
./build/simon32_linear_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --fixed-side output \
  --backend gpu \
  --chunk-size 1 \
  --top 5 \
  --csv-output ciphers/simon/results/linear_r10_gpu.csv \
  --force
```

## Note

The full exact linear and DL runs use a `2^32` double buffer. That is about 32 GiB for the spectrum alone.
For many keys, the tools keep one more `2^32` double array for the running sum of squares, so the minimum becomes about 64 GiB before any codebook.
For the DL GPU sweep backend, there is also a temporary `uint32` pair-count buffer of length `2^32` (about 16 GiB per active chunk) used before FWHT.
