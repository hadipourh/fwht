# Simon32 Exact Tools

This folder has the exact Simon32/64 code for libfwht.

Files:

- `simon32_exact.h`: public API
- `simon32_exact.c`: exact linear and differential-linear core
- `test_simon32_exact.c`: self-test
- `simon32_linear_sweep.py`: sweep fixed input and output masks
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

When `nvcc` is installed and usable, libfwht enables CUDA automatically. Build
without `NO_CUDA=1`:

```bash
make test-simon32
make simon32-linear
make simon32-dl
```

The `simon32-linear` target also builds `build/simon32_linear_sweep`, and `simon32-dl`
also builds `build/simon32_dl_sweep`.

For tools that accept `--backend`, select `gpu` explicitly or use `auto` to
choose the available CUDA FWHT backend. Together with `--codebook`, the requested
forward or inverse Simon32 codebook is constructed by a CUDA grid-stride kernel
from the regular expanded round keys, then copied into the existing exact-analysis
buffer. The truth-table and histogram routines remain the standalone C
implementation.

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

Each CSV row is one top result for one fixed mask. This writes:

- `simon32_5r_key_1918111009080100_linear_fixed_input_masks_top5.csv`
- `simon32_5r_key_1918111009080100_linear_fixed_output_masks_top5.csv`

Many-key linear sweep:

```bash
python3 ciphers/simon/simon32_linear_sweep.py \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --chunk-size 2 \
  --output-dir ./build/simon_runs
```

This uses the same random key sample for every fixed mask in the sweep. It writes:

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

## Discovery Modes And Auxiliary Outputs

`build/simon32_linear_sweep` and `build/simon32_dl_sweep` accept `--discovery-mode rms|stable`.
`rms` is the default and ranks the root mean square over discovery keys.
`stable` ranks mean absolute correlation minus its sample standard deviation.
Stable mode requires at least two random keys.

The linear sweep also accepts `--selector-weight 1|1-2`. The default `1-2`
sweeps all 528 Hamming-weight-one/two fixed masks; `1` restricts it to the 32
Hamming-weight-one masks.

Pass either `--zc-csv-output PATH` or `--v2-csv-output PATH` to enable the
auxiliary exact-discovery outputs. The omitted path is derived from the primary
CSV as `_zc.csv` or `_v2_top.csv`; `--v2-top N` controls the number of divisibility
candidates retained. Each ZC row is zero for every tested key. Each `$v_2$` row
reports the minimum 2-adic valuation of its nonzero raw Walsh numerators and
the number of keys above that minimum; an all-zero pair is ZC-only.

These outputs retain a packed ZC bitmap plus two one-byte valuation arrays per
active selector, about 8.5 GiB at the full `2^32` domain, so they are opt-in.
Auxiliary discovery supports at most 255 keys per run because the count-at-floor
state is one byte. Unlike Speck32/KATAN32, Simon32's `--backend gpu` only
accelerates codebook construction (there is no on-device sweep/discovery
pipeline yet), so discovery mode and the auxiliary outputs work the same way
under every backend.

## GPU Backend Notes

- `build/simon32_dl`, `build/simon32_linear_sweep`, and
  `build/simon32_dl_sweep` accept `--backend auto|cpu|openmp|gpu`.
- CUDA codebook construction uses device 0. Use `CUDA_VISIBLE_DEVICES` to select
  a different physical GPU before launching a tool.
- With `--codebook` and a GPU-capable backend, CUDA builds the needed map on
  device. Linear fixed-input searches use an inverse map; linear fixed-output
  and DL fixed-input searches use a forward map.
- The completed map is copied to the host exact-analysis buffer. Host-side
  truth-table or derivative construction is then transformed by libfwht's
  selected backend, including the generic CUDA FWHT backend when requested.
- Pinned-pair queries do not allocate a codebook or invoke the FWHT.

The full $2^{32}$ codebook is 16 GiB on both host and device. Full-spectrum
requests additionally need the documented 32 GiB host spectrum, plus enough
device memory for the generic CUDA FWHT working buffers.

Direct GPU codebook sweep examples:

```bash
./build/simon32_dl_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --backend gpu \
  --codebook \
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
  --codebook \
  --chunk-size 1 \
  --top 5 \
  --csv-output ciphers/simon/results/linear_r10_gpu.csv \
  --force
```

## Note

The full exact linear and DL runs use a `2^32` double buffer. That is about 32 GiB for the spectrum alone.
For many keys, the tools keep one more `2^32` double array for the running sum of squares, so the minimum becomes about 64 GiB before any codebook.
