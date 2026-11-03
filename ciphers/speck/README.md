# Speck32 Exact Tools

This folder has the exact Speck32 code for libfwht.

Files:

- `speck32_exact.h`: public API
- `speck32_exact.c`: exact linear, differential-linear, boomerang-linear, and cube parity core
- `speck32_gpu.cu`: CUDA one-mask, sweep, boomerang-linear, and cube/integral backends
- `test_speck32_exact.c`: self-test
- `speck32_linear_sweep.py`: Python driver for sweeping fixed input and output masks
- `speck32_dl_sweep.py`: Python driver for sweeping fixed input differences

## Build

From the repository root:

```bash
make test-speck32 NO_CUDA=1
make speck32-linear NO_CUDA=1
make speck32-dl NO_CUDA=1
make speck32-boomerang-linear-sweep NO_CUDA=1
make speck32-integral NO_CUDA=1
```

When `nvcc` is installed and usable, libfwht enables CUDA automatically. Build
without `NO_CUDA=1`:

```bash
make speck32-linear
make speck32-dl
make speck32-boomerang-linear-sweep
make speck32-integral
```

The `speck32-linear` target also builds `build/speck32_linear_sweep`, and `speck32-dl`
also builds `build/speck32_dl_sweep`. `speck32-integral` builds
`build/speck32_integral` from `tools/speck32_integral.c`; it uses the same
cube/integral interface as `build/simon32_integral`.

## Boomerang-Linear Discovery

`build/speck32_boomerang_linear_sweep` fixes an input difference $\alpha$ and
ciphertext shift $\beta$, then ranks nonzero return-error masks $\gamma$. It uses
the return error

$$
E_K^{-1}(E_K(x) \oplus \beta) \oplus
E_K^{-1}(E_K(x \oplus \alpha) \oplus \beta) \oplus \alpha.
$$

The requested ten-round stable experiment is reproducible with:

```bash
mkdir -p ciphers/speck/results
./build/speck32_boomerang_linear_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --input-difference 0x28000010 \
  --output-difference 0x81028108 \
  --discovery-mode stable \
  --backend gpu \
  --top 5 \
  --csv-output ciphers/speck/results/speck32_bl_r10_stable.csv \
  --force
```

The CUDA path builds the forward codebook, histogram, FWHT, stable aggregation,
and top-$k$ ranking on device; only final entries are copied to the host.

## Self-Test

```bash
./build/test_speck32_exact
```

## Linear Tool

Show the plan only:

```bash
./build/speck32_linear \
  --rounds 5 \
  --key 0x1918111009080100 \
  --output-mask 0x00000003 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random master keys:

```bash
./build/speck32_linear \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --output-mask 0x00000003 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/speck32_linear \
  --rounds 5 \
  --key 0x1918111009080100 \
  --output-mask 0x00000003 \
  --top 8 \
  --force
```

## DL Tool

Show the plan only:

```bash
./build/speck32_dl \
  --rounds 5 \
  --key 0x1918111009080100 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random master keys:

```bash
./build/speck32_dl \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/speck32_dl \
  --rounds 5 \
  --key 0x1918111009080100 \
  --input-difference 0x00000001 \
  --top 8 \
  --force
```

## Sweep Scripts

The Python sweep drivers now prefer the shared-process backends when they are available:

- `build/speck32_linear_sweep`
- `build/speck32_dl_sweep`

Those backends keep a small chunk of full `2^32` spectra in one process so that key
schedules and optional forward codebooks can be reused across several selectors. The old
single-query binaries are still used as a fallback when the sweep backend is missing.

Use `--chunk-size` on the Python drivers if you want to override the backend's automatic
chunk selection.

Linear sweep:

```bash
python3 ciphers/speck/speck32_linear_sweep.py \
  --rounds 5 \
  --key 0x1918111009080100 \
  --chunk-size 2 \
  --output-dir ./build/speck_runs
```

Each CSV row is one top result for one fixed mask. This writes:

- `speck32_5r_key_1918111009080100_linear_fixed_input_masks_top5.csv`
- `speck32_5r_key_1918111009080100_linear_fixed_output_masks_top5.csv`

Many-key linear sweep:

```bash
python3 ciphers/speck/speck32_linear_sweep.py \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --chunk-size 2 \
  --output-dir ./build/speck_runs
```

This uses the same random key sample for every fixed mask in the sweep. It writes:

- `speck32_5r_256keys_seed_0000000000001234_linear_fixed_input_masks_top5.csv`
- `speck32_5r_256keys_seed_0000000000001234_linear_fixed_output_masks_top5.csv`

DL sweep:

```bash
python3 ciphers/speck/speck32_dl_sweep.py \
  --rounds 5 \
  --key 0x1918111009080100 \
  --chunk-size 2 \
  --output-dir ./build/speck_runs
```

Each CSV row is one top nontrivial output-mask result for one fixed input difference.
The zero output mask is excluded because its differential-linear coefficient is identically one.
This writes:

- `speck32_5r_key_1918111009080100_dl_fixed_input_differences_top5.csv`

Many-key DL sweep:

```bash
python3 ciphers/speck/speck32_dl_sweep.py \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --chunk-size 2 \
  --output-dir ./build/speck_runs
```

This uses the same random key sample for every fixed input difference in the sweep. It writes:

- `speck32_5r_256keys_seed_0000000000001234_dl_fixed_input_differences_top5.csv`

## Discovery Modes And Auxiliary Outputs

The shared C sweep backends accept `--discovery-mode rms|stable|lower-tail`.
`rms` is the default and ranks the root mean square over discovery keys.
`stable` ranks mean absolute correlation minus its sample standard deviation.
Stable mode requires at least two random keys.
`lower-tail` ranks the mean absolute correlation over the weakest `ceil(Q * num_keys)` samples and requires `--num-keys`.
Its default `Q` is `0.20`; pass `--discovery-mode lower-tail --tail-fraction 0.25` for the literal lower quartile.

Pass either `--zc-csv-output PATH` or `--v2-csv-output PATH` to enable the
auxiliary exact-discovery outputs. The omitted path is derived from the primary
CSV as `_zc.csv` or `_v2_top.csv`; `--v2-top N` controls the number of divisibility
candidates retained. Each ZC row is zero for every tested key. Each `$v_2$` row
reports the minimum 2-adic valuation of its nonzero raw Walsh numerators and
the number of keys above that minimum; an all-zero pair is ZC-only.

These outputs retain a packed ZC bitmap plus two one-byte valuation arrays per
active selector, about 8.5 GiB at the full `2^32` domain. They are therefore
opt-in. CUDA runs update and reduce this metadata on device; only packed ZC
words and compact `$v_2$` finalists are copied to the host. Auxiliary discovery
supports at most 255 keys per run because the device count-at-floor state is
one byte.

## GPU Backend Notes

- `build/speck32_dl`, `build/speck32_dl_sweep`, `build/speck32_linear_sweep`, and `build/speck32_boomerang_linear_sweep` accept `--gpu-device N` (default 0).
- `build/speck32_linear` has no `--gpu-device` option; use `CUDA_VISIBLE_DEVICES` to choose its GPU.
- The exact DL GPU sweep path builds derivative histograms as pair counts in `uint32`, then expands to `double` before FWHT. This keeps the result exact while reducing histogram atomic bandwidth.
- `--dl-histogram-mode auto` selects a direct `double` histogram when the pair-count buffer would not fit in available HBM. Use `pair` to force the bandwidth-optimized path or `direct` to force the memory-saving path. Direct mode does not currently support pre-FWHT DDT artifacts.
- `--ddt-v2-csv-output` and `--ddt-zero-csv-output` are supported on the DL GPU sweep. The device updates DDT zero-survivor and `$v_2$` metadata from those pair counts before FWHT, reduces finalists on-device, and transfers only bounded candidates plus per-selector zero counts.
- In many-key RMS mode, scaling is applied once in the final RMS kernel; this is algebraically equivalent to scaling each key before accumulation.

Direct GPU sweep examples:

```bash
./build/speck32_dl_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --backend gpu \
  --chunk-size 1 \
  --top 5 \
  --csv-output ciphers/speck/results/dl_r10_gpu.csv \
  --force
```

```bash
./build/speck32_linear_sweep \
  --rounds 10 \
  --num-keys 5 \
  --seed 0x1234 \
  --fixed-side output \
  --backend gpu \
  --chunk-size 1 \
  --top 5 \
  --csv-output ciphers/speck/results/linear_r10_gpu.csv \
  --force
```

## Note

The full exact linear and DL runs use a `2^32` double buffer. That is about 32 GiB for the spectrum alone.
For many keys, the tools keep one more `2^32` double array for the running sum of squares, so the minimum becomes about 64 GiB before any codebook.
For the DL GPU sweep backend, there is also a temporary `uint32` pair-count buffer of length `2^32` (about 16 GiB per active chunk) used before FWHT.