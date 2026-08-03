# RC5-32 Exact Analysis

This directory implements RC5-32 only: 32-bit words, 64-bit blocks, RC5's
standard 16-byte key input, and one to 255 expanded conventional rounds. It
does not implement other RC5 word sizes or boomerang-linear analysis.

## Analysis Domain

A complete RC5-32 codebook has $2^{64}$ entries and cannot be exhaustively
transformed. The exact linear, differential-linear, and integral commands use
an explicit $2^{32}$ word slice instead:

- `--active-input-word 0|1` ranges one plaintext word over every 32-bit value.
- `--fixed-input` fixes the other plaintext word.
- `--output-word 0|1` projects the ciphertext onto one 32-bit word.

Thus every reported spectrum has all masks of the selected 32-bit word, for
the stated fixed companion-word value. This is not a claim about every mask or
every difference of the full 64-bit block cipher.

## Round Windows

`--total-rounds` chooses the expanded RC5 key schedule. `--offset` and
`--rounds` choose the executed round window:

- `--offset 0` starts from plaintext, applies RC5 initial whitening, and runs
  conventional rounds `1` through `--rounds`.
- `--offset k` for $k > 0$ treats the supplied input as the state immediately
  before conventional round $k$, applies no whitening, and runs `--rounds`
  rounds from $k$.

If `--rounds` is omitted, the default window ends at `--total-rounds`. For
example, an RC5-32/12/16 execution can be composed from `--offset 0 --rounds
3` followed by `--offset 4 --rounds 9`.

## Build And Test

```bash
make NO_CUDA=1 test-rc532
make NO_CUDA=1 test-rc532-sweep-csv test-rc532-integral
make NO_CUDA=1 rc532-linear rc532-linear-sweep rc532-dl rc532-dl-sweep rc532-integral
```

When CUDA is available, omit `NO_CUDA=1`; the same commands compile the CUDA
translation unit and make `--backend gpu` available.

## Linear And Differential-Linear

```bash
./build/rc532_linear \
  --key 00000000000000000000000000000000 \
  --total-rounds 12 --offset 4 --rounds 9 \
  --input-mask 0x00000001 \
  --active-input-word 0 --fixed-input 0 --output-word 1 \
  --backend openmp --dry-run

./build/rc532_dl \
  --key 00000000000000000000000000000000 \
  --total-rounds 12 --offset 4 --rounds 9 \
  --input-difference 0x00000001 \
  --active-input-word 0 --fixed-input 0 --output-word 1 \
  --backend gpu --force
```

`rc532_linear` accepts exactly one of `--input-mask` and `--output-mask`.
The former computes all output-mask correlations, and the latter computes all
active-input-mask correlations. `rc532_dl` computes all output-mask
differential-linear coefficients for its fixed active-word input difference.

Both full spectra require 32 GiB of host memory. `--codebook` adds 16 GiB for
the selected word slice and is valid only for CPU/OpenMP execution. `--force`
is required before either full analysis allocates memory. `--dry-run` reports
the exact window, slice, backend, and memory plan without allocation.

## Selector Sweeps

`rc532_linear_sweep` and `rc532_dl_sweep` mirror the SIMON discovery workflow
over the same word-slice domain. They sweep all 32 one-bit selectors by default
with `--selector-weight 1`, or all 528 selectors of weight one or two with
`--selector-weight 1-2`.

```bash
./build/rc532_linear_sweep \
  --key 00000000000000000000000000000000 \
  --total-rounds 12 --offset 4 --rounds 9 \
  --fixed-side output --active-input-word 0 --fixed-input 0 --output-word 1 \
  --selector-weight 1 --csv-output linear.csv --dry-run

./build/rc532_dl_sweep \
  --num-keys 20 --seed 0x1234 \
  --total-rounds 12 --offset 4 --rounds 9 \
  --active-input-word 0 --fixed-input 0 --output-word 1 \
  --selector-weight 1 --csv-output dl.csv \
  --zc-csv-output dl_zc.csv --v2-csv-output dl_v2.csv --v2-top 64 --dry-run
```

`--csv-output` ranks strongest components. With `--num-keys`, the default
metric is the RMS over the deterministic key sample; `--discovery-mode stable`
instead ranks mean absolute correlation or coefficient minus its sample
standard deviation. `--zc-csv-output` records components that are exactly zero
for every sampled key. `--v2-csv-output` records the strongest all-key minimum
2-adic Walsh-numerator candidates. These outputs are independent, so a run may
request only the property it needs.

Each active selector retains one 32 GiB FP64 spectrum. RMS aggregation retains
another spectrum, stable discovery retains two 16 GiB FP32 accumulators, and
ZC/$v_2$ tracking adds its own metadata. `--chunk-size` chooses how many
selectors are retained together; the default is memory-aware. Every execution
requires `--force`, and the detected-RAM guard additionally requires
`--unsafe-memory` when the requested working set is too large.

## Integral

```bash
./build/rc532_integral \
  --key 00000000000000000000000000000000 \
  --total-rounds 12 --offset 4 --rounds 9 \
  --cube-base 0 --cube-mask 0x0000ffff \
  --active-input-word 1 --fixed-input 0 --output-word 0 \
  --backend openmp
```

The basic command computes the XOR of all selected output words over the cube
`cube_base OR subset(cube_mask)`. `cube_base` must not set a free mask bit.
Use `--num-keys N --seed S` instead of `--key` to derive $N$ reproducible
128-bit sample keys with SplitMix64. The command reduces the sampled cube-XOR
differences over GF(2), then prints a basis for the kernel of output masks whose
component parity is constant for every sampled key. `--report-output PATH`
writes the same key-XOR and kernel result. This kernel is exact for the sampled
keys; adding independent keys can only shrink it. All-component $v_2$ analysis
currently accepts one explicit key.
With `--all-component-v2`, the command builds the output histogram, applies an
FWHT, and obtains each component's one-count as

$$
N_a = \frac{|C| - W_a}{2}.
$$

It reports the highest $v_2(N_a)$ values for nonzero output masks and writes
them with `--v2-csv-output`. A zero count is displayed as `v2=infinity`.
All-component divisibility requires the same 32 GiB FP64 buffer and `--force`.

## Backends

`--backend cpu` and `--backend openmp` use the RC5 word-slice host primitives;
the latter also configures libfwht's OpenMP transform context. `--backend gpu`
uses dedicated RC5 CUDA kernels for linear truth tables, linear signed
histograms, differential histograms, cube XOR reduction, and cube histograms.
The GPU linear/DL and all-component integral paths perform the FWHT on the
device before copying their result to the host. The selector sweeps use those
same RC5 GPU spectrum APIs per selector, so their CSV and aggregation semantics
match CPU/OpenMP execution.