# ChiLow-32 Exact FWHT Tools

This directory provides exact full-domain analyses of the ChiLow-32 data-only
decryption permutation. Every round is the ChiChi-32 nonlinear layer followed
by the ChiLow-32 linear layer and its round injection. The PRF/tag data path
and the ChiLow-40 variant are outside this exact adapter.

The $2^{32}$ domain requires a 32 GiB `double` spectrum. Multi-key RMS uses a
second 32 GiB accumulator. ChiLow-40 would need an 8 TiB spectrum, so it is
not an exact-FWHT target. ChiLow-40 is not supported by these tools.

## Build

From the repository root:

```bash
make test-chilow32 NO_CUDA=1
make test-chilow32-sweep-csv NO_CUDA=1
make chilow32-linear chilow32-dl chilow32-integral NO_CUDA=1
```

When `nvcc` is installed and usable, libfwht enables CUDA and the `gpu`
transform backend automatically; pass `NO_CUDA=1` for a CPU-only build. The
linear and differential-linear tools accept `--backend auto|cpu|openmp|gpu`
and `--gpu-device N`. The linear and differential-linear build targets also
produce `build/chilow32_linear_sweep` and `build/chilow32_dl_sweep`.

## Key And Tweak Sampling

Single-triple analyses require all three values:

```bash
--key-high <64-bit-hex> --key-low <64-bit-hex> --tweak <64-bit-hex>
```

In `--num-keys N` mode, each sample derives a new 128-bit key and a new 64-bit
tweak from the seed. The same deterministic set of $N$ triples is used within
one command, and `--seed` makes the experiment reproducible. `chilow32_integral`
also accepts `--zero-tweak`, which samples only new 128-bit keys and fixes every
tweak to zero; this mode consumes two SplitMix64 values per configuration.

Pinned multi-configuration linear and differential-linear runs accept
`--csv-out PATH`. Their rows retain `key_high_hex`, `key_low_hex`, and
`tweak_hex`, so every result can be reproduced from the CSV alone.

## Linear Analysis

Pinned pairs use direct exact enumeration and no spectrum allocation:

```bash
./build/chilow32_linear \
  --rounds 4 \
  --key-high 0xfedcba9876543210 \
  --key-low 0x7766554433221100 \
  --tweak 0x0011223344556677 \
  --input-mask 0x00000001 \
  --output-mask 0x00010000
```

For a full exact spectrum, inspect the plan, then add `--force` on a host with
enough memory:

```bash
./build/chilow32_linear \
  --rounds 4 \
  --num-keys 8 --seed 0x1234 \
  --output-mask 0x00000001 \
  --backend gpu \
  --dry-run
```

The default direct-analysis guideline accepts fixed masks of Hamming weight
one or two. Use `--allow-any-mask` for a deliberate wider search. Full-domain
runs require `--force` and reject requests larger than detected RAM unless
`--unsafe-memory` is supplied.

## Differential-Linear Analysis

Pinned differential-linear pairs similarly use O(1) memory:

```bash
./build/chilow32_dl \
  --rounds 4 \
  --key-high 0xfedcba9876543210 \
  --key-low 0x7766554433221100 \
  --tweak 0x0011223344556677 \
  --input-difference 0x00000001 \
  --output-mask 0x00010000
```

An input difference produces all output-mask coefficients. An output
difference produces all input-mask coefficients using the exact inverse of the
same data-only permutation.

The same full-domain safety controls apply to differential-linear analysis;
use `--allow-any-difference` to bypass its weight-one-or-two guideline.

## Selector Discovery

The sweep executables share the SPECK-style ranking, stable aggregation,
zero-correlation, and Walsh-$v_2$ workflows. Linear discovery needs the fixed
side, while differential-linear discovery always fixes the input difference:

```bash
./build/chilow32_linear_sweep \
  --rounds 4 \
  --num-keys 8 --seed 0x1234 \
  --fixed-side input \
  --csv-output chilow_linear.csv \
  --zc-csv-output chilow_linear_zc.csv \
  --v2-csv-output chilow_linear_v2.csv \
  --discovery-mode stable \
  --dry-run

./build/chilow32_dl_sweep \
  --rounds 4 \
  --num-keys 8 --seed 0x1234 \
  --csv-output chilow_dl.csv \
  --selector-weight 1 \
  --backend gpu --gpu-device 0 \
  --dry-run
```

`rms` is the default discovery mode. `stable` ranks mean absolute value minus
sample standard deviation and requires at least two sampled configurations.
The auxiliary CSVs are opt-in because their packed zero-correlation and
Walsh-valuation state consume substantial full-domain memory. All sweep CSVs
record either the single triple or the deterministic sampling seed and count.

`--selectors-file <path>` replaces `--selector-weight` enumeration with an
explicit list of masks/input-differences (one hex or decimal `uint32` per
line, `#` comments and blank lines skipped); the two flags are mutually
exclusive.

For `chilow32_dl_sweep`, `--ddt-v2-csv-output`/`--ddt-zero-csv-output` reuse
the pre-FWHT derivative histogram already built for each (key,
input-difference) pair instead of the post-FWHT Walsh spectrum: they report
the raw DDT cell's 2-adic valuation or exact-zero status across sampled keys,
capped at `--ddt-top` (default 256). These are DL-only (rejected on
`chilow32_linear_sweep`) and supported on every backend, including
`--backend gpu`, which keeps the DDT accumulator arrays device-resident
across the whole `--num-keys` loop for a selector chunk instead of copying a
spectrum back per key; the GPU ddt path always live-encrypts, so it cannot be
combined with `--codebook`.

Boomerang-linear discovery is intentionally not implemented for ChiLow-32.

## Integral Analysis

The integral runner XORs all decryption outputs over a selected input cube:

```bash
./build/chilow32_integral \
  --rounds 4 \
  --num-keys 16 --seed 0x1234 \
  --cube-mask 0x0000ffff
```

The integral command also accepts `--v2-csv-output`, `--zero-csv-output`, and
`--report-output` for all-output component divisibility and constant-parity
reports. It supports `--cube-mask-sweep`, CPU/OpenMP/GPU backends, and
`--gpu-device` with the same triple sampling semantics.

`--cube-mask-sweep-active K` evaluates all $\binom{32}{K}$ cubes with exactly
`K` active input positions, for $1 \le K \le 32$. Each cube contains $2^K$
points. In this mode, `--cube-base` is a fixed-coordinate template: its bits
are retained for inactive coordinates and cleared where a coordinate is active.
Omit `--cube-base` to fix every inactive coordinate to zero. Combine it with
`--zero-tweak` to hold every sampled tweak at zero; otherwise, each sampled
configuration derives a deterministic key and tweak triple.

```bash
./build/chilow32_integral \
  --rounds 6 \
  --num-keys 50 --seed 0x1234 \
  --zero-tweak \
  --cube-mask-sweep-active 3 \
  --cube-base 0xa5a5a5a5 \
  --backend gpu --gpu-device 0
```