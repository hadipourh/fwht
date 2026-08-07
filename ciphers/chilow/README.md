# ChiLow-32 Exact FWHT Tools

This directory provides exact full-domain analyses of the ChiLow-32 data-only
decryption permutation. Every round is the ChiChi-32 nonlinear layer followed
by the ChiLow-32 linear layer and its round injection. The PRF/tag data path
and the ChiLow-40 variant are outside this exact adapter.

The $2^{32}$ domain requires a 32 GiB `double` spectrum. Multi-key RMS uses a
second 32 GiB accumulator. ChiLow-40 would need an 8 TiB spectrum, so it is
not an exact-FWHT target; use the maintained blackbox tools for that variant.

## Build

From `code/fwht`:

```bash
make test-chilow32 NO_CUDA=1
make chilow32-linear chilow32-dl chilow32-integral NO_CUDA=1
```

Build with `USE_CUDA=1` to enable the `gpu` libfwht transform backend. The
linear and differential-linear tools accept `--backend auto|cpu|openmp|gpu`.

## Key And Tweak Sampling

Single-triple analyses require all three values:

```bash
--key-high <64-bit-hex> --key-low <64-bit-hex> --tweak <64-bit-hex>
```

In `--num-keys N` mode, each sample derives a new 128-bit key and a new 64-bit
tweak from the seed. The same deterministic set of $N$ triples is used within
one command, and `--seed` makes the experiment reproducible.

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

## Integral Analysis

The integral runner XORs all decryption outputs over a selected input cube:

```bash
./build/chilow32_integral \
  --rounds 4 \
  --num-keys 16 --seed 0x1234 \
  --cube-mask 0x0000ffff \
  --verbose
```