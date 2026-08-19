instead ranks mean absolute correlation or coefficient minus its sample
them with `--v2-csv-output`. A zero count is displayed as `v2=infinity`.
device before copying their result to the host. The selector sweeps use those
# RC5-16 Exact Full-Block Analysis

This module implements RC5-16/r/b: two 16-bit words per block, for a 32-bit
block. The analysis CLIs use a 16-byte master key, so their concrete parameter
set is RC5-16/r/16. The legacy `rc532_*` source, target, and executable names
remain for compatibility; they do not identify RC5 with 32-bit words.

Each packed block is a `uint32_t`: the low 16 bits are word `A` and the high
16 bits are word `B`. Key bytes are supplied in the written byte order and RC5
key expansion packs each pair little-endian. The core API also exposes
`rc532_exact_init_key_bytes` for specification tests with any key length from
zero through 255 bytes.

## Specification And Test Vector

The core uses RC5-16 constants `P16 = 0xb7e1` and `Q16 = 0x9e37`, with
data-dependent rotations modulo 16. Encryption is the standard construction:

```text
A = A + S[0]
B = B + S[1]
for i = 1..r:
  A = ROTL16(A xor B, B) + S[2*i]
  B = ROTL16(B xor A, A) + S[2*i+1]
```

`test_rc532_exact` verifies the full-round RC5-16/16/8 vector from Ted
Krovetz, "RC6 and RC5 Test Vectors For Multiple Block Sizes," section 4:

```text
key bytes:    00 01 02 03 04 05 06 07
input bytes:  00 01 02 03
output bytes: 23 A8 D7 2E
```

The packed core values are plaintext `0x03020100` and ciphertext
`0x2ed7a823`. The test checks both encryption and decryption, then proves that
a 7-round prefix followed by a 9-round tail reproduces the full 16-round
ciphertext.

## Round Windows

`--total-rounds` chooses the expanded key schedule. `--offset` and `--rounds`
select its execution window:

- `--offset 0` accepts a plaintext, applies initial whitening, then executes
  exactly `--rounds` conventional rounds starting at round 1.
- `--offset k` for $k > 0$ accepts the state immediately before conventional
  round $k$, applies no whitening, then executes exactly `--rounds`
  conventional rounds starting at $k$.

If `--rounds` is omitted, the window ends at `--total-rounds`. For example, a
16-round computation is exactly the composition of `--offset 0 --rounds 7`
and `--offset 8 --rounds 9`. Every requested round is a complete standard RC5
round. Passing `--final-half-round` additionally applies the first update of
the next conventional round,

```text
A = ROTL16(A xor B, B) + S[2*i]
```

without updating `B`. Thus `--total-rounds 3 --offset 0 --rounds 2
--final-half-round` selects $2.5$ rounds. A final half round is valid only
when the expanded key schedule contains that next round. It is available to
all RC5 linear, differential-linear, selector-sweep, and integral CLIs on CPU,
OpenMP, and GPU backends.

## Analysis Domain

All linear, differential-linear, selector-sweep, and integral operations use
the complete 32-bit plaintext and ciphertext blocks. A full codebook contains
$2^{32}$ entries. There are no active-word, fixed-input, or output-word
options.

Full FP64 spectra require 32 GiB. The optional full-block `uint32_t` codebook
uses another 16 GiB and is available only to CPU/OpenMP execution. `--force`
is required before an operation allocates a full spectrum; `--dry-run` reports
the selected round window and allocation plan without running it.

## Build And Test

```sh
make test-rc532 test-rc532-sweep-csv test-rc532-dl-pinned test-rc532-integral NO_CUDA=1
make rc532-linear rc532-dl rc532-integral NO_CUDA=1
```

When CUDA is available, omit `NO_CUDA=1` to build the GPU implementation and
enable `--backend gpu`.

## Linear And Differential-Linear

```sh
./build/rc532_linear \
  --key 00000000000000000000000000000000 \
  --total-rounds 9 --offset 0 --rounds 9 \
  --input-mask 0x00000001 \
  --backend openmp --dry-run

./build/rc532_dl \
  --key 00000000000000000000000000000000 \
  --total-rounds 9 --offset 0 --rounds 9 \
  --input-difference 0x00000001 \
  --backend openmp --dry-run
```

`rc532_linear` accepts exactly one of `--input-mask` and `--output-mask`. A
fixed input mask computes all 32-bit output-mask correlations, while a fixed
output mask computes all 32-bit input-mask correlations. `rc532_dl` computes
all 32-bit output-mask coefficients for its whole-block input difference.

For a known DL pair, combine `--input-difference` and `--output-mask`. This
uses a direct derivative-pair reduction rather than an FWHT, so it does not
allocate a 32 GiB spectrum and does not enumerate input differences. It accepts
either one `--key` or deterministic `--num-keys`/`--seed` sampling, and
`--csv-out` writes one coefficient per sampled key. `--v2-csv-output` writes
the pair's minimum nonzero Walsh-numerator $v_2$ over all sampled keys and the
exact number of keys above that minimum; unlike selector-sweep v2 storage, the
pinned count is not limited to 255 keys.

```sh
./build/rc532_dl \
  --total-rounds 12 --offset 0 --rounds 12 \
  --num-keys 1000 --seed 0x20260729 \
  --input-difference 0x00200040 \
  --output-mask 0x1a61a4b9 \
  --backend gpu --gpu-device 0 \
  --csv-out build/rc5_dl_r12_00200040_1a61a4b9_k1000.csv \
  --v2-csv-output build/rc5_dl_r12_00200040_1a61a4b9_k1000_v2.csv
```

## Selector Sweeps

`rc532_linear_sweep` and `rc532_dl_sweep` discover full-block selectors. They
enumerate 32 one-bit selectors with `--selector-weight 1`, or 528 selectors of
Hamming weight one or two with `--selector-weight 1-2`.

```sh
./build/rc532_linear_sweep \
  --key 00000000000000000000000000000000 \
  --total-rounds 9 --offset 0 --rounds 9 \
  --fixed-side output --selector-weight 1 \
  --csv-output linear.csv --dry-run

./build/rc532_dl_sweep \
  --num-keys 20 --seed 0x1234 \
  --total-rounds 9 --offset 0 --rounds 9 \
  --selector-weight 1 --csv-output dl.csv \
  --zc-csv-output dl_zc.csv --v2-csv-output dl_v2.csv --v2-top 64 --dry-run
```

`--csv-output` ranks strongest components. For sampled keys, the default
metric is RMS; `--discovery-mode stable` ranks mean absolute coefficient minus
its sample standard deviation; `--discovery-mode lower-tail` ranks the mean absolute
coefficient over the weakest `ceil(Q * num_keys)` samples. The lower-tail default is
`Q = 0.20`; pass `--discovery-mode lower-tail --tail-fraction 0.25` for the literal
lower quartile. `--zc-csv-output` records coefficients that are
exactly zero for every sampled key, and `--v2-csv-output` records all-key
minimum 2-adic Walsh-numerator candidates.

`--selectors-file <path>` replaces `--selector-weight` enumeration with an
explicit list of masks/input-differences (one hex or decimal `uint32` per
line, `#` comments and blank lines skipped); the two flags are mutually
exclusive.

For `rc532_dl_sweep`, `--ddt-v2-csv-output`/`--ddt-zero-csv-output` reuse the
pre-FWHT derivative histogram already built for each (key, input-difference)
pair instead of the post-FWHT Walsh spectrum: they report the raw DDT cell's
2-adic valuation or exact-zero status across sampled keys, capped at
`--ddt-top` (default 256). These are DL-only (rejected on
`rc532_linear_sweep`) and supported on every backend, including `--backend
gpu`, which keeps the DDT accumulator arrays device-resident across the whole
`--num-keys` loop for a selector chunk instead of building a spectrum per key.

Each active selector retains a 32 GiB FP64 spectrum. RMS aggregation retains
another such spectrum, while stable discovery retains two 16 GiB FP32
accumulators. `--chunk-size` controls how many selectors remain resident;
`--unsafe-memory` overrides the detected-RAM guard when necessary.

## Integral

```sh
./build/rc532_integral \
  --key 00000000000000000000000000000000 \
  --total-rounds 3 --offset 0 --rounds 2 --final-half-round \
  --cube-base 0 --cube-mask 0x0000ffff \
  --backend openmp
```

The basic result is the XOR of complete 32-bit output blocks over
`cube_base OR subset(cube_mask)`. `cube_base` cannot set a free cube bit. Use
`--num-keys N --seed S` to derive reproducible 16-byte sample keys with
SplitMix64. The command reduces the sampled output-XOR differences over
GF(2), then reports a basis for output masks whose component parity is
constant over that key sample. `--report-output` writes the same result.

`--cube-mask-sweep` evaluates the 32 dimension-31 cubes with exactly one
inactive input bit. It requires zero cube base and appends
`.inactive-bit-00` through `.inactive-bit-31` to requested report paths.
These large cubes require `--force`.

`--all-component-v2` builds the full output histogram for every tested key,
applies an FWHT, and derives each component's one-count as

$$
N_a = \frac{|C| - W_a}{2}.
$$

For one key, it reports $v_2(N_a)$ directly. For sampled keys, it reports each
nonzero output mask's minimum $v_2(N_a)$ and the number of tested keys strictly
above that minimum. A zero one-count is `v2=infinity`. `--v2-csv-output` writes
these results. This option requires a 32 GiB FP64 buffer and `--force`; sampled
key mode additionally retains 8 GiB of byte-valued aggregation state.

## Backends

`--backend cpu` and `--backend openmp` use the full-block host implementation;
OpenMP also configures the LibFWHT transform context. `--backend gpu` uses
matching RC5-16 CUDA kernels for linear truth tables and histograms,
differential histograms, cube XOR reduction, and cube histograms. GPU
linear/DL and all-component integral paths transform on device before copying
results to the host. The selector sweeps use the same full-block GPU spectrum
APIs, so their CSV and aggregation semantics match CPU/OpenMP execution.
Pre-FWHT DDT discovery (`--ddt-v2-csv-output`/`--ddt-zero-csv-output`) has its
own device-resident accumulator (`rc532_exact_gpu_ddt_state_*`): the raw
derivative histogram, zero-survivor bitmap, and per-cell minimum-valuation
arrays for a selector chunk all stay on device across the `--num-keys` loop,
copied to the host only once per chunk; it does not support `--codebook`.