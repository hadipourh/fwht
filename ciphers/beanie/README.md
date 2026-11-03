# BEANIE Exact Tools

This folder has the exact BEANIE code for libfwht.

Files:

- `beanie_exact.h`: public API
- `beanie_exact.c`: exact linear and differential-linear core
- `test_beanie_exact.c`: self-test
- `cross_test_beanie.c`: cross-validates `beanie_exact.c` against independently
  implemented upstream reference primitives embedded in the test

## Cipher

BEANIE is a 32-bit tweakable block cipher for cryptographic mitigations against
software attacks (Gerhalter, Hodzic, Medwed, Nageler, Folwarczny, Nikov,
Hoogerbrugge, Schneider, McConville, Eichlseder; IACR ToSC 2025/4). The
reference implementation is available in the
[authors' repository](https://github.com/isec-tugraz/beanie_cipher).

- Block: 32 bits, as two 16-bit columns (four nibbles each)
- Key material: a 128-bit key `K` and a 128-bit tweak `T`
- Round function: AddRoundKey, nibble S-box, a fixed nibble shuffle, and a
  GF(2^4) MDS MixColumns applied independently to each 16-bit column (the
  final round drops MixColumns, matching an AES-style "last round" shortcut)
- Key schedule: a PRINCE/TWEAKEY-style schedule turns `(K, T)` into a 128-bit
  value via the parent cipher's number of iterations of AddRoundKey/AddConstant, nibble S-box, a
  PRINCE-style column mix, a PRINCE-style shift, a Feistel word swap, and a
  final shuffle; the 128-bit result is split into 4 round-key words, with
  6 more produced as fixed XOR combinations (10 round keys maximum)
- Rounds: a two-round evaluation uses three round-key words; the key schedule
  produces at most 10 round-key words, so `1 <= rounds <= 9`
  (`BEANIE_EXACT_MIN_ROUNDS` / `BEANIE_EXACT_MAX_ROUNDS`)

`beanie_exact_init_key` takes the 32-byte concatenation `K || T` (both
big-endian); `beanie_exact_init_key_kt` takes `K` and `T` as separate 16-byte
arrays.
These two initializers construct a standalone variant: `rounds` sets both the
datapath length and the TKS depth, retaining compatibility with the reference
implementation.
Use `beanie_exact_init_key_window[_kt]` for a zero-based window
`[start_round, start_round + rounds)` that retains the complete `total_rounds`
parent schedule.
Only windows ending at `total_rounds` include the special final round and
output whitening.

## U-Shape Round Convention

The standard parent has five datapath rounds and five TKS rounds.
For U-shape linear, DL, and integral analysis, `--total-rounds N` selects the
parent variant (default `5`); **both** tweaks use an `N`-round TKS with the same
128-bit master key `K`.
`--rounds-r1 R1` and `--rounds-r2 R2` select bottom-connected suffixes of this
parent, with `1 <= R1,R2 <= N <= 9`:

```
U = inverse(E_{K,T2}[N-R2:N]) o E_{K,T1}[N-R1:N].
```

Both suffixes retain the special final round (without MixColumns) and final
whitening.
For `--rounds-r1 2 --rounds-r2 3`, the default `N=5` gives:

- Encryption under `(K,T1)`: round keys `k3, k4, k5` (including whitening).
- Decryption under `(K,T2)`: round keys `k'5, k'4, k'3, k'2`, in application order.

The primed keys come from the second tweak, not a second master key.
`K`, `T1`, and `T2` remain fixed throughout each full-codebook evaluation.
Unequal branch lengths describe an internal distinguisher window, not a pair
of complete reduced ciphers with different schedule depths.
This follows the bottom-connected convention in Section 5 of the
[BEANIE specification](https://fileserver-az.core.ac.uk/download/690750225.pdf).
Use `--total-rounds 7` explicitly for suffixes of the seven-round variant;
branch lengths never implicitly change the parent or its TKS depth.
In linear/DL tools, `--rounds` remains a fallback for the two branch lengths;
without U-shape mode it retains its standalone-variant meaning.

The C API `beanie_exact_ushape_init_key` uses the standard five-round parent.
`beanie_exact_ushape_init_key_window` accepts an explicit `total_rounds` before
`rounds_r1, rounds_r2`.
GPU discovery and pinned-pair APIs likewise take `total_rounds` before the
two branch lengths; CPU and GPU use the same host schedule initializer.

**Result compatibility:** before this correction, U-shape runs derived
separate `R1`- and `R2`-round schedules and used their initial round keys.
Those files are legacy-variant measurements, not key-by-key confirmations
of the corrected suffix windows.
Existing result files have not been modified.
New pinned CSV comments and discovery/integral CSV fields record
`total_rounds` and `round_window=bottom_suffix_v1` (pinned comments also record
`tks_rounds`).
Keep reruns in separate folders, for example with `n5-tks5-suffix` in the name;
do not combine legacy and corrected samples.

Test vectors (produced by the upstream reference C implementation):

```
K = T = 0, rounds = 5
Plaintext:  00000000
Ciphertext: da46f4d3

K: 0123456789abcdef fedcba9876543210
T: 1111111111111111 2222222222222222
rounds = 6
Plaintext:  12345678
Ciphertext: ca02d424
```

## Build

From the repository root:

```bash
make test-beanie NO_CUDA=1
make beanie-linear NO_CUDA=1
make beanie-dl NO_CUDA=1
```

When `nvcc` is installed and usable, libfwht enables CUDA automatically and
`ciphers/beanie/beanie_gpu.cu` provides a real `beanie_exact_gpu_*` backend
(codebook or on-the-fly evaluation, selected per call via `--codebook`),
mirroring `ciphers/katan/katan32_gpu.cu`. Without a usable `nvcc`, or with
`NO_CUDA=1`, `beanie_exact_gpu_*` fall back to stubs that report
`FWHT_ERROR_BACKEND_UNAVAILABLE`, the same way `byte2`/`byte4` behave; the
CPU/OpenMP path still works either way.
U-shape GPU discovery and pinned-pair verification use both branch schedules;
their round convention matches CPU/OpenMP.

The `beanie-linear` target also builds `build/beanie_linear_sweep`, and
`beanie-dl` also builds `build/beanie_dl_sweep`.

## Self-Test

```bash
./build/test_beanie_exact
make test-beanie-cross test-beanie-round-options NO_CUDA=1
```

## Cross-Validation

```bash
make test-beanie-cross NO_CUDA=1
```

This checks both standalone variants and full-schedule U-shape suffixes against
the embedded independent reference primitives.
`make test-beanie` additionally checks every supported parent/branch-length
combination, inversion, and invalid window bounds.
`make test-beanie-round-options` exercises all five CLIs in dry-run mode without
full-codebook allocations.
On a CUDA machine, `make test-beanie-gpu-ushape` checks the GPU paths (its
full-codebook discovery tests require substantial GPU memory).

## Linear Tool

Show the plan only:

```bash
./build/beanie_linear \
  --rounds 5 \
  --key-K 0x0000...0000 \
  --key-T 0x0000...0000 \
  --output-mask 0x00000001 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random `(K, T)` pairs:

```bash
./build/beanie_linear \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --output-mask 0x00000001 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/beanie_linear \
  --rounds 5 \
  --key-K 0x0000...0000 \
  --key-T 0x0000...0000 \
  --output-mask 0x00000001 \
  --top 8 \
  --force
```

## DL Tool

Show the plan only:

```bash
./build/beanie_dl \
  --rounds 5 \
  --key-K 0x0000...0000 \
  --key-T 0x0000...0000 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Show the many-key RMS plan with uniformly random `(K, T)` pairs:

```bash
./build/beanie_dl \
  --rounds 5 \
  --num-keys 256 \
  --seed 0x1234 \
  --input-difference 0x00000001 \
  --top 8 \
  --dry-run
```

Run the exact search on a machine with enough memory:

```bash
./build/beanie_dl \
  --rounds 5 \
  --key-K 0x0000...0000 \
  --key-T 0x0000...0000 \
  --input-difference 0x00000001 \
  --top 8 \
  --force
```

## Separating Key Dependence From Tweak Dependence

By default `--num-keys n` draws `n` uniformly random `(K, T)` pairs, and in
U-shape mode it also draws a fresh `T2` for every sample. The reported RMS is
therefore a spread over the key *and* both tweaks together.

`--fixed-tweak` holds the tweaks at values you supply and redraws only `K`, so
the spread isolates the master key. It requires `--num-keys` and `--key-T`
(plus `--key-T2` in U-shape mode), and it rejects `--key-K`, since `K` is the
quantity that has to vary.

```bash
./build/beanie_dl \
  --rounds-r1 3 --rounds-r2 2 \
  --input-difference 0x00000080 --output-mask 0x20000700 \
  --num-keys 10000 --seed 0x20260824 \
  --fixed-tweak \
  --key-T  0x9750cc153926e8e2430795447f279c18 \
  --key-T2 0x99344f7e18c0d9338d84be1bb6937d4d \
  --backend gpu --csv-out fixed_tweak.csv
```

The random draws happen whether or not the tweaks are pinned, so a
`--fixed-tweak` run and a plain run under the same `--seed` walk the identical
`K` sequence. Running both and comparing the two distributions is the intended
way to tell a key-dependent effect from a tweak-dependent one. Both tools print
which quantities are held fixed in their run banner, and the per-key CSV records
`key_K_hex`, `key_T_hex` and `key_T2_hex` for every sample.

For fixed `K`, the TKS is a permutation of the tweak, so uniform `T` gives a
uniform 128-bit schedule state.
This does not establish the same distribution when only `K` varies with the
tweaks fixed; fixed-tweak key dependence must be measured separately using
the stated parent schedule.

## Sweep Backends

`build/beanie_linear_sweep` and `build/beanie_dl_sweep` sweep every
Hamming-weight-1-or-2 mask/difference in one process, reusing key schedules
and optional forward codebooks across selectors. Use `--help` on each binary
for the full option list (CSV output, chunk size, GPU backend selection).

## Discovery Modes And Auxiliary Outputs

`build/beanie_linear_sweep` and `build/beanie_dl_sweep` accept `--discovery-mode rms|stable`.
`rms` is the default and ranks the root mean square over discovery keys.
`stable` ranks mean absolute correlation (or coefficient) minus its sample
standard deviation. Stable mode requires at least two random keys. For the DL
sweep, both stable ranking and the auxiliary outputs exclude the trivial zero
output mask, whose differential-linear coefficient is always 1.

Pass either `--zc-csv-output PATH` or `--v2-csv-output PATH` to enable the
auxiliary exact-discovery outputs. The omitted path is derived from the primary
CSV as `_zc.csv` or `_v2_top.csv`; `--v2-top N` controls the number of divisibility
candidates retained. Each ZC row is zero for every tested key. Each `$v_2$` row
reports the minimum 2-adic valuation of its nonzero raw Walsh numerators and
the number of keys above that minimum; an all-zero pair is ZC-only.

These outputs retain a packed ZC bitmap plus two one-byte valuation arrays per
active selector, about 8.5 GiB at the full `2^32` domain, so they are opt-in.
Auxiliary discovery supports at most 255 keys per run because the count-at-floor
state is one byte.

U-shape GPU discovery supports stable ranking and ZC/v2 auxiliary outputs;
the same corrected schedule is used for CPU/OpenMP and GPU execution.
`build/beanie_dl_sweep` also ranks U-shape RMS (or single-key) coefficients on
the GPU: this path streams `U` on the device, so `--codebook` has no effect,
`--top` is at most 128, the zero output mask is excluded, and the ZC/v2
auxiliary outputs remain stable-only.
Consult each command's `--help` for the supported combinations in standalone
and U-shape modes.

Both sweep binaries also accept `--selectors-file PATH`, replacing the
built-in Hamming-weight-1-or-2 enumeration with an explicit list read from a
text file (one 0x-prefixed hex or decimal `uint32_t` value per line; blank
lines and `#` comments are skipped). `--selector-limit` still truncates
whichever source is active.

`build/beanie_dl_sweep` additionally accepts `--ddt-v2-csv-output PATH` and
`--ddt-zero-csv-output PATH`. These reuse the pre-FWHT derivative histogram
`DDT_E(delta,gamma) = #{x : E(x) xor E(x xor delta) = gamma}` already held for
each `(key, input difference)` pair right before it is transformed, rather
than the post-FWHT coefficient spectrum: `--ddt-v2-csv-output` ranks the top
`--ddt-top` nonzero histogram cells (default 256) by minimum 2-adic valuation
across tested keys, and `--ddt-zero-csv-output` records up to `--ddt-top`
cells that are exactly zero for every tested key, plus the true, uncapped
total. Both exclude the structurally trivial output difference 0. Unlike
`--discovery-mode stable` and the ZC/v2 CSVs, which also run on the GPU, these
DDT outputs require `--backend cpu` or `--backend openmp`, since the GPU sweep
pipeline never retains the pre-FWHT histogram on host; `--ddt-v2-csv-output` shares the
255-tested-key limit with `--v2-csv-output` for the same `uint8_t`
counter-overflow reason. At least one of `--csv-output`, `--zc-csv-output`,
`--v2-csv-output`, `--ddt-v2-csv-output`, or `--ddt-zero-csv-output` must be
given; without `--csv-output`, the ZC/v2 pair requires both
`--zc-csv-output` and `--v2-csv-output` explicitly (there is no primary CSV
name to derive their defaults from).

## Note

The full exact linear and DL runs use a `2^32` double buffer, about 32 GiB for
the spectrum alone (the same order of magnitude as Simon32/Speck32). For many
keys, the tools keep one more `2^32` double array for the running sum of
squares, so the minimum becomes about 64 GiB before any codebook.
