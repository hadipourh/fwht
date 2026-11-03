# KATAN32 Exact Tools

This directory provides a standalone KATAN32 integration for libfwht. The
KATAN32 constants, 80-bit key schedule, encryption/decryption oracles, and
round-window handling are implemented locally in C.

Files:

- `katan32_exact.h` and `katan32_exact.c`: public exact-analysis API and core.
- `katan32_gpu.cu`: CUDA codebooks, pinned queries, and device-resident sweeps.
- `test_katan32_exact.c`: independent encryption/decryption and API self-test.
- `katan32_linear_sweep.py`: launch linear HW1/HW2 sweeps.
- `katan32_dl_sweep.py`: launch differential-linear HW1/HW2 sweeps.
- `katan32_pinned_distribution.py`: take the strongest row of a sweep CSV and
  sample its pinned coefficient over random keys.

## KATAN32 Conventions

- A block is a 32-bit unsigned integer with `L2` in bits `0..18` and `L1` in
  bits `19..31`.
- A master key is an 80-bit unsigned integer. CLI hexadecimal keys are parsed
  as ordinary integer literals and expanded LSB first, so `0x...01` has only
  master-key bit zero set.
- Every operation uses both a start round and a round count. KATAN's irregular
  round sequence is indexed by the absolute round, so `--start-round` is a
  correctness parameter rather than optional metadata. Pass it explicitly: it
  defaults to 0 in `katan32_linear`, `katan32_dl`, the sweeps, and the Python
  launchers, and `katan32_integral` requires it.

## Build

From the repository root:

```sh
make test-katan32 NO_CUDA=1
make katan32-linear NO_CUDA=1
make katan32-dl NO_CUDA=1
make katan32-linear-sweep NO_CUDA=1
make katan32-dl-sweep NO_CUDA=1
```

When `nvcc` is installed and usable, libfwht enables CUDA automatically. Build
without `NO_CUDA=1`:

```sh
make test-katan32
make katan32-linear
make katan32-dl
make katan32-linear-sweep
make katan32-dl-sweep
```

## Exact Queries

Both single-query tools provide a full-spectrum path and a constant-memory
pinned path. A full spectrum is a `2^32` `double` array, or 32 GiB; multi-key
RMS requires one additional 32 GiB accumulator. The tools require `--force`
for this operation and refuse allocations beyond detected physical memory unless
`--unsafe-memory` is supplied.

```sh
./build/katan32_linear \
  --rounds 29 --start-round 17 \
  --key 0x0f1e2d3c4b5a69782468 \
  --output-mask 0x00000001 --top 8 --dry-run

./build/katan32_dl \
  --rounds 29 --start-round 17 \
  --key 0x0f1e2d3c4b5a69782468 \
  --input-difference 0x00000001 --output-mask 0x00000001 --dry-run
```

The first command plans all input-mask correlations for a fixed output mask.
The second is a pinned differential-linear coefficient and uses O(1) memory.

## Sweeps

The C sweep backends process all 528 Hamming-weight-one/two selectors in one
process and write one CSV row per top result. `--chunk-size` controls the number
of 32 GiB spectra held together, so it trades memory for key-schedule and
optional-codebook reuse. The Python launchers run those backends and construct
reproducible output names.

```sh
python3 ciphers/katan/katan32_linear_sweep.py \
  --rounds 29 --start-round 17 \
  --key 0x0f1e2d3c4b5a69782468 \
  --chunk-size 1 --threads 10 --output-dir ./build/katan_runs --dry-run

python3 ciphers/katan/katan32_dl_sweep.py \
  --rounds 29 --start-round 17 \
  --num-keys 5 --seed 0x1234 \
  --chunk-size 1 --threads 10 --output-dir ./build/katan_runs --dry-run
```

For more than one key, all spectral values are aggregated as RMS, not signed
means. The same deterministic random key sample is regenerated for every fixed
selector in a sweep.

## Discovery Modes And Auxiliary Outputs

The C sweep backends accept `--discovery-mode rms|stable|lower-tail`. `rms` is the default.
`stable` ranks mean absolute coefficient minus its sample standard deviation and
requires at least two random keys.
`lower-tail` ranks the mean absolute coefficient over the weakest `ceil(Q * num_keys)` samples and requires `--num-keys`.
Its default `Q` is `0.20`; pass `--discovery-mode lower-tail --tail-fraction 0.25` for the literal lower quartile.

Every sweep also runs exact auxiliary discovery and writes two more CSVs. Their
paths are derived from the primary CSV as `_zc.csv` and `_v2_top.csv`;
`--zc-csv-output PATH` and `--v2-csv-output PATH` only override these paths.
`--v2-top N` chooses the retained divisibility candidate count. ZC rows are
exactly zero for every tested key. `$v_2$` rows rank the minimum valuation of
nonzero raw Walsh numerators, then the number of keys above that floor. Pairs
that are zero for every key are emitted only in the ZC CSV.

Auxiliary discovery stores a packed ZC bitmap and two one-byte valuation arrays
per active selector, about 8.5 GiB for a full `2^32` domain. CUDA updates this
state directly after the raw FWHT and transfers only packed ZC words and compact
`$v_2$` finalists to the host. The one-byte count-at-floor state limits every
sweep to 255 keys.

## Backends

`--backend auto|cpu|openmp|gpu` selects the backend; `auto` uses the GPU when
one is available. Select the CUDA device with `--gpu-device N` (default 0).

Single-query full-spectrum `katan32_linear` and `katan32_dl` runs build the
truth table or derivative histogram on the host and transform it with the
selected libfwht backend. With a GPU-capable backend and `--codebook`, CUDA
builds the requested forward or inverse KATAN32 codebook on device using the
absolute `start_round` and expanded local key bits, then copies it to the host
analysis buffer. Here the full `2^32` codebook is 16 GiB on both host and
device, in addition to the 32 GiB host spectrum and CUDA FWHT working memory.

Pinned queries do not allocate a codebook or invoke the FWHT. With a GPU
backend they run on the device; otherwise they use the OpenMP scalar enumerator
when OpenMP is enabled.

GPU sweeps run on the device: the codebook and raw spectra stay in device
memory, and only top entries, packed ZC words, and compact `$v_2$` finalists are
copied to the host. They do not need `--codebook`.

Linear fixed-input searches use an inverse codebook; linear fixed-output and DL
fixed-input searches use a forward codebook.

For example, a CUDA-backed linear sweep with a device-built forward codebook is:

```sh
mkdir -p ciphers/katan/results
./build/katan32_linear_sweep \
  --rounds 29 --start-round 17 \
  --key 0x0f1e2d3c4b5a69782468 \
  --fixed-side output \
  --backend gpu --codebook \
  --chunk-size 1 --top 5 \
  --csv-output ciphers/katan/results/linear_r29_gpu.csv \
  --force
```

For a DL sweep, use the forward map in the same way:

```sh
./build/katan32_dl_sweep \
  --rounds 29 --start-round 17 \
  --key 0x0f1e2d3c4b5a69782468 \
  --backend gpu --codebook \
  --chunk-size 1 --top 5 \
  --csv-output ciphers/katan/results/dl_r29_gpu.csv \
  --force
```
