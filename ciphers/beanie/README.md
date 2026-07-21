# BEANIE Exact Tools

This folder has the exact BEANIE code for libfwht.

Files:

- `beanie_exact.h`: public API
- `beanie_exact.c`: exact linear and differential-linear core
- `test_beanie_exact.c`: self-test
- `cross_test_beanie.c`: cross-validates `beanie_exact.c` against the upstream
  reference implementation from `beanie_cipher-main/reference_implementations/c`

## Cipher

BEANIE is a 32-bit tweakable block cipher for cryptographic mitigations against
software attacks (Gerhalter, Hodzic, Medwed, Nageler, Folwarczny, Nikov,
Hoogerbrugge, Schneider, McConville, Eichlseder; IACR ToSC 2025/4). The
reference implementation lives in `beanie_cipher-main/reference_implementations/`.

- Block: 32 bits, as two 16-bit columns (four nibbles each)
- Key material: a 128-bit key `K` and a 128-bit tweak `T`
- Round function: AddRoundKey, nibble S-box, a fixed nibble shuffle, and a
  GF(2^4) MDS MixColumns applied independently to each 16-bit column (the
  final round drops MixColumns, matching an AES-style "last round" shortcut)
- Key schedule: a PRINCE/TWEAKEY-style schedule turns `(K, T)` into a 128-bit
  value via `rounds` iterations of AddRoundKey/AddConstant, nibble S-box, a
  PRINCE-style column mix, a PRINCE-style shift, a Feistel word swap, and a
  final shuffle; the 128-bit result is split into 4 round-key words, with
  6 more produced as fixed XOR combinations (10 round keys maximum)
- Rounds: the datapath key schedule requires at least 3 rounds (4 round-key
  words) and produces at most 10 round-key words, so `3 <= rounds <= 9`
  (`BEANIE_EXACT_MIN_ROUNDS` / `BEANIE_EXACT_MAX_ROUNDS`)

`beanie_exact_init_key` takes the 32-byte concatenation `K || T` (both
big-endian); `beanie_exact_init_key_kt` takes `K` and `T` as separate 16-byte
arrays.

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

From `code/fwht`:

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
CPU/OpenMP path still works either way. U-shape mode is CPU/OpenMP-only (the
GPU pipeline is single-schedule).

The `beanie-linear` target also builds `build/beanie_linear_sweep`, and
`beanie-dl` also builds `build/beanie_dl_sweep`.

## Self-Test

```bash
./build/test_beanie_exact
```

## Cross-Validation

```bash
gcc -O2 -o build/cross_test_beanie \
  ciphers/beanie/cross_test_beanie.c ciphers/beanie/beanie_exact.c \
  -Iinclude -Llib -lfwht -lm
./build/cross_test_beanie
```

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

## Sweep Backends

`build/beanie_linear_sweep` and `build/beanie_dl_sweep` sweep every
Hamming-weight-1-or-2 mask/difference in one process, reusing key schedules
and optional forward codebooks across selectors. Use `--help` on each binary
for the full option list (CSV output, chunk size, GPU backend selection).

## Note

The full exact linear and DL runs use a `2^32` double buffer, about 32 GiB for
the spectrum alone (the same order of magnitude as Simon32/Speck32). For many
keys, the tools keep one more `2^32` double array for the running sum of
squares, so the minimum becomes about 64 GiB before any codebook.
