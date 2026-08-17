# KeeLoq Exact Analysis

This directory integrates KeeLoq into libfwht's exact 32-bit analysis
pipeline. KeeLoq has a 32-bit block, a 64-bit key, and 528 rounds. The round
function and published test vectors come from
[`hadipourh/KeeLoq`](https://github.com/hadipourh/KeeLoq), revision
`58485b267eecc9cdb031979aef35f35c108e45d1` (GPL-3.0).

The integration was adapted on 2026-08-01 for this repository. It adds:

- reduced-round and full 528-round encryption/decryption;
- exact CPU linear and differential-linear analysis;
- device-resident CUDA codebook, histogram, FWHT, stable aggregation,
  zero-correlation, Walsh-v2, and top-k processing;
- a packed 64-bit device key loaded into a register once per thread rather
  than a 528-entry expanded key;
- published-vector, round-trip, cube, and CPU/GPU checks.

Build and test from the repository root:

```sh
make test-keeloq test-keeloq-integral keeloq-linear-sweep keeloq-dl-sweep keeloq-integral
```

## Integral Cube Analysis

`build/keeloq_integral` uses the same cube, constant-parity, zero-count, and
component-count divisibility interface as the Simon32 frontend. It accepts one
64-bit `--key`, or deterministic discovery samples through `--num-keys` and
`--seed`:

```sh
make keeloq-integral
build/keeloq_integral --rounds 128 --num-keys 64 --seed 0x1234 \
  --cube-mask 0x0000ffff --backend auto --report-output keeloq-integral.txt
```

Use `--v2-csv-output` or `--zero-csv-output` for all-output component analysis;
those modes require `--force` after the memory plan is displayed. CUDA-capable
builds use the native KeeLoq cube backend for `--backend gpu`.

## Low-data structural analysis

The strict sub-`2^16` structural and cube campaign is documented in
[`docs/keeloq_low_data_analysis.md`](../../docs/keeloq_low_data_analysis.md).
Its entry points are `make test-keeloq-low-data` and
`run_scripts/run_keeloq_low_data_v1.sh`.

The full-domain FP64 spectrum is 32 GiB. Stable ranking plus zero-correlation
and Walsh-v2 tracking uses about 72.5 GiB with `--chunk-size 1`, so one attack
job is assigned wholly to one H100. Independent KeeLoq and other-cipher jobs
can run concurrently through `run_scripts/run_sweep_run_v1.sh --gpus 0,1`.
