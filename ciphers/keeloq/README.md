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
make test-keeloq keeloq-linear-sweep keeloq-dl-sweep
```

The full-domain FP64 spectrum is 32 GiB. Stable ranking plus zero-correlation
and Walsh-v2 tracking uses about 72.5 GiB with `--chunk-size 1`, so one attack
job is assigned wholly to one H100. Independent KeeLoq and other-cipher jobs
can run concurrently through `run_scripts/run_sweep_run_v1.sh --gpus 0,1`.
