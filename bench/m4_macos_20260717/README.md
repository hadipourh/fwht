# CPU and OpenMP benchmark environment: Apple M4

Host benchmarks measured on the development laptop. Backends covered here are
the single-thread CPU path and the OpenMP path; this folder holds no GPU data.

| item | value |
|---|---|
| host | Apple M4 (arm64), macOS |
| cores | 10 |
| CPU path | `FWHT_BACKEND_CPU`, 1 worker, NEON active |
| OpenMP path | `FWHT_BACKEND_OPENMP`, 10 workers |
| compiler | `gcc -O3 -march=native` with Homebrew `libomp` |
| LibFWHT | 2.0.1 |
| date | 2026-07-17 |

## Files

`fwht_cpu_openmp_macos_m4_20260717.csv` — paired CPU versus OpenMP sweep,
\(2^{10}\) to \(2^{30}\), 21 rows. Each size uses 20 balanced paired samples,
10 CPU-first and 10 OpenMP-first, calibrated to at least 100 ms per sample, and
reports per-transform medians. Every size passed the exact-output and hash
checks.

`sboxu_macos_scalar_paired_20260717.csv` — paired comparison against `sboxU`'s
`cpp_walsh_transform` on one Boolean S-box, \(2^{10}\) to \(2^{29}\), 20 rows,
all `PASS`. Single-thread only, because upstream's parallel API aggregates a
different workload.

## What the paper draws from this folder

The CPU and OpenMP curves of the backend-latency figure, and the three claims
stated next to it, all verified against the CSV:

| claim | value |
|---|---|
| OpenMP first overtakes single-core CPU | \(2^{18}\) |
| OpenMP speedup at \(2^{22}\) | 4.13x |
| OpenMP speedup at \(2^{30}\) | 2.01x |
| LibFWHT versus `sboxU` at \(2^{29}\) | 2.00x |

## Not backed by this folder

The paper's CPU/OpenMP table reports means of 10 repetitions, whereas this sweep
reports medians of 20 samples, and its numbers do not match these files: it
gives 27.4 ms and 15.3 ms at \(2^{24}\) where this CSV gives 33.8 ms and
13.3 ms, and 2417.8 ms and 1119.7 ms at \(2^{30}\) where this CSV gives
2698.1 ms and 1344.6 ms.

That table comes from an earlier campaign on a different pair of hosts, an Apple
M4 and an AMD EPYC 9254, documented in `draft/report/report_evaluation.tex`. Its
raw CSVs were never archived, so it cannot be regenerated or checked from
`bench/`. See `../README.md` and the undated entry in `../benchmarks.md`.

## Reproduce

```bash
make thread-bench -j4
./build/compare_fwht_cpu_openmp \
  --threads 10 --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/m4_macos_20260717/fwht_cpu_openmp_macos_m4_20260717.csv
```
