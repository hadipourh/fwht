# CPU and OpenMP benchmark environment: AMD EPYC 7742

Host benchmarks measured on `server01`. Backends covered here are the
single-thread CPU path and the OpenMP path; this folder holds no GPU data.

| item | value |
|---|---|
| host | `server01`, dual-socket AMD EPYC 7742 (x86_64) |
| cores | 128 physical, 256 logical, 2 SMT threads per core |
| memory topology | 2 NUMA nodes, workers spread across all 256 logical CPUs |
| CPU path | `FWHT_BACKEND_CPU`, 1 worker, AVX2 active |
| OpenMP path | `FWHT_BACKEND_OPENMP`, 256 workers, `OMP_PLACES=threads`, `OMP_PROC_BIND=spread` |
| compiler | `gcc -O3 -march=native -fopenmp` |
| LibFWHT | 2.0.1 |
| date | 2026-07-17 |

## Files

`fwht_cpu_openmp_server01_epyc7742_20260717_256threads.csv` — paired CPU versus
OpenMP sweep, \(2^{10}\) to \(2^{29}\), 20 rows, same paired-sampling method as
the Apple M4 folder. Note the upper limit: this sweep stops at \(2^{29}\) and
contains no \(2^{30}\) row.

## Status: a different machine from the paper's x86 rows

This file does not back the paper's CPU/OpenMP table, and it was never meant to.
The two describe different hosts.

The paper's x86 rows come from an **AMD EPYC 9254** campaign that is documented
in `draft/report/report_evaluation.tex`, whose table carries exactly the eight
values the paper reports. That campaign is real; what is missing is its raw CSV,
which was never archived here. This folder holds a **different** server, an EPYC
7742, measured with a different method.

The numbers therefore differ as expected rather than as a contradiction. The
paper gives 56.1 ms and 29.5 ms at \(2^{24}\), a 1.90x speedup, from the EPYC
9254 with means over 10 repetitions; this CSV gives 126.0 ms and 12.6 ms, a
9.98x speedup, from the EPYC 7742 with medians over 20 samples and 256 workers.
The paper's \(2^{30}\) row has no counterpart here because this sweep stops at
\(2^{29}\).

Either archive the EPYC 9254 data or re-measure. Both new GPU servers carry EPYC
processors, an EPYC 9554 in `../h200_epyc9554_20260829/` and an EPYC 9534 in
`../rtxpro6000_epyc9534_20260830/`, so re-measuring there would put the x86 rows
next to a machine record that is already kept. See `../README.md`.

## Reproduce

```bash
export OMP_PLACES=threads OMP_PROC_BIND=spread
make NO_CUDA=1 thread-bench -j8
./build/compare_fwht_cpu_openmp \
  --threads "$(nproc)" --min-exp 10 --max-exp 29 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/epyc7742_linux_20260717/fwht_cpu_openmp_server01_epyc7742_20260717_256threads.csv
```
