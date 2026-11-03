# CPU and OpenMP benchmark environment: AMD EPYC 7742

Supersedes `../epyc7742_linux_20260717/` on the same host. That sweep stopped at
\(2^{29}\); this one reaches \(2^{30}\), the size the paper's CPU/OpenMP table
reports.

| item | value |
|---|---|
| host | `server01`, dual-socket AMD EPYC 7742 (x86_64) |
| cores | 128 physical, 256 logical |
| CPU path | `FWHT_BACKEND_CPU`, 1 worker, AVX2 active |
| OpenMP path | `FWHT_BACKEND_OPENMP`, 256 workers, `OMP_PLACES=threads`, `OMP_PROC_BIND=spread` |
| LibFWHT | 2.0.1 |
| date | 2026-08-30 |

## Files

`fwht_cpu_openmp_epyc7742.csv` — paired sweep, \(2^{10}\) to \(2^{30}\), 21
rows, 20 balanced paired samples per size. Every size passed its check.

`ffht_int32_vs_libfwht.csv` — LibFWHT `int32_t` against FFHT `float`,
single-threaded, 18 rows, \(2^{8}\) to \(2^{25}\), 30 iterations per size. Not
datatype-matched.

`ffht_fp64_vs_libfwht.csv` — LibFWHT `double` against FFHT `double`, same sizes
and iteration count. This is the datatype-matched comparison. Both FFHT tables
are in `../benchmarks.md`.

## Result

OpenMP overtakes the single-core path at \(2^{17}\), reaches 17.77x at
\(2^{24}\), and settles near 10x from \(2^{28}\) upward where memory bandwidth
bounds it. Below \(2^{17}\) it is far slower, down to 0.01x, because scheduling
256 threads costs more than the transform.

The \(2^{26}\) row reports 65.46x against 30.49x and 16.97x on either side. Its
OpenMP median rests on 2 iterations of one timed sample, so treat it as noise
rather than a peak. Every size from \(2^{25}\) up runs few enough iterations
that its median carries more uncertainty than the smaller sizes.

## Relation to the paper

This is the strongest candidate for the x86 half of the paper's CPU/OpenMP
table. That table currently names an **AMD EPYC 9254**, a machine for which no
data exists anywhere in this repository; the hosts actually measured are this
7742, an EPYC 9554, an EPYC 9534, and an Apple M4. Using this run means naming
the 7742 in the paper.

## Reproduce

```bash
export OMP_PLACES=threads OMP_PROC_BIND=spread
make NO_CUDA=1 thread-bench
./build/compare_fwht_cpu_openmp \
  --threads "$(nproc)" --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/epyc7742_linux_20260830/fwht_cpu_openmp_epyc7742.csv

make -B -C bench ffht
./bench/compare_ffht_fwht      --csv bench/epyc7742_linux_20260830/ffht_int32_vs_libfwht.csv
./bench/compare_ffht_fwht_fp64 --csv bench/epyc7742_linux_20260830/ffht_fp64_vs_libfwht.csv
```

The FFHT commands need an upstream FFHT checkout in `otherlibs/FFHT`, which is
not part of this repository.
