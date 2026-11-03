# Cross-library benchmark environment: AMD EPYC 9554

> **The FFHT files here are superseded.** `benchmarks.md` now carries the
> EPYC 7742 runs in `../epyc7742_linux_20260830/` instead, because that is the
> host the original 2025-12-02 comparison used and its tool wrote a real CSV.
> These files are kept as a second-machine cross-check on a newer EPYC
> generation, not as the cited data. The 8-worker OpenMP sweep here is
> unaffected.

Measurements on the GPU server's host processor: single-thread FFHT
comparisons, an 8-worker CPU versus OpenMP sweep, and a batched sboxU
comparison. The sboxU run also records LibFWHT's kernel time on the server's
NVIDIA H200.

| item | value |
|---|---|
| host | `h200gpu001` |
| CPU | 2 x AMD EPYC 9554 64-Core (x86_64), 128 cores, 1 thread per core |
| CPU family | 25, model 17 |
| LibFWHT path | CPU backend, AVX2 vector path active |
| compiler (FFHT runs) | `cc -O3 -std=c11 -march=native`, single-threaded |
| date | 2026-08-30 |

This is the same host recorded in `../h200_epyc9554_20260829/`, measured here
mainly for its processor rather than its graphics processor.

## Files

`fwht_cpu_openmp_epyc9554_8workers.csv` — paired CPU versus OpenMP sweep,
\(2^{10}\) to \(2^{30}\), 21 rows, 20 balanced paired samples per size, 8 OpenMP
workers. Every size passed its check. The table is in `../benchmarks.md`.

`sboxu_host_parallel.csv` and `sboxu_gpu_kernel.csv` — batched Boolean
Walsh-spectrum sweep against upstream sboxU, \(2^{10}\) to \(2^{27}\), 18 rows
each, all `PASS`. The host half uses 8 workers and a batch of 8 from
\(2^{13}\) upward; LibFWHT leads at 14 of 18 sizes, 1.01x to 3.70x, with sboxU
ahead at \(2^{16}\) to \(2^{18}\). The GPU half records the NVIDIA H200's
identity on every row and is a separate device-kernel measurement, not a speedup
against sboxU, which has no GPU backend.

`ffht_int32_vs_libfwht.csv` — LibFWHT `int32_t` against FFHT `float`, 18 rows,
\(2^{8}\) to \(2^{25}\), 30 iterations per size. Not datatype-matched.

`ffht_fp64_vs_libfwht.csv` — LibFWHT `double` against FFHT `double`, same sizes
and iteration count. This is the datatype-matched comparison.

## Result

FFHT leads at every size in both runs: by 3.57x to 9.75x in the int32 pairing,
and by 2.77x to 5.64x once datatypes are matched. LibFWHT sustains 3.4 to 6.6
GOps/s against FFHT's 12.3 to 37.6 GOps/s.

This is expected and does not contradict the paper, which states only that FFHT
remains faster for its narrower single-thread assembly-oriented workload. FFHT
is x86-only and built on hand-written AVX assembly; LibFWHT trades peak
single-thread speed for portability, several data types, and one shared CPU,
OpenMP, and CUDA code base.

## Reproduce

```bash
make -B -C bench ffht
mkdir -p bench/epyc9554_linux_20260830
./bench/compare_ffht_fwht      --csv bench/epyc9554_linux_20260830/ffht_int32_vs_libfwht.csv
./bench/compare_ffht_fwht_fp64 --csv bench/epyc9554_linux_20260830/ffht_fp64_vs_libfwht.csv
```

The FFHT commands need an upstream FFHT checkout in `otherlibs/FFHT`, which is
not part of this repository. The OpenMP and sboxU commands are in
`../benchmarks.md`.
