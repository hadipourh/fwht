# Cross-library benchmark environment: AMD EPYC 9554

> **The FFHT files here are superseded.** `benchmarks.md` now carries the
> EPYC 7742 runs in `../epyc7742_linux_20260830/` instead, because that is the
> host the original 2025-12-02 comparison used and its tool wrote a real CSV.
> These files are kept as a second-machine cross-check on a newer EPYC
> generation, not as the cited data. The 8-worker OpenMP sweep here is
> unaffected.

FFHT comparisons measured on the GPU server's host processor. Backend is the
single-thread CPU path; this folder holds no GPU data.

| item | value |
|---|---|
| host | `h200gpu001` |
| CPU | 2 x AMD EPYC 9554 64-Core (x86_64), 128 cores, 1 thread per core |
| CPU family | 25, model 17 |
| LibFWHT path | CPU backend, AVX2 vector path active |
| compiler | `cc -O3 -std=c11 -march=native`, single-threaded |
| date | 2026-08-30 |

This is the same host recorded in `../h200_epyc9554_20260829/`, measured here for
its processor rather than its graphics processor.

## Files

`sboxu_host_parallel.csv` and `sboxu_gpu_kernel.csv` — batched Boolean
Walsh-spectrum sweep against upstream sboxU, \(2^{10}\) to \(2^{27}\), 18 rows
each, all `PASS`. The host half uses 8 workers and a batch of 8 from
\(2^{13}\) upward; LibFWHT leads at 14 of 18 sizes, 1.01x to 3.70x, with sboxU
ahead at \(2^{16}\) to \(2^{18}\). The GPU half records the NVIDIA H200's
identity on every row and is a separate device-kernel measurement, not a speedup
against sboxU, which has no GPU backend.

**On the recorded revision:** both files show `sboxu_commit = unknown`, because
the sboxU checkout on this host has no git metadata. The revision was verified by
content instead: all 68 `.cpp` and `.hpp` sources hash identically to the local
checkout pinned at `7066b825c979`, so this run used the same sboxU as the scalar
comparison in `../m4_macos_20260717/`.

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

## Provenance: transcribed, not tool-written

The binaries on this host were built from a revision predating the `--csv`
option, so the tool wrote no file and these values were transcribed from its
console output. The console prints 6 decimal places, so sub-microsecond times
print as zero; those were recovered from the GOps/s column, which retains the
precision. Five entries are affected, all FFHT times at the smallest sizes:
\(2^{8}\), \(2^{9}\), \(2^{10}\) in the int32 run and \(2^{8}\), \(2^{9}\) in
the fp64 run. Every other value is transcribed exactly as printed.

Re-running after the host has the current sources would replace these files with
tool-written data at full precision.

## Reproduce

```bash
make -B -C bench ffht
mkdir -p bench/epyc9554_linux_20260830
./bench/compare_ffht_fwht      --csv bench/epyc9554_linux_20260830/ffht_int32_vs_libfwht.csv
./bench/compare_ffht_fwht_fp64 --csv bench/epyc9554_linux_20260830/ffht_fp64_vs_libfwht.csv
```
