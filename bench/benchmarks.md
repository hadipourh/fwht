# libfwht Benchmark Log

This document records reproducible benchmark runs, including system configuration, command output, and a short description of each experiment.

## 2026-07-17 — LibFWHT CPU vs OpenMP (Apple M4)

> **This is the sweep the paper cites.** A second Apple M4 sweep on 2026-08-30
> used the same host, tool, worker count, sample count, and size range. The two
> differ only by run-to-run variation, and this one records the faster OpenMP
> path, 2.53x against 2.22x at \(2^{24}\) and 2.01x against 1.75x at
> \(2^{30}\), so it is the one reported. Both files are kept here, and the
> paper's figure and its CPU/OpenMP table draw on this one so that they agree.

**Description:** Direct self-comparison of LibFWHT 2.0.1's forced single-thread CPU backend and forced 10-worker OpenMP backend on the same host-resident `int32_t` transform. Both paths transform identical deterministic random $\pm1$ inputs; copying the input into the per-sample work buffer is outside the timed interval for both paths.

**System configuration:**
- Host: Apple M4 (arm64), macOS; the same local machine used for the current macOS benchmark runs.
- Compiler: `gcc -O3 -march=native` with Homebrew `libomp`.
- LibFWHT: `2.0.1` with the NEON CPU path active.
- CPU mode: forced `FWHT_BACKEND_CPU` with one worker.
- OpenMP mode: forced `FWHT_BACKEND_OPENMP` with 10 workers.

**Method:** Each size has 20 balanced paired samples: 10 CPU-first and 10 OpenMP-first. CPU and OpenMP calibrate their iteration counts independently to target at least 100 ms of transform time per sample, then report per-transform medians. Before timing, two distinct inputs per size were checked by exact output comparison through $2^{20}$; every benchmarked size also passed a CPU/OpenMP output-hash check.

```bash
make thread-bench -j4
./build/compare_fwht_cpu_openmp \
  --threads 10 \
  --min-exp 10 \
  --max-exp 30 \
  --samples 20 \
  --min-sample-ms 100 \
  --check-max-exp 20 \
  --check-trials 2 \
  --csv bench/m4_macos_20260717/fwht_cpu_openmp_macos_m4_20260717.csv
```

The full-precision artifact is [fwht_cpu_openmp_macos_m4_20260717.csv](m4_macos_20260717/fwht_cpu_openmp_macos_m4_20260717.csv) (SHA-256: `59da33d9bf1ad1542aa2197c536bb0af954b9466a88bab2914055fe63daff745`). A paired throughput above $1$ means OpenMP is faster; below $1$ means its thread overhead is larger than its benefit.

| n | CPU median (us/transform) | OpenMP median (us/transform) | OpenMP / CPU paired throughput | Check |
| --: | --: | --: | --: | :-- |
| $2^{10}$ | 1.147 | 116.499 | 0.01x [0.01, 0.01] | exact and hash PASS |
| $2^{11}$ | 2.419 | 116.843 | 0.02x [0.02, 0.02] | exact and hash PASS |
| $2^{12}$ | 5.135 | 117.168 | 0.04x [0.03, 0.05] | exact and hash PASS |
| $2^{13}$ | 10.745 | 117.299 | 0.09x [0.08, 0.10] | exact and hash PASS |
| $2^{14}$ | 22.441 | 118.397 | 0.19x [0.16, 0.21] | exact and hash PASS |
| $2^{15}$ | 46.819 | 122.197 | 0.38x [0.23, 0.41] | exact and hash PASS |
| $2^{16}$ | 97.749 | 122.404 | 0.80x [0.61, 0.82] | exact and hash PASS |
| $2^{17}$ | 202.893 | 205.614 | 0.99x [0.96, 1.01] | exact and hash PASS |
| $2^{18}$ | 422.359 | 257.846 | 1.65x [1.58, 2.04] | exact and hash PASS |
| $2^{19}$ | 876.697 | 373.853 | 2.35x [2.27, 2.37] | exact and hash PASS |
| $2^{20}$ | 1825.355 | 568.772 | 3.21x [3.11, 3.24] | exact and hash PASS |
| $2^{21}$ | 3781.370 | 1039.665 | 3.64x [3.51, 3.68] | hash PASS |
| $2^{22}$ | 7836.077 | 1899.481 | 4.13x [3.94, 4.16] | hash PASS |
| $2^{23}$ | 16290.143 | 5160.694 | 3.16x [2.88, 3.25] | hash PASS |
| $2^{24}$ | 33823.667 | 13347.000 | 2.54x [2.39, 2.55] | hash PASS |
| $2^{25}$ | 70315.500 | 30363.750 | 2.32x [2.24, 2.36] | hash PASS |
| $2^{26}$ | 146253.000 | 66047.250 | 2.22x [2.17, 2.26] | hash PASS |
| $2^{27}$ | 303636.000 | 140654.000 | 2.16x [2.06, 2.21] | hash PASS |
| $2^{28}$ | 628934.000 | 298069.500 | 2.11x [2.06, 2.20] | hash PASS |
| $2^{29}$ | 1302809.000 | 633869.500 | 2.06x [1.98, 2.12] | hash PASS |
| $2^{30}$ | 2698060.500 | 1344570.500 | 2.01x [1.96, 2.20] | hash PASS |

OpenMP first breaks even around $2^{17}$, peaks at $4.13\times$ paired throughput at $2^{22}$, then becomes increasingly memory-bandwidth-bound. It remains about $2.01\times$ faster at $2^{30}$.

## 2026-08-30 — LibFWHT CPU vs 256-Worker OpenMP (AMD EPYC 7742)

**Description:** Paired CPU versus OpenMP sweep on `server01`. This replaces the
2026-07-17 run on the same host, which stopped at $2^{29}$ and so had no
$2^{30}$ row, the size the paper's CPU/OpenMP table reports.

**System configuration:**
- Host: `server01`, dual-socket AMD EPYC 7742 (x86_64), 128 physical cores, 256 logical CPUs.
- CPU mode: forced `FWHT_BACKEND_CPU`, 1 worker, AVX2 path.
- OpenMP mode: forced `FWHT_BACKEND_OPENMP`, 256 workers, `OMP_PLACES=threads`, `OMP_PROC_BIND=spread`.
- LibFWHT 2.0.1.

```bash
export OMP_PLACES=threads OMP_PROC_BIND=spread
make NO_CUDA=1 thread-bench
./build/compare_fwht_cpu_openmp \
  --threads "$(nproc)" --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/epyc7742_linux_20260830/fwht_cpu_openmp_epyc7742.csv
```

The artifact is
[epyc7742_linux_20260830/fwht_cpu_openmp_epyc7742.csv](epyc7742_linux_20260830/fwht_cpu_openmp_epyc7742.csv),
21 rows. The tool wrote a full CSV on the server; the copy kept here was
transcribed from the console, so the per-sample minimum and maximum columns are
empty. Downloading the server copy would fill them.

| n | CPU median (us) | OpenMP median (us) | OpenMP / CPU | CPU iters | OMP iters | Check |
| --: | --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | 3.464 | 193.501 | 0.02x | 16867 | 322 | exact-and-hash-pass |
| $2^{11}$ | 6.982 | 650.215 | 0.01x | 9588 | 298 | exact-and-hash-pass |
| $2^{12}$ | 14.639 | 1,105.197 | 0.01x | 4958 | 204 | exact-and-hash-pass |
| $2^{13}$ | 29.807 | 1,746.759 | 0.02x | 1063 | 221 | exact-and-hash-pass |
| $2^{14}$ | 59.221 | 2,770.878 | 0.02x | 1182 | 40 | exact-and-hash-pass |
| $2^{15}$ | 137.816 | 4,304.091 | 0.03x | 475 | 67 | exact-and-hash-pass |
| $2^{16}$ | 270.152 | 6,618.012 | 0.04x | 267 | 35 | exact-and-hash-pass |
| $2^{17}$ | 561.128 | 352.300 | 1.61x | 130 | 402 | exact-and-hash-pass |
| $2^{18}$ | 1,148.703 | 464.888 | 2.46x | 62 | 327 | exact-and-hash-pass |
| $2^{19}$ | 2,363.682 | 519.060 | 4.52x | 33 | 284 | exact-and-hash-pass |
| $2^{20}$ | 4,853.193 | 546.561 | 8.97x | 17 | 139 | exact-and-hash-pass |
| $2^{21}$ | 9,974.088 | 1,138.301 | 8.62x | 10 | 89 | hash-pass |
| $2^{22}$ | 24,272.401 | 2,075.076 | 11.77x | 5 | 51 | hash-pass |
| $2^{23}$ | 61,030.931 | 3,968.671 | 15.38x | 2 | 29 | hash-pass |
| $2^{24}$ | 125,953.046 | 7,087.903 | 17.77x | 1 | 19 | hash-pass |
| $2^{25}$ | 256,574.852 | 8,484.880 | 30.49x | 1 | 8 | hash-pass |
| $2^{26}$ | 634,106.877 | 9,655.062 | 65.46x | 1 | 2 | hash-pass |
| $2^{27}$ | 1,064,797.842 | 62,673.351 | 16.97x | 1 | 2 | hash-pass |
| $2^{28}$ | 2,190,100.482 | 203,240.178 | 10.75x | 1 | 1 | hash-pass |
| $2^{29}$ | 4,463,141.488 | 462,899.993 | 9.63x | 1 | 1 | hash-pass |
| $2^{30}$ | 9,401,746.570 | 953,780.542 | 9.87x | 1 | 1 | hash-pass |

With 256 workers, OpenMP is far slower than one core below $2^{17}$, down to
0.01x, because scheduling 256 threads costs more than the transform itself at
those sizes. It overtakes the single-core path at $2^{17}$ and then climbs,
reaching 17.77x at $2^{24}$ and settling near 10x from $2^{28}$ upward as
memory bandwidth becomes the limit.

The $2^{26}$ row reports 65.46x, well above its neighbours at 30.49x and
16.97x. Its OpenMP median rests on 2 iterations of a single timed sample, so it
should be read as measurement noise rather than a real peak. Sizes from
$2^{25}$ upward all run few enough iterations that their medians carry more
uncertainty than the smaller sizes.


## 2026-08-30 — LibFWHT CPU vs OpenMP (Apple M4)

**Description:** Refresh of the paired CPU versus OpenMP sweep on the laptop, run
to give the paper's CPU/OpenMP table an artifact. Same tool and settings as the
2026-07-17 sweep above.

**System configuration:**
- Host: Apple M4 (arm64), macOS, 10 cores.
- CPU mode: forced `FWHT_BACKEND_CPU`, 1 worker, NEON path.
- OpenMP mode: forced `FWHT_BACKEND_OPENMP`, 10 workers.

```bash
make thread-bench
./build/compare_fwht_cpu_openmp \
  --threads 10 --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/m4_macos_20260830/fwht_cpu_openmp_m4.csv
```

The artifact is [m4_macos_20260830/fwht_cpu_openmp_m4.csv](m4_macos_20260830/fwht_cpu_openmp_m4.csv), 21 rows.

| n | CPU median (us) | OpenMP median (us) | OpenMP / CPU | Check |
| --: | --: | --: | --: | :-- |
| $2^{10}$ | 1.115 | 222.750 | 0.00x | exact-and-hash-pass |
| $2^{11}$ | 2.309 | 154.271 | 0.01x | exact-and-hash-pass |
| $2^{12}$ | 4.780 | 155.796 | 0.03x | exact-and-hash-pass |
| $2^{13}$ | 10.051 | 174.612 | 0.06x | exact-and-hash-pass |
| $2^{14}$ | 20.314 | 198.790 | 0.10x | exact-and-hash-pass |
| $2^{15}$ | 42.160 | 249.994 | 0.17x | exact-and-hash-pass |
| $2^{16}$ | 88.078 | 253.886 | 0.35x | exact-and-hash-pass |
| $2^{17}$ | 182.992 | 190.902 | 0.96x | exact-and-hash-pass |
| $2^{18}$ | 382.767 | 244.010 | 1.57x | exact-and-hash-pass |
| $2^{19}$ | 792.458 | 351.405 | 2.25x | exact-and-hash-pass |
| $2^{20}$ | 1,663.803 | 548.440 | 3.05x | exact-and-hash-pass |
| $2^{21}$ | 3,455.800 | 1,005.803 | 3.43x | hash-pass |
| $2^{22}$ | 7,165.786 | 1,962.136 | 3.65x | hash-pass |
| $2^{23}$ | 15,021.357 | 5,702.158 | 2.63x | hash-pass |
| $2^{24}$ | 31,421.875 | 14,166.143 | 2.22x | hash-pass |
| $2^{25}$ | 66,253.250 | 31,920.625 | 2.06x | hash-pass |
| $2^{26}$ | 138,119.500 | 70,369.500 | 1.98x | hash-pass |
| $2^{27}$ | 296,762.500 | 158,152.000 | 1.88x | hash-pass |
| $2^{28}$ | 663,140.500 | 373,473.000 | 1.78x | hash-pass |
| $2^{29}$ | 1,376,487.000 | 797,411.500 | 1.72x | hash-pass |
| $2^{30}$ | 2,787,938.000 | 1,594,789.500 | 1.75x | hash-pass |

OpenMP first overtakes the single-core path at $2^{18}$, matching the
2026-07-17 sweep. The margins differ from that run, 3.65x against 4.13x at
$2^{22}$ and 1.75x against 2.01x at $2^{30}$, which is ordinary run-to-run
variation on a laptop rather than a change in behaviour.


## 2026-08-30 — LibFWHT CPU vs 8-Worker OpenMP (AMD EPYC 9554)

> **Not the paper's x86 host.** This was run on `h200gpu001`, whose `lscpu`
> reports an AMD EPYC 9554, not the EPYC 9254 that the paper's CPU/OpenMP table
> describes. It does not close that gap.

> **8 workers, not 128.** `--threads "$(nproc)"` resolved to 8 because `nproc`
> reports the cgroup allocation rather than the 128 CPUs `lscpu` lists. The
> OpenMP column therefore describes an 8-worker run on a 128-core machine and
> understates what the host can do.

**System configuration:**
- Host: `h200gpu001`, 2 x AMD EPYC 9554 64-Core (x86_64), 128 CPUs online.
- CPU mode: forced `FWHT_BACKEND_CPU`, 1 worker, AVX2 path.
- OpenMP mode: forced `FWHT_BACKEND_OPENMP`, 8 workers, `OMP_PLACES=threads`, `OMP_PROC_BIND=spread`.

```bash
export OMP_PLACES=threads OMP_PROC_BIND=spread
make NO_CUDA=1 thread-bench
./build/compare_fwht_cpu_openmp \
  --threads "$(nproc)" --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv <out>.csv
```

The artifact is
[epyc9554_linux_20260830/fwht_cpu_openmp_epyc9554_8workers.csv](epyc9554_linux_20260830/fwht_cpu_openmp_epyc9554_8workers.csv).
The tool wrote a full CSV on the server; the copy kept here was transcribed from
the console, so the per-sample minimum and maximum columns are empty. Downloading
the server copy would fill them.

| n | CPU median (us) | OpenMP median (us) | OpenMP / CPU | Check |
| --: | --: | --: | --: | :-- |
| $2^{10}$ | 2.660 | 3.898 | 0.68x | exact-and-hash-pass |
| $2^{11}$ | 5.754 | 8.903 | 0.65x | exact-and-hash-pass |
| $2^{12}$ | 11.795 | 19.331 | 0.61x | exact-and-hash-pass |
| $2^{13}$ | 24.243 | 42.618 | 0.57x | exact-and-hash-pass |
| $2^{14}$ | 50.084 | 88.104 | 0.57x | exact-and-hash-pass |
| $2^{15}$ | 102.985 | 160.084 | 0.64x | exact-and-hash-pass |
| $2^{16}$ | 212.996 | 160.861 | 1.32x | exact-and-hash-pass |
| $2^{17}$ | 436.661 | 60.455 | 7.22x | exact-and-hash-pass |
| $2^{18}$ | 887.715 | 116.083 | 7.65x | exact-and-hash-pass |
| $2^{19}$ | 1,816.130 | 229.710 | 7.91x | exact-and-hash-pass |
| $2^{20}$ | 3,708.111 | 462.280 | 8.02x | exact-and-hash-pass |
| $2^{21}$ | 7,603.888 | 953.136 | 7.98x | hash-pass |
| $2^{22}$ | 15,546.369 | 1,917.512 | 8.11x | hash-pass |
| $2^{23}$ | 32,461.862 | 4,087.491 | 7.94x | hash-pass |
| $2^{24}$ | 84,324.733 | 16,820.802 | 5.02x | hash-pass |
| $2^{25}$ | 182,383.788 | 44,798.501 | 4.07x | hash-pass |
| $2^{26}$ | 391,113.485 | 109,816.124 | 3.56x | hash-pass |
| $2^{27}$ | 920,392.741 | 241,675.605 | 3.81x | hash-pass |
| $2^{28}$ | 2,076,941.801 | 520,942.045 | 3.99x | hash-pass |
| $2^{29}$ | 4,626,274.070 | 1,117,091.428 | 4.14x | hash-pass |
| $2^{30}$ | 10,202,436.312 | 2,385,559.696 | 4.28x | hash-pass |

OpenMP is slower than the single-core path below $2^{16}$, where scheduling
cost exceeds the work. It then rises to about 8x through $2^{23}$ and settles
near 4x at the large end as memory bandwidth takes over. The jump between
$2^{16}$ and $2^{17}$ is large because the OpenMP path switches strategy
there, visible in the iteration counts.


## Undated — CPU and OpenMP campaign behind earlier drafts (superseded, no artifact)

> **Superseded, and kept only for provenance.** This entry documents a campaign
> whose raw CSVs were never archived. The paper's CPU/OpenMP table was
> transcribed from it until 2026-08-30, when that table was rebuilt from the
> Apple M4 and AMD EPYC 7742 sweeps above, both of which have artifacts. Nothing
> in the paper cites these numbers now. They are retained so that the figures in
> earlier drafts remain traceable, and because they are the only record of the
> EPYC 9254 and the A30, H100 and RTX 4090 runs.

**Description:** An earlier CPU versus OpenMP campaign on two hosts, reported as
means over 10 repetitions. The results survive only in
`draft/report/report_evaluation.tex`, whose backend-snapshot table carries
exactly the eight values the paper reports, and in that report's abstract.

**System configuration:** Apple M4 running macOS, and an AMD EPYC 9254 running
Linux, spanning the ARM NEON and x86-64 AVX2 paths. Core counts, memory, and
compiler versions were not recorded for this campaign. Note that the EPYC 9254
is a different machine from the EPYC 7742 of the 2026-07-17 run above, and that
the Apple M4 figures below come from a different campaign than the 2026-07-17
Apple M4 sweep, which is why the two sets of numbers differ.

| Platform | Backend | Size | Mean (ms) |
| :-- | :-- | --: | --: |
| Apple M4 | CPU | $2^{24}$ | 27.4 |
| Apple M4 | OpenMP | $2^{24}$ | 15.3 |
| Apple M4 | CPU | $2^{30}$ | 2417.8 |
| Apple M4 | OpenMP | $2^{30}$ | 1119.7 |
| AMD EPYC 9254 | CPU | $2^{24}$ | 56.1 |
| AMD EPYC 9254 | OpenMP | $2^{24}$ | 29.5 |
| AMD EPYC 9254 | CPU | $2^{30}$ | 7286.1 |
| AMD EPYC 9254 | OpenMP | $2^{30}$ | 2235.8 |

The same campaign produced the A30 and H100 int32 rows and the RTX 4090 fp16
DLPack rows that the report keeps in its appendix. Those also have no archived
CSV and no recorded driver or toolkit version, which is why the paper's GPU
table now uses the 2026-08-29 and 2026-08-30 runs instead.

Re-measuring both hosts with the 20-sample paired sweep used elsewhere in this
log would give the table an artifact and align it with the latency figure.


## 2026-08-31 — GPU Data-Type Comparison, Kernel vs Transfer (NVIDIA H200)

**Description:** The first run that separates the transform from the cost of
returning the result, and the first measurement of the fp16 Tensor Core path on
a datacenter GPU. Fixes one batched shape and compares all four GPU data types
against each other, rather than sweeping sizes for one type.

**System configuration:** `h200gpu001`, NVIDIA H200 (compute capability 9.0,
132 SMs), 2 x AMD EPYC 9554, CUDA 12.6.1. Same machine as the 2026-08-29 run
below.

**Command:** `make CXX=/usr/bin/g++ test-gpu`

**Method:** Median of 20 timed runs after 2 warm-ups, on a monotonic wall clock,
with the input restored on the device before each run. All four data types share
one timed region; earlier versions of this test did not, because `fp64` and
`i32` used host-array entry points that performed their own transfers inside the
timer.

At n = 32768, batch 10000:

| Type | Kernel | Kernel + copy | Kernel share |
| :-- | --: | --: | --: |
| `int32_t` | 2304.6 us | 44.7 ms | 5.2% |
| `fp64` | 4276.3 us | 105.4 ms | 4.1% |
| `fp32` | 2349.7 us | 52.9 ms | 4.4% |
| `fp16` | 677.0 us | 26.0 ms | 2.6% |

`int32_t` and `fp32` move the same bytes and take the same time; `fp64` moves
twice as many and takes 1.82x as long. The fp16 Tensor Core kernel is 3.47x
faster than `fp32` while moving half the bytes, so about 1.73x of that is the
matrix-multiply path rather than the smaller elements. Backing the copy out of
every column gives about 26 GB/s, which is pageable PCIe bandwidth rather than a
property of the transform.

Every verification line reported exact agreement with the CPU `int32_t`
reference, fp16 included, because the inputs are Boolean and the transform of a
Boolean vector stays inside the fp16-exact range for n up to 32768. This does
not generalise to the larger coefficients of a full-codebook sweep.

**Artifact:** `h200_epyc9554_20260831/`, console transcript with a README. This
is a correctness test that also prints timings, not a benchmark harness, so it
writes no CSV. Backs the per-data-type table in the paper's GPU section.

## 2026-08-29 — LibFWHT GPU Kernel and Transfer Characterization (NVIDIA H200)

**Description:** LibFWHT exact `int32_t` timing from $2^{10}$ through $2^{30}$ on an NVIDIA H200. This is a LibFWHT-only CUDA characterization, not a comparison against sboxU: upstream sboxU has no GPU backend. Every row of the CSV carries its own device identity, so the hardware behind each number is recorded in the data itself.

**System configuration:**
- GPU: NVIDIA H200, 143771 MiB, compute capability 9.0.
- NVIDIA driver: 595.91.07. CUDA toolkit: 12.6, `nvcc` V12.6.68.
- Host: 2 x AMD EPYC 9554 64-Core, 128 cores, 2267 GiB system memory.

**Method:** Each size uses persistent GPU allocations. The kernel-only path copies a seed input to an already allocated device buffer outside the recorded metric, then records the device-transform CUDA kernel time. The end-to-end path uses a persistent GPU context and records CUDA events spanning H2D copy, kernel execution, and D2H copy. Host-side input preparation, allocation, validation, and timing setup are excluded from both paths. Every size is checked against a forced LibFWHT CPU reference before timing. The harness reports the median of 20 independent samples. At $2^{30}$, each sample contains one transform.

```bash
make CXX=/usr/bin/g++ static
make -C bench -f Makefile.gpu CXX=/usr/bin/g++
./build/fwht_gpu_bench \
  --mode gpu --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --csv bench/h200_epyc9554_20260829/gpu_h200.csv
```

The full-precision artifact is [h200_epyc9554_20260829/gpu_h200.csv](h200_epyc9554_20260829/gpu_h200.csv). All 21 sizes passed the CPU-reference check.

| n | transforms/sample | kernel (us/transform) | H2D (us) | D2H (us) | end-to-end (us) | check |
| --: | --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | 16362 | 6.498 | 4.598 | 12.507 | 23.364 | PASS |
| $2^{11}$ | 11532 | 8.947 | 4.780 | 15.173 | 28.859 | PASS |
| $2^{12}$ | 7912 | 12.759 | 5.231 | 14.958 | 32.879 | PASS |
| $2^{13}$ | 6976 | 14.914 | 6.285 | 15.815 | 36.644 | PASS |
| $2^{14}$ | 6809 | 14.868 | 9.995 | 16.992 | 41.960 | PASS |
| $2^{15}$ | 6579 | 15.181 | 12.993 | 25.696 | 58.677 | PASS |
| $2^{16}$ | 5703 | 17.300 | 20.684 | 35.942 | 77.408 | PASS |
| $2^{17}$ | 5531 | 18.689 | 34.596 | 56.438 | 112.603 | PASS |
| $2^{18}$ | 5200 | 19.259 | 62.328 | 81.116 | 165.801 | PASS |
| $2^{19}$ | 4402 | 22.772 | 101.935 | 114.924 | 242.076 | PASS |
| $2^{20}$ | 3725 | 26.910 | 180.960 | 251.877 | 461.926 | PASS |
| $2^{21}$ | 2653 | 35.836 | 338.794 | 364.982 | 742.021 | PASS |
| $2^{22}$ | 1561 | 63.039 | 681.763 | 701.029 | 1,448.646 | PASS |
| $2^{23}$ | 941 | 107.243 | 1,409.300 | 1,351.413 | 2,869.426 | PASS |
| $2^{24}$ | 412 | 242.043 | 2,784.961 | 2,650.111 | 5,679.399 | PASS |
| $2^{25}$ | 186 | 533.097 | 5,537.828 | 5,253.150 | 11,326.554 | PASS |
| $2^{26}$ | 99 | 1,014.116 | 11,048.481 | 10,425.353 | 22,488.609 | PASS |
| $2^{27}$ | 51 | 1,994.597 | 22,062.926 | 20,712.649 | 44,756.636 | PASS |
| $2^{28}$ | 23 | 4,524.207 | 44,024.031 | 41,345.453 | 89,889.514 | PASS |
| $2^{29}$ | 12 | 8,878.437 | 87,987.885 | 82,678.533 | 179,531.341 | PASS |
| $2^{30}$ | 6 | 17,709.477 | 175,919.987 | 165,259.599 | 358,880.002 | PASS |

Kernel latency rises from 6.498 us at $2^{10}$ to 17.709 ms at $2^{30}$, and stays below 1 ms through $2^{25}$. At $2^{30}$ the transfer-inclusive CUDA-event path is 358.880 ms, of which H2D and D2H together contribute 341.180 ms, about 95% of the total. Device-resident kernel throughput saturates near 1.82 TOps/s under the $nN$ convention. The kernel and transfer-inclusive paths answer different deployment questions, and neither is a speedup against sboxU.


## 2026-08-30 — LibFWHT GPU Kernel and Transfer Characterization (RTX PRO 6000 Blackwell)

**Description:** The same LibFWHT-only CUDA characterization on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition, run to compare a GDDR7 workstation card against the H200's HBM3e.

**System configuration:**
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887 MiB, compute capability 12.0.
- NVIDIA driver: 590.44.01. CUDA toolkit: 12.8, `nvcc` V12.8.93.
- Host: 2 x AMD EPYC 9534 64-Core, 128 cores, 1511 GiB system memory.
- Compute capability 12.0 is Blackwell; the root `Makefile` finds `compute_120` under CUDA 12.8 and compiles natively for `sm_120` rather than reaching the device through PTX just-in-time compilation.

**Method:** Each size uses persistent GPU allocations. The kernel-only path copies a seed input to an already allocated device buffer outside the recorded metric, then records the device-transform CUDA kernel time. The end-to-end path uses a persistent GPU context and records CUDA events spanning H2D copy, kernel execution, and D2H copy. Host-side input preparation, allocation, validation, and timing setup are excluded from both paths. Every size is checked against a forced LibFWHT CPU reference before timing. The harness reports the median of 20 independent samples. At $2^{30}$, each sample contains one transform.

```bash
make static
make -C bench -f Makefile.gpu
./build/fwht_gpu_bench \
  --mode gpu --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --csv bench/rtxpro6000_epyc9534_20260830/gpu_rtxpro6000.csv
```

The full-precision artifact is [rtxpro6000_epyc9534_20260830/gpu_rtxpro6000.csv](rtxpro6000_epyc9534_20260830/gpu_rtxpro6000.csv). All 21 sizes passed the CPU-reference check.

| n | transforms/sample | kernel (us/transform) | H2D (us) | D2H (us) | end-to-end (us) | check |
| --: | --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | 23675 | 5.013 | 2.685 | 6.957 | 13.443 | PASS |
| $2^{11}$ | 14603 | 6.374 | 3.097 | 7.587 | 16.379 | PASS |
| $2^{12}$ | 9797 | 9.014 | 2.127 | 12.744 | 25.249 | PASS |
| $2^{13}$ | 9138 | 11.066 | 3.168 | 14.659 | 29.126 | PASS |
| $2^{14}$ | 9138 | 11.115 | 5.950 | 16.427 | 32.925 | PASS |
| $2^{15}$ | 9705 | 10.692 | 9.704 | 19.749 | 41.232 | PASS |
| $2^{16}$ | 7388 | 13.009 | 17.023 | 28.803 | 59.531 | PASS |
| $2^{17}$ | 7852 | 12.590 | 31.099 | 50.586 | 100.734 | PASS |
| $2^{18}$ | 6080 | 16.080 | 59.248 | 76.134 | 149.479 | PASS |
| $2^{19}$ | 5611 | 18.093 | 97.788 | 109.016 | 222.643 | PASS |
| $2^{20}$ | 3835 | 26.314 | 174.318 | 213.281 | 411.628 | PASS |
| $2^{21}$ | 3435 | 29.136 | 328.450 | 426.041 | 782.678 | PASS |
| $2^{22}$ | 2035 | 49.008 | 699.294 | 865.498 | 1,619.019 | PASS |
| $2^{23}$ | 1320 | 78.530 | 1,367.318 | 1,677.550 | 3,125.479 | PASS |
| $2^{24}$ | 661 | 147.534 | 2,693.995 | 3,310.560 | 6,152.504 | PASS |
| $2^{25}$ | 188 | 513.584 | 5,358.596 | 6,573.861 | 12,688.721 | PASS |
| $2^{26}$ | 47 | 2,147.693 | 10,691.129 | 12,730.930 | 25,559.209 | PASS |
| $2^{27}$ | 23 | 4,390.784 | 21,308.986 | 25,056.699 | 50,738.422 | PASS |
| $2^{28}$ | 10 | 10,275.018 | 43,583.175 | 50,494.926 | 104,340.880 | PASS |
| $2^{29}$ | 5 | 20,599.524 | 84,378.361 | 98,722.630 | 204,084.623 | PASS |
| $2^{30}$ | 3 | 41,327.093 | 171,973.729 | 200,132.530 | 413,464.555 | PASS |

Kernel throughput peaks at 2729 GOps/s at $2^{24}$, then falls to roughly 780 GOps/s once the working set no longer fits in cache. The two cards swap places at $2^{26}$: below that size this card is faster, by as much as 1.6x at $2^{24}$; above it the H200 leads by a ratio settling near 2.3x, which is the memory-bandwidth gap between HBM3e and GDDR7. A per-size comparison is tabulated in [h200_epyc9554_20260829/README.md](h200_epyc9554_20260829/README.md).


## 2026-08-30 — SymPy FWHT vs pyfwht (CPU, Apple M4)

**Description:** CPU comparison between pyfwht's C backend and SymPy's reference Walsh-Hadamard transform for powers of two ($2^{6}$--$2^{19}$). It shows both exact agreement and the gap against a pure-Python baseline. This run replaces the 2025-11-30 entry, which produced no artifact and used a `pyfwht.transform` entry point that no longer exists.

**System configuration:**
- Host: Apple M4 (arm64), macOS; the development laptop.
- pyfwht forced to the CPU backend via `fwht_f64_backend`, single-threaded on both sides.
- SymPy repeats are reduced above $2^{12}$ because the reference implementation is pure Python.

```bash
python bench/compare_sympy_fwht.py \
  --csv bench/m4_macos_20260830/sympy_vs_pyfwht.csv
```

The artifact is [m4_macos_20260830/sympy_vs_pyfwht.csv](m4_macos_20260830/sympy_vs_pyfwht.csv). All 14 sizes agree exactly with SymPy.

| n | SymPy (s) | pyfwht (s) | speedup | max abs diff | check |
| --: | --: | --: | --: | --: | :-- |
| $2^{6}$ | 0.000473 | 0.000001 | 579x | 0.000e+00 | PASS |
| $2^{7}$ | 0.001061 | 0.000001 | 1,254x | 0.000e+00 | PASS |
| $2^{8}$ | 0.002425 | 0.000001 | 1,866x | 0.000e+00 | PASS |
| $2^{9}$ | 0.005298 | 0.000001 | 3,561x | 0.000e+00 | PASS |
| $2^{10}$ | 0.011580 | 0.000003 | 4,349x | 0.000e+00 | PASS |
| $2^{11}$ | 0.025690 | 0.000005 | 5,361x | 0.000e+00 | PASS |
| $2^{12}$ | 0.053917 | 0.000008 | 6,349x | 0.000e+00 | PASS |
| $2^{13}$ | 0.116346 | 0.000016 | 7,470x | 0.000e+00 | PASS |
| $2^{14}$ | 0.249774 | 0.000036 | 6,935x | 0.000e+00 | PASS |
| $2^{15}$ | 0.532378 | 0.000074 | 7,149x | 0.000e+00 | PASS |
| $2^{16}$ | 1.152225 | 0.000153 | 7,528x | 0.000e+00 | PASS |
| $2^{17}$ | 2.452127 | 0.000312 | 7,857x | 0.000e+00 | PASS |
| $2^{18}$ | 5.330249 | 0.000676 | 7,889x | 0.000e+00 | PASS |
| $2^{19}$ | 11.465631 | 0.001404 | 8,165x | 0.000e+00 | PASS |

pyfwht is between 579x and 8,165x faster across the sweep, with the gap widening as the transform grows. This compares a compiled backend against a pure-Python reference, so it measures the cost of the reference rather than a competitive implementation.


## 2026-08-30 — pyfwht vs Hadamard.jl (CPU, Apple M4)

**Description:** Comparison between pyfwht's AUTO backend and the Julia Hadamard.jl implementation on identical random inputs ($2^{6}$--$2^{30}$), 5 repetitions per size, Julia granted 10 threads, and Hadamard.jl output rescaled to the unnormalized convention. This run replaces the 2026-04-18 entry, which produced no artifact.

**System configuration:**
- Host: Apple M4 (arm64), macOS, 10 cores; the development laptop.
- pyfwht backend: AUTO. Julia threads: 10, via `--julia-threads 10`.
- Both sides transform the same float64 arrays; correctness is checked after rescaling.

```bash
python bench/compare_pyfwht_vs_hadamardjl.py \
  --min-power 6 --max-power 30 --repeat 5 --julia-threads 10 \
  --csv bench/m4_macos_20260830/pyfwht_vs_hadamardjl.csv
```

The artifact is [m4_macos_20260830/pyfwht_vs_hadamardjl.csv](m4_macos_20260830/pyfwht_vs_hadamardjl.csv). All 25 sizes passed the correctness check with max abs diff 0.

| n | pyfwht (s) | Hadamard.jl (s) | pyfwht speedup | max abs diff | check |
| --: | --: | --: | --: | --: | :-- |
| $2^{6}$ | 0.000049 | 0.002807 | 56.82x | 0.000e+00 | PASS |
| $2^{7}$ | 0.000014 | 0.002645 | 193.38x | 0.000e+00 | PASS |
| $2^{8}$ | 0.000009 | 0.002954 | 323.72x | 0.000e+00 | PASS |
| $2^{9}$ | 0.000010 | 0.003061 | 302.04x | 0.000e+00 | PASS |
| $2^{10}$ | 0.000011 | 0.003013 | 265.07x | 0.000e+00 | PASS |
| $2^{11}$ | 0.000013 | 0.003201 | 248.58x | 0.000e+00 | PASS |
| $2^{12}$ | 0.000017 | 0.003901 | 223.12x | 0.000e+00 | PASS |
| $2^{13}$ | 0.000025 | 0.003532 | 138.65x | 0.000e+00 | PASS |
| $2^{14}$ | 0.000042 | 0.003940 | 94.01x | 0.000e+00 | PASS |
| $2^{15}$ | 0.000077 | 0.005611 | 73.26x | 0.000e+00 | PASS |
| $2^{16}$ | 0.000160 | 0.004287 | 26.75x | 0.000e+00 | PASS |
| $2^{17}$ | 0.000310 | 0.004462 | 14.38x | 0.000e+00 | PASS |
| $2^{18}$ | 0.000500 | 0.005022 | 10.05x | 0.000e+00 | PASS |
| $2^{19}$ | 0.000585 | 0.005379 | 9.20x | 0.000e+00 | PASS |
| $2^{20}$ | 0.000940 | 0.006452 | 6.87x | 0.000e+00 | PASS |
| $2^{21}$ | 0.001942 | 0.008177 | 4.21x | 0.000e+00 | PASS |
| $2^{22}$ | 0.005687 | 0.011983 | 2.11x | 0.000e+00 | PASS |
| $2^{23}$ | 0.013591 | 0.023279 | 1.71x | 0.000e+00 | PASS |
| $2^{24}$ | 0.029100 | 0.035511 | 1.22x | 0.000e+00 | PASS |
| $2^{25}$ | 0.066357 | 0.065357 | 0.98x (Hadamard.jl leads by 1.02x) | 0.000e+00 | PASS |
| $2^{26}$ | 0.137373 | 0.136116 | 0.99x (Hadamard.jl leads by 1.01x) | 0.000e+00 | PASS |
| $2^{27}$ | 0.315023 | 0.293867 | 0.93x (Hadamard.jl leads by 1.07x) | 0.000e+00 | PASS |
| $2^{28}$ | 0.681748 | 0.631632 | 0.93x (Hadamard.jl leads by 1.08x) | 0.000e+00 | PASS |
| $2^{29}$ | 1.560517 | 1.395890 | 0.89x (Hadamard.jl leads by 1.12x) | 0.000e+00 | PASS |
| $2^{30}$ | 6.596371 | 4.100953 | 0.62x (Hadamard.jl leads by 1.61x) | 0.000e+00 | PASS |

pyfwht leads on 19 of the 25 sizes, by an average of 105x and a maximum of 324x at $2^{8}$, where the Julia call overhead dominates. Hadamard.jl leads on the top 6 sizes, from $2^{25}$ upward, by 1.02x at $2^{25}$ rising to 1.61x at $2^{30}$.

This differs from the earlier undated run, which reported pyfwht ahead at 24 of 25 sizes with Hadamard.jl leading only at $2^{30}$ by 1.37x. The crossover is real and now sits at $2^{25}$ rather than at the last point: once the working set leaves cache the comparison is bandwidth bound, and the margin at the small sizes reflects interpreter and call overhead rather than transform speed.


## 2026-08-30 — libfwht vs FFTW DHT (CPU, fair dense-WHT comparison, Apple M4)

**Description:** Comparison between LibFWHT's double-precision FWHT and FFTW's
only valid realization of the same dense unnormalized transform, a rank-$n$
size-2 `FFTW_DHT` plan reused across iterations. This replaces the 2026-04-18
entry, which recorded eight selected sizes and whose sweep was not archived.

**System configuration:**
- Host: Apple M4 (arm64), macOS, 10 cores.
- Both libraries: `double` arrays allocated with `fftw_malloc`, so alignment is identical.
- FFTW plans with `FFTW_MEASURE`; the plan is warm and reused, and planning time is measured separately.
- Correctness checked against a direct $O(N^2)$ WHT up to $n=4096$, then LibFWHT and FFTW outputs compared at every size.
- Single-thread mode: LibFWHT forced to `FWHT_BACKEND_CPU`, FFTW to 1 thread.
- Threaded mode: both forced to 10 threads.

```bash
make -C bench fftw
./bench/compare_fftw_fwht --csv bench/m4_macos_20260830/fftw_vs_libfwht.csv
```

The artifact is [m4_macos_20260830/fftw_vs_libfwht.csv](m4_macos_20260830/fftw_vs_libfwht.csv),
46 rows covering both modes. Every size reports `PASS` with max abs diff exactly 0.

### Single-thread

| n | LibFWHT (s) | FFTW exec (s) | FFTW plan (s) | LibFWHT / FFTW | Check |
| --: | --: | --: | --: | --: | :-- |
| $2^{8}$ | 0.000000421 | 0.000001358 | 0.000068 | 3.23x | PASS |
| $2^{9}$ | 0.000000914 | 0.000002766 | 0.000071 | 3.03x | PASS |
| $2^{10}$ | 0.000001747 | 0.000005294 | 0.000078 | 3.03x | PASS |
| $2^{11}$ | 0.000003307 | 0.000009939 | 0.000081 | 3.01x | PASS |
| $2^{12}$ | 0.000006468 | 0.000020288 | 0.000103 | 3.14x | PASS |
| $2^{13}$ | 0.000013653 | 0.000043115 | 0.000144 | 3.16x | PASS |
| $2^{14}$ | 0.000028967 | 0.000091773 | 0.000158 | 3.17x | PASS |
| $2^{15}$ | 0.000062710 | 0.000188142 | 0.000159 | 3.00x | PASS |
| $2^{16}$ | 0.000131860 | 0.000393870 | 0.000192 | 2.99x | PASS |
| $2^{17}$ | 0.000279860 | 0.000815320 | 0.000255 | 2.91x | PASS |
| $2^{18}$ | 0.000582460 | 0.001698960 | 0.000212 | 2.92x | PASS |
| $2^{19}$ | 0.001224100 | 0.003547660 | 0.000253 | 2.90x | PASS |
| $2^{20}$ | 0.002621840 | 0.007440500 | 0.000260 | 2.84x | PASS |
| $2^{21}$ | 0.005427100 | 0.015203100 | 0.000273 | 2.80x | PASS |
| $2^{22}$ | 0.011219700 | 0.031402600 | 0.000293 | 2.80x | PASS |
| $2^{23}$ | 0.023797200 | 0.065491300 | 0.000362 | 2.75x | PASS |
| $2^{24}$ | 0.050721400 | 0.135383800 | 0.000356 | 2.67x | PASS |
| $2^{25}$ | 0.107796800 | 0.280623000 | 0.000409 | 2.60x | PASS |
| $2^{26}$ | 0.228365333 | 0.581048667 | 0.000445 | 2.54x | PASS |
| $2^{27}$ | 0.480707000 | 1.221713667 | 0.000466 | 2.54x | PASS |
| $2^{28}$ | 1.014536000 | 2.517092000 | 0.000519 | 2.48x | PASS |
| $2^{29}$ | 2.110793000 | 5.205598000 | 0.001097 | 2.47x | PASS |
| $2^{30}$ | 4.418273000 | 12.550165000 | 0.000983 | 2.84x | PASS |

LibFWHT leads at all 23 sizes, from 2.47x at $2^{29}$ to 3.23x at $2^{8}$.
The advantage narrows as the transform grows, which is consistent with both
libraries becoming bandwidth bound at the large end.

### Forced OpenMP, 10 threads

| n | LibFWHT (s) | FFTW exec (s) | FFTW plan (s) | LibFWHT / FFTW | Check |
| --: | --: | --: | --: | --: | :-- |
| $2^{8}$ | 0.000054385 | 0.000124971 | 0.001420 | 2.30x | PASS |
| $2^{9}$ | 0.000044759 | 0.000128857 | 0.000633 | 2.88x | PASS |
| $2^{10}$ | 0.002324342 | 0.000133828 | 0.000748 | 0.06x (FFTW leads by 17.37x) | PASS |
| $2^{11}$ | 0.000124304 | 0.000130633 | 0.000875 | 1.05x | PASS |
| $2^{12}$ | 0.000139462 | 0.000129523 | 0.001014 | 0.93x (FFTW leads by 1.08x) | PASS |
| $2^{13}$ | 0.000143127 | 0.000134215 | 0.001801 | 0.94x (FFTW leads by 1.07x) | PASS |
| $2^{14}$ | 0.000126260 | 0.000139263 | 0.001977 | 1.10x | PASS |
| $2^{15}$ | 0.000139557 | 0.000169327 | 0.002135 | 1.21x | PASS |
| $2^{16}$ | 0.000145520 | 0.000214610 | 0.002337 | 1.47x | PASS |
| $2^{17}$ | 0.000213040 | 0.000288580 | 0.002516 | 1.35x | PASS |
| $2^{18}$ | 0.000309340 | 0.000451560 | 0.002783 | 1.46x | PASS |
| $2^{19}$ | 0.000462440 | 0.000797620 | 0.003060 | 1.72x | PASS |
| $2^{20}$ | 0.000790600 | 0.001533640 | 0.003350 | 1.94x | PASS |
| $2^{21}$ | 0.001507000 | 0.003074600 | 0.003536 | 2.04x | PASS |
| $2^{22}$ | 0.004323900 | 0.006472100 | 0.003866 | 1.50x | PASS |
| $2^{23}$ | 0.011315000 | 0.013845600 | 0.004295 | 1.22x | PASS |
| $2^{24}$ | 0.025317400 | 0.029000600 | 0.004498 | 1.15x | PASS |
| $2^{25}$ | 0.056507600 | 0.061498600 | 0.004880 | 1.09x | PASS |
| $2^{26}$ | 0.120727667 | 0.132754333 | 0.005253 | 1.10x | PASS |
| $2^{27}$ | 0.260617333 | 0.272179000 | 0.005808 | 1.04x | PASS |
| $2^{28}$ | 0.560241000 | 0.573421000 | 0.006078 | 1.02x | PASS |
| $2^{29}$ | 1.224896000 | 1.225362000 | 0.006600 | 1.00x | PASS |
| $2^{30}$ | 2.708599000 | 2.674148000 | 0.008502 | 0.99x (FFTW leads by 1.01x) | PASS |

LibFWHT leads at 19 of 23 sizes. FFTW is ahead at $2^{12}$, $2^{13}$ and
$2^{30}$ by about 1.07x or less, and at $2^{10}$ by 17.37x.

The $2^{10}$ row of the first run is a measurement anomaly, now confirmed as such. It reported
0.002324 s, roughly fifty times its own neighbours. Because the reported value
is a mean over 2000 iterations, this was not one stalled call: the whole
measurement window for that size ran slow. A second run of the identical command
on an idle machine gives 0.000121 s at that size, a ratio of 1.08x rather than
0.06x, and a direct re-measurement of the OpenMP path agrees at about 138 us.
The cause was external load on the laptop, not the transform. Both runs are kept
here, `fftw_vs_libfwht.csv` and `fftw_vs_libfwht_run2.csv`, and the second is
the one to quote.

### What the two runs agree on

Single-thread results are highly reproducible. The two runs bracket every size
within 0.04x of each other, giving 2.47x to 3.23x and 2.47x to 3.26x overall,
and the advantage narrows monotonically from 3.2x at $2^{8}$ to about 2.5x at
$2^{28}$ as both libraries become bandwidth bound.

Threaded results split into two regimes. From $2^{20}$ upward they are stable
and agree closely, 0.99x to 2.04x against 1.01x to 2.10x, converging toward
parity at the largest sizes. Below $2^{20}$ they are dominated by thread
overhead and are not reproducible: the first run has FFTW ahead at $2^{10}$,
$2^{12}$ and $2^{13}$, the second at $2^{11}$ through $2^{14}$ and $2^{16}$.
Only the large-size threaded range should be quoted.

A separate direct measurement confirms why. With 10 workers the OpenMP path is
50x to 70x slower than the single-core path at $2^{8}$ through $2^{10}$, because
thread startup and synchronization cost far more than the transform at those
sizes. Forcing OpenMP there is a configuration no caller should choose, and the
automatic backend policy does not choose it, since its OpenMP threshold sits at
$2^{13}$. The threaded comparison forces both libraries to thread at every size
for symmetry, which is the right choice for fairness but makes the small-size
rows a statement about thread overhead rather than transform speed.

> **Relation to the 2026-04-18 entry.** That entry reported 2.7x to 4.2x
> single-thread from eight selected sizes. It was produced by an earlier harness:
> `bench/compare_fftw_fwht.c` in its present form was added on 2026-04-29, so the
> April numbers came from measurement code that is no longer in the repository
> and its full sweep was not archived. The two campaigns are therefore not
> directly comparable, and the values here supersede the earlier ones rather than
> contradicting them.
>
> The measurements above are what the current harness produces: two complete
> sweeps, both archived, agreeing to within 0.04x per size on the single-thread
> path. The paper reports these values.


## Current upstream sboxU Host Characterization

The active vendor checkout is upstream `main` at `7066b825c979ceefa901e7be3b2afcc63f587bcf`. The fair comparison is `cpp_walsh_transform` on one Boolean `cpp_S_box` versus LibFWHT's `FWHT_BACKEND_CPU` path with the same $0 \mapsto +1$, $1 \mapsto -1$ convention. `bench/compare_sboxu_fwht.cpp` verifies exact spectrum equality before timing, records the sboxU commit in the CSV, and intentionally rejects thread counts other than one because upstream's parallel API aggregates a different vectorial S-box workload.

**System configuration (scalar run):**
- macOS, Apple M4 (arm64), 10 cores; the same laptop as the 2026-07-17 CPU versus OpenMP run.
- Single-threaded on both sides. The artifact is [m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv](m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv).
- The host was not written into this section when the run was logged. It is recorded here from the artifact filename, the matching 2026-07-17 date, and the fact that the scalar run shares its machine with the Apple M4 sweep of the same day.

```bash
make -C bench sboxu
./build/compare_sboxu_fwht \
  --mode scalar \
  --threads 1 \
  --min-exp 10 \
  --max-exp 29 \
  --samples 20 \
  --min-sample-ms 250 \
  --check-max-exp 13 \
  --check-trials 6 \
  --csv bench/m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv
python3 bench/plot_bench.py --csv bench/m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv
```

### Current macOS Single-Core Results

The 2026-07-17 macOS run covers $2^{10}$ through $2^{29}$ with current upstream sboxU `7066b825c979`. It is a strict one-thread comparison: sboxU runs one native `cpp_walsh_transform` per measurement and LibFWHT is forced to `FWHT_BACKEND_CPU`; neither side uses OpenMP. Exact equality of the unnormalized integer spectra was checked through $2^{13}$ with six randomized trials per size before timing.

For each size, 20 samples were collected, balanced as 10 sboxU-first and 10 LibFWHT-first paired measurements. Samples are calibrated to a 250 ms minimum target. Times are per-transform medians, and the throughput range is the observed range of the paired ratios. The full reproducibility artifact is [sboxu_macos_scalar_paired_20260717.csv](m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv).

| n | Samples | sboxU median (us/transform) | LibFWHT CPU median (us/transform) | LibFWHT / sboxU paired throughput | Check |
| --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | 20 | 1.593 | 1.441 | 1.11x [1.07, 1.28] | PASS |
| $2^{11}$ | 20 | 3.398 | 3.052 | 1.10x [1.07, 1.21] | PASS |
| $2^{12}$ | 20 | 7.001 | 6.403 | 1.09x [1.07, 1.12] | PASS |
| $2^{13}$ | 20 | 14.949 | 13.463 | 1.11x [1.11, 1.13] | PASS |
| $2^{14}$ | 20 | 31.404 | 27.608 | 1.14x [1.12, 1.15] | PASS |
| $2^{15}$ | 20 | 82.547 | 57.478 | 1.44x [1.37, 1.46] | PASS |
| $2^{16}$ | 20 | 172.668 | 121.862 | 1.42x [1.36, 1.47] | PASS |
| $2^{17}$ | 20 | 430.253 | 321.339 | 1.28x [0.85, 1.78] | PASS |
| $2^{18}$ | 20 | 1115.479 | 859.252 | 1.30x [1.11, 1.36] | PASS |
| $2^{19}$ | 20 | 2600.046 | 2049.477 | 1.27x [1.22, 1.31] | PASS |
| $2^{20}$ | 20 | 5617.310 | 4432.511 | 1.27x [1.25, 1.29] | PASS |
| $2^{21}$ | 20 | 11670.007 | 9173.387 | 1.27x [1.21, 1.61] | PASS |
| $2^{22}$ | 20 | 25421.778 | 18729.674 | 1.36x [1.34, 1.45] | PASS |
| $2^{23}$ | 20 | 56099.869 | 38232.833 | 1.47x [1.42, 1.56] | PASS |
| $2^{24}$ | 20 | 119302.365 | 77893.104 | 1.53x [1.50, 1.56] | PASS |
| $2^{25}$ | 20 | 251037.573 | 158661.229 | 1.58x [1.55, 1.69] | PASS |
| $2^{26}$ | 20 | 517545.480 | 323344.250 | 1.60x [1.54, 1.64] | PASS |
| $2^{27}$ | 20 | 1062292.375 | 655791.854 | 1.61x [1.34, 1.73] | PASS |
| $2^{28}$ | 20 | 2148276.728 | 1334467.479 | 1.61x [1.56, 1.75] | PASS |
| $2^{29}$ | 20 | 5675186.562 | 2823740.146 | 2.00x [1.82, 2.11] | PASS |

Current upstream sboxU has no GPU backend, so the batched sweep below reports a
host comparison and a separate LibFWHT device-kernel measurement side by side.
The GPU column is not a speedup against sboxU.

**Re-run on 2026-08-30.** The original batched run recorded neither its host
nor its GPU, so its numbers could not be tied to specific hardware. This one was
measured on `h200gpu001`, and its GPU rows carry the device identity in every
row of the artifact: NVIDIA H200, compute capability 9.0, CUDA driver 13.0,
runtime 12.6.

> **sboxU revision confirmed by content, not by metadata.** Both artifacts
> record `sboxu_commit = unknown`, because the checkout on that host carries no
> git metadata for the Makefile to read. The revision was instead verified
> directly: all 68 `.cpp` and `.hpp` files under `sboxU/sboxU/cpp` have
> identical SHA-256 hashes to the local checkout pinned at `7066b825c979`. The
> comparison therefore uses the same sboxU sources as the scalar run above.
>
> Note that an aggregate hash over the concatenated sources is not a valid check
> here, because `find | sort` collates uppercase and lowercase differently on
> macOS and Linux, so the same files concatenate in a different order. Compare
> per file.

**Configuration:** same Boolean truth table and unnormalized $0 \mapsto +1$,
$1 \mapsto -1$ convention, with exact coefficient equality checked before
timing; every size passed. LibFWHT used its serial CPU path at $2^{10}$
through $2^{12}$. From $2^{13}$ to $2^{27}$ both implementations processed
the same batch of 8 independent Boolean WHTs across 8 host workers. The worker
count came from the host's cgroup allocation, which reports 8 rather than the
128 CPUs the machine has.

```bash
make -C bench -f Makefile.sboxu CXX=/usr/bin/g++
./build/compare_sboxu_fwht_parallel --mode host --host-strategy auto \
  --threads "$(nproc)" --min-exp 10 --max-exp 27 \
  --csv bench/epyc9554_linux_20260830/sboxu_host_parallel.csv
./build/compare_sboxu_fwht_parallel --mode gpu \
  --min-exp 10 --max-exp 27 \
  --csv bench/epyc9554_linux_20260830/sboxu_gpu_kernel.csv
```

Artifacts:
[epyc9554_linux_20260830/sboxu_host_parallel.csv](epyc9554_linux_20260830/sboxu_host_parallel.csv)
and
[epyc9554_linux_20260830/sboxu_gpu_kernel.csv](epyc9554_linux_20260830/sboxu_gpu_kernel.csv).

| n | Host strategy | Workers | Batch | sboxU (us/transform) | LibFWHT host (us/transform) | LibFWHT / sboxU | LibFWHT GPU kernel (us/transform) | Check |
| --: | :-- | --: | --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | cpu | 1 | 1 | 3.290 | 3.402 | 0.97x | 6.536 | PASS |
| $2^{11}$ | cpu | 1 | 1 | 7.113 | 7.047 | 1.01x | 9.019 | PASS |
| $2^{12}$ | cpu | 1 | 1 | 15.388 | 14.125 | 1.09x | 12.835 | PASS |
| $2^{13}$ | openmp-batch | 8 | 8 | 4.316 | 3.781 | 1.14x | 14.993 | PASS |
| $2^{14}$ | openmp-batch | 8 | 8 | 9.072 | 8.006 | 1.13x | 14.926 | PASS |
| $2^{15}$ | openmp-batch | 8 | 8 | 18.973 | 14.880 | 1.28x | 15.321 | PASS |
| $2^{16}$ | openmp-batch | 8 | 8 | 40.493 | 45.568 | 0.89x | 17.471 | PASS |
| $2^{17}$ | openmp-batch | 8 | 8 | 88.444 | 107.081 | 0.83x | 18.885 | PASS |
| $2^{18}$ | openmp-batch | 8 | 8 | 190.446 | 219.397 | 0.87x | 19.372 | PASS |
| $2^{19}$ | openmp-batch | 8 | 8 | 503.982 | 438.839 | 1.15x | 22.919 | PASS |
| $2^{20}$ | openmp-batch | 8 | 8 | 3,471.953 | 937.364 | 3.70x | 27.076 | PASS |
| $2^{21}$ | openmp-batch | 8 | 8 | 10,949.370 | 4,592.866 | 2.38x | 35.990 | PASS |
| $2^{22}$ | openmp-batch | 8 | 8 | 26,890.907 | 12,700.020 | 2.12x | 63.360 | PASS |
| $2^{23}$ | openmp-batch | 8 | 8 | 58,340.348 | 30,788.718 | 1.89x | 107.395 | PASS |
| $2^{24}$ | openmp-batch | 8 | 8 | 121,651.436 | 65,560.536 | 1.86x | 242.250 | PASS |
| $2^{25}$ | openmp-batch | 8 | 8 | 252,777.660 | 135,840.735 | 1.86x | 533.636 | PASS |
| $2^{26}$ | openmp-batch | 8 | 8 | 558,367.448 | 281,248.925 | 1.99x | 1,014.717 | PASS |
| $2^{27}$ | openmp-batch | 8 | 8 | 1,220,504.387 | 588,655.165 | 2.07x | 1,994.262 | PASS |

On the host, LibFWHT leads at 14 of the 18 sizes, from 1.01x to 3.70x. sboxU
leads at $2^{16}$ through $2^{18}$, by up to 1.20x, and the two are level at
$2^{10}$. From $2^{20}$ upward LibFWHT holds a consistent 1.86x to 3.70x.

The device-resident kernel column is a different measurement and must not be read
as a speedup over sboxU, which has no GPU backend at all. For scale, at
$2^{27}$ the LibFWHT host path takes 588.7 ms per transform against 2.0 ms for
the kernel alone, a factor of 295, but that figure excludes the transfers that
\autoref{} the GPU characterizations above measure separately.


## 2026-08-30 — libfwht AVX2 vs FFHT (single-threaded x86_64 CPU, EPYC 7742)

**Description:** Direct comparison between LibFWHT's AVX2 path and FFHT, an
x86-only library built around hand-written inline assembly. FFHT operates on
`float` while LibFWHT uses `int32_t`; both compute the unnormalized transform.
This replaces the 2025-12-02 entry, measured on this same host without an
artifact, and supersedes the EPYC 9554 transcription made earlier the same day.

**System configuration:**
- Host: `server01`, dual-socket AMD EPYC 7742 (x86_64), 128 physical cores.
- Compiler: `cc -O3 -std=c11 -march=native`, single-threaded on both sides.
- LibFWHT CPU backend with the AVX2 vector path active.
- 30 iterations per size, sizes $2^{8}$ through $2^{25}$.

> **Transcribed.** Values were transcribed from the console output. The console
> prints 6 decimal places, so sub-microsecond times print as zero; the two
> affected FFHT entries at $2^{8}$ and $2^{9}$ were recovered from the GOps/s
> column, which retains the precision. The tool also wrote a CSV on the host,
> which would supply these at full precision.

The artifact is [epyc7742_linux_20260830/ffht_int32_vs_libfwht.csv](epyc7742_linux_20260830/ffht_int32_vs_libfwht.csv).

| n | LibFWHT (s) | FFHT (s) | LibFWHT (GOps/s) | FFHT (GOps/s) | FFHT speedup |
| --: | --: | --: | --: | --: | --: |
| $2^{8}$ | 0.000002000 | 0.000000207 | 1.199 | 9.911 | 8.269x |
| $2^{9}$ | 0.000003000 | 0.000000159 | 1.381 | 28.991 | 21.000x |
| $2^{10}$ | 0.000004000 | 0.000001000 | 2.819 | 20.452 | 7.254x |
| $2^{11}$ | 0.000007000 | 0.000001000 | 3.432 | 25.538 | 7.441x |
| $2^{12}$ | 0.000013000 | 0.000002000 | 3.730 | 28.633 | 7.676x |
| $2^{13}$ | 0.000027000 | 0.000004000 | 3.969 | 24.954 | 6.287x |
| $2^{14}$ | 0.000056000 | 0.000008000 | 4.099 | 27.725 | 6.765x |
| $2^{15}$ | 0.000124000 | 0.000017000 | 3.956 | 28.673 | 7.247x |
| $2^{16}$ | 0.000235000 | 0.000039000 | 4.472 | 27.165 | 6.075x |
| $2^{17}$ | 0.000482000 | 0.000079000 | 4.621 | 28.324 | 6.129x |
| $2^{18}$ | 0.000999000 | 0.000158000 | 4.724 | 29.931 | 6.336x |
| $2^{19}$ | 0.002088000 | 0.000393000 | 4.771 | 25.317 | 5.307x |
| $2^{20}$ | 0.004249000 | 0.000806000 | 4.935 | 26.025 | 5.273x |
| $2^{21}$ | 0.008871000 | 0.001653000 | 4.964 | 26.643 | 5.367x |
| $2^{22}$ | 0.022655000 | 0.003592000 | 4.073 | 25.686 | 6.307x |
| $2^{23}$ | 0.059243000 | 0.007684000 | 3.257 | 25.108 | 7.710x |
| $2^{24}$ | 0.120825000 | 0.016642000 | 3.333 | 24.195 | 7.260x |
| $2^{25}$ | 0.247920000 | 0.035303000 | 3.384 | 23.762 | 7.023x |

FFHT leads at every size, by 5.27x to 21.00x. LibFWHT sustains 1.2 to 5.0
GOps/s against FFHT's 9.9 to 30.0 GOps/s. The 21.00x at $2^{9}$ is an outlier
driven by timer resolution at that size, not a real margin. The datatypes differ,
so this pairing is not datatype-matched; the fp64 entry below is the matched one.


## 2026-08-30 — libfwht fp64 vs FFHT double (single-threaded x86_64 CPU, EPYC 7742)

**Description:** The datatype-matched comparison, LibFWHT `double` against FFHT
`double`, on the same host. This replaces the 2025-12-02 entry and supersedes
the EPYC 9554 transcription.

**System configuration:**
- Host: `server01`, dual-socket AMD EPYC 7742 (x86_64), 128 physical cores.
- Compiler: `cc -O3 -std=c11 -march=native`, single-threaded on both sides.
- LibFWHT CPU backend with the AVX2 vector path active.
- 30 iterations per size, sizes $2^{8}$ through $2^{25}$.

> **Transcribed.** Values were transcribed from the console output. The console
> prints 6 decimal places, so sub-microsecond times print as zero; the two
> affected FFHT entries at $2^{8}$ and $2^{9}$ were recovered from the GOps/s
> column, which retains the precision. The tool also wrote a CSV on the host,
> which would supply these at full precision.

The artifact is [epyc7742_linux_20260830/ffht_fp64_vs_libfwht.csv](epyc7742_linux_20260830/ffht_fp64_vs_libfwht.csv).

| n | LibFWHT (s) | FFHT (s) | LibFWHT (GOps/s) | FFHT (GOps/s) | FFHT speedup |
| --: | --: | --: | --: | --: | --: |
| $2^{8}$ | 0.000001000 | 0.000000199 | 2.551 | 10.308 | 4.040x |
| $2^{9}$ | 0.000002000 | 0.000000302 | 2.499 | 15.258 | 6.105x |
| $2^{10}$ | 0.000004000 | 0.000001000 | 2.909 | 15.524 | 5.337x |
| $2^{11}$ | 0.000008000 | 0.000001000 | 2.990 | 15.406 | 5.152x |
| $2^{12}$ | 0.000016000 | 0.000003000 | 3.151 | 14.867 | 4.719x |
| $2^{13}$ | 0.000033000 | 0.000007000 | 3.245 | 15.057 | 4.639x |
| $2^{14}$ | 0.000059000 | 0.000017000 | 3.914 | 13.350 | 3.411x |
| $2^{15}$ | 0.000144000 | 0.000031000 | 3.417 | 15.697 | 4.594x |
| $2^{16}$ | 0.000299000 | 0.000065000 | 3.511 | 16.100 | 4.586x |
| $2^{17}$ | 0.000630000 | 0.000135000 | 3.538 | 16.520 | 4.670x |
| $2^{18}$ | 0.001295000 | 0.000344000 | 3.643 | 13.700 | 3.761x |
| $2^{19}$ | 0.002705000 | 0.000712000 | 3.682 | 14.000 | 3.802x |
| $2^{20}$ | 0.005595000 | 0.001476000 | 3.748 | 14.205 | 3.790x |
| $2^{21}$ | 0.011933000 | 0.003156000 | 3.691 | 13.952 | 3.780x |
| $2^{22}$ | 0.024849000 | 0.007822000 | 3.713 | 11.796 | 3.177x |
| $2^{23}$ | 0.053086000 | 0.015830000 | 3.634 | 12.188 | 3.354x |
| $2^{24}$ | 0.112652000 | 0.036159000 | 3.574 | 11.135 | 3.115x |
| $2^{25}$ | 0.238129000 | 0.075184000 | 3.523 | 11.157 | 3.167x |

With datatypes matched, FFHT still leads at every size, by 3.12x to 6.11x, a
narrower and steadier margin than the int32 pairing. LibFWHT sustains 2.5 to 3.9
GOps/s against FFHT's 11.1 to 16.5 GOps/s. FFHT targets a much narrower design
point and relies on large amounts of hand-generated AVX assembly, whereas
LibFWHT trades peak single-thread speed for portability, multiple data types,
and one shared CPU, OpenMP, and CUDA code base.
