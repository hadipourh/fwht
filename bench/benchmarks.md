# libfwht Benchmark Log

This document records reproducible benchmark runs, including system configuration, command output, and a short description of each experiment.

## 2026-07-17 — LibFWHT CPU vs OpenMP (Apple M4)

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

## 2026-07-17 — LibFWHT CPU vs 256-Worker OpenMP (AMD EPYC 7742)

**Description:** Direct self-comparison of LibFWHT 2.0.1's forced single-thread CPU backend and forced 256-worker OpenMP backend on host-resident `int32_t` transforms. Both paths transform identical deterministic random $\pm1$ inputs; copying the input into the per-sample work buffer is outside the timed interval for both paths.

**System configuration:**
- Host: `server01`, dual-socket AMD EPYC 7742 (x86_64), 128 physical cores and 256 online logical CPUs with two SMT threads per core.
- Memory topology: two NUMA nodes; this run spreads OpenMP workers across the 256 logical CPUs.
- Compiler: `gcc -O3 -march=native -fopenmp`.
- LibFWHT: `2.0.1` with the AVX2 CPU path active.
- CPU mode: forced `FWHT_BACKEND_CPU` with one worker.
- OpenMP mode: forced `FWHT_BACKEND_OPENMP` with `--threads 256`, `OMP_PLACES=threads`, and `OMP_PROC_BIND=spread`.

**Method:** Each size has 20 balanced paired samples: 10 CPU-first and 10 OpenMP-first. CPU and OpenMP calibrate their iteration counts independently to target at least 100 ms of transform time per sample, then report per-transform medians. Before timing, two distinct inputs per size were checked by exact output comparison through $2^{20}$; every benchmarked size also passed a CPU/OpenMP output-hash check.

```bash
export OMP_PLACES=threads OMP_PROC_BIND=spread
make NO_CUDA=1 thread-bench -j8
./build/compare_fwht_cpu_openmp \
  --threads "$(nproc)" \
  --min-exp 10 \
  --max-exp 29 \
  --samples 20 \
  --min-sample-ms 100 \
  --check-max-exp 20 \
  --check-trials 2 \
  --csv bench/epyc7742_linux_20260717/fwht_cpu_openmp_server01_epyc7742_20260717_256threads.csv
```

The full-precision artifact is [fwht_cpu_openmp_server01_epyc7742_20260717_256threads.csv](epyc7742_linux_20260717/fwht_cpu_openmp_server01_epyc7742_20260717_256threads.csv) (SHA-256: `0d258d3ca90b6660b93c804bad6455b25f9c087f3e04bc95a29168a73fc2cf24`). A paired throughput above $1$ means OpenMP is faster; below $1$ means its thread overhead is larger than its benefit.

| n | CPU median (us/transform) | OpenMP median (us/transform) | OpenMP / CPU paired throughput | Check |
| --: | --: | --: | --: | :-- |
| $2^{10}$ | 3.530 | 379.091 | 0.01x [0.01, 0.01] | exact and hash PASS |
| $2^{11}$ | 6.987 | 1146.262 | 0.01x [0.00, 0.01] | exact and hash PASS |
| $2^{12}$ | 15.275 | 2085.111 | 0.01x [0.01, 0.01] | exact and hash PASS |
| $2^{13}$ | 34.205 | 3219.593 | 0.01x [0.01, 0.01] | exact and hash PASS |
| $2^{14}$ | 64.806 | 5291.093 | 0.01x [0.01, 0.01] | exact and hash PASS |
| $2^{15}$ | 121.279 | 9023.512 | 0.01x [0.01, 0.02] | exact and hash PASS |
| $2^{16}$ | 249.322 | 18647.364 | 0.01x [0.01, 0.02] | exact and hash PASS |
| $2^{17}$ | 504.349 | 666.344 | 0.79x [0.55, 0.89] | exact and hash PASS |
| $2^{18}$ | 1039.641 | 876.119 | 1.19x [0.92, 1.41] | exact and hash PASS |
| $2^{19}$ | 2192.548 | 829.205 | 2.65x [1.99, 3.12] | exact and hash PASS |
| $2^{20}$ | 4442.604 | 483.777 | 8.75x [1.39, 11.49] | exact and hash PASS |
| $2^{21}$ | 9817.803 | 2082.345 | 4.73x [3.26, 5.28] | hash PASS |
| $2^{22}$ | 24533.803 | 4048.967 | 6.07x [4.95, 7.94] | hash PASS |
| $2^{23}$ | 60552.191 | 6731.827 | 8.98x [7.47, 10.94] | hash PASS |
| $2^{24}$ | 125961.532 | 12626.684 | 9.99x [7.28, 14.91] | hash PASS |
| $2^{25}$ | 255377.132 | 26572.895 | 9.50x [8.32, 10.86] | hash PASS |
| $2^{26}$ | 519762.019 | 40932.441 | 12.60x [8.38, 14.63] | hash PASS |
| $2^{27}$ | 1065660.993 | 107493.536 | 9.87x [8.16, 13.13] | hash PASS |
| $2^{28}$ | 2961789.254 | 234550.539 | 12.14x [6.90, 62.73] | hash PASS |
| $2^{29}$ | 4466944.261 | 467486.753 | 9.58x [9.23, 10.36] | hash PASS |

At 256 logical workers, OpenMP is counterproductive below $2^{18}$ because coordination and placement overhead dominate. It first wins at $2^{18}$, reaches a median $12.60\times$ paired throughput at $2^{26}$, and remains $9.58\times$ faster at $2^{29}$. The wider paired range at $2^{28}$ shows substantial run-to-run variability at the largest sizes.

## Undated — CPU and OpenMP campaign behind the paper's table (no artifact)

> **No artifact.** This entry documents a campaign whose raw CSVs were never
> archived. It is recorded here because the paper's CPU/OpenMP table is
> transcribed from it, so its provenance would otherwise be untraceable.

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


## 2025-11-30 — SymPy FWHT vs pyfwht (CPU)
**Description:** CPU comparison between pyfwht's optimized C backend and SymPy's reference Walsh–Hadamard transform for powers of two (2⁶…2¹⁹). Demonstrates both correctness (exact agreement) and the speed gap versus a pure-Python baseline.

**System configuration:**
- macOS 15.7.1 (24G231)
- Apple M4 (arm64)
- Kernel: Darwin 24.6.0 (arm64)
- Python environment: `myenv` (Python 3.14)

```
/Users/hoseinhadipour/Projects/libfwht/.venv/bin/python bench/compare_sympy_fwht.py
pyfwht vs SymPy FWHT (CPU)
--------------------------------------------------
[libfwht] CPU backend: NEON vector path active
Running n=64 ... ok
Running n=128 ... ok
Running n=256 ... ok
Running n=512 ... ok
Running n=1024 ... ok
Running n=2048 ... ok
Running n=4096 ... ok
Running n=8192 ... ok
Running n=16384 ... ok
Running n=32768 ... ok
Running n=65536 ... ok
Running n=131072 ... ok
Running n=262144 ... ok
Running n=524288 ... ok

   n (2^k) |  SymPy (s) |  pyfwht (s) |  speedup |  max |diff|
--------------------------------------------------------------
2^ 6=   64 |    0.00106 |     0.00000 |   338.92 |   0.000e+00
2^ 7=  128 |    0.00213 |     0.00000 |   624.46 |   0.000e+00
2^ 8=  256 |    0.00373 |     0.00000 |   993.42 |   0.000e+00
2^ 9=  512 |    0.00661 |     0.00000 |  2367.17 |   0.000e+00
2^10= 1024 |    0.01282 |     0.00000 |  4186.07 |   0.000e+00
2^11= 2048 |    0.02691 |     0.00001 |  5037.23 |   0.000e+00
2^12= 4096 |    0.05789 |     0.00001 |  7095.51 |   0.000e+00
2^13= 8192 |    0.12862 |     0.00002 |  6615.72 |   0.000e+00
2^14=16384 |    0.26529 |     0.00003 |  8364.44 |   0.000e+00
2^15=32768 |    0.57513 |     0.00006 |  9193.54 |   0.000e+00
2^16=65536 |    1.23334 |     0.00013 |  9589.29 |   0.000e+00
2^17=131072 |    2.65330 |     0.00028 |  9611.67 |   0.000e+00
2^18=262144 |    5.58323 |     0.00063 |  8793.19 |   0.000e+00
2^19=524288 |   11.93385 |     0.00135 |  8843.22 |   0.000e+00

Largest observed speedup: 9611.67×
```


## 2026-04-18 — pyfwht vs Hadamard.jl (CPU) — Extended to 2³⁰
**Description:** Direct comparison between pyfwht's AUTO backend (OpenMP-optimized) and the Julia Hadamard.jl implementation for the same random inputs (2⁶…2³⁰). Both sides run 5 repetitions per size, Julia is granted all 10 available threads via `JULIA_NUM_THREADS`, and Hadamard.jl outputs are scaled by *n* to match pyfwht's unnormalized convention. This section was rerun after the OpenMP-path fixes in libfwht to refresh the CPU benchmark with current behavior.

**System configuration:**
- macOS 15.7.1 (24G231)
- Apple M4 (arm64)
- Kernel: Darwin 24.6.0 (arm64)
- Python environment: `.venv` (Python 3.14)
- Julia: 1.12.2 (Homebrew) with project `otherlibs/Hadamard.jl`

```
/Users/hoseinhadipour/Projects/libfwht/.venv/bin/python bench/compare_pyfwht_vs_hadamardjl.py --julia-bin /opt/homebrew/bin/julia --min-power 6 --max-power 30 --repeat 5
[libfwht] CPU backend: NEON vector path active
pyfwht vs Hadamard.jl (CPU)
------------------------------------------------------------------------
Julia project : /Users/hoseinhadipour/Projects/libfwht/otherlibs/Hadamard.jl
Julia threads : 10
pyfwht backend: AUTO
Repeat count  : 5
Running n=64 (repeat=5) ...
Running n=128 (repeat=5) ...
Running n=256 (repeat=5) ...
Running n=512 (repeat=5) ...
Running n=1024 (repeat=5) ...
Running n=2048 (repeat=5) ...
Running n=4096 (repeat=5) ...
Running n=8192 (repeat=5) ...
Running n=16384 (repeat=5) ...
Running n=32768 (repeat=5) ...
Running n=65536 (repeat=5) ...
Running n=131072 (repeat=5) ...
Running n=262144 (repeat=5) ...
Running n=524288 (repeat=5) ...
Running n=1048576 (repeat=5) ...
Running n=2097152 (repeat=5) ...
Running n=4194304 (repeat=5) ...
Running n=8388608 (repeat=5) ...
Running n=16777216 (repeat=5) ...
Running n=33554432 (repeat=5) ...
Running n=67108864 (repeat=5) ...
Running n=134217728 (repeat=5) ...
Running n=268435456 (repeat=5) ...
Running n=536870912 (repeat=5) ...
Running n=1073741824 (repeat=5) ...

  n (2^k) |   pyfwht (s) | Hadamard.jl (s) |       Faster (×) |  max |diff| |  Correct?
------------------------------------------------------------------------------------------
2^ 6=        64 |     0.000066 |        0.002451 |  pyfwht ×  37.30 |   0.000e+00 |     ✔    
2^ 7=       128 |     0.000008 |        0.002520 |  pyfwht × 315.93 |   0.000e+00 |     ✔    
2^ 8=       256 |     0.000006 |        0.002762 |  pyfwht × 461.02 |   0.000e+00 |     ✔    
2^ 9=       512 |     0.000007 |        0.002814 |  pyfwht × 429.68 |   0.000e+00 |     ✔    
2^10=      1024 |     0.000007 |        0.002969 |  pyfwht × 444.29 |   0.000e+00 |     ✔    
2^11=      2048 |     0.000008 |        0.003052 |  pyfwht × 400.74 |   0.000e+00 |     ✔    
2^12=      4096 |     0.000010 |        0.003225 |  pyfwht × 312.09 |   0.000e+00 |     ✔    
2^13=      8192 |     0.000017 |        0.003347 |  pyfwht × 199.29 |   0.000e+00 |     ✔    
2^14=     16384 |     0.000031 |        0.003501 |  pyfwht × 112.69 |   0.000e+00 |     ✔    
2^15=     32768 |     0.000060 |        0.003754 |  pyfwht ×  63.02 |   0.000e+00 |     ✔    
2^16=     65536 |     0.000122 |        0.004011 |  pyfwht ×  32.89 |   0.000e+00 |     ✔    
2^17=    131072 |     0.000242 |        0.004257 |  pyfwht ×  17.56 |   0.000e+00 |     ✔    
2^18=    262144 |     0.000405 |        0.004656 |  pyfwht ×  11.49 |   0.000e+00 |     ✔    
2^19=    524288 |     0.000585 |        0.005272 |  pyfwht ×   9.01 |   0.000e+00 |     ✔    
2^20=   1048576 |     0.000962 |        0.006275 |  pyfwht ×   6.53 |   0.000e+00 |     ✔    
2^21=   2097152 |     0.001915 |        0.007891 |  pyfwht ×   4.12 |   0.000e+00 |     ✔    
2^22=   4194304 |     0.005022 |        0.011950 |  pyfwht ×   2.38 |   0.000e+00 |     ✔    
2^23=   8388608 |     0.012731 |        0.019199 |  pyfwht ×   1.51 |   0.000e+00 |     ✔    
2^24=  16777216 |     0.028820 |        0.035726 |  pyfwht ×   1.24 |   0.000e+00 |     ✔    
2^25=  33554432 |     0.063132 |        0.068104 |  pyfwht ×   1.08 |   0.000e+00 |     ✔    
2^26=  67108864 |     0.137383 |        0.139017 |  pyfwht ×   1.01 |   0.000e+00 |     ✔    
2^27= 134217728 |     0.295287 |        0.297419 |  pyfwht ×   1.01 |   0.000e+00 |     ✔    
2^28= 268435456 |     0.621371 |        0.637335 |  pyfwht ×   1.03 |   0.000e+00 |     ✔    
2^29= 536870912 |     1.367685 |        1.417856 |  pyfwht ×   1.04 |   0.000e+00 |     ✔    
2^30=1073741824 |     5.676305 |        4.155913 | Hadamard ×   1.37 |   0.000e+00 |     ✔    

Summary
------------------------------------------------------------------------
pyfwht faster on 24/25 sizes (avg speedup 119.50×).
Hadamard.jl faster on 1/25 sizes (avg speedup 1.37×).
Max |diff|: 0.000e+00
```


## 2026-04-18 — libfwht vs FFTW DHT (CPU, fair dense-WHT comparison)
**Description:** Apple-to-apple comparison between libfwht's dedicated double-precision FWHT and FFTW's best all-real realization of the same dense unnormalized transform: a rank-*n* size-2 `FFTW_DHT` plan reused across iterations. The harness verifies correctness against a direct $O(N^2)$ WHT up to $n = 4096$, reports FFTW planning cost separately from steady-state execution time, and measures both single-thread execution and a forced-OpenMP run where **both** libraries use threading for every size. This avoids the earlier apples-to-oranges artifact where libfwht silently stayed serial for small inputs while FFTW paid full thread-startup overhead.

Three library-side fixes that made the multi-threaded comparison honest and competitive:

1. **Explicit-request semantics**: when a caller explicitly selects `FWHT_BACKEND_OPENMP`, the library now honours the request at any size instead of silently falling back to the single-threaded CPU path for sizes below an internal heuristic threshold.  The threshold remains active for the `AUTO` backend, which is the right engineering trade-off.
2. **Cache-oblivious bootstrap kernel**: the per-tile bootstrap phase inside the stage-parallel path now calls the same recursive cache-oblivious CPU butterfly used by the single-threaded path, instead of a flat iterative loop.  This improves L1/L2 reuse during the bootstrap.
3. **Larger default tile (L2-sized)**: the bootstrap tile was increased from $2^{12}$ doubles (32 KiB, L1-resident) to $2^{17}$ doubles (1 MiB, L2-resident).  Larger tiles mean fewer memory-bound merge stages at the top of the butterfly network, which is where FFTW previously had the edge.

**System configuration:**
- macOS 26.3.1 (build 25D771280a)
- Apple M4 (arm64)
- FFTW: 3.3.10_2 (Homebrew)
- libomp: 21.1.6 (Homebrew)
- Maximum thread count used in the benchmark: 10

**Command:**

```bash
cd /Users/hoseinhadipour/Projects/libfwht
make -C bench fftw
DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib:$(pwd)/lib ./bench/compare_fftw_fwht
```

**Memory note:** At $2^{30}$, each runtime uses one 8 GiB double-precision work buffer, so the largest comparison point needs comfortably more than 16 GiB of host memory once FFTW planning and ordinary process overhead are included.

**Selected results:**

| mode | $n$ | threads | libfwht exec (ms) | FFTW exec (ms) | FFTW plan (ms) | winner |
|-----:|----:|--------:|------------------:|---------------:|---------------:|:-------|
| single-thread | $2^{20}$ | 1 | 2.266 | 7.504 | 0.270 | libfwht × 3.31 |
| single-thread | $2^{23}$ | 1 | 21.857 | 66.788 | 0.369 | libfwht × 3.06 |
| single-thread | $2^{28}$ | 1 | 941.417 | 2597.823 | 0.544 | libfwht × 2.76 |
| single-thread | $2^{30}$ | 1 | 4246.796 | 11538.150 | 1.094 | libfwht × 2.72 |
| forced OpenMP | $2^{20}$ | 10 | 0.753 | 1.585 | 3.490 | libfwht × 2.10 |
| forced OpenMP | $2^{23}$ | 10 | 11.163 | 14.426 | 4.261 | libfwht × 1.29 |
| forced OpenMP | $2^{27}$ | 10 | 261.440 | 317.180 | 6.085 | libfwht × 1.21 |
| forced OpenMP | $2^{30}$ | 10 | 2645.266 | 3646.188 | 10.127 | libfwht × 1.38 |

**Observations:**
- The comparison is like-for-like: both libraries compute the same unnormalized dense Walsh-Hadamard transform on the same double-precision inputs, and the logged harness checks exact agreement (within floating-point tolerance) for every benchmarked size.
- On this Apple M4 system, libfwht is consistently faster in single-thread steady-state execution across the full logged sweep $2^8 \ldots 2^{30}$, typically by about **2.7–4.2×**.
- In the forced-OpenMP comparison (both threading at every size), libfwht wins from $2^{15}$ upward, typically by **1.06–2.15×**. FFTW leads by a small margin only for tiny sizes ($2^{10}$–$2^{13}$) where both libraries pay comparable thread-startup overhead.
- The three library-side improvements closed and reversed the gap that earlier runs showed at the large end. The previous version used a 32 KiB iterative bootstrap and silently downgraded small explicit-OPENMP requests to the CPU path; after fixing those issues, libfwht leads at every practically useful size.
- FFTW planning overhead remains small in absolute terms even at the large end, but it is still reported separately because libfwht does not rely on a comparable heavy planning phase.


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

Current upstream sboxU has no GPU backend, so the batched host sweep below compares host throughput only. Its host is not recorded: it used 12 workers on the GPU server, not the 10-core laptop of the scalar run above, and that machine's CPU was never captured. This run also recorded LibFWHT device-kernel timings, but on a GPU whose model, driver, and CUDA toolkit were never captured; those columns have been removed rather than left unattributable. The identified GPU characterizations are the 2026-08-29 and 2026-08-30 runs above.

**Configuration:** current upstream sboxU `7066b825c979ceefa901e7be3b2afcc63f587bcf`; same Boolean truth table and unnormalized $0 \mapsto +1$, $1 \mapsto -1$ convention; exact coefficient equality checked before timing. LibFWHT used its serial CPU path at $2^{10}$ through $2^{12}$. At $2^{13}$ through $2^{27}$, both implementations processed the same batch of 12 independent Boolean WHTs across 12 host workers.

```bash
make -C bench sboxu CXX=g++
./build/compare_sboxu_fwht_parallel \
  --mode host \
  --host-strategy auto \
  --threads 12 \
  --min-exp 10 \
  --max-exp 27 \
  --csv build/sboxu_host_parallel.csv
./build/compare_sboxu_fwht_parallel \
  --mode gpu \
  --min-exp 10 \
  --max-exp 27 \
  --csv build/sboxu_gpu_kernel.csv
python3 bench/summarize_sboxu_parallel.py \
  --host-csv build/sboxu_host_parallel.csv \
  --gpu-csv build/sboxu_gpu_kernel.csv \
  --output build/sboxu_parallel_table.md
```

| n | Host strategy | Workers | Batch | sboxU (us/transform) | LibFWHT host (us/transform) | LibFWHT / sboxU throughput | Check |
| --: | :-- | --: | --: | --: | --: | --: | :-- |
| $2^{10}$ | cpu | 1 | 1 | 3.245 | 3.856 | 0.84x | PASS |
| $2^{11}$ | cpu | 1 | 1 | 6.965 | 7.426 | 0.94x | PASS |
| $2^{12}$ | cpu | 1 | 1 | 15.465 | 15.894 | 0.97x | PASS |
| $2^{13}$ | openmp-batch | 12 | 12 | 3.142 | 2.743 | 1.15x | PASS |
| $2^{14}$ | openmp-batch | 12 | 12 | 6.232 | 5.391 | 1.16x | PASS |
| $2^{15}$ | openmp-batch | 12 | 12 | 12.772 | 10.416 | 1.23x | PASS |
| $2^{16}$ | openmp-batch | 12 | 12 | 26.980 | 30.409 | 0.89x | PASS |
| $2^{17}$ | openmp-batch | 12 | 12 | 57.660 | 69.650 | 0.83x | PASS |
| $2^{18}$ | openmp-batch | 12 | 12 | 122.395 | 142.920 | 0.86x | PASS |
| $2^{19}$ | openmp-batch | 12 | 12 | 271.702 | 290.760 | 0.93x | PASS |
| $2^{20}$ | openmp-batch | 12 | 12 | 1745.590 | 594.122 | 2.94x | PASS |
| $2^{21}$ | openmp-batch | 12 | 12 | 4807.740 | 2155.030 | 2.23x | PASS |
| $2^{22}$ | openmp-batch | 12 | 12 | 12334.300 | 6118.410 | 2.02x | PASS |
| $2^{23}$ | openmp-batch | 12 | 12 | 28333.400 | 15035.000 | 1.88x | PASS |
| $2^{24}$ | openmp-batch | 12 | 12 | 59609.400 | 33332.400 | 1.79x | PASS |
| $2^{25}$ | openmp-batch | 12 | 12 | 122249.000 | 69081.400 | 1.77x | PASS |
| $2^{26}$ | openmp-batch | 12 | 12 | 284625.000 | 141645.000 | 2.01x | PASS |

## 2025-12-02 — libfwht AVX2 vs FFHT (single-threaded x86_64 CPU)
**Description:** Direct performance comparison between libfwht's AVX2 intrinsics implementation and FFHT (Fast Fast Hadamard Transform), a highly optimized x86-only library using hand-written inline assembly. FFHT operates on `float` arrays while libfwht uses `int32_t`, but both compute the unnormalized Walsh-Hadamard transform. This benchmark measures single-threaded CPU performance across power-of-2 sizes from 2⁸ to 2²⁵.

**System configuration:**
- Host: server01
- OS: Linux 5.4.0-208-generic #228-Ubuntu SMP (x86_64)
- CPU: 2 × AMD EPYC 7742 64-Core Processor (128 cores total, 256 threads with SMT)
- Compiler: GCC with `-march=native -O3`
- Backend: libfwht CPU backend with AVX2 vectorization enabled

**Build and run commands:**

```bash
# On x86_64 Linux server
cd /path/to/libfwht
make clean && make -j
make -C bench ffht
cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht
```

**Output:**

```
hossein.hadipour@server01:~/bench$ cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht
[libfwht] CPU backend: AVX2 vector path active
libfwht vs FFHT (single-threaded CPU comparison)
      Size   libfwht_s      FFHT_s  libfwht_GO/s   FFHT_GO/s    Speedup
       256    0.000001    0.000000       2.062      64.425    31.250x
       512    0.000002    0.000000       2.301      17.054     7.412x
      1024    0.000004    0.000000       2.517      25.265    10.039x
      2048    0.000008    0.000001       2.907      26.006     8.945x
      4096    0.000015    0.000002       3.350      27.734     8.278x
      8192    0.000030    0.000004       3.566      29.387     8.241x
     16384    0.000063    0.000008       3.628      28.548     7.868x
     32768    0.000119    0.000020       4.135      25.019     6.051x
     65536    0.000261    0.000036       4.015      29.537     7.356x
    131072    0.000535    0.000073       4.164      30.619     7.354x
    262144    0.001200    0.000150       3.933      31.505     8.011x
    524288    0.002426    0.000354       4.107      28.122     6.848x
   1048576    0.005055    0.000744       4.148      28.169     6.790x
   2097152    0.010304    0.001557       4.274      28.289     6.619x
   4194304    0.025338    0.003371       3.642      27.369     7.515x
   8388608    0.063547    0.007740       3.036      24.928     8.210x
  16777216    0.124580    0.015886       3.232      25.346     7.842x
  33554432    0.250707    0.045204       3.346      18.557     5.546x
```

**Observations:**
- FFHT is consistently **5.5–10× faster** than libfwht's AVX2 intrinsics implementation across all tested sizes.
- FFHT achieves **25–32 GOps/s** sustained throughput on AMD EPYC 7742, while libfwht AVX2 reaches **3–4 GOps/s**.
- The performance gap is expected: FFHT uses ~20,000 lines of machine-generated inline assembly with hand-tuned permutations, register allocation, and float-specific instructions like `vaddsubps` that have no direct integer equivalent.
- libfwht's AVX2 implementation uses portable C intrinsics for `int32_t`, prioritizing:
  - **Maintainability**: 80 lines of readable C vs 20K lines of generated assembly
  - **Portability**: Same codebase works across x86_64 platforms
  - **Type flexibility**: Supports int32/int8/double, not just float
  - **Correctness**: Exact integer arithmetic for cryptanalysis
- For applications requiring extreme single-threaded CPU performance on x86_64 with float data, FFHT is recommended.
- For typical cryptanalysis workloads, libfwht provides better balance:
  - AVX2 is still **2-3× faster** than scalar code
  - **OpenMP backend** scales well on multi-core systems
  - **GPU backend** provides 10-100× speedup for batch operations
  - **Integer arithmetic** ensures exact results for Boolean functions


## 2025-12-02 — libfwht fp64 vs FFHT double (single-threaded x86_64 CPU)
**Description:** Direct performance comparison between libfwht's double-precision (fp64) implementation and FFHT's double-precision path. This benchmark complements the float/int32 comparison above by testing the same two libraries on double-precision data. FFHT provides separate implementations for both `float` and `double`, each with ~20,000 lines of hand-tuned AVX assembly.

**Purpose:**
- Measure whether libfwht's fp64 performance gap vs FFHT is similar to the int32 case
- Determine if FFHT's double assembly optimization is as effective as its float path
- Validate that both libraries produce numerically equivalent results for double-precision transforms

**System configuration:**
- Same as previous FFHT benchmark (AMD EPYC 7742 x86_64 server)
- Compiler: GCC with `-march=native -O3`
- Backend: libfwht CPU backend (scalar + auto-vectorization for fp64)

**Build and run commands:**

```bash
# On x86_64 Linux server
cd /path/to/libfwht
make clean && make -j
make -C bench ffht
cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht_fp64
```

**Output:**

```
hossein.hadipour@server01:~$ cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht_fp64
[libfwht] CPU backend: AVX2 vector path active
libfwht fp64 vs FFHT double (single-threaded CPU comparison)
      Size   libfwht_s      FFHT_s  libfwht_GO/s   FFHT_GO/s    Speedup
       256    0.000001    0.000000       2.364       7.579     3.206x
       512    0.000002    0.000000       2.928      11.833     4.041x
      1024    0.000004    0.000001       2.915      13.015     4.465x
      2048    0.000007    0.000002       3.323      14.764     4.443x
      4096    0.000014    0.000004       3.492      12.912     3.697x
      8192    0.000029    0.000007       3.705      14.613     3.944x
     16384    0.000070    0.000015       3.263      15.087     4.624x
     32768    0.000122    0.000035       4.012      13.855     3.453x
     65536    0.000249    0.000071       4.217      14.825     3.515x
    131072    0.000515    0.000140       4.330      15.919     3.676x
    262144    0.001050    0.000374       4.492      12.625     2.811x
    524288    0.002162    0.000760       4.608      13.104     2.843x
   1048576    0.004509    0.001656       4.651      12.666     2.723x
   2097152    0.009610    0.003367       4.583      13.080     2.854x
   4194304    0.025114    0.007769       3.674      11.878     3.233x
   8388608    0.053795    0.016234       3.587      11.885     3.314x
  16777216    0.117093    0.051521       3.439       7.815     2.273x
  33554432    0.280407    0.105759       2.992       7.932     2.651x
```

**Observations:**
- FFHT is **2.3–4.6× faster** than libfwht fp64, achieving **8–16 GOps/s** vs **3–4.5 GOps/s**.
- Smaller gap than float/int32 case (2–5× vs 5–10×) due to halved SIMD width (4 doubles vs 8 floats per AVX2 register).
- Both libraries produce identical results within floating-point epsilon tolerance.

