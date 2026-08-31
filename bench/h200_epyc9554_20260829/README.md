# GPU benchmark environment: h200gpu001

Recorded before the run, because the superseded 2026-07-17 GPU characterization
could not be used for device-specific claims: its GPU model, driver, and CUDA
toolkit were never captured.

| item | value |
|---|---|
| host | `h200gpu001` |
| GPU | NVIDIA H200, 143771 MiB, compute capability 9.0 |
| NVIDIA driver | 595.91.07 |
| CUDA toolkit | 12.6, `nvcc` V12.6.68 (`cuda_12.6.r12.6/compiler.34714021_0`) |
| CPU | 2 x AMD EPYC 9554 64-Core, 128 cores total, 1 thread per core |
| system memory | 2267 GiB |
| date | 2026-08-29 |

The CSV written by `compare_sboxu_fwht_parallel` also carries `gpu_name`,
`gpu_compute_capability`, `gpu_memory_mib`, `cuda_driver_version`, and
`cuda_runtime_version` on every row, so each result is self-identifying and this
table can be checked against the data.

## Build

GPU mode validates every size against LibFWHT's own forced-CPU result and never
calls sboxU, so this uses the standalone `Makefile.gpu` rather than the sboxU
build. `CXX` is set explicitly because the login shell's Spack compiler wrapper
fails here.

```bash
make CXX=/usr/bin/g++ static
make -C bench -f Makefile.gpu CXX=/usr/bin/g++
```

## Run

```bash
./build/fwht_gpu_bench \
  --mode gpu --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --csv bench/h200_epyc9554_20260829/gpu_h200.csv
```

## Result

`gpu_h200.csv`, 21 rows covering \(2^{10}\) to \(2^{30}\), every row `PASS`.
Device-resident kernel throughput saturates near 1.8 TOps/s under the \(nN\)
convention; at \(2^{30}\) the kernel takes 17.709 ms while H2D plus D2H adds
341.180 ms, which is the transfer-dominance point the paper's figure makes.

The CSV reports 143157 MiB of device memory, from `cudaGetDeviceProperties`,
against the 143771 MiB that `nvidia-smi` shows in the table above. The two
differ because the runtime figure excludes memory reserved by the driver.

CPU and OpenMP curves for the same figure are measured separately on the Apple
M4 laptop, so the figure remains explicitly cross-platform as its caption states.

## Comparison With The RTX PRO 6000 Blackwell

"Blackwell" below is the NVIDIA RTX PRO 6000 Blackwell Workstation Edition
measured in `../rtxpro6000_epyc9534_20260830/`, compute capability 12.0, 97887
MiB GDDR7, driver 590.44.01, CUDA 12.8. It is a workstation card, not a
datacenter part, so this is a memory-technology comparison rather than a
like-for-like one: HBM3e against GDDR7.

Both columns are median times per transform, in milliseconds, over 20 samples.
The ratio is Blackwell divided by H200, so a value below 1 means Blackwell is
faster and a value above 1 means the H200 is faster.

| size | H200 kernel | Blackwell kernel | ratio | H200 end-to-end | Blackwell end-to-end |
|---|---|---|---|---|---|
| \(2^{10}\) | 0.006 | 0.005 | 0.77 | 0.023 | 0.013 |
| \(2^{11}\) | 0.009 | 0.006 | 0.71 | 0.029 | 0.016 |
| \(2^{12}\) | 0.013 | 0.009 | 0.71 | 0.033 | 0.025 |
| \(2^{13}\) | 0.015 | 0.011 | 0.74 | 0.037 | 0.029 |
| \(2^{14}\) | 0.015 | 0.011 | 0.75 | 0.042 | 0.033 |
| \(2^{15}\) | 0.015 | 0.011 | 0.70 | 0.059 | 0.041 |
| \(2^{16}\) | 0.017 | 0.013 | 0.75 | 0.077 | 0.060 |
| \(2^{17}\) | 0.019 | 0.013 | 0.67 | 0.113 | 0.101 |
| \(2^{18}\) | 0.019 | 0.016 | 0.83 | 0.166 | 0.149 |
| \(2^{19}\) | 0.023 | 0.018 | 0.79 | 0.242 | 0.223 |
| \(2^{20}\) | 0.027 | 0.026 | 0.98 | 0.462 | 0.412 |
| \(2^{21}\) | 0.036 | 0.029 | 0.81 | 0.742 | 0.783 |
| \(2^{22}\) | 0.063 | 0.049 | 0.78 | 1.449 | 1.619 |
| \(2^{23}\) | 0.107 | 0.079 | 0.73 | 2.869 | 3.125 |
| \(2^{24}\) | 0.242 | 0.148 | 0.61 | 5.679 | 6.153 |
| \(2^{25}\) | 0.533 | 0.514 | 0.96 | 11.327 | 12.689 |
| \(2^{26}\) | 1.014 | 2.148 | 2.12 | 22.489 | 25.559 |
| \(2^{27}\) | 1.995 | 4.391 | 2.20 | 44.757 | 50.738 |
| \(2^{28}\) | 4.524 | 10.275 | 2.27 | 89.890 | 104.341 |
| \(2^{29}\) | 8.878 | 20.600 | 2.32 | 179.531 | 204.085 |
| \(2^{30}\) | 17.709 | 41.327 | 2.33 | 358.880 | 413.465 |

The cards swap places at \(2^{26}\). Below that size the transform is limited
by kernel launch overhead and cache-resident work, and Blackwell is faster
throughout, by as much as 1.6x at \(2^{24}\). From \(2^{26}\) upward the
working set no longer fits in cache and the transform becomes bandwidth bound,
where the H200 leads by a ratio that settles near 2.3x.

This is the same bandwidth limit the paper gives for the OpenMP curves, observed
here across two graphics processors instead of across core counts. Dense FWHT
has constant arithmetic intensity, so once a transform exceeds cache its speed
tracks memory bandwidth rather than arithmetic throughput.
