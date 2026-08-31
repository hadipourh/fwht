# GPU benchmark environment: RTX PRO 6000 Blackwell

Recorded before the run, following the same convention as
`../h200_epyc9554_20260829/`: the superseded 2026-07-17 GPU characterization
could not support device-specific claims because its GPU model, driver, and CUDA
toolkit were never captured.

| item | value |
|---|---|
| host | `C.49187121` (container, `/workspace`) |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887 MiB, compute capability 12.0 |
| NVIDIA driver | 590.44.01 |
| CUDA toolkit | 12.8, `nvcc` V12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`) |
| CPU | 2 x AMD EPYC 9534 64-Core, 128 cores total, 2 threads per core, 256 logical |
| system memory | 1511 GiB |
| date | 2026-08-30 |

Compute capability 12.0 is Blackwell. The root `Makefile` queries
`nvcc --list-gpu-arch`, finds `compute_120` under CUDA 12.8, and appends
architecture 120 to `CUDA_ARCH_LIST`, so the kernels are compiled natively for
`sm_120` rather than reaching the device through PTX just-in-time compilation.

The CSV written by `compare_sboxu_fwht_parallel` also carries `gpu_name`,
`gpu_compute_capability`, `gpu_memory_mib`, `cuda_driver_version`, and
`cuda_runtime_version` on every row, so each result is self-identifying and this
table can be checked against the data.

## Build

GPU mode validates every size against LibFWHT's own forced-CPU result and never
calls sboxU, so this uses the standalone `Makefile.gpu` rather than the sboxU
build.

```bash
make static
make -C bench -f Makefile.gpu
```

## Run

```bash
./build/fwht_gpu_bench \
  --mode gpu --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --csv bench/rtxpro6000_epyc9534_20260830/gpu_rtxpro6000.csv
```

## Result

`gpu_rtxpro6000.csv`, 21 rows covering \(2^{10}\) to \(2^{30}\), every row `PASS`.

Device-resident kernel throughput peaks at 2729 GOps/s at \(2^{24}\) under the
\(nN\) convention, then falls to roughly 780 GOps/s once the working set no
longer fits in cache. At \(2^{30}\) the kernel takes 41.327 ms and the
transfer-inclusive total is 413.465 ms.

Comparison with `../h200_epyc9554_20260829/`, kernel median per transform:

| size | H200 | RTX PRO 6000 | faster |
|---|---|---|---|
| \(2^{20}\) | 0.027 ms | 0.026 ms | comparable |
| \(2^{24}\) | 0.242 ms | 0.148 ms | Blackwell, 1.6x |
| \(2^{26}\) | 1.014 ms | 2.148 ms | H200, 2.1x |
| \(2^{30}\) | 17.709 ms | 41.327 ms | H200, 2.3x |

The two cards swap places at \(2^{26}\). Below that the transform is bound by
kernel launch and cache-resident work, where the Blackwell part is consistently
faster. Above it the transform is bound by memory bandwidth, where the H200's
HBM3e outperforms this card's GDDR7 by a factor that settles near 2.3x. This is
the same bandwidth limit that the paper describes for the OpenMP curves, seen
here across two graphics processors.

The CSV reports 97250 MiB of device memory, from `cudaGetDeviceProperties`,
against the 97887 MiB that `nvidia-smi` shows in the table above. The two differ
because the runtime figure excludes memory reserved by the driver.
