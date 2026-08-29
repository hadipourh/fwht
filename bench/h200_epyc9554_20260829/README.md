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

```bash
make -j"$(nproc)" lib
make -C bench -f Makefile.sboxu -j"$(nproc)"
```

## Run

```bash
./build/compare_sboxu_fwht_parallel \
  --mode gpu --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --csv bench/h200_epyc9554_20260829/libfwht_gpu_kernel_e2e_h200_20260829.csv
```

CPU and OpenMP curves for the same figure are measured separately on the Apple
M4 laptop, so the figure remains explicitly cross-platform as its caption states.
