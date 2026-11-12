# libfwht API Guide

This document explains how to use libfwht at three levels: the C/CUDA library, the command-line interface, and the Python bindings. Use it as a reference when integrating the Walsh-Hadamard transform into your own tooling.

### Upgrading existing applications

- Python in-place calls now reject wrong dtypes, noncontiguous, read-only or misaligned arrays. Prepare a writable, contiguous array of the exact dtype and use that array's result; see the [array contracts](../python/README.md#array-and-concurrency-contracts).
- Context normalization now scales double transforms by `1/sqrt(n)` and rejects integer transforms. Leave it disabled for unnormalized Walsh coefficients.
- Include `fwht_cuda.h` for CUDA APIs. Custom device callbacks require `libfwht_callbacks.a` and an `nvcc -rdc=true` link, including the host link flags described below. Ordinary libraries reject non-NULL callbacks; callbacks above the device's threads-per-block limit are rejected.
- Prefer the `fwht_context_batch_*` APIs with `size_t` counts and `fwht_f16_cuda_device` with `fwht_status_t`; legacy wrappers remain available. Free allocating-transform results with `fwht_free()`.
- `fwht_has_gpu()` now checks runtime availability; use `fwht_has_cuda_support()` to query the build. Configure thresholds explicitly with `fwht_set_backend_thresholds()`; working-directory files are no longer loaded. Diagnostics require `FWHT_LOG_DISPATCH=1`.
- Cipher CUDA implementations now live in `libfwht_ciphers.a` (`make cipher-lib`) and use the `fwhtc_` symbol prefix. Rebuild cipher consumers against that archive; core users need no cipher archive.

---

## 1. Getting Started

| Step | Command | Notes |
|------|---------|-------|
| Default build | `make` | Produces `lib/libfwht.a` plus `.so` (Linux) or `.dylib` (macOS); enables CUDA when the `nvcc` probe succeeds |
| Force a CPU-only build | `make NO_CUDA=1` | Omits CUDA even when `nvcc` is available |
| Run the regression suite | `make test` | Builds and runs the C correctness tests |
| Build the CLI | `make cli` | Creates `build/fwht_cli` linked against the shared library |
| Build examples | `make examples` | Generates sample programs under `examples/` |

To link libfwht into your own C program, include the header and link against `libfwht`:

```c
#include "fwht.h"
#include <stdio.h>
// gcc app.c -Iinclude -Llib -lfwht -lm -o app -Wl,-rpath,$(pwd)/lib
```

Fundamentals:
- All transform sizes must be powers of two (`fwht_is_power_of_2` helps with validation).
- The core transform APIs run in-place; `fwht_compute_*` is the allocating out-of-place alternative.
- Concurrent transforms need distinct input/output buffers. Do not concurrently modify or destroy the same context.

Buffers must be large enough for the declared dimensions and aligned for their
element type. Mutable arrays in a batch must be disjoint. The C API checks sizes
and null pointers, but cannot discover the allocation extent behind a pointer.
Free results from `fwht_compute_*` with `fwht_free()`, including across shared
library boundaries. An explicit backend is honored by allocating transforms;
they return `NULL` if it is unavailable or the operation fails.

Validation failures leave buffers unchanged. A failure after computation starts
(including integer overflow or a later batch allocation failure) may leave
partially transformed data. Check every status; do not use a failed result as a
complete spectrum. Unchecked integer transforms require inputs whose intermediate
values fit the integer type. Use `fwht_i32_safe()` when overflow detection is needed.

`fwht_config_t.normalize = true` divides every double result by `sqrt(n)` across
single, pointer-batch and contiguous-batch context calls. Integer context calls
reject normalization before modifying their inputs. OpenMP thread counts apply
to the library's parallel regions without changing the caller's OpenMP settings.

Backend-selection helpers:
- `fwht_recommend_backend(n)` recommends a backend for one transform of size `n`.
- `fwht_recommend_batch_backend(n, batch_size)` recommends a backend for repeated host-side batch work by applying the same threshold logic to total work `n * batch_size`.

`fwht_set_backend_thresholds(openmp_elements, gpu_elements)` changes the positive
thresholds explicitly and safely across threads; `fwht_get_backend_thresholds()`
returns a consistent pair. Defaults are 8192 and 1048576 elements. Tuner output
must be read and applied by the application: no working-directory JSON file is
loaded implicitly. `FWHT_LOG_DISPATCH=1` enables diagnostics; default calls are quiet.

For CUDA extensions include `fwht_cuda.h` and link a CUDA-enabled library.
`fwht_has_cuda_support()` checks the build and `fwht_has_gpu()` checks the runtime.
CPU consumers can include `fwht.h` without a CUDA toolkit. The legacy combination
of `USE_CUDA` and `fwht.h` remains supported.

GPU contexts retain the device selected at creation and restore the caller's
device after compute or destruction. Their integer and double buffers allocate
on first use and grow independently, bounded by the declared maximum dimensions.
Serialize operations on a shared C context. Independent contexts can be used by
different threads. Kernel toggles, profiling enablement and last metrics belong
to the calling host thread. Convenience Boolean, S-box and LAT caches are
synchronized and track their owning device; calls sharing a cache may serialize.
Use `fwht_gpu_release_caches()` before CUDA runtime teardown to release those
caches. This does not destroy contexts created by the application.

Callbacks currently support transforms no larger than the device's maximum
threads per block. Unsupported sizes return `FWHT_ERROR_INVALID_ARGUMENT` before
writing output. Integer and double callbacks retain separate parameter pointers.

Custom device callbacks require the optional `lib/libfwht_callbacks.a` archive,
built by `make callback-lib`. Link it explicitly with the application's CUDA
code using `nvcc -rdc=true`, with the same CUDA architectures used to build the
archive. Include the host link flags for OpenMP (`-Xcompiler -fopenmp` on Linux
when enabled), pthreads (`-Xcompiler -pthread`) and math (`-lm`). The archive
contains the complete core library, so do not also link `-lfwht`.
`make example-gpu-callbacks` provides a complete build example.

The ordinary shared/static libraries reject non-NULL callbacks with
`FWHT_ERROR_BACKEND_UNAVAILABLE`; clearing callbacks with NULL still succeeds.
CUDA requires a callback and its calling kernel to participate in the same
device link, and its device linker ignores shared libraries. See
[NVIDIA's CUDA linking documentation](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-compiler-driver-nvcc/index.html#libraries).
`make test-cuda-contracts` tests both the ordinary shared library and the callback
archive. Tests are quiet by default apart from their pass/fail summaries. Use
`make TEST_VERBOSE=1 test-cuda-contracts` to enable kernel-selection logs and
CUDA error diagnostics when investigating a failure. The Makefile explicitly
sets `FWHT_LOG_DISPATCH=0` for normal test runs so an inherited shell setting
cannot enable tracing accidentally. Test failures are always printed. Library
users and direct executable invocations still control tracing through
`FWHT_LOG_DISPATCH`.

`make test` and `make test-gpu` run correctness checks without performance
benchmarks or kernel tracing by default. Use `make bench-gpu` to request GPU
timing tables explicitly; it runs `build/test_gpu --benchmark`.

On a GPU node use `make test test-cuda-contracts TEST_REQUIRE_GPU=1`. Without
this flag, a missing device produces explicit skips. Allocation, transfer and
execution errors after device detection fail the tests. These commands require
no network access. The FP16 API returns `fwht_status_t` and takes `size_t`
dimensions; its legacy `fwht_batch_f16_cuda_device` wrapper retains integer error
codes and unsigned counts.

---

## 2. Core Integer Transforms

Convert Boolean truth tables into ±1 integers and call the int32 interface:

```c
#include <stdio.h>

int32_t data[8] = { 1, -1, -1, 1, -1, 1, 1, -1 };
fwht_status_t st = fwht_i32(data, 8);
if (st != FWHT_SUCCESS) {
    fprintf(stderr, "FWHT failed: %s\n", fwht_error_string(st));
}
```

Common variants:
- `fwht_i32_safe(data, n)` – identical signature with overflow detection.
- `fwht_f64(data, n)` – double-precision transform when you need fractional outputs immediately.
- `fwht_i8(data, n)` – compact path for very small transforms.
- `fwht_i32_backend(data, n, backend)` / `fwht_f64_backend(...)` – pin a specific backend instead of relying on auto-selection.

Boolean helpers save boilerplate:

```c
uint8_t truth[256] = { /* 0/1 values */ };
int32_t walsh[256];
fwht_from_bool(truth, walsh, 256, /*signed_rep=*/true);

double corr[256];
fwht_correlations(truth, corr, 256);  // normalized to [-1, 1]
```

---

## 3. Batch and Bit-Packed APIs

### SIMD batch transforms

Batch APIs eliminate per-transform overhead when you have many signals of the same length:

```c
int32_t *blocks[32];
for (size_t i = 0; i < 32; ++i) {
    blocks[i] = malloc(256 * sizeof(int32_t));
    // populate blocks[i]
}
fwht_status_t st = fwht_i32_batch(blocks, 256, 32);
```

`fwht_f64_batch` mirrors the same interface for double precision. Performance
depends on the compiled ISA, batch dimensions and memory layout.

For backend-controlled batches, prefer `fwht_context_batch_i32` and
`fwht_context_batch_f64`; their contiguous counterparts append `_contiguous`.
Both dimensions use `size_t`. The older `fwht_batch_*` entry points remain
compatible wrappers and reject nonpositive signed batch counts. A null context
uses AUTO with no normalization. CPU contexts retain configuration and GPU
contexts also retain device buffers; they do not own OpenMP thread pools.

When your batch is already stored contiguously, use the contiguous variants to avoid pointer packing overhead and to let persistent GPU contexts reuse their device buffers directly:

```c
int32_t *slab = malloc(32 * 256 * sizeof(int32_t));
fwht_context_t* ctx = fwht_create_context(NULL);
fwht_status_t st = fwht_context_batch_i32_contiguous(ctx, slab, 256, 32);
fwht_destroy_context(ctx);
```

### S-box output width and analysis headers

Include `fwht_analysis.h` for S-box metrics and mask-correlation helpers. The core
header re-exports them for compatibility unless `FWHT_NO_LEGACY_ANALYSIS` is set.
Cipher implementations live in the separate optional `libfwht_ciphers.a` archive.

`fwht_sbox_analyze_components_with_output_bits(table, size, output_bits, request, metrics)`
and `fwht_sbox_analyze_lat_with_output_bits(...)` accept an explicit width from
1 to 32. This preserves unused output bits in constant or non-surjective tables
and allows rectangular S-boxes. Values outside that width are rejected. The
component buffer needs `output_bits * size` entries; the row-major LAT needs
`size * 2^output_bits` entries. Check these sizes before allocating. Zero selects
legacy inference; the original functions retain that behavior and ABI.

### Bit-packed Boolean transforms

Packed Boolean input stores truth-table bit $i$ in bit $i \bmod 64$ of word $\lfloor i / 64 \rfloor$:

```c
uint64_t packed[4] = { /* 256 bits */ };
int32_t walsh[256];
fwht_boolean_packed(packed, walsh, 256);

fwht_boolean_packed_backend(packed, walsh, 256, FWHT_BACKEND_OPENMP);
```

`fwht_boolean_packed` reduces input storage, then expands the packed bits to `int32_t` values (`0 -> +1`, `1 -> -1`) in `wht_out` before applying the optimized CPU butterfly. `fwht_boolean_batch` applies that operation to arrays of packed truth tables, which is useful for S-box component analysis.

---

## 4. GPU Acceleration

`fwht_has_cuda_support()` reports whether the library was built with CUDA.
`fwht_has_gpu()` additionally queries the CUDA runtime for a device. AUTO avoids
the GPU when this query fails. Device detection does not guarantee that a later
allocation or kernel launch will succeed, so check the status of GPU work:

```c
if (!fwht_has_gpu()) {
    fprintf(stderr, "No CUDA device is available to this libfwht build.\n");
    return 1;
}

fwht_status_t status = fwht_i32_backend(data, 1024, FWHT_BACKEND_GPU);
if (status != FWHT_SUCCESS) {
    fprintf(stderr, "GPU FWHT failed: %s\n", fwht_error_string(status));
}
```

CUDA-enabled builds provide the following GPU capabilities:
- **Batch kernels**: `fwht_batch_i32_cuda`, `fwht_batch_f64_cuda`, `fwht_batch_f32_cuda` operate on host arrays (copies handled internally).
- **Contiguous batch APIs**: `fwht_context_batch_i32_contiguous` and `fwht_context_batch_f64_contiguous` avoid array-of-pointers repacking. A context configured for the GPU reuses an internal GPU context while its capacity remains sufficient.
- **Device-pointer APIs**: `fwht_batch_*_cuda_device` skip host copies when you already hold device memory.
- **Bit-packed Boolean GPU path**: `fwht_boolean_packed_backend(..., FWHT_BACKEND_GPU)` expands 1-bit truth tables on the device for `n ≤ 65536`, saving PCIe bandwidth for CLI and S-box workflows.
- **Boolean GPU contexts**: `fwht_gpu_boolean_context_{create,compute,destroy}` reuse packed-input and spectrum buffers across calls.
- **Verification helper**: `fwht_gpu_mask_correlation_u8` computes batched linear-mask correlation sums on the GPU for callers that already hold random sample points, oracle bits, and byte masks on the host.
- **FP16 device path**: `fwht_f16_cuda_device` accepts IEEE-754 binary16 values in device buffers. It uses the optimized FP16 path when the GPU and transform size qualify, otherwise it converts through the FP32 CUDA path.
- **Persistent contexts**: `fwht_gpu_context_create(max_n, max_batch)` plus `fwht_gpu_context_compute_*` amortize allocations across repeated calls.
- **Profiling and tuning**: enable metrics via `fwht_gpu_set_profiling(true)` and read them with `fwht_gpu_get_last_metrics`. Adjust kernel behavior with `fwht_gpu_set_block_size`, `fwht_gpu_set_multi_shuffle`, and inspect device info (`fwht_gpu_get_device_name`, `fwht_gpu_get_compute_capability`, etc.).
- **Memory helpers**: `fwht_gpu_host_alloc`, `fwht_gpu_device_alloc`, and the copy utilities simplify pinned-memory transfers.

The general backend APIs, such as `fwht_i32_backend` and `fwht_boolean_packed_backend`, remain available in CPU-only builds and return `FWHT_ERROR_BACKEND_UNAVAILABLE` when forced to use the GPU. Include `fwht_cuda.h` for CUDA-specific functions such as `fwht_batch_i32_cuda` and `fwht_gpu_context_create`; this requires CUDA headers and a CUDA-enabled library. `fwht_gpu_mask_correlation_u8` is declared in `fwht_analysis.h` in all builds and reports the unavailable backend when CUDA is disabled.

---

### Persistent GPU Contexts

Reusing device buffers is critical when you launch thousands of transforms back-to-back. libfwht ships two lightweight context types that you can hang onto for as long as you need.

#### Float/Double/Int Context

```c
fwht_gpu_context_t* ctx = fwht_gpu_context_create(/*max_n=*/32768, /*max_batch=*/64);
fwht_status_t status = fwht_gpu_context_compute_i32(ctx, host_data, n, batch);
fwht_gpu_context_destroy(ctx);
```

The context owns a CUDA stream plus separate `int32_t` and `double` buffers. Each host-facing `fwht_gpu_context_compute_*` call queues H2D copies, launches the selected kernel, queues the D2H copy, and synchronizes before returning. The buffers and stream are reused, but the host data are transferred on every call.

#### Bit-packed Boolean Context

```c
fwht_gpu_boolean_context_t* bctx = fwht_gpu_boolean_context_create(65536);
fwht_gpu_boolean_context_compute(bctx, packed_truth_table, walsh, n);
fwht_gpu_boolean_context_destroy(bctx);
```

This variant reuses buffers for packed `uint64_t` input and the `int32_t` spectrum. It also backs `fwht_boolean_packed_backend(..., FWHT_BACKEND_GPU)`, so repeated calls avoid per-call allocation; each host-facing computation still transfers its input and result and synchronizes before returning.

---

## 5. Command-Line Interface

The CLI lets you test data or integrate WHT computations into shell pipelines:

```bash
./build/fwht_cli --values 0,1,1,0,1,0,0,1 --backend cpu --normalize
```

Key options (see `./build/fwht_cli --help` for the full list):
- `--input <file>` / `--values <list>` – read whitespace or comma-separated tokens.
- `--dtype i32|f64` plus `--input-format bool|signed|float` – control parsing.
- `--batch-size <n>` – split the stream into `n` equal transforms and use the batch APIs automatically.
- `--backend auto|cpu|cpu-safe|openmp|gpu` – mirror the C backend selector.
- `--gpu-profile`, `--gpu-block-size <pow2>` – expose CUDA profiling/tuning knobs when the library is built with CUDA.
- `--normalize`, `--precision <digits>`, `--no-index`, `--quiet` – adjust output formatting for downstream tools.
- Boolean input (`--input-format bool`, default) keeps truth tables packed whenever you run `--backend gpu` with `n ≤ 65536`, so the CLI hands the CUDA backend compressed data and unpacks directly on device.

---

## 6. Python Bindings

`pyfwht` mirrors the C API with NumPy and DLPack support:

```python
import numpy as np
import pyfwht as fwht

truth = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
spectrum = fwht.fwht_from_bool(truth, signed_rep=True)

vec = np.random.randint(-50, 50, size=1024, dtype=np.int32)
fwht.fwht_i32_backend(vec, fwht.Backend.AUTO)  # in-place
```

Highlights:
- Zero-copy NumPy interoperability when arrays are aligned.
- Backend auto-selection identical to the C implementation.
- GPU support for fp64/fp32/fp16, including Tensor Core acceleration via DLPack tensors (PyTorch, JAX, etc.).
- Example scripts in `python/examples/` cover Boolean analysis, GPU batching, and precision benchmarking.

Install locally with `pip install -e python/` or build a wheel via `python -m build` inside the `python` directory.

---

## 7. Troubleshooting & Best Practices

- **Power-of-two enforcement** – use `fwht_is_power_of_2(n)` and `fwht_log2(n)` before running transforms.
- **Overflow concerns** – switch to `fwht_i32_safe` or `fwht_f64` when `n * max(|data|)` approaches `2^31`.
- **Backend availability** – `fwht_has_openmp()` reports OpenMP build support; `fwht_has_gpu()` checks CUDA runtime availability. Use `fwht_has_cuda_support()` to check CUDA build support. Check transform status for runtime failures.
- **Batch layout** – each pointer passed to pointer-array batch APIs must reference `n` contiguous elements. Check the returned status for invalid arguments or sizes.
- **GPU contexts** – destroy contexts with `fwht_gpu_context_destroy` to free device memory.
- **CLI parsing** – float tokens require `--dtype f64 --input-format float`; otherwise the CLI intentionally rejects non-integer data.

### Customizing backend thresholds

`make tune-backend` benchmarks CPU versus OpenMP and writes `meta/backend_threshold.json`; it retains the default GPU threshold. Applications may read this file and apply its values with `fwht_set_backend_thresholds()`. The library never loads the file automatically. Defaults are CPU-to-OpenMP at $2^{13}$ and CPU-to-GPU at $2^{20}$.

---

## 8. Further Reading

- `examples/example_basic.c` – core API walkthrough.
- `examples/example_boolean_packed.c` – bit-packed Boolean workflow.
- `examples/example_batch.c` – overflow-safe mode, SIMD batches, and Boolean batches.
- `examples/example_gpu_multi_precision.cu` – GPU profiling, device-pointer APIs, and multi-precision transforms.
- `docs/wht.md` – background on Walsh-Hadamard theory.
- `README.md` – repository overview, build instructions, and benchmarks.

Use this guide as your map: start with the quick snippets above, then explore the example programs for complete reference implementations.
