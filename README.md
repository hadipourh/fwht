# LibFWHT

LibFWHT is a C99 implementation of the unnormalized Fast Walsh-Hadamard Transform (FWHT) for Boolean-function analysis, cryptanalysis, and dense signal transforms. It provides SIMD CPU, OpenMP, and CUDA backends, with automatic or explicit backend selection.

Documentation:

- [FWHT algorithm and backend design](docs/wht.md)
- [C API reference](docs/api.md)
- [Exact cryptanalysis of small block ciphers](ciphers/README.md)

<p align="center">
  <img src="examples/butterfly.svg" alt="Animated 8-point FWHT: three butterfly passes compute sums and differences" width="600">
</p>

## Highlights

- In-place `int32_t`, `int8_t`, and `double` transforms for power-of-two sizes.
- SIMD support on AVX2, SSE2, and NEON; OpenMP and CUDA when available.
- Bit-packed Boolean, batch, persistent GPU-context, and device-pointer APIs.
- Optional overflow detection for integer transforms.
- C CLI and Python bindings with NumPy and DLPack support.

The transform costs $O(n \log_2 n)$ operations for $n = 2^k$ inputs. LibFWHT uses the unnormalized convention, so applying the transform twice yields $n x$. See [docs/wht.md](docs/wht.md) for the mathematical definition and [docs/api.md](docs/api.md) for the full API reference.

## Build

Prerequisites are a C99 compiler and `make`; OpenMP and CUDA are optional. CUDA is enabled automatically when a compatible `nvcc` is on `PATH`.

```bash
make                    # Build static and shared libraries
make test               # Run correctness tests; includes GPU tests in CUDA builds
make test-cuda-contracts # Additional CUDA ownership, cache and callback tests
make cli                # Build build/fwht_cli
make examples           # Build the examples
make NO_CUDA=1          # Force a CPU-only build
```

Install into the default `/usr/local` prefix, or set a custom prefix:

```bash
sudo make install
make PREFIX=/opt/libfwht install
```

Libraries go to `lib/` (`.so` on Linux, `.dylib` on macOS), executables to `build/`.
Builds use baseline CPU instructions; `make NO_SIMD=0` enables machine-specific
optimization. Use `NO_OPENMP=1` to disable OpenMP and `CUDA_ARCH_LIST="80 90"` to
select CUDA targets.

Include `fwht.h` for core APIs, `fwht_cuda.h` for CUDA, and `fwht_analysis.h` for
analysis helpers. Core headers need no CUDA toolkit; consumers need no `USE_CUDA`
definition. CUDA cipher implementations build separately with `make cipher-lib`.

Custom GPU callbacks require `make callback-lib` and an `nvcc -rdc=true` link
against `lib/libfwht_callbacks.a`; `make example-gpu-callbacks` provides a complete
linking example.

On a GPU node, require the device when testing:

```bash
make test test-cuda-contracts TEST_REQUIRE_GPU=1
```

Builds and tests work offline once dependencies are installed. The library is
quiet by default; enable diagnostics with `FWHT_LOG_DISPATCH=1`, or
`TEST_VERBOSE=1` for test runs. See the [API guide](docs/api.md#1-getting-started)
for runtime GPU detection, explicit backend thresholds, compatibility and linking
details.

## C Usage

```c
#include <fwht.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    /* Boolean encoding: 0 -> +1, 1 -> -1. */
    int32_t values[8] = {1, -1, -1, 1, -1, 1, 1, -1};

    fwht_status_t status = fwht_i32(values, 8);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "FWHT failed: %s\n", fwht_error_string(status));
        return 1;
    }

    printf("W[0] = %d\n", values[0]);
    return 0;
}
```

Link an application with `-Iinclude -Llib -lfwht -lm -pthread`.

### Main APIs

| Need | API |
| :-- | :-- |
| Default exact integer transform | `fwht_i32` |
| Checked integer transform | `fwht_i32_safe` |
| Double-precision transform | `fwht_f64` |
| Pin a backend | `fwht_i32_backend`, `fwht_f64_backend` |
| Many same-sized transforms | `fwht_i32_batch`, `fwht_f64_batch` |
| Context / contiguous batches | `fwht_context_batch_i32`, `fwht_context_batch_i32_contiguous` (also `f64`) |
| Bit-packed Boolean input | `fwht_boolean_packed` |
| Boolean conversion and correlations | `fwht_from_bool`, `fwht_correlations` |

For Boolean inputs, `int32_t` is exact while $n \max_i |x_i| < 2^{31}$. Use `fwht_i32_safe` when that bound is unknown. The API guide documents batch layouts, normalization, error handling, and all backend options.

### CUDA

CUDA builds expose the same transform families for host buffers and device-resident buffers. Use `fwht_batch_i32_cuda_device`, its `f64` and `f32` counterparts, and `fwht_f16_cuda_device` when data already resides on the GPU. Persistent contexts (`fwht_gpu_context_*` and `fwht_gpu_boolean_context_*`) avoid repeated allocation and transfer overhead for repeated workloads.

The packed Boolean GPU path accepts packed input for $n \le 65536$ and expands it to $\pm1$ on the device. FP16 is a throughput-oriented GPU mode, not an exact cryptanalytic representation; use `int32_t` or `double` when exactness matters.

## Python

Install the bindings from PyPI:

```bash
pip install pyfwht
```

```python
import numpy as np
import pyfwht as fwht

truth_table = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
spectrum = fwht.fwht_from_bool(truth_table, signed_rep=True)
```

The Python package provides NumPy transforms, backend selection, Boolean utilities, and DLPack interoperability. See [python/README.md](python/README.md) for installation variants, CUDA support, and the complete Python API.

## CLI

```bash
make cli

# Boolean truth table
./build/fwht_cli --values 0,1,1,0,1,0,0,1 --backend cpu

# Bit-packed Boolean GPU path, when CUDA is available
./build/fwht_cli --values 0,1,1,0,1,0,0,1 --backend gpu

# S-box LAT statistics
./build/fwht_cli --sbox \
  --values 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --sbox-lat-stats --sbox-lat-only
```

Run `./build/fwht_cli --help` for input, batch, backend, normalization, S-box, and profiling options.

## Tests and Examples

```bash
make test
make examples

./examples/example_basic
./examples/example_boolean_packed
./examples/example_batch
```

`make test` verifies CPU behavior and adds GPU tests when CUDA is enabled. It
prints test results and pass/fail summaries without running performance
benchmarks. For CUDA builds, `make test-cuda-contracts` additionally checks
ownership, caches and custom callbacks. Test commands explicitly disable kernel
tracing, even if `FWHT_LOG_DISPATCH` is enabled in the shell. Use
`make TEST_VERBOSE=1 test-cuda-contracts` to enable tracing when debugging.
Normal compilation commands, compiler diagnostics and test failures remain visible.
The public examples cover basic transforms, packed Boolean inputs, batch APIs,
and multi-precision CUDA execution.

## Benchmarks

Build with `make bench`, then run `./build/fwht_bench --help` for backend,
size and timing options. Use `make bench-gpu` for GPU precision and batch-size
timings after correctness checks.

See the [benchmark index](bench/README.md) for recorded runs and the
[detailed results](bench/benchmarks.md) for comparisons, environments and
reproduction commands. GPU end-to-end timings include transfers;
device-resident timings measure kernel work with data already on the GPU.

## Repository Layout

```text
libfwht/
├── include/     Public header
├── src/         CPU and CUDA implementations
├── examples/    C and CUDA examples
├── tests/       Regression tests
├── bench/       Benchmark harnesses, artifacts, and logs
├── python/      Python bindings and package documentation
├── docs/        API and transform documentation
├── ciphers/     Small block ciphers for exact cryptanalysis
├── licenses/    Third-party license notices
└── tools/       CLI, cipher analysis tools, and maintenance utilities
```

## Authors

- Hosein Hadipour (maintainer)
- Saleh Khalaj Monfared
- Jens Alich
- Jan Vorloeper

## Citation

If you use LibFWHT in your work, please cite:

```bibtex
@misc{cryptoeprint:2026/1997,
      author = {Hosein Hadipour and Saleh Khalaj Monfared and Jens Alich and Jan Vorloeper},
      title = {{LibFWHT}: From Exact Walsh Spectra to Key Dependence in Differential-Linear Correlations},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/1997},
      year = {2026},
      url = {https://eprint.iacr.org/2026/1997}
}
```

## License and Support

LibFWHT is distributed under the [GNU GPL v3.0](LICENSE). Report bugs or propose changes through this repository.

The fp16 Tensor Core kernels are adapted from Meta's HadaCore implementation in
the public `meta-pytorch/applied-ai` repository, which is BSD 3-Clause licensed
and therefore GPL-3.0 compatible. See
[licenses/third-party.md](licenses/third-party.md) for the notice this requires
and for exactly which files derive from it.
