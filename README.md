# LibFWHT

LibFWHT is a C99 implementation of the unnormalized Fast Walsh-Hadamard Transform (FWHT) for Boolean-function analysis, cryptanalysis, and dense signal transforms. It provides SIMD CPU, OpenMP, and CUDA backends, with automatic or explicit backend selection.

Documentation:

- [FWHT algorithm and backend design](docs/wht.md)
- [C API reference](docs/api.md)
- [Exact cryptanalysis of small block ciphers](ciphers/README.md)

<p align="center">
  <img src="examples/butterfly.svg" alt="FWHT butterfly diagram" width="200">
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

The build writes libraries to `lib/` and executables to `build/`. Linux produces
`libfwht.so`; macOS produces `libfwht.dylib` with a `.so` compatibility link.
Make and Python share their source list, language standards and CUDA target
policy in `build_config.mk`. Override CUDA targets with `CUDA_ARCH_LIST="80 90"`.

Builds use the compiler's baseline instruction set by default. Use `make NO_SIMD=0`
to enable instructions specific to the build machine, and `NO_OPENMP=1` to disable
OpenMP. Header dependencies and compiler configuration changes trigger rebuilds.
`libfwht` contains the transform library; CUDA cipher implementations are built
separately by `make cipher-lib` or when a cipher tool needs them.

Include `<fwht_cuda.h>` for the optional CUDA APIs. Consumers do not need to
define `USE_CUDA`; including `<fwht.h>` alone requires no CUDA headers.
Include `<fwht_analysis.h>` for S-box analysis and mask-correlation helpers.
These declarations remain available through `<fwht.h>` for compatibility;
`FWHT_NO_LEGACY_ANALYSIS` opts into the smaller core header.
`fwht_has_cuda_support()` reports compiled support, while `fwht_has_gpu()` checks
runtime device availability. Automatic dispatch uses the latter.

Custom GPU load/store callbacks require `make callback-lib` and a final
`nvcc -rdc=true` link against `lib/libfwht_callbacks.a`. The ordinary library
rejects non-NULL callbacks because CUDA cannot call device function pointers
across independently linked modules. Run `make example-gpu-callbacks` for the
consumer example and `make test-cuda-contracts` to test both build variants.

GPU test summaries distinguish passes, skips and failures. On a GPU node, run
`make test test-cuda-contracts TEST_REQUIRE_GPU=1` to fail if the device is missing.
The tests and builds need no internet access once the compiler and CUDA toolkit
are installed. `TEST_VERBOSE=0` is the default; users do not need to specify it.

The library is quiet by default. Set `FWHT_LOG_DISPATCH=1` for diagnostics.
Backend thresholds are configured explicitly with `fwht_set_backend_thresholds()`;
the library does not load configuration files from the working directory.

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

Build the generic benchmark with `make bench` and run `./build/fwht_bench --help` to select the backend, sizes, repeats, and GPU profiling options. The detailed commands, environments, and recorded results live in [bench/benchmarks.md](bench/benchmarks.md).

Run `make bench-gpu` for the GPU precision and batch-size timing tables. This
explicitly enables the longer benchmark phase after GPU correctness checks;
the equivalent executable command is `./build/test_gpu --benchmark`.

Interpret GPU measurements by scope: end-to-end timings include transfers, while device-resident timings report kernel work after data is already on the GPU. They answer different deployment questions.

### sboxU `7066b825c979`

The comparison uses upstream sboxU at revision `7066b825c979ceefa901e7be3b2afcc63f587bcf`, checked out in `otherlibs/sboxU`. LibFWHT compares its native Boolean `cpp_walsh_transform` with forced `FWHT_BACKEND_CPU`, using the same $0 \mapsto +1$, $1 \mapsto -1$ convention and exact spectrum checks.

The macOS scalar run uses 20 balanced paired samples per size, with 10 measurements in each library order and a 250 ms minimum sample target. It covers $2^{10}$ through $2^{29}$; the full data are in [bench/m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv](bench/m4_macos_20260717/sboxu_macos_scalar_paired_20260717.csv).

| n | sboxU median (us/transform) | LibFWHT median (us/transform) | Paired throughput |
| --: | --: | --: | --: |
| $2^{10}$ | 1.593 | 1.441 | 1.11x [1.07, 1.28] |
| $2^{15}$ | 82.547 | 57.478 | 1.44x [1.37, 1.46] |
| $2^{20}$ | 5617.310 | 4432.511 | 1.27x [1.25, 1.29] |
| $2^{25}$ | 251037.573 | 158661.229 | 1.58x [1.55, 1.69] |
| $2^{29}$ | 5675186.562 | 2823740.146 | 2.00x [1.82, 2.11] |

Run the scalar comparison with:

```bash
make -C bench sboxu
./build/compare_sboxu_fwht \
  --mode scalar --threads 1 --min-exp 10 --max-exp 29 \
  --samples 20 --min-sample-ms 250 \
  --check-max-exp 13 --check-trials 6 \
  --csv build/sboxu_scalar.csv
```

sboxU revision `7066b825c979` has no GPU backend. The host-parallel comparison and LibFWHT-only GPU characterization are documented in [bench/benchmarks.md](bench/benchmarks.md); GPU measurements are not reported as speedups over sboxU.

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
