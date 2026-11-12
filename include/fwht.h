/*
 * Fast Walsh-Hadamard Transform (FWHT) Library
 *
 * High-performance implementation of the Walsh-Hadamard Transform
 * for cryptanalysis and Boolean function analysis.
 *
 * Copyright (C) 2025 Hosein Hadipour
 *
 * Author: Hosein Hadipour <hsn.hadipour@gmail.com>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
 *
 * Version: 3.0.0
 */

#ifndef FWHT_H
#define FWHT_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/* ============================================================================
 * VERSION INFORMATION
 * ============================================================================ */

#define FWHT_VERSION_MAJOR 3
#define FWHT_VERSION_MINOR 0
#define FWHT_VERSION_PATCH 0
#define FWHT_VERSION "3.0.0"

/* ============================================================================
 * BACKEND SELECTION
 * ============================================================================ */

typedef enum {
    FWHT_BACKEND_AUTO = 0,    /* Automatic selection based on size */
    FWHT_BACKEND_CPU,         /* Single-threaded reference implementation */
    FWHT_BACKEND_CPU_SAFE,    /* CPU with runtime overflow detection */
    FWHT_BACKEND_OPENMP,      /* Multi-threaded CPU (OpenMP) */
    FWHT_BACKEND_GPU          /* GPU-accelerated (CUDA) */
} fwht_backend_t;

/* Query available backends at runtime */
bool fwht_has_openmp(void);
/* Runtime availability of a usable CUDA device, not just compiled support. */
bool fwht_has_gpu(void);
bool fwht_has_cuda_support(void);
const char* fwht_backend_name(fwht_backend_t backend);

/* ============================================================================
 * ERROR HANDLING
 * ============================================================================ */

typedef enum {
    FWHT_SUCCESS = 0,
    FWHT_ERROR_INVALID_SIZE,        /* Size not a power of 2 */
    FWHT_ERROR_NULL_POINTER,        /* Null pointer argument */
    FWHT_ERROR_BACKEND_UNAVAILABLE, /* Requested backend not available */
    FWHT_ERROR_OUT_OF_MEMORY,       /* Memory allocation failed */
    FWHT_ERROR_INVALID_ARGUMENT,    /* Other invalid argument */
    FWHT_ERROR_CUDA,                /* CUDA runtime error */
    FWHT_ERROR_OVERFLOW             /* Integer overflow detected */
} fwht_status_t;

const char* fwht_error_string(fwht_status_t status);

/* Explicit, process-wide AUTO thresholds. Thread-safe; no implicit file I/O.
 * Defaults: OpenMP = 8192 elements, GPU = 1048576 elements.
 * For batches the thresholds apply to n * batch_size. Both must be positive.
 */
fwht_status_t fwht_set_backend_thresholds(size_t openmp_elements, size_t gpu_elements);
void fwht_get_backend_thresholds(size_t* openmp_elements, size_t* gpu_elements);

/* ============================================================================
 * CORE API - SIMPLE INTERFACE
 * 
 * These are the primary functions most users need.
 * All transforms are in-place and use the standard butterfly algorithm.
 * ============================================================================ */

/*
 * In-place Walsh-Hadamard Transform for 32-bit signed integers.
 * 
 * Parameters:
 *   data - Array of n signed 32-bit integers (modified in-place)
 *   n    - Size of array (must be power of 2)
 * 
 * Returns: FWHT_SUCCESS or error code
 * 
 * Mathematical Definition:
 *   WHT[u] = Σ_{x=0}^{n-1} data[x] * (-1)^{popcount(u & x)}
 * 
 * Typical Usage:
 *   For Boolean function f: {0,1}^k → {0,1} where n = 2^k
 *   Convert: data[x] = (f(x) == 0) ? +1 : -1
 *   After transform: data[u] = WHT coefficient for mask u
 *   Correlation: Cor(f, u) = data[u] / n
 * 
 * Complexity: O(n log n)
 * Thread-safe: Yes (different arrays can be processed concurrently)
 */
fwht_status_t fwht_i32(int32_t* data, size_t n);

/*
 * In-place WHT for 32-bit integers with runtime overflow detection.
 * 
 * This variant uses compiler builtins (__builtin_add_overflow,
 * __builtin_sub_overflow) to detect integer overflow during computation.
 * Returns FWHT_ERROR_OVERFLOW if any overflow is detected.
 * 
 * Overflow checks add work; their cost depends on the input size and backend.
 * 
 * Use when:
 *   - Input magnitudes are large or unknown
 *   - Safety is more important than performance
 *   - Validating that n * max(|input|) < 2^31
 * 
 * Returns:
 *   FWHT_SUCCESS - Transform completed without overflow
 *   FWHT_ERROR_OVERFLOW - Integer overflow detected, data may be corrupted
 */
fwht_status_t fwht_i32_safe(int32_t* data, size_t n);

/*
 * In-place Walsh-Hadamard Transform for double precision floats.
 * 
 * Same as fwht_i32 but for floating-point data.
 * Useful when normalization or fractional values are needed.
 */
fwht_status_t fwht_f64(double* data, size_t n);

/*
 * In-place WHT for 8-bit signed integers (memory-efficient).
 * WARNING: May overflow for large n. Use only when n * max(|data|) < 128
 */
fwht_status_t fwht_i8(int8_t* data, size_t n);

/* ============================================================================
 * VECTORIZED BATCH API - HIGH PERFORMANCE FOR SMALL TRANSFORMS
 * 
 * Process multiple independent transforms simultaneously using SIMD.
 * Ideal for cryptanalysis: compute WHT for thousands of S-boxes in parallel.
 * 
 * Uses AVX2/NEON when enabled at build time; otherwise uses scalar kernels.
 * 
 * Requirements:
 *   - All transforms must have the same size n
 *   - n must be a power of 2
 *   - batch_size can be any positive integer
 * 
 * Memory layout:
 *   data_array[0] points to first transform (n elements)
 *   data_array[1] points to second transform (n elements)
 *   ...
 *   data_array[batch_size-1] points to last transform
 * 
 * Example - S-box linear cryptanalysis:
 *   int32_t* sboxes[256];  // 256 different S-boxes
 *   for (int i = 0; i < 256; i++) {
 *       sboxes[i] = malloc(256 * sizeof(int32_t));
 *       // Fill with truth table...
 *   }
 *   fwht_i32_batch(sboxes, 256, 256);  // Process all rows
 * 
 * ============================================================================ */

/*
 * Vectorized batch WHT for int32 arrays.
 * Processes batch_size transforms of size n in parallel using SIMD.
 * 
 * Parameters:
 *   data_array - Array of pointers to transforms
 *   n          - Size of each transform (must be power of 2)
 *   batch_size - Number of transforms to process
 * 
 * Returns:
 *   FWHT_SUCCESS on success
 *   FWHT_ERROR_INVALID_SIZE if n is not power of 2
 *   FWHT_ERROR_NULL_POINTER if data_array is NULL
 * 
 * Throughput depends on the compiled ISA, transform size, batch size and
 * memory layout. Measure representative workloads on the target machine.
 */
fwht_status_t fwht_i32_batch(int32_t** data_array, size_t n, size_t batch_size);

/*
 * Vectorized batch WHT for float64 arrays.
 * Same as fwht_i32_batch but for double precision.
 */
fwht_status_t fwht_f64_batch(double** data_array, size_t n, size_t batch_size);

/* ============================================================================
 * CORE API - BACKEND CONTROL
 * 
 * Explicit backend selection for performance tuning.
 * ============================================================================ */

fwht_status_t fwht_i32_backend(int32_t* data, size_t n, fwht_backend_t backend);
fwht_status_t fwht_f64_backend(double* data, size_t n, fwht_backend_t backend);

/* ============================================================================
 * GPU/CUDA BATCH PROCESSING
 * 
 * Process multiple WHTs in parallel on GPU.
 * Only available when compiled with CUDA support.
 * ============================================================================ */

/* CUDA extensions are declared in fwht_cuda.h. */

/* ============================================================================
 * ADVANCED API - OUT-OF-PLACE TRANSFORMS
 * 
 * Allocates output array and returns pointer.
 * Release the result with fwht_free().
 * ============================================================================ */

/*
 * Compute WHT and return new array (input unchanged).
 * Returns: Pointer to newly allocated array, or NULL on error
 * User responsibility: Call fwht_free() on the result
 */
int32_t* fwht_compute_i32(const int32_t* input, size_t n);
double*  fwht_compute_f64(const double* input, size_t n);

/* Matches the allocator used by every fwht_compute_* function. Accepts NULL. */
void fwht_free(void* ptr);

/* With backend control */
int32_t* fwht_compute_i32_backend(const int32_t* input, size_t n, fwht_backend_t backend);
double*  fwht_compute_f64_backend(const double* input, size_t n, fwht_backend_t backend);

/* ============================================================================
 * ADVANCED API - CONTEXT FOR REPEATED CALLS
 * 
 * For applications that compute many WHTs, creating a context amortizes
 * GPU allocation costs. CPU contexts retain configuration; they do not own
 * an OpenMP thread pool. GPU buffers are allocated lazily as needed.
 * ============================================================================ */

typedef struct fwht_context fwht_context_t;

typedef struct {
    fwht_backend_t backend;
    int num_threads;        /* For OpenMP (0 = auto-detect) */
    int gpu_device;         /* GPU device ID (default: 0) */
    bool normalize;         /* f64: divide by sqrt(n); i32: rejected when true */
} fwht_config_t;

/* Default configuration */
fwht_config_t fwht_default_config(void);

/* Create/destroy context. Serialize calls sharing a context, including destruction.
 * Independent contexts and calls on disjoint buffers may run concurrently. */
fwht_context_t* fwht_create_context(const fwht_config_t* config);
void            fwht_destroy_context(fwht_context_t* ctx);

/* Compute using context (more efficient for repeated calls) */
fwht_status_t fwht_transform_i32(fwht_context_t* ctx, int32_t* data, size_t n);
fwht_status_t fwht_transform_f64(fwht_context_t* ctx, double* data, size_t n);

/* ============================================================================
 * ADVANCED API - BATCH PROCESSING
 * 
 * Compute multiple WHTs in parallel (optimal for GPU).
 * All arrays must have the same size and occupy disjoint storage.
 * Check status: failures after computation starts can leave partial results.
 * ============================================================================ */

/* Preferred context batch entry points: dimensions use size_t consistently.
 * NULL ctx uses AUTO with no normalization. Existing signed-count functions
 * below remain available for source and binary compatibility. */
fwht_status_t fwht_context_batch_i32(fwht_context_t* ctx, int32_t** data,
                                    size_t n, size_t batch_size);
fwht_status_t fwht_context_batch_f64(fwht_context_t* ctx, double** data,
                                    size_t n, size_t batch_size);
fwht_status_t fwht_context_batch_i32_contiguous(fwht_context_t* ctx, int32_t* data,
                                               size_t n, size_t batch_size);
fwht_status_t fwht_context_batch_f64_contiguous(fwht_context_t* ctx, double* data,
                                               size_t n, size_t batch_size);

/*
 * Batch transform: compute WHT for multiple arrays in parallel.
 * 
 * Parameters:
 *   ctx        - Context (use NULL for default)
 *   data_array - Array of pointers to data arrays
 *   n          - Size of each array (must be same for all)
 *   batch_size - Number of arrays to process
 * 
 * GPU batch operations can amortize allocation and transfer overhead.
 * CPU execution follows the context backend and normalization settings.
 */
fwht_status_t fwht_batch_i32(fwht_context_t* ctx, int32_t** data_array, 
                             size_t n, int batch_size);
fwht_status_t fwht_batch_f64(fwht_context_t* ctx, double** data_array,
                             size_t n, int batch_size);

/*
 * Batch transform for contiguous storage.
 *
 * Layout: data[0..n-1] is the first transform, data[n..2n-1] is the second,
 * and so on for batch_size transforms.
 */
fwht_status_t fwht_batch_i32_contiguous(fwht_context_t* ctx,
                                        int32_t* data,
                                        size_t n,
                                        int batch_size);
fwht_status_t fwht_batch_f64_contiguous(fwht_context_t* ctx,
                                        double* data,
                                        size_t n,
                                        int batch_size);

/* ============================================================================
 * CONVENIENCE API - BOOLEAN FUNCTIONS
 * 
 * Direct operations on Boolean functions represented as bit arrays.
 * ============================================================================ */

/*
 * Compute WHT of Boolean function.
 * 
 * Parameters:
 *   bool_func - Boolean function as array of 0/1 values
 *   wht_out   - Output array for WHT coefficients (size n)
 *   n         - Size (must be power of 2)
 *   signed_rep - If true: converts 0→+1, 1→-1 before transform
 *                If false: uses values as-is
 * 
 * This is a convenience wrapper that handles the conversion:
 *   signed_rep=true:  wht_out[u] = Σ (-1)^{bool_func[x] ⊕ popcount(u&x)}
 *   signed_rep=false: wht_out[u] = Σ bool_func[x] * (-1)^{popcount(u&x)}
 */
fwht_status_t fwht_from_bool(const uint8_t* bool_func, int32_t* wht_out, 
                             size_t n, bool signed_rep);

/*
 * Compute correlations between Boolean function and all linear functions.
 * 
 * Parameters:
 *   bool_func - Boolean function as array of 0/1 values
 *   corr_out  - Output array for correlations (size n)
 *   n         - Size (must be power of 2)
 * 
 * Output: corr_out[u] = Cor(f, ℓ_u) where ℓ_u(x) = popcount(u & x) mod 2
 *         Values in range [-1.0, +1.0]
 */
fwht_status_t fwht_correlations(const uint8_t* bool_func, double* corr_out, size_t n);

/* ============================================================================
 * BIT-PACKED BOOLEAN WHT
 *
 * The input stores one Boolean value per bit, using 32 times less input storage
 * than int32. The implementation unpacks into an int32 spectrum buffer before
 * transforming it; the output and workspace still scale with n.
 *
 * Use cases:
 * - S-box analysis (compute WHT for thousands of Boolean components)
 * - Nonlinearity computation (find max |Walsh coefficient|)
 * - Correlation immunity testing
 * - Bent function verification
 * ============================================================================ */

/*
 * Compute WHT from bit-packed Boolean function (CPU-optimized).
 * 
 * Input format: bit i of uint64_t word j represents bool_func[j*64 + i].
 * 
 * Parameters:
 *   packed_bits - Bit-packed Boolean function (ceil(n/64) uint64_t elements)
 *   wht_out     - Output WHT spectrum (n int32_t elements)
 *   n           - Transform size (must be a positive power of 2)
 * 
 * Example (n=8):
 *   Truth table: [0,1,1,0,1,0,0,1]
 *   Packed: 0b10010110 = 0x96 (one uint64_t with bits 1,2,4,7 set)
 *   
 *   uint64_t packed = 0x96;
 *   int32_t wht[8];
 *   fwht_boolean_packed(&packed, wht, 8);
 */
fwht_status_t fwht_boolean_packed(const uint64_t* packed_bits, int32_t* wht_out, size_t n);

/*
 * Compute WHT from bit-packed Boolean function with backend selection.
 * Allows explicit CPU vs GPU backend choice for bit-sliced transforms.
 */
fwht_status_t fwht_boolean_packed_backend(const uint64_t* packed_bits, int32_t* wht_out, 
                                           size_t n, fwht_backend_t backend);

/*
 * Batch bit-sliced WHT for vectorial Boolean functions (S-box cryptanalysis).
 * 
 * Process multiple bit-packed Boolean functions in parallel.
 * Ideal for analyzing all component functions of an S-box simultaneously.
 * 
 * Parameters:
 *   packed_batch - Array of pointers to bit-packed functions
 *   wht_batch    - Array of pointers to output WHT spectra
 *   n            - Transform size (same for all functions)
 *   batch_size   - Number of Boolean functions to process
 * 
 * Example (analyze 8-bit S-box with 8 component functions):
 *   uint64_t* sbox_bits[8];  // 8 component functions
 *   int32_t* sbox_wht[8];    // 8 WHT spectra
 *   for (int i = 0; i < 8; i++) {
 *       sbox_bits[i] = malloc((256/64) * sizeof(uint64_t));
 *       sbox_wht[i] = malloc(256 * sizeof(int32_t));
 *       // Pack S-box component function i into sbox_bits[i]
 *   }
 *   fwht_boolean_batch(sbox_bits, sbox_wht, 256, 8);
 */
fwht_status_t fwht_boolean_batch(const uint64_t** packed_batch, int32_t** wht_batch,
                                  size_t n, size_t batch_size);

/* ============================================================================
 * UTILITY FUNCTIONS
 * ============================================================================ */

/* Check if n is a power of 2 */
bool fwht_is_power_of_2(size_t n);

/* Compute log2(n) for power of 2 (returns -1 if not power of 2) */
int fwht_log2(size_t n);

/* Get recommended backend for given size */
fwht_backend_t fwht_recommend_backend(size_t n);

/* Get recommended backend for repeated host-side batch work */
fwht_backend_t fwht_recommend_batch_backend(size_t n, size_t batch_size);

/* Get version string */
const char* fwht_version(void);

/* ============================================================================
 * C11 GENERIC INTERFACE (OPTIONAL)
 * 
 * Type-safe polymorphic interface using C11 _Generic.
 * Only available when compiling with C11 or later.
 * ============================================================================ */

#if __STDC_VERSION__ >= 201112L

#define fwht(data, n) _Generic((data), \
    int32_t*: fwht_i32, \
    int8_t*:  fwht_i8, \
    double*:  fwht_f64  \
)(data, n)

#define fwht_compute(input, n) _Generic((input), \
    const int32_t*: fwht_compute_i32, \
    int32_t*:       fwht_compute_i32, \
    const double*:  fwht_compute_f64, \
    double*:        fwht_compute_f64  \
)(input, n)

#endif /* C11 */

#ifdef __cplusplus
}
#endif

/* Legacy umbrella-header behavior. New analysis consumers should explicitly
 * include fwht_analysis.h; define FWHT_NO_LEGACY_ANALYSIS for a core-only API. */
#ifndef FWHT_NO_LEGACY_ANALYSIS
#include "fwht_analysis.h"
#endif

/* Source compatibility for existing CUDA builds. Prefer fwht_cuda.h explicitly. */
#ifdef USE_CUDA
#include "fwht_cuda.h"
#endif

#endif /* FWHT_H */
