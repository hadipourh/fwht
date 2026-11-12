/*
 * Fast Walsh-Hadamard Transform - GPU Test Suite
 *
 * Exercises CUDA backend correctness and performance validation.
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
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "../include/fwht.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#include "gpu_test_availability.h"

#define TEST_PASS "\033[32m✓\033[0m"
#define TEST_FAIL "\033[31m✗\033[0m"

static int tests_run = 0;
static int tests_passed = 0;
static int tests_skipped = 0;
static int gpu_available = 0;
enum { TEST_RESULT_FAIL = 0, TEST_RESULT_PASS = 1, TEST_RESULT_SKIP = 2 };

static int require_success(fwht_status_t status) {
    if (status == FWHT_SUCCESS) return 1;
    printf(" (%s, status=%d)", fwht_error_string(status), (int)status);
    return 0;
}

/* Test helper */
#define RUN_TEST_IMPL(test_func, needs_gpu) do { \
    printf("  Running %s...", #test_func); \
    fflush(stdout); \
    int result_ = (needs_gpu) && !gpu_available ? TEST_RESULT_SKIP : test_func(); \
    if (result_ == TEST_RESULT_SKIP) { \
        printf(" SKIPPED\n"); \
        tests_skipped++; \
    } else if (result_ == TEST_RESULT_PASS) { \
        printf(" %s\n", TEST_PASS); \
        tests_passed++; \
    } else { \
        printf(" %s\n", TEST_FAIL); \
    } \
    tests_run++; \
} while(0)
#define RUN_TEST(test_func) RUN_TEST_IMPL(test_func, 0)
#define RUN_GPU_TEST(test_func) RUN_TEST_IMPL(test_func, 1)

/* ============================================================================
 * GPU Correctness Tests
 * ============================================================================ */

/* Test: GPU matches CPU for random data */
static int test_gpu_vs_cpu_small() {
    const size_t n = 256;
    int32_t cpu_data[256];
    int32_t gpu_data[256];
    
    /* Random data */
    for (size_t i = 0; i < n; i++) {
        cpu_data[i] = (int32_t)(rand() % 100 - 50);
        gpu_data[i] = cpu_data[i];
    }
    
    /* CPU transform */
    fwht_status_t cpu_status = fwht_i32_backend(cpu_data, n, FWHT_BACKEND_CPU);
    if (cpu_status != FWHT_SUCCESS) return 0;
    
    /* GPU transform */
    fwht_status_t gpu_status = fwht_i32_backend(gpu_data, n, FWHT_BACKEND_GPU);
    if (!require_success(gpu_status)) return TEST_RESULT_FAIL;
    
    /* Compare results */
    for (size_t i = 0; i < n; i++) {
        if (cpu_data[i] != gpu_data[i]) {
            printf(" (mismatch at index %zu: CPU=%d, GPU=%d)", i, cpu_data[i], gpu_data[i]);
            return 0;
        }
    }
    
    return 1;
}

/* Test: GPU matches CPU for larger data */
static int test_gpu_vs_cpu_large() {
    const size_t n = 4096;
    int32_t* cpu_data = (int32_t*)malloc(n * sizeof(int32_t));
    int32_t* gpu_data = (int32_t*)malloc(n * sizeof(int32_t));
    
    if (!cpu_data || !gpu_data) {
        free(cpu_data);
        free(gpu_data);
        return 0;
    }
    
    /* Random data */
    for (size_t i = 0; i < n; i++) {
        cpu_data[i] = (int32_t)(rand() % 200 - 100);
        gpu_data[i] = cpu_data[i];
    }
    
    /* CPU transform */
    fwht_status_t cpu_status = fwht_i32_backend(cpu_data, n, FWHT_BACKEND_CPU);
    
    /* GPU transform */
    fwht_status_t gpu_status = fwht_i32_backend(gpu_data, n, FWHT_BACKEND_GPU);
    
    int result = 1;
    if (cpu_status != FWHT_SUCCESS || gpu_status != FWHT_SUCCESS) {
        require_success(cpu_status);
        require_success(gpu_status);
        result = TEST_RESULT_FAIL;
    } else {
        /* Compare results */
        for (size_t i = 0; i < n; i++) {
            if (cpu_data[i] != gpu_data[i]) {
                printf(" (mismatch at %zu)", i);
                result = 0;
                break;
            }
        }
    }
    
    free(cpu_data);
    free(gpu_data);
    return result;
}

/* Test: Large transform uses stage kernel and matches CPU */
static int test_gpu_stage_large_transform() {
    const size_t n = 16384;
    int32_t* cpu_data = (int32_t*)malloc(n * sizeof(int32_t));
    int32_t* gpu_data = (int32_t*)malloc(n * sizeof(int32_t));

    if (!cpu_data || !gpu_data) {
        free(cpu_data);
        free(gpu_data);
        return 0;
    }

    for (size_t i = 0; i < n; ++i) {
        cpu_data[i] = (int32_t)(rand() % 512 - 256);
        gpu_data[i] = cpu_data[i];
    }

    unsigned int original_block = fwht_gpu_get_block_size();
    /* Force a different launch configuration to exercise setter */
    if (fwht_gpu_set_block_size(512) != FWHT_SUCCESS) {
        free(cpu_data);
        free(gpu_data);
        return 0;
    }

    fwht_status_t cpu_status = fwht_i32_backend(cpu_data, n, FWHT_BACKEND_CPU);
    fwht_status_t gpu_status = fwht_i32_backend(gpu_data, n, FWHT_BACKEND_GPU);

    fwht_status_t restore_status = fwht_gpu_set_block_size(original_block);

    int result = require_success(restore_status);
    if (cpu_status != FWHT_SUCCESS || gpu_status != FWHT_SUCCESS) {
        require_success(cpu_status);
        require_success(gpu_status);
        result = TEST_RESULT_FAIL;
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (cpu_data[i] != gpu_data[i]) {
                result = 0;
                break;
            }
        }
    }

    free(cpu_data);
    free(gpu_data);
    return result;
}

/* Test: Batch API handles large transforms (n > 1024) */
static int test_gpu_batch_large_transform() {
    const size_t n = 2048;
    const size_t batch_size = 16;
    size_t total = n * batch_size;

    int32_t* gpu_data = (int32_t*)malloc(total * sizeof(int32_t));
    int32_t* expected = (int32_t*)malloc(total * sizeof(int32_t));

    if (!gpu_data || !expected) {
        free(gpu_data);
        free(expected);
        return 0;
    }

    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t i = 0; i < n; ++i) {
            int32_t value = (int32_t)(rand() % 256 - 128);
            gpu_data[b * n + i] = value;
            expected[b * n + i] = value;
        }
        if (!require_success(fwht_i32_backend(&expected[b * n], n, FWHT_BACKEND_CPU))) {
            free(gpu_data);
            free(expected);
            return TEST_RESULT_FAIL;
        }
    }

    fwht_status_t status = fwht_batch_i32_cuda(gpu_data, n, batch_size);
    if (status != FWHT_SUCCESS) {
        free(gpu_data);
        free(expected);
        return 0;
    }

    int result = 1;
    for (size_t i = 0; i < total; ++i) {
        if (gpu_data[i] != expected[i]) {
            result = 0;
            break;
        }
    }

    free(gpu_data);
    free(expected);
    return result;
}

static int test_gpu_boolean_packed_backend(void) {
    const size_t sizes[] = {64, 256, 1024, 4096};
    const size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    for (size_t idx = 0; idx < num_sizes; ++idx) {
        const size_t n = sizes[idx];
        const size_t words = (n + 63u) / 64u;
        uint64_t* packed = (uint64_t*)calloc(words, sizeof(uint64_t));
        int32_t* cpu_out = (int32_t*)malloc(n * sizeof(int32_t));
        int32_t* gpu_out = (int32_t*)malloc(n * sizeof(int32_t));

        if (!packed || !cpu_out || !gpu_out) {
            free(packed);
            free(cpu_out);
            free(gpu_out);
            return 0;
        }

        for (size_t w = 0; w < words; ++w) {
            uint64_t value = ((uint64_t)rand() << 32) ^ (uint64_t)rand();
            packed[w] = value;
        }

        fwht_status_t cpu_status = fwht_boolean_packed(packed, cpu_out, n);
        fwht_status_t gpu_status = fwht_boolean_packed_backend(packed, gpu_out, n, FWHT_BACKEND_GPU);

        if (cpu_status != FWHT_SUCCESS || gpu_status != FWHT_SUCCESS) {
            free(packed);
            free(cpu_out);
            free(gpu_out);
            return 0;
        }

        for (size_t i = 0; i < n; ++i) {
            if (cpu_out[i] != gpu_out[i]) {
                free(packed);
                free(cpu_out);
                free(gpu_out);
                printf(" (bit-packed mismatch at size %zu index %zu)", n, i);
                return 0;
            }
        }

        free(packed);
        free(cpu_out);
        free(gpu_out);
    }

    return 1;
}

/* Test: GPU double precision matches CPU */
static int test_gpu_vs_cpu_f64() {
    const size_t n = 1024;
    double* cpu_data = (double*)malloc(n * sizeof(double));
    double* gpu_data = (double*)malloc(n * sizeof(double));
    
    if (!cpu_data || !gpu_data) {
        free(cpu_data);
        free(gpu_data);
        return 0;
    }
    
    /* Random data */
    for (size_t i = 0; i < n; i++) {
        cpu_data[i] = (double)(rand() % 100 - 50);
        gpu_data[i] = cpu_data[i];
    }
    
    /* CPU transform */
    fwht_status_t cpu_status = fwht_f64_backend(cpu_data, n, FWHT_BACKEND_CPU);
    
    /* GPU transform */
    fwht_status_t gpu_status = fwht_f64_backend(gpu_data, n, FWHT_BACKEND_GPU);
    
    int result = 1;
    if (!require_success(cpu_status) || !require_success(gpu_status)) {
        result = TEST_RESULT_FAIL;
    } else {
        /* Compare results (allow small floating-point error) */
        const double epsilon = 1e-10;
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(gpu_data[i]) || fabs(cpu_data[i] - gpu_data[i]) > epsilon) {
                printf(" (mismatch at %zu: diff=%e)", i, fabs(cpu_data[i] - gpu_data[i]));
                result = 0;
                break;
            }
        }
    }
    
    free(cpu_data);
    free(gpu_data);
    return result;
}

/* Test: Auto backend selection */
static int test_auto_backend() {
    const size_t n = 2048;
    int32_t* data1 = (int32_t*)malloc(n * sizeof(int32_t));
    int32_t* data2 = (int32_t*)malloc(n * sizeof(int32_t));
    
    if (!data1 || !data2) {
        free(data1);
        free(data2);
        return 0;
    }
    
    /* Same data */
    for (size_t i = 0; i < n; i++) {
        data1[i] = (int32_t)(rand() % 100 - 50);
        data2[i] = data1[i];
    }
    
    /* Auto backend (might use GPU if available) */
    fwht_status_t auto_status = fwht_i32(data1, n);
    
    /* Explicit CPU */
    fwht_status_t cpu_status = fwht_i32_backend(data2, n, FWHT_BACKEND_CPU);
    
    /* Results should match */
    int result = require_success(auto_status) && require_success(cpu_status);
    for (size_t i = 0; i < n; i++) {
        if (data1[i] != data2[i]) {
            result = 0;
            break;
        }
    }
    
    free(data1);
    free(data2);
    return result;
}

/* Test: GPU callback NULL context handling */
static int test_gpu_callback_null_context() {
#ifdef USE_CUDA
    fwht_status_t status;
    
    status = fwht_gpu_context_set_callbacks_i32(NULL, NULL, NULL, NULL);
    if (status != FWHT_ERROR_NULL_POINTER) {
        return 0;
    }
    
    status = fwht_gpu_context_set_callbacks_f64(NULL, NULL, NULL, NULL);
    if (status != FWHT_ERROR_NULL_POINTER) {
        return 0;
    }
    
    return 1;
#else
    return TEST_RESULT_SKIP;
#endif
}

/* Test: GPU callback configuration */
static int test_gpu_callback_configuration() {
#ifdef USE_CUDA
    /* Create context */
    fwht_gpu_context_t* ctx = fwht_gpu_context_create(256, 10);
    if (!ctx) {
        return 0;
    }
    
    /* Set callbacks to NULL (should succeed) */
    fwht_status_t status = fwht_gpu_context_set_callbacks_i32(ctx, NULL, NULL, NULL);
    if (status != FWHT_SUCCESS) {
        fwht_gpu_context_destroy(ctx);
        return 0;
    }
    
    status = fwht_gpu_context_set_callbacks_f64(ctx, NULL, NULL, NULL);
    if (status != FWHT_SUCCESS) {
        fwht_gpu_context_destroy(ctx);
        return 0;
    }
    
    /* Cleanup */
    fwht_gpu_context_destroy(ctx);
    
    return 1;
#else
    return TEST_RESULT_SKIP;
#endif
}

/* Test: Transform with NULL callbacks */
static int test_gpu_transform_with_null_callbacks() {
#ifdef USE_CUDA
    const size_t n = 256;
    int32_t* data = (int32_t*)malloc(n * sizeof(int32_t));
    if (!data) {
        return 0;
    }
    
    /* Initialize data */
    for (size_t i = 0; i < n; i++) {
        data[i] = (i % 2 == 0) ? 1 : -1;
    }
    
    /* Create context and set NULL callbacks */
    fwht_gpu_context_t* ctx = fwht_gpu_context_create(n, 1);
    if (!ctx) {
        free(data);
        return 0;
    }
    
    if (!require_success(fwht_gpu_context_set_callbacks_i32(ctx, NULL, NULL, NULL))) {
        fwht_gpu_context_destroy(ctx);
        free(data);
        return TEST_RESULT_FAIL;
    }
    
    /* Perform transform */
    fwht_status_t status = fwht_gpu_context_compute_i32(ctx, data, n, 1);
    if (status != FWHT_SUCCESS) {
        fwht_gpu_context_destroy(ctx);
        free(data);
        return 0;
    }
    
    /* The complete spectrum of (-1)^i is n at index 1 and zero elsewhere. */
    for (size_t i = 0; i < n; ++i) {
        if (data[i] != (i % n == 1 ? (int32_t)n : 0)) {
            fwht_gpu_context_destroy(ctx);
            free(data);
            return TEST_RESULT_FAIL;
        }
    }
    
    /* Cleanup */
    fwht_gpu_context_destroy(ctx);
    free(data);
    
    return 1;
#else
    return TEST_RESULT_SKIP;
#endif
}

/* ============================================================================
 * Performance Benchmarks
 * ============================================================================ */

/* Test: GPU batch processing with many transforms */
static int test_gpu_batch_intensive() {
    const size_t n = 1024;
    const size_t batch_size = 100;  /* Process 100 WHTs at once */
    
    int32_t* batch_data = (int32_t*)malloc(n * batch_size * sizeof(int32_t));
    int32_t* cpu_ref = (int32_t*)malloc(n * batch_size * sizeof(int32_t));
    
    if (!batch_data || !cpu_ref) {
        free(batch_data);
        free(cpu_ref);
        return 0;
    }
    
    /* Initialize batch with random data */
    for (size_t i = 0; i < n * batch_size; i++) {
        batch_data[i] = (int32_t)(rand() % 200 - 100);
    }
    
    /* Save the complete batch for the CPU reference. */
    memcpy(cpu_ref, batch_data, n * batch_size * sizeof(int32_t));
    
    /* GPU batch transform */
    fwht_status_t gpu_status = fwht_batch_i32_cuda(batch_data, n, batch_size);
    
    fwht_status_t cpu_status = FWHT_SUCCESS;
    for (size_t b = 0; b < batch_size; ++b) {
        cpu_status = fwht_i32_backend(cpu_ref + b * n, n, FWHT_BACKEND_CPU);
        if (cpu_status != FWHT_SUCCESS) break;
    }
    
    int result = 1;
    if (!require_success(cpu_status) || !require_success(gpu_status)) {
        result = TEST_RESULT_FAIL;
    } else {
        /* Verify every array, including rows beyond the first launch block. */
        for (size_t i = 0; i < n * batch_size; i++) {
            if (batch_data[i] != cpu_ref[i]) {
                printf(" (batch mismatch at %zu)", i);
                result = 0;
                break;
            }
        }
    }
    
    free(batch_data);
    free(cpu_ref);
    return result;
}

/* ============================================================================
 * Tensor Core FP16 Tests
 * ============================================================================ */

#ifdef USE_CUDA

/* Match CUDA's binary16 rounding and subnormal handling. */
static inline uint16_t float_to_fp16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

static inline float fp16_to_float(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

/* Test: Tensor Core fp16 vs CPU f64 reference */
static int test_tensor_core_fp16() {
    const size_t test_sizes[] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    const size_t batch_size = 10;
    
    for (size_t t = 0; t < sizeof(test_sizes)/sizeof(test_sizes[0]); t++) {
        size_t n = test_sizes[t];
    const size_t total_size = n * batch_size;
    
    /* Allocate host memory */
    double* cpu_data = (double*)malloc(total_size * sizeof(double));
    uint16_t* h_fp16_in = (uint16_t*)malloc(total_size * sizeof(uint16_t));
    uint16_t* h_fp16_out = (uint16_t*)malloc(total_size * sizeof(uint16_t));
    
    if (!cpu_data || !h_fp16_in || !h_fp16_out) {
        free(cpu_data);
        free(h_fp16_in);
        free(h_fp16_out);
        return 0;
    }
    
    /* Large cases use Walsh basis vectors: their spectra remain exactly
     * representable in FP16 while exercising every Tensor Core launch shape. */
    for (size_t i = 0; i < total_size; i++) {
        double val = n > 4096
            ? (((i % n) & (n >> (1 + i / n))) ? -1.0 : 1.0)
            : (double)(rand() % 200 - 100) / 10.0;
        h_fp16_in[i] = float_to_fp16((float)val);
        cpu_data[i] = fp16_to_float(h_fp16_in[i]);
    }
    
    /* CPU reference (f64) - process each batch element separately */
    for (size_t b = 0; b < batch_size; b++) {
        fwht_status_t status = fwht_f64_backend(cpu_data + b * n, n, FWHT_BACKEND_CPU);
        if (status != FWHT_SUCCESS) {
            free(cpu_data);
            free(h_fp16_in);
            free(h_fp16_out);
            return 0;
        }
    }
    
    /* Allocate GPU memory */
    uint16_t* d_fp16_in = NULL;
    uint16_t* d_fp16_out = NULL;
    
    cudaError_t err = cudaMalloc(&d_fp16_in, total_size * sizeof(uint16_t));
    if (err != cudaSuccess) {
        free(cpu_data);
        free(h_fp16_in);
        free(h_fp16_out);
        printf(" (GPU alloc failed: %s)", cudaGetErrorString(err));
        return TEST_RESULT_FAIL;
    }
    
    err = cudaMalloc(&d_fp16_out, total_size * sizeof(uint16_t));
    if (err != cudaSuccess) {
        cudaFree(d_fp16_in);
        free(cpu_data);
        free(h_fp16_in);
        free(h_fp16_out);
        printf(" (GPU alloc failed: %s)", cudaGetErrorString(err));
        return TEST_RESULT_FAIL;
    }

    err = cudaMemcpy(d_fp16_in, h_fp16_in, total_size * sizeof(uint16_t), cudaMemcpyHostToDevice);
    int result = 0;
    if (err == cudaSuccess) {
        result = fwht_batch_f16_cuda_device(d_fp16_in, d_fp16_out,
                                            (unsigned int)n, (unsigned int)batch_size);
        if (result == 0)
            err = cudaMemcpy(h_fp16_out, d_fp16_out, total_size * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    }
    cudaError_t free_in = cudaFree(d_fp16_in);
    cudaError_t free_out = cudaFree(d_fp16_out);
    if (err == cudaSuccess) err = free_in;
    if (err == cudaSuccess) err = free_out;
    if (result != 0 || err != cudaSuccess) {
        free(cpu_data);
        free(h_fp16_in);
        free(h_fp16_out);
        printf(" (FP16 transform failed: status=%d, CUDA=%s)", result, cudaGetErrorString(err));
        return TEST_RESULT_FAIL;
    }

    /* Compare results with tolerance for fp16 */
    double max_error = 0.0;
    int mismatches = 0;
    const double rel_tolerance = n > 4096 ? 0.0 : 0.05;
    const double abs_tolerance = n > 4096 ? 0.0 : 1.0;
    
    for (size_t i = 0; i < total_size; i++) {
        double cpu_val = cpu_data[i];
        double gpu_val = fp16_to_float(h_fp16_out[i]);
        double error = fabs(cpu_val - gpu_val);
        
        /* Use combined relative + absolute tolerance */
        double threshold = abs_tolerance + rel_tolerance * fabs(cpu_val);
        
        if (!isfinite(gpu_val) || error > threshold) {
            mismatches++;
        }
        if (error > max_error) max_error = error;
    }
    
    free(cpu_data);
    free(h_fp16_in);
    free(h_fp16_out);
    
    if (mismatches > 0) {
        printf(" (n=%zu: %d mismatches, max_err=%.6f)", n, mismatches, max_error);
        return 0;
    }
    }  /* end for each test size */
    
    return 1;
}

#else  /* !USE_CUDA */

static int test_tensor_core_fp16() {
    printf(" (CUDA not available)");
    return TEST_RESULT_SKIP;
}

#endif  /* USE_CUDA */


/* Benchmark timing.
 *
 * Batch benchmarks report the median of BENCH_SAMPLES timed runs on a
 * monotonic wall clock, after BENCH_WARMUPS untimed runs. An earlier version
 * used clock(), which measures processor time and understates a GPU run that
 * blocks in the driver, and it took a single sample per cell.
 *
 * The GPU batch benchmarks all time the same region: the transform, the
 * device-to-host copy, and the synchronisation. The host-to-device copy is
 * excluded, and it also restores the input before each run so that repeated
 * transforms do not grow the values out of range.
 */
#define BENCH_WARMUPS 2
#define BENCH_SAMPLES 20

static double bench_now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int bench_compare_double(const void* a, const void* b) {
    double x = *(const double*)a;
    double y = *(const double*)b;
    return (x > y) - (x < y);
}

/* Two timings taken from one run: the device-resident transform on its own,
 * and that transform plus the device-to-host copy. The first measures the
 * kernel, the second measures what a caller pays when the result has to come
 * back to the host. Reporting only the second makes every precision look like
 * a copy, because the copy dominates it.
 */
typedef struct {
    double kernel;
    double total;
} bench_gpu_times_t;

static void print_bench_time_cell(double seconds) {
    char buf[32];
    if (seconds < 0.0) {
        snprintf(buf, sizeof(buf), "N/A");
    } else {
        snprintf(buf, sizeof(buf), "%.4fs", seconds);
    }
    printf("%12s", buf);
}

/* Kernel times run from under a microsecond to a few milliseconds, so seconds
 * with four decimals throws away every significant digit at the small sizes. */
static void print_bench_us_cell(double seconds) {
    char buf[32];
    if (seconds < 0.0) {
        snprintf(buf, sizeof(buf), "N/A");
    } else {
        snprintf(buf, sizeof(buf), "%.3fus", seconds * 1e6);
    }
    printf("%14s", buf);
}

static double bench_median(double* samples, int count) {
    if (count <= 0) return -1.0;
    qsort(samples, (size_t)count, sizeof(double), bench_compare_double);
    if (count % 2) return samples[count / 2];
    return 0.5 * (samples[count / 2 - 1] + samples[count / 2]);
}

/* Cumulative transform time; restore input outside each timed region. */
static double benchmark_backend(size_t n, fwht_backend_t backend, int iterations) {
    int32_t* data = (int32_t*)malloc(n * sizeof(int32_t));
    int32_t* seed = (int32_t*)malloc(n * sizeof(int32_t));
    if (!data || !seed) { free(data); free(seed); return -1.0; }
    uint32_t state = 12345;
    for (size_t i = 0; i < n; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        seed[i] = (state >> 31) ? 1 : -1;
    }
    double elapsed = 0.0;
    for (int iter = -BENCH_WARMUPS; iter < iterations; ++iter) {
        memcpy(data, seed, n * sizeof(int32_t));
        double start = bench_now_seconds();
        fwht_status_t status = fwht_i32_backend(data, n, backend);
        double duration = bench_now_seconds() - start;
        if (status != FWHT_SUCCESS) { elapsed = -1.0; break; }
        if (iter >= 0) elapsed += duration;
    }
    free(data); free(seed);
    return elapsed;
}

static double benchmark_batch(size_t n, size_t batch_size, fwht_backend_t backend) {
    size_t total = n * batch_size;
    int32_t* data = (int32_t*)malloc(total * sizeof(int32_t));
    int32_t* seed = (int32_t*)malloc(total * sizeof(int32_t));
    if (!data || !seed) {
        free(data);
        free(seed);
        return -1.0;
    }

    /* Random data */
    for (size_t i = 0; i < total; i++) {
        seed[i] = (int32_t)(rand() % 100 - 50);
    }

    double samples[BENCH_SAMPLES];
    int collected = 0;
    int failed = 0;

    for (int rep = 0; rep < BENCH_WARMUPS + BENCH_SAMPLES; rep++) {
        memcpy(data, seed, total * sizeof(int32_t));

        double start = bench_now_seconds();
        fwht_status_t status = FWHT_SUCCESS;
        if (backend == FWHT_BACKEND_GPU) {
            status = fwht_batch_i32_cuda(data, n, batch_size);
        } else {
            /* CPU: process sequentially */
            for (size_t b = 0; b < batch_size; b++) {
                status = fwht_i32_backend(data + b * n, n, FWHT_BACKEND_CPU);
                if (status != FWHT_SUCCESS) break;
            }
        }
        double elapsed = bench_now_seconds() - start;

        if (status != FWHT_SUCCESS) {
            failed = 1;
            break;
        }
        if (rep >= BENCH_WARMUPS) {
            samples[collected++] = elapsed;
        }
    }

    free(data);
    free(seed);

    if (failed) return -1.0;
    return bench_median(samples, collected);
}

#if defined(USE_CUDA)
static bench_gpu_times_t benchmark_i32_gpu_batch(size_t n, size_t batch_size) {
    bench_gpu_times_t out;
    out.kernel = -1.0;
    out.total = -1.0;

    if (!fwht_has_gpu()) return out;
    if (batch_size == 0 || n == 0 || (n & (n - 1))) return out;

    size_t total = n * batch_size;
    size_t bytes = total * sizeof(int32_t);
    int32_t* h_data = (int32_t*)malloc(bytes);
    if (!h_data) return out;

    for (size_t i = 0; i < total; i++) {
        h_data[i] = (int32_t)(rand() % 100 - 50);
    }

    int32_t* d_data = NULL;
    if (cudaMalloc((void**)&d_data, bytes) != cudaSuccess) {
        free(h_data);
        return out;
    }

    double kernel_samples[BENCH_SAMPLES];
    double total_samples[BENCH_SAMPLES];
    int collected = 0;
    int failed = 0;

    for (int rep = 0; rep < BENCH_WARMUPS + BENCH_SAMPLES; rep++) {
        /* Untimed: restore the input so repeated transforms stay in range. */
        if (cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            failed = 1;
            break;
        }

        double start = bench_now_seconds();
        if (fwht_batch_i32_cuda_device(d_data, n, batch_size) != FWHT_SUCCESS) {
            failed = 1;
            break;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double mid = bench_now_seconds();

        if (cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double end = bench_now_seconds();

        if (rep >= BENCH_WARMUPS) {
            kernel_samples[collected] = mid - start;
            total_samples[collected] = end - start;
            collected++;
        }
    }

    cudaFree(d_data);
    free(h_data);

    if (failed || collected == 0) return out;
    out.kernel = bench_median(kernel_samples, collected);
    out.total = bench_median(total_samples, collected);
    return out;
}

static bench_gpu_times_t benchmark_fp32_batch(size_t n, size_t batch_size) {
    bench_gpu_times_t out;
    out.kernel = -1.0;
    out.total = -1.0;

    if (!fwht_has_gpu()) return out;
    if (batch_size == 0 || n == 0 || (n & (n - 1))) return out;

    size_t total = n * batch_size;
    size_t bytes = total * sizeof(float);
    float* h_data = (float*)malloc(bytes);
    if (!h_data) return out;

    for (size_t i = 0; i < total; i++) {
        h_data[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }

    float* d_data = NULL;
    if (cudaMalloc((void**)&d_data, bytes) != cudaSuccess) {
        free(h_data);
        return out;
    }

    double kernel_samples[BENCH_SAMPLES];
    double total_samples[BENCH_SAMPLES];
    int collected = 0;
    int failed = 0;

    for (int rep = 0; rep < BENCH_WARMUPS + BENCH_SAMPLES; rep++) {
        /* Untimed: restore the input so repeated transforms stay in range. */
        if (cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            failed = 1;
            break;
        }

        double start = bench_now_seconds();
        if (fwht_batch_f32_cuda_device(d_data, n, batch_size) != FWHT_SUCCESS) {
            failed = 1;
            break;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double mid = bench_now_seconds();

        if (cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double end = bench_now_seconds();

        if (rep >= BENCH_WARMUPS) {
            kernel_samples[collected] = mid - start;
            total_samples[collected] = end - start;
            collected++;
        }
    }

    cudaFree(d_data);
    free(h_data);

    if (failed || collected == 0) return out;
    out.kernel = bench_median(kernel_samples, collected);
    out.total = bench_median(total_samples, collected);
    return out;
}

static bench_gpu_times_t benchmark_fp64_batch(size_t n, size_t batch_size) {
    bench_gpu_times_t out;
    out.kernel = -1.0;
    out.total = -1.0;

    if (!fwht_has_gpu()) return out;
    if (batch_size == 0 || n == 0 || (n & (n - 1))) return out;

    size_t total = n * batch_size;
    size_t bytes = total * sizeof(double);
    double* h_data = (double*)malloc(bytes);
    if (!h_data) return out;

    for (size_t i = 0; i < total; i++) {
        h_data[i] = ((double)rand() / (double)RAND_MAX) * 2.0 - 1.0;
    }

    double* d_data = NULL;
    if (cudaMalloc((void**)&d_data, bytes) != cudaSuccess) {
        free(h_data);
        return out;
    }

    double kernel_samples[BENCH_SAMPLES];
    double total_samples[BENCH_SAMPLES];
    int collected = 0;
    int failed = 0;

    for (int rep = 0; rep < BENCH_WARMUPS + BENCH_SAMPLES; rep++) {
        /* Untimed: restore the input so repeated transforms stay in range. */
        if (cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            failed = 1;
            break;
        }

        double start = bench_now_seconds();
        if (fwht_batch_f64_cuda_device(d_data, n, batch_size) != FWHT_SUCCESS) {
            failed = 1;
            break;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double mid = bench_now_seconds();

        if (cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double end = bench_now_seconds();

        if (rep >= BENCH_WARMUPS) {
            kernel_samples[collected] = mid - start;
            total_samples[collected] = end - start;
            collected++;
        }
    }

    cudaFree(d_data);
    free(h_data);

    if (failed || collected == 0) return out;
    out.kernel = bench_median(kernel_samples, collected);
    out.total = bench_median(total_samples, collected);
    return out;
}

static bench_gpu_times_t benchmark_tensorcore_batch(size_t n, size_t batch_size) {
    bench_gpu_times_t out;
    out.kernel = -1.0;
    out.total = -1.0;

    if (!fwht_has_gpu()) return out;
    if (batch_size == 0 || n == 0 || (n & (n - 1))) return out;
    if (n > 32768 || (n % 256) != 0) return out;
    if (fwht_gpu_get_compute_capability() < 70) return out;

    size_t total = n * batch_size;
    size_t bytes = total * sizeof(uint16_t);
    uint16_t* h_data = (uint16_t*)malloc(bytes);
    if (!h_data) return out;

    /* Cryptanalysis: Use Boolean function representation {-1, +1} */
    for (size_t i = 0; i < total; i++) {
        float val = (rand() % 2) ? 1.0f : -1.0f;  /* Only -1 or +1 */
        h_data[i] = float_to_fp16(val);
    }

    uint16_t* d_data = NULL;
    if (cudaMalloc((void**)&d_data, bytes) != cudaSuccess) {
        free(h_data);
        return out;
    }

    double kernel_samples[BENCH_SAMPLES];
    double total_samples[BENCH_SAMPLES];
    int collected = 0;
    int failed = 0;

    for (int rep = 0; rep < BENCH_WARMUPS + BENCH_SAMPLES; rep++) {
        /* Untimed: restore the input so repeated transforms stay in range. */
        if (cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            failed = 1;
            break;
        }

        double start = bench_now_seconds();
        if (fwht_batch_f16_cuda_device(d_data, d_data, (unsigned int)n, (unsigned int)batch_size) != 0) {
            failed = 1;
            break;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double mid = bench_now_seconds();

        if (cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            failed = 1;
            break;
        }
        double end = bench_now_seconds();

        if (rep >= BENCH_WARMUPS) {
            kernel_samples[collected] = mid - start;
            total_samples[collected] = end - start;
            collected++;
        }
    }

    cudaFree(d_data);
    free(h_data);

    if (failed || collected == 0) return out;
    out.kernel = bench_median(kernel_samples, collected);
    out.total = bench_median(total_samples, collected);
    return out;
}
#else
static bench_gpu_times_t benchmark_tensorcore_batch(size_t n, size_t batch_size) {
    bench_gpu_times_t out;
    out.kernel = -1.0;
    out.total = -1.0;
    (void)n;
    (void)batch_size;
    return out;
}
#endif

#if defined(USE_CUDA)
static void verify_batch_outputs(size_t n, size_t batch_size) {
    if (!fwht_has_gpu()) return;
    size_t total = n * batch_size;
    if (total == 0) return;

    int32_t* base = (int32_t*)malloc(total * sizeof(int32_t));
    int32_t* cpu_buf = (int32_t*)malloc(total * sizeof(int32_t));
    int32_t* gpu_buf = (int32_t*)malloc(total * sizeof(int32_t));
    double* gpu_fp64 = (double*)malloc(total * sizeof(double));
    uint16_t* tc_host = (uint16_t*)malloc(total * sizeof(uint16_t));
    float* gpu_fp32 = (float*)malloc(total * sizeof(float));

    if (!base || !cpu_buf || !gpu_buf || !gpu_fp64 || !tc_host || !gpu_fp32) {
        free(base); free(cpu_buf); free(gpu_buf); free(gpu_fp64); free(tc_host); free(gpu_fp32);
        return;
    }

    /* Cryptanalysis: Use Boolean function representation {-1, +1} */
    for (size_t i = 0; i < total; i++) {
        int32_t val = (rand() % 2) ? 1 : -1;  /* Only -1 or +1 */
        base[i] = val;
        cpu_buf[i] = val;
        gpu_buf[i] = val;
        gpu_fp64[i] = (double)val;
        tc_host[i] = float_to_fp16((float)val);
        gpu_fp32[i] = (float)val;
    }

    for (size_t b = 0; b < batch_size; ++b) {
        fwht_i32_backend(cpu_buf + b * n, n, FWHT_BACKEND_CPU);
    }

    fwht_status_t gpu_status = fwht_batch_i32_cuda(gpu_buf, n, batch_size);
    long long max_cpu_gpu = 0;
    if (gpu_status == FWHT_SUCCESS) {
        for (size_t i = 0; i < total; ++i) {
            long long diff = (long long)cpu_buf[i] - (long long)gpu_buf[i];
            if (llabs(diff) > max_cpu_gpu) {
                max_cpu_gpu = llabs(diff);
            }
        }
    }

    bool gpu_fp64_ran = false;
    double max_cpu_gpu_fp64 = 0.0;
    if (fwht_has_gpu()) {
        fwht_status_t fp64_status = fwht_batch_f64_cuda(gpu_fp64, n, batch_size);
        if (fp64_status == FWHT_SUCCESS) {
            gpu_fp64_ran = true;
            for (size_t i = 0; i < total; ++i) {
                double cpu_val = (double)cpu_buf[i];
                double gpu_val = gpu_fp64[i];
                double diff = fabs(cpu_val - gpu_val);
                if (diff > max_cpu_gpu_fp64) {
                    max_cpu_gpu_fp64 = diff;
                }
            }
        }
    }

    bool tc_ran = false;
    double max_cpu_tc = 0.0;
    bool gpu_fp32_ran = false;
    double max_cpu_gpu_fp32 = 0.0;
    size_t worst_fp32_idx = 0;
    double worst_fp32_cpu = 0.0;
    double worst_fp32_raw = 0.0;
    bool tc_supported = (fwht_gpu_get_compute_capability() >= 70) && (n <= 32768) && ((n % 256) == 0);
    if (tc_supported) {
        uint16_t* d_tc = NULL;
        cudaError_t err = cudaMalloc((void**)&d_tc, total * sizeof(uint16_t));
        if (err == cudaSuccess) {
            err = cudaMemcpy(d_tc, tc_host, total * sizeof(uint16_t), cudaMemcpyHostToDevice);
            if (err == cudaSuccess) {
                int status = fwht_batch_f16_cuda_device(d_tc, d_tc, (unsigned int)n, (unsigned int)batch_size);
                if (status == 0) {
                    err = cudaMemcpy(tc_host, d_tc, total * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    if (err == cudaSuccess) {
                        tc_ran = true;
                        for (size_t i = 0; i < total; ++i) {
                            double cpu_val = (double)cpu_buf[i];
                            double tc_val = (double)fp16_to_float(tc_host[i]);
                            double diff = fabs(cpu_val - tc_val);
                            if (diff > max_cpu_tc) max_cpu_tc = diff;
                        }
                    }
                }
            }
            cudaFree(d_tc);
        }
    }

    if (fwht_has_gpu()) {
        /* Use host API for consistency with int32 path */
        fwht_status_t fp32_status = fwht_batch_f32_cuda(gpu_fp32, n, batch_size);
        if (fp32_status == FWHT_SUCCESS) {
            /* Check how much of the batch was actually transformed */
                        size_t unchanged_count = 0;
                        for (size_t i = 0; i < total; ++i) {
                            if (fabs(gpu_fp32[i] - (float)base[i]) < 0.1f) {
                                unchanged_count++;
                            }
                        }
                        if (unchanged_count > 0 && unchanged_count < total) {
                            size_t first_suspicious = (size_t)(-1);
                            size_t sample_suspicious[5] = {0};
                            size_t sample_count = 0;
                            for (size_t i = 0; i < total; ++i) {
                                if (fabs(gpu_fp32[i] - (float)base[i]) < 0.1f) {
                                    double cpu_val = (double)cpu_buf[i];
                                    double base_val = (double)base[i];
                                    if (fabs(cpu_val - base_val) > 1.0) {
                                        if (first_suspicious == (size_t)(-1)) {
                                            first_suspicious = i;
                                        }
                                        if (sample_count < 5) {
                                            sample_suspicious[sample_count++] = i;
                                        }
                                    }
                                }
                            }
                            if (sample_count > 0) {
                                size_t report_idx = first_suspicious;
                                fprintf(stderr,
                                        "[WARNING] GPU fp32: %zu/%zu elements equal to input while CPU output differs (first idx=%zu, batch=%zu)\n",
                                        sample_count, total, report_idx, report_idx / n);
                                for (size_t si = 0; si < sample_count; ++si) {
                                    size_t idx = sample_suspicious[si];
                                    fprintf(stderr,
                                            "        suspicious idx=%zu (batch=%zu, pos=%zu): base=%d cpu=%lld gpu=%.1f\n",
                                            idx,
                                            idx / n,
                                            idx % n,
                                            base[idx],
                                            (long long)cpu_buf[idx],
                                            (double)gpu_fp32[idx]);
                                }
                            }
                        } else if (unchanged_count == total && total > 0) {
                            fprintf(stderr, "[WARNING] GPU fp32 output completely unchanged (batch=%zu)\n", batch_size);
                        }
                        
                        gpu_fp32_ran = true;
                        for (size_t i = 0; i < total; ++i) {
                            double cpu_val = (double)cpu_buf[i];
                            double gpu_val = (double)gpu_fp32[i];
                            double diff = fabs(cpu_val - gpu_val);
                            if (diff > max_cpu_gpu_fp32) {
                                max_cpu_gpu_fp32 = diff;
                                worst_fp32_idx = i;
                                worst_fp32_cpu = cpu_val;
                                worst_fp32_raw = gpu_val;
                            }
                        }
        } else {
            fprintf(stderr, "[ERROR] fwht_batch_f32_cuda failed (batch=%zu): status=%d\n",
                    batch_size, fp32_status);
        }
    }

    printf("  [verify] max|CPU-GPU(i32)|=%lld", max_cpu_gpu);
    if (gpu_fp64_ran) {
        printf(", max|CPU-GPU(fp64)|=%#.4f", max_cpu_gpu_fp64);
    }
    if (gpu_fp32_ran) {
        printf(", max|CPU-GPU(fp32)|=%#.4f", max_cpu_gpu_fp32);
    }
    if (tc_ran) {
        printf(", max|CPU-TC(fp16)|=%.4f\n", max_cpu_tc);
    } else if (tc_supported) {
        printf(", Tensor Core verify skipped (alloc/copy failure)\n");
    } else {
        printf(", Tensor Core verify skipped (unsupported size/GPU)\n");
    }

    if (gpu_fp32_ran && max_cpu_gpu_fp32 > 1.0) {
        printf("        fp32 hint: idx=%zu cpu=%.0f gpu=%.4f\n",
               worst_fp32_idx, worst_fp32_cpu, worst_fp32_raw);
    }

    free(base);
    free(cpu_buf);
    free(gpu_buf);
    free(gpu_fp64);
    free(tc_host);
    free(gpu_fp32);
}
#else
static void verify_batch_outputs(size_t n, size_t batch_size) {
    (void)n;
    (void)batch_size;
}
#endif

static void benchmark_comparison() {
    const size_t sizes[] = {256, 512, 1024, 33554432, 67108864};  /* 2^8, 2^9, 2^10, 2^25, 2^26 */
    const int iterations_small = 1000;  /* More iterations for small sizes */
    const int iterations_large = 10;    /* Fewer iterations for large sizes */
    
    printf("\nPerformance Comparison - Single Transform (CPU vs GPU):\n");
    printf("  Size      Iterations  CPU Time    GPU Time    Speedup\n");
    printf("  ----------------------------------------------------------\n");
    
    for (size_t i = 0; i < sizeof(sizes)/sizeof(sizes[0]); i++) {
        size_t n = sizes[i];
        int iterations = (n <= 1024) ? iterations_small : iterations_large;
        
        double cpu_time = benchmark_backend(n, FWHT_BACKEND_CPU, iterations);
        double gpu_time = benchmark_backend(n, FWHT_BACKEND_GPU, iterations);
        
        printf("  %-8zu  %-10d  %.4fs", n, iterations, cpu_time);
        
        if (gpu_time < 0) {
            printf("      N/A         N/A\n");
        } else {
            double speedup = cpu_time / gpu_time;
            printf("      %.4fs      %.2fx\n", gpu_time, speedup);
        }
    }
    
    /* Batch processing benchmark */
    const size_t batch_sizes[] = {10, 50, 100, 200, 512, 1024};
    
    printf("\nPerformance Comparison - Batch Processing (n=1024):\n");
    printf("  Batch Size  CPU Time    GPU Time    Speedup\n");
    printf("  -----------------------------------------------\n");
    
    for (size_t i = 0; i < sizeof(batch_sizes)/sizeof(batch_sizes[0]); i++) {
        size_t batch = batch_sizes[i];
        
        double cpu_time = benchmark_batch(1024, batch, FWHT_BACKEND_CPU);
        double gpu_time = benchmark_batch(1024, batch, FWHT_BACKEND_GPU);
        
        printf("  %-10zu  %.4fs", batch, cpu_time);
        
        if (gpu_time < 0) {
            printf("      N/A         N/A\n");
        } else {
            double speedup = cpu_time / gpu_time;
            printf("      %.4fs      %.2fx\n", gpu_time, speedup);
        }
    }
}

#if defined(USE_CUDA)
static void print_tensorcore_sample_vector(void) {
    if (!fwht_has_gpu()) return;
    if (fwht_gpu_get_compute_capability() < 70) return;

    const size_t n = 256;           /* Smallest Tensor Core-supported size */
    const size_t batch_size = 1;
    const size_t visible = 10;      /* Show first/last 10 entries */

    int32_t sample_input[256];
    for (size_t i = 0; i < n; ++i) {
        sample_input[i] = (int32_t)(((i * 7) % 31) - 15);
    }

    int32_t cpu_buf[256];
    memcpy(cpu_buf, sample_input, sizeof(sample_input));

    if (fwht_i32_backend(cpu_buf, n, FWHT_BACKEND_CPU) != FWHT_SUCCESS) {
        return;
    }

    uint16_t h_tc[256];
    for (size_t i = 0; i < n; ++i) {
        h_tc[i] = float_to_fp16((float)sample_input[i]);
    }

    int32_t gpu_i32_buf[256];
    double gpu_fp64_buf[256];
    float gpu_fp32_buf[256];
    bool gpu_i32_ok = false;
    bool gpu_fp64_ok = false;
    bool gpu_fp32_ok = false;
    if (fwht_has_gpu()) {
        memcpy(gpu_i32_buf, sample_input, sizeof(sample_input));
        if (fwht_batch_i32_cuda(gpu_i32_buf, n, batch_size) == FWHT_SUCCESS) {
            gpu_i32_ok = true;
        }

        for (size_t i = 0; i < n; ++i) {
            gpu_fp64_buf[i] = (double)sample_input[i];
        }
        if (fwht_batch_f64_cuda(gpu_fp64_buf, n, batch_size) == FWHT_SUCCESS) {
            gpu_fp64_ok = true;
        }

        for (size_t i = 0; i < n; ++i) {
            gpu_fp32_buf[i] = (float)sample_input[i];
        }
        float* d_fp32 = NULL;
        cudaError_t err = cudaMalloc((void**)&d_fp32, n * batch_size * sizeof(float));
        if (err == cudaSuccess) {
            err = cudaMemcpy(d_fp32, gpu_fp32_buf, n * batch_size * sizeof(float), cudaMemcpyHostToDevice);
            if (err == cudaSuccess) {
                fwht_status_t status = fwht_batch_f32_cuda_device(d_fp32, n, batch_size);
                if (status == FWHT_SUCCESS) {
                    err = cudaMemcpy(gpu_fp32_buf, d_fp32, n * batch_size * sizeof(float), cudaMemcpyDeviceToHost);
                    if (err == cudaSuccess) {
                        gpu_fp32_ok = true;
                    }
                }
            }
            cudaFree(d_fp32);
        }
    }

    uint16_t* d_tc = NULL;
    cudaError_t err = cudaMalloc((void**)&d_tc, n * sizeof(uint16_t));
    if (err != cudaSuccess) {
        return;
    }

    err = cudaMemcpy(d_tc, h_tc, n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tc);
        return;
    }

    if (fwht_batch_f16_cuda_device(d_tc, d_tc, (unsigned int)n, (unsigned int)batch_size) != 0) {
        cudaFree(d_tc);
        return;
    }

    err = cudaMemcpy(h_tc, d_tc, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaFree(d_tc);
    if (err != cudaSuccess) {
        return;
    }

    printf("\nSample CPU vs GPU Precision Comparison (n=%zu, first %zu entries):\n", n, visible);
    printf("  idx  CPU(i32)    GPU(i32)   GPU(fp64)  GPU(fp32)  TC(fp16)   diff(TC)\n");
    printf("  -----------------------------------------------------------------------\n");
    for (size_t i = 0; i < visible && i < n; ++i) {
        double tc_val = (double)fp16_to_float(h_tc[i]);
        double cpu_val = (double)cpu_buf[i];
        char gpu_i32_str[16];
        char gpu_fp64_str[16];
        char gpu_fp32_str[16];
        if (gpu_i32_ok) {
            snprintf(gpu_i32_str, sizeof(gpu_i32_str), "%d", gpu_i32_buf[i]);
        } else {
            snprintf(gpu_i32_str, sizeof(gpu_i32_str), "N/A");
        }
        if (gpu_fp64_ok) {
            snprintf(gpu_fp64_str, sizeof(gpu_fp64_str), "%.1f", gpu_fp64_buf[i]);
        } else {
            snprintf(gpu_fp64_str, sizeof(gpu_fp64_str), "N/A");
        }
        if (gpu_fp32_ok) {
            snprintf(gpu_fp32_str, sizeof(gpu_fp32_str), "%.1f", (double)gpu_fp32_buf[i]);
        } else {
            snprintf(gpu_fp32_str, sizeof(gpu_fp32_str), "N/A");
        }
        printf("  %-3zu  %10.0f  %10s  %10s  %10s  %9.4f  %+5.1f\n",
               i, cpu_val, gpu_i32_str, gpu_fp64_str, gpu_fp32_str, tc_val, cpu_val - tc_val);
    }

    size_t tail_start = (n > visible) ? (n - visible) : 0;
    if (tail_start > 0) {
        printf("\nSample CPU vs GPU Precision Comparison (n=%zu, last %zu entries):\n", n, visible);
        printf("  idx  CPU(i32)    GPU(i32)   GPU(fp64)  GPU(fp32)  TC(fp16)   diff(TC)\n");
        printf("  -----------------------------------------------------------------------\n");
    }
    for (size_t i = tail_start; i < n; ++i) {
        double tc_val = (double)fp16_to_float(h_tc[i]);
        double cpu_val = (double)cpu_buf[i];
        char gpu_i32_str[16];
        char gpu_fp64_str[16];
        char gpu_fp32_str[16];
        if (gpu_i32_ok) {
            snprintf(gpu_i32_str, sizeof(gpu_i32_str), "%d", gpu_i32_buf[i]);
        } else {
            snprintf(gpu_i32_str, sizeof(gpu_i32_str), "N/A");
        }
        if (gpu_fp64_ok) {
            snprintf(gpu_fp64_str, sizeof(gpu_fp64_str), "%.1f", gpu_fp64_buf[i]);
        } else {
            snprintf(gpu_fp64_str, sizeof(gpu_fp64_str), "N/A");
        }
        if (gpu_fp32_ok) {
            snprintf(gpu_fp32_str, sizeof(gpu_fp32_str), "%.1f", (double)gpu_fp32_buf[i]);
        } else {
            snprintf(gpu_fp32_str, sizeof(gpu_fp32_str), "N/A");
        }
        printf("  %-3zu  %10.0f  %10s  %10s  %10s  %9.4f  %+5.1f\n",
               i, cpu_val, gpu_i32_str, gpu_fp64_str, gpu_fp32_str, tc_val, cpu_val - tc_val);
    }
}
#else
static void print_tensorcore_sample_vector(void) {}
#endif

static void benchmark_tensorcore_comparison() {
#if defined(USE_CUDA)
    if (!fwht_has_gpu()) return;
    if (fwht_gpu_get_compute_capability() < 70) return;

    print_tensorcore_sample_vector();

    const size_t test_sizes[] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    const size_t batch_sizes[] = {1, 10, 100, 1000, 10000};
    
    for (size_t s = 0; s < sizeof(test_sizes)/sizeof(test_sizes[0]); s++) {
        size_t n = test_sizes[s];
        const size_t batch_count = sizeof(batch_sizes)/sizeof(batch_sizes[0]);

        double cpu_time[sizeof(batch_sizes)/sizeof(batch_sizes[0])];
        bench_gpu_times_t gpu_i32[sizeof(batch_sizes)/sizeof(batch_sizes[0])];
        bench_gpu_times_t gpu_f64[sizeof(batch_sizes)/sizeof(batch_sizes[0])];
        bench_gpu_times_t gpu_f32[sizeof(batch_sizes)/sizeof(batch_sizes[0])];
        bench_gpu_times_t gpu_tc[sizeof(batch_sizes)/sizeof(batch_sizes[0])];

        /* Transform plus the device-to-host copy: what a caller pays when the
         * result must reach the host. The copy dominates this at every size. */
        printf("\nPerformance Comparison - Batch Processing (n=%zu, kernel + device-to-host copy):\n", n);
        printf("  %-10s%12s%12s%12s%12s%12s%14s\n", "Batch", "CPU (i32)", "GPU (i32)",
               "GPU (fp64)", "GPU (fp32)", "TC (fp16)", "Speedup (TC)");
        printf("  ------------------------------------------------------------------------------------\n");

        for (size_t i = 0; i < batch_count; i++) {
            size_t batch = batch_sizes[i];
            cpu_time[i] = benchmark_batch(n, batch, FWHT_BACKEND_CPU);
            gpu_i32[i] = benchmark_i32_gpu_batch(n, batch);
            gpu_f64[i] = benchmark_fp64_batch(n, batch);
            gpu_f32[i] = benchmark_fp32_batch(n, batch);
            gpu_tc[i] = benchmark_tensorcore_batch(n, batch);

            printf("  %-10zu", batch);
            print_bench_time_cell(cpu_time[i]);
            print_bench_time_cell(gpu_i32[i].total);
            print_bench_time_cell(gpu_f64[i].total);
            print_bench_time_cell(gpu_f32[i].total);
            print_bench_time_cell(gpu_tc[i].total);

            char speedup[32];
            if (gpu_tc[i].total > 0.0 && cpu_time[i] > 0.0) {
                snprintf(speedup, sizeof(speedup), "%.2fx", cpu_time[i] / gpu_tc[i].total);
            } else {
                snprintf(speedup, sizeof(speedup), "N/A");
            }
            printf("%14s\n", speedup);

            verify_batch_outputs(n, batch);
        }

        /* The transform on its own, with the input already on the device. This
         * is the figure to compare against a kernel-only number from another
         * library, and the only one of the two that measures the kernels. */
        printf("\n  Device-resident kernel only, microseconds (n=%zu):\n", n);
        printf("  %-10s%14s%14s%14s%14s\n", "Batch", "GPU (i32)", "GPU (fp64)",
               "GPU (fp32)", "TC (fp16)");
        printf("  ----------------------------------------------------------------------\n");
        for (size_t i = 0; i < batch_count; i++) {
            printf("  %-10zu", batch_sizes[i]);
            print_bench_us_cell(gpu_i32[i].kernel);
            print_bench_us_cell(gpu_f64[i].kernel);
            print_bench_us_cell(gpu_f32[i].kernel);
            print_bench_us_cell(gpu_tc[i].kernel);
            printf("\n");
        }
    }  /* end for each test size */
#else
    (void)benchmark_tensorcore_batch;
#endif
}

/* ============================================================================
 * Main Test Runner
 * ============================================================================ */

int main(int argc, char** argv) {
    int run_benchmarks = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--benchmark") == 0) {
            run_benchmarks = 1;
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--benchmark]\n", argv[0]);
            printf("Run GPU correctness tests. Add --benchmark for performance tables.\n");
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\nUsage: %s [--benchmark]\n", argv[i], argv[0]);
            return 2;
        }
    }

    printf("FWHT GPU Tests\n");
    printf("==============\n\n");
    
    gpu_available = fwht_test_gpu_available();
    if (gpu_available < 0) return 1;
    if (gpu_available) {
        printf("GPU backend: AVAILABLE\n\n");
    } else {
        printf("GPU backend: NOT AVAILABLE (GPU tests will be skipped)\n\n");
    }
    
    printf("Correctness Tests:\n");
    RUN_GPU_TEST(test_gpu_vs_cpu_small);
    RUN_GPU_TEST(test_gpu_vs_cpu_large);
    RUN_GPU_TEST(test_gpu_stage_large_transform);
    RUN_GPU_TEST(test_gpu_vs_cpu_f64);
    RUN_TEST(test_auto_backend);
    RUN_GPU_TEST(test_gpu_batch_large_transform);
    RUN_GPU_TEST(test_gpu_batch_intensive);
    RUN_GPU_TEST(test_tensor_core_fp16);
    RUN_TEST(test_gpu_callback_null_context);
    RUN_GPU_TEST(test_gpu_callback_configuration);
    RUN_GPU_TEST(test_gpu_transform_with_null_callbacks);
    RUN_GPU_TEST(test_gpu_boolean_packed_backend);
    
    printf("\n");
    printf("Test Summary:\n");
    printf("  Total:  %d\n", tests_run);
    printf("  Passed: %d\n", tests_passed);
    printf("  Skipped: %d\n", tests_skipped);
    printf("  Failed: %d\n", tests_run - tests_passed - tests_skipped);
    
    if (tests_passed + tests_skipped == tests_run) {
        printf("\n%s NO TEST FAILURES\n", TEST_PASS);
        
        /* Performance measurements are opt-in; ordinary tests only check correctness. */
        if (run_benchmarks && fwht_has_gpu()) {
            benchmark_comparison();
            benchmark_tensorcore_comparison();
        } else if (run_benchmarks) {
            printf("GPU benchmarks skipped: no CUDA device available.\n");
        }
        
        return 0;
    } else {
        printf("\n%s SOME TESTS FAILED!\n", TEST_FAIL);
        return 1;
    }
}
