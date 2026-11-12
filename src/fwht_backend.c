/*
 * Fast Walsh-Hadamard Transform - Backend Dispatcher
 *
 * Routes calls to the appropriate backend (CPU, OpenMP, or CUDA).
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

#include "fwht_internal.h"
#include "fwht_platform.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <limits.h>

#define FWHT_DEFAULT_OPENMP_THRESHOLD 8192u
#define FWHT_DEFAULT_GPU_THRESHOLD (1u << 20)
static size_t fwht_openmp_threshold = FWHT_DEFAULT_OPENMP_THRESHOLD;
static size_t fwht_gpu_threshold = FWHT_DEFAULT_GPU_THRESHOLD;
static fwht_mutex_t fwht_threshold_mutex = FWHT_MUTEX_INITIALIZER;

fwht_status_t fwht_set_backend_thresholds(size_t openmp_elements, size_t gpu_elements) {
    if (openmp_elements == 0 || gpu_elements == 0) return FWHT_ERROR_INVALID_ARGUMENT;
    fwht_mutex_lock(&fwht_threshold_mutex);
    fwht_openmp_threshold = openmp_elements;
    fwht_gpu_threshold = gpu_elements;
    fwht_mutex_unlock(&fwht_threshold_mutex);
    return FWHT_SUCCESS;
}

void fwht_get_backend_thresholds(size_t* openmp_elements, size_t* gpu_elements) {
    fwht_mutex_lock(&fwht_threshold_mutex);
    if (openmp_elements) *openmp_elements = fwht_openmp_threshold;
    if (gpu_elements) *gpu_elements = fwht_gpu_threshold;
    fwht_mutex_unlock(&fwht_threshold_mutex);
}

bool fwht_logging_enabled(void) {
    const char* value = getenv("FWHT_LOG_DISPATCH");
    return value && value[0] && strcmp(value, "0") != 0 &&
        strcmp(value, "false") != 0 && strcmp(value, "off") != 0;
}

static size_t fwht_saturating_mul_size(size_t a, size_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > SIZE_MAX / b) {
        return SIZE_MAX;
    }
    return a * b;
}

/* Forward declarations for CUDA functions */
#ifdef USE_CUDA
extern fwht_status_t fwht_i32_cuda(int32_t* data, size_t n);
extern fwht_status_t fwht_f64_cuda(double* data, size_t n);
#endif

/* Forward declarations for CPU functions */
extern fwht_status_t fwht_i32_cpu(int32_t* data, size_t n);
extern fwht_status_t fwht_f64_cpu(double* data, size_t n);

/* Runtime backend availability */
bool fwht_has_cuda_support(void) {
#ifdef USE_CUDA
    return true;
#else
    return false;
#endif
}

bool fwht_has_gpu(void) {
#ifdef USE_CUDA
    return fwht_cuda_available();
#else
    return false;
#endif
}

bool fwht_has_openmp(void) {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

const char* fwht_backend_name(fwht_backend_t backend) {
    switch (backend) {
        case FWHT_BACKEND_AUTO:      return "auto";
        case FWHT_BACKEND_CPU:       return "cpu";
        case FWHT_BACKEND_CPU_SAFE:  return "cpu_safe";
        case FWHT_BACKEND_OPENMP:    return "openmp";
        case FWHT_BACKEND_GPU:       return "gpu";
        default:                     return "unknown";
    }
}

const char* fwht_error_string(fwht_status_t status) {
    switch (status) {
        case FWHT_SUCCESS:                    return "success";
        case FWHT_ERROR_INVALID_SIZE:         return "invalid size (must be power of 2)";
        case FWHT_ERROR_NULL_POINTER:         return "null pointer argument";
        case FWHT_ERROR_BACKEND_UNAVAILABLE:  return "backend not available";
        case FWHT_ERROR_OUT_OF_MEMORY:        return "out of memory";
        case FWHT_ERROR_INVALID_ARGUMENT:     return "invalid argument";
        case FWHT_ERROR_CUDA:                 return "CUDA error";
        case FWHT_ERROR_OVERFLOW:             return "integer overflow detected";
        default:                              return "unknown error";
    }
}

/* Recommend backend based on size */
fwht_backend_t fwht_recommend_backend(size_t n) {
    size_t openmp_threshold, gpu_threshold;
    fwht_get_backend_thresholds(&openmp_threshold, &gpu_threshold);

    /* Use GPU for large transforms if available */
    if (n >= gpu_threshold && fwht_has_gpu()) {
        return FWHT_BACKEND_GPU;
    }
    
    /* Use OpenMP for medium transforms if available */
    if (n >= openmp_threshold && fwht_has_openmp()) {
        return FWHT_BACKEND_OPENMP;
    }
    
    /* Use CPU for small transforms */
    return FWHT_BACKEND_CPU;
}

/*
 * Recommend backend for batched host workloads.
 *
 * Keep this intentionally simple: reuse the existing per-machine thresholds,
 * but apply them to total batch work rather than only per-transform size.
 */
fwht_backend_t fwht_recommend_batch_backend(size_t n, size_t batch_size) {
    if (batch_size <= 1) {
        return fwht_recommend_backend(n);
    }

    size_t openmp_threshold, gpu_threshold;
    fwht_get_backend_thresholds(&openmp_threshold, &gpu_threshold);

    size_t total_work = fwht_saturating_mul_size(n, batch_size);

    if (total_work >= gpu_threshold && fwht_has_gpu()) {
        return FWHT_BACKEND_GPU;
    }

    if (total_work >= openmp_threshold && fwht_has_openmp()) {
        return FWHT_BACKEND_OPENMP;
    }

    return FWHT_BACKEND_CPU;
}

/* Get version */
const char* fwht_version(void) {
    return FWHT_VERSION;
}

/* Check if power of 2 */
bool fwht_is_power_of_2(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

/* Compute log2 */
int fwht_log2(size_t n) {
    if (!fwht_is_power_of_2(n)) return -1;
    int log = 0;
    while (n > 1) {
        n >>= 1;
        log++;
    }
    return log;
}
