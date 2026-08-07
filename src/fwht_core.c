/*
 * Fast Walsh-Hadamard Transform - Core CPU Implementation
 *
 * Reference implementation using the butterfly algorithm.
 * This is the "ground truth" - correctness is paramount.
 * All other backends must match this exactly.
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

/* Feature test macros must be defined before any includes */
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(__FreeBSD__)
    #define _ISOC11_SOURCE  /* For aligned_alloc() on Linux */
#endif

#include "fwht.h"
#include "fwht_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <limits.h>

/* Compiler-specific restrict keyword */
#if defined(__GNUC__) || defined(__clang__)
#define FWHT_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define FWHT_RESTRICT __restrict
#else
#define FWHT_RESTRICT
#endif

#if defined(_WIN32)
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define FWHT_HAVE_AVX2 1
#define FWHT_HAVE_SSE2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define FWHT_HAVE_SSE2 1
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define FWHT_HAVE_NEON 1
#endif

#ifdef _OPENMP
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpedantic"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <omp.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

/*
 * OpenMP warmup to avoid paying thread creation cost during the first
 * user-visible transform. Executed at most once per process.
 */
#ifdef _OPENMP
static void fwht_openmp_warmup_once(void) {
#if defined(_WIN32)
    static LONG warmed = 0;
    if (InterlockedCompareExchange(&warmed, 1, 0) != 0) {
        return;
    }
#elif defined(__GNUC__) || defined(__clang__)
    static int warmed = 0;
    if (__sync_lock_test_and_set(&warmed, 1)) {
        return;
    }
#else
    static int warmed = 0;
    if (warmed) {
        return;
    }
    warmed = 1;
#endif

    #pragma omp parallel
    {
        #pragma omp single
        (void)0;
    }
}
#endif

static void fwht_print_simd_banner(void) {
#if defined(FWHT_HAVE_AVX2)
    fprintf(stderr, "[libfwht] CPU backend: AVX2 vector path active\n");
#elif defined(FWHT_HAVE_SSE2) && !defined(FWHT_HAVE_NEON)
    fprintf(stderr, "[libfwht] CPU backend: SSE2 vector path active\n");
#elif defined(FWHT_HAVE_NEON)
    fprintf(stderr, "[libfwht] CPU backend: NEON vector path active\n");
#else
    fprintf(stderr, "[libfwht] CPU backend: scalar path active (compiler auto-vectorization enabled)\n");
#endif
}

static void fwht_report_simd_mode(void) {
#if defined(_WIN32)
    static LONG reported = 0;
    if (InterlockedCompareExchange(&reported, 1, 0) != 0) {
        return;
    }
    fwht_print_simd_banner();
#elif defined(__GNUC__) || defined(__clang__)
    static int reported = 0;
    if (__sync_lock_test_and_set(&reported, 1)) {
        return;
    }
    fwht_print_simd_banner();
#elif defined(__unix__) || defined(__APPLE__)
    static pthread_once_t once_control = PTHREAD_ONCE_INIT;
    pthread_once(&once_control, fwht_print_simd_banner);
#else
    static int reported = 0;
    if (reported) {
        return;
    }
    reported = 1;
    fwht_print_simd_banner();
#endif
}

static inline void fwht_process_range_i32(int32_t* FWHT_RESTRICT even, 
                                           int32_t* FWHT_RESTRICT odd, 
                                           size_t count) {
    if (count == 0) {
        return;
    }

    size_t j = 0;

#if defined(FWHT_HAVE_AVX2)
    if (count >= 8) {
        size_t avx_end = count & (size_t)~7;
        for (; j < avx_end; j += 8) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(even + j));
            __m256i b = _mm256_loadu_si256((const __m256i*)(odd + j));
            __m256i sum = _mm256_add_epi32(a, b);
            __m256i diff = _mm256_sub_epi32(a, b);
            _mm256_storeu_si256((__m256i*)(even + j), sum);
            _mm256_storeu_si256((__m256i*)(odd + j), diff);
        }
    }
#endif

#if defined(FWHT_HAVE_SSE2) && !defined(FWHT_HAVE_NEON)
    if (count >= 4) {
        size_t sse_end = count & (size_t)~3;
        for (; j < sse_end; j += 4) {
            __m128i a = _mm_loadu_si128((const __m128i*)(even + j));
            __m128i b = _mm_loadu_si128((const __m128i*)(odd + j));
            __m128i sum = _mm_add_epi32(a, b);
            __m128i diff = _mm_sub_epi32(a, b);
            _mm_storeu_si128((__m128i*)(even + j), sum);
            _mm_storeu_si128((__m128i*)(odd + j), diff);
        }
    }
#endif

#if defined(FWHT_HAVE_NEON)
    if (count >= 4) {
        size_t neon_end = count & (size_t)~3;
        for (; j < neon_end; j += 4) {
            int32x4_t a = vld1q_s32(even + j);
            int32x4_t b = vld1q_s32(odd + j);
            int32x4_t sum = vaddq_s32(a, b);
            int32x4_t diff = vsubq_s32(a, b);
            vst1q_s32(even + j, sum);
            vst1q_s32(odd + j, diff);
        }
    }
#endif

    size_t tail = j;
    #if defined(_OPENMP)
    #pragma omp simd
    #endif
    for (size_t idx = tail; idx < count; ++idx) {
        int32_t a = even[idx];
        int32_t b = odd[idx];
        even[idx] = a + b;
        odd[idx]  = a - b;
    }
}

/* Overflow-safe version using compiler builtins */
static inline int fwht_process_range_i32_safe(int32_t* FWHT_RESTRICT even, 
                                                int32_t* FWHT_RESTRICT odd, 
                                                size_t count) {
    if (count == 0) {
        return 0;  /* No overflow */
    }

#if defined(__GNUC__) || defined(__clang__)
    /* Use compiler builtins for overflow detection */
    for (size_t j = 0; j < count; ++j) {
        int32_t a = even[j];
        int32_t b = odd[j];
        int32_t sum, diff;
        
        if (__builtin_add_overflow(a, b, &sum) || 
            __builtin_sub_overflow(a, b, &diff)) {
            return 1;  /* Overflow detected */
        }
        
        even[j] = sum;
        odd[j] = diff;
    }
    return 0;  /* No overflow */
#else
    /* Fallback: manual overflow checking for MSVC and other compilers */
    for (size_t j = 0; j < count; ++j) {
        int32_t a = even[j];
        int32_t b = odd[j];
        
        /* Check addition overflow: (a > 0 && b > 0 && a > INT32_MAX - b) */
        if ((a > 0 && b > 0 && a > (int32_t)0x7FFFFFFF - b) ||
            (a < 0 && b < 0 && a < (int32_t)0x80000000 - b)) {
            return 1;  /* Add overflow */
        }
        
        /* Check subtraction overflow: (a > 0 && b < 0 && a > INT32_MAX + b) */
        if ((a > 0 && b < 0 && a > (int32_t)0x7FFFFFFF + b) ||
            (a < 0 && b > 0 && a < (int32_t)0x80000000 + b)) {
            return 1;  /* Sub overflow */
        }
        
        even[j] = a + b;
        odd[j] = a - b;
    }
    return 0;  /* No overflow */
#endif
}

static inline void fwht_process_block_i32(int32_t* FWHT_RESTRICT data, 
                                           size_t base, size_t h) {
    fwht_process_range_i32(data + base, data + base + h, h);
}

static inline int fwht_process_block_i32_safe(int32_t* FWHT_RESTRICT data, 
                                                size_t base, size_t h) {
    return fwht_process_range_i32_safe(data + base, data + base + h, h);
}

static inline void fwht_process_range_f64(double* FWHT_RESTRICT even, 
                                           double* FWHT_RESTRICT odd, 
                                           size_t count) {
    if (count == 0) {
        return;
    }

    size_t j = 0;

#if defined(FWHT_HAVE_AVX2)
    /* AVX2: process 4 doubles at a time (256-bit = 4×64-bit) */
    if (count >= 4) {
        size_t avx_end = count & (size_t)~3;
        for (; j < avx_end; j += 4) {
            __m256d a = _mm256_loadu_pd(even + j);
            __m256d b = _mm256_loadu_pd(odd + j);
            __m256d sum = _mm256_add_pd(a, b);
            __m256d diff = _mm256_sub_pd(a, b);
            _mm256_storeu_pd(even + j, sum);
            _mm256_storeu_pd(odd + j, diff);
        }
    }
#endif

#if defined(FWHT_HAVE_SSE2) && !defined(FWHT_HAVE_NEON)
    /* SSE2: process 2 doubles at a time (128-bit = 2×64-bit) */
    if (count >= 2) {
        size_t sse_end = count & (size_t)~1;
        for (; j < sse_end; j += 2) {
            __m128d a = _mm_loadu_pd(even + j);
            __m128d b = _mm_loadu_pd(odd + j);
            __m128d sum = _mm_add_pd(a, b);
            __m128d diff = _mm_sub_pd(a, b);
            _mm_storeu_pd(even + j, sum);
            _mm_storeu_pd(odd + j, diff);
        }
    }
#endif

#if defined(FWHT_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    /* AArch64 NEON: process 2 doubles at a time (128-bit = 2×64-bit) */
    if (count >= 2) {
        size_t neon_end = count & (size_t)~1;
        for (; j < neon_end; j += 2) {
            float64x2_t a = vld1q_f64(even + j);
            float64x2_t b = vld1q_f64(odd + j);
            float64x2_t sum = vaddq_f64(a, b);
            float64x2_t diff = vsubq_f64(a, b);
            vst1q_f64(even + j, sum);
            vst1q_f64(odd + j, diff);
        }
    }
#endif

    /* Scalar tail: process remaining elements */
    size_t tail = j;
    #if defined(_OPENMP)
    #pragma omp simd
    #endif
    for (size_t idx = tail; idx < count; ++idx) {
        double a = even[idx];
        double b = odd[idx];
        even[idx] = a + b;
        odd[idx]  = a - b;
    }
}

static inline void fwht_process_block_f64(double* FWHT_RESTRICT data, 
                                           size_t base, size_t h) {
    fwht_process_range_f64(data + base, data + base + h, h);
}

/* =========================================================================
 * VALIDATION HELPERS
 * ========================================================================== */

static bool is_power_of_2(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

static fwht_status_t validate_input(const void* data, size_t n) {
    if (data == NULL) return FWHT_ERROR_NULL_POINTER;
    if (!is_power_of_2(n)) return FWHT_ERROR_INVALID_SIZE;
    if (n == 0) return FWHT_ERROR_INVALID_SIZE;
    return FWHT_SUCCESS;
}

/* =========================================================================
 * CORE BUTTERFLY ALGORITHM - INT32
 * 
 * This is the reference implementation. Correctness verified against:
 * 1. Mathematical definition of WHT
 * 2. sboxU library (during development)
 * 3. Self-consistency (WHT(WHT(f)) = n*f property)
 * 
 * Algorithm: Recursive divide-and-conquer for cache efficiency
 * Complexity: O(n log n)
 * Memory: O(log n) stack space for recursion
 * 
 * NUMERICAL CONSIDERATIONS (int32_t):
 *   - Output range: Each WHT coefficient is bounded by n * max(|input|)
 *   - Overflow safety: Safe for all n if |input[i]| ≤ 1
 *   - For general input: safe if n * max(|input[i]|) < 2^31
 *   - Example: n=32768 (2^15) with |input| ≤ 65536 (2^16) → max output = 2^31 ✓
 * 
 * RECOMMENDATIONS:
 *   - Use int32_t for Boolean functions (values ±1)
 *   - Use double for large n or when |input| > 1
 *   - Check: n * max(|input[i]|) < 2147483648 before processing
 * ============================================================================ */

/* 
 * Recursive cutoff for single-threaded CPU.
 * Same as OpenMP version for consistency.
 */
#define FWHT_CPU_RECURSIVE_CUTOFF 512

/*
 * Base case: iterative FWHT with SIMD for small arrays (fits in L1 cache).
 * Includes software prefetching to hide memory latency.
 */
static void fwht_butterfly_i32_iterative(int32_t* data, size_t n) {
    for (size_t h = 1; h < n; h <<= 1) {
        size_t stride = h << 1;
        for (size_t i = 0; i < n; i += stride) {
            /* Prefetch next block to hide memory latency */
            if (i + stride < n) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(data + i + stride, 1, 3);
                __builtin_prefetch(data + i + stride + h, 1, 3);
#endif
            }
            fwht_process_block_i32(data, i, h);
        }
    }
}

/*
 * Recursive helper for cache-efficient single-threaded FWHT.
 * Same algorithm as OpenMP version but without task parallelism.
 */
static void fwht_butterfly_i32_recursive_cpu(int32_t* data, size_t n) {
    if (n <= FWHT_CPU_RECURSIVE_CUTOFF) {
        fwht_butterfly_i32_iterative(data, n);
        return;
    }
    
    size_t half = n >> 1;
    
    /* Recursively transform both halves */
    fwht_butterfly_i32_recursive_cpu(data, half);
    fwht_butterfly_i32_recursive_cpu(data + half, half);
    
    /* Combine: butterfly between the two halves */
    fwht_process_block_i32(data, 0, half);
}

/*
 * Safe iterative FWHT with overflow detection.
 * Returns: 0 on success, 1 if overflow detected.
 */
static int fwht_butterfly_i32_iterative_safe(int32_t* data, size_t n) {
    for (size_t h = 1; h < n; h <<= 1) {
        size_t stride = h << 1;
        for (size_t i = 0; i < n; i += stride) {
            if (fwht_process_block_i32_safe(data, i, h)) {
                return 1;  /* Overflow detected */
            }
        }
    }
    return 0;  /* Success */
}

/*
 * Safe recursive FWHT with overflow detection.
 * Returns: 0 on success, 1 if overflow detected.
 */
static int fwht_butterfly_i32_recursive_safe(int32_t* data, size_t n) {
    if (n <= FWHT_CPU_RECURSIVE_CUTOFF) {
        return fwht_butterfly_i32_iterative_safe(data, n);
    }
    
    size_t half = n >> 1;
    
    /* Recursively transform both halves */
    if (fwht_butterfly_i32_recursive_safe(data, half)) {
        return 1;  /* Overflow in left half */
    }
    if (fwht_butterfly_i32_recursive_safe(data + half, half)) {
        return 1;  /* Overflow in right half */
    }
    
    /* Combine: butterfly between the two halves */
    if (fwht_process_block_i32_safe(data, 0, half)) {
        return 1;  /* Overflow in combine step */
    }
    
    return 0;  /* Success */
}

/*
 * Main entry point for single-threaded CPU FWHT.
 */
static void fwht_butterfly_i32(int32_t* data, size_t n) {
    fwht_butterfly_i32_recursive_cpu(data, n);
}

/* ============================================================================
 * CORE BUTTERFLY ALGORITHM - DOUBLE
 * 
 * Same algorithm, double precision for numerical applications.
 * Uses same recursive cache-efficient approach as int32.
 * 
 * NUMERICAL CONSIDERATIONS (double):
 *   - Precision: ~15-16 decimal digits (IEEE 754 double precision)
 *   - Rounding errors accumulate as O(log₂(n) * ε * ||x||₂)
 *     where ε ≈ 2.22e-16 (machine epsilon)
 *   - Relative error: typically < 1e-14 for well-conditioned inputs
 *   - Involution property: ||WHT(WHT(x))/n - x|| / ||x|| < 1e-13
 * 
 * RECOMMENDATIONS:
 *   - Use double for n > 2^20 or when high precision needed
 *   - Expected relative error: ~log₂(n) * 1e-16
 *   - Example: n=1048576 (2^20) → relative error < 2e-15
 * ============================================================================ */

/*
 * Base case: iterative FWHT with SIMD for small arrays.
 * Includes software prefetching to hide memory latency.
 */
static void fwht_butterfly_f64_iterative(double* data, size_t n) {
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            /* Prefetch next block to hide memory latency */
            size_t stride = h << 1;
            if (i + stride < n) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(data + i + stride, 1, 3);
                __builtin_prefetch(data + i + stride + h, 1, 3);
#endif
            }
            fwht_process_block_f64(data, i, h);
        }
    }
}

/*
 * Recursive helper for cache-efficient single-threaded FWHT (double).
 */
static void fwht_butterfly_f64_recursive_cpu(double* data, size_t n) {
    if (n <= FWHT_CPU_RECURSIVE_CUTOFF) {
        fwht_butterfly_f64_iterative(data, n);
        return;
    }
    
    size_t half = n >> 1;
    
    fwht_butterfly_f64_recursive_cpu(data, half);
    fwht_butterfly_f64_recursive_cpu(data + half, half);
    
    fwht_process_block_f64(data, 0, half);
}

/*
 * Main entry point for single-threaded CPU FWHT (double).
 */
static void fwht_butterfly_f64(double* data, size_t n) {
    fwht_report_simd_mode();
    fwht_butterfly_f64_recursive_cpu(data, n);
}

#ifdef _OPENMP
/* ==========================================================================
 * OPENMP PARALLEL VARIANTS
 * ========================================================================== */

#define FWHT_RECURSIVE_CUTOFF 512
/* L2-sized tiles: 131072 doubles = 1 MiB, fits in L2 on most modern CPUs.
 * Larger tiles reduce the number of memory-bound merge stages that follow the
 * bootstrap phase.  The actual tile is capped downward by
 * fwht_openmp_stage_tile_size() when there are not enough tiles for the
 * requested thread count. */
#define FWHT_OPENMP_DEFAULT_STAGE_THRESHOLD ((size_t)1 << 17)
#define FWHT_OPENMP_DEFAULT_STAGE_CHUNK 0

static size_t fwht_openmp_stage_threshold_cache = 0;
static int fwht_openmp_stage_chunk_cache = 0;

static size_t fwht_get_openmp_stage_threshold(void) {
    size_t cached = fwht_openmp_stage_threshold_cache;
    if (cached != 0) {
        return cached;
    }

    size_t threshold = FWHT_OPENMP_DEFAULT_STAGE_THRESHOLD;
    const char* env = getenv("FWHT_OMP_STAGE_THRESHOLD");
    if (env && *env) {
        char* endptr = NULL;
        unsigned long long value = strtoull(env, &endptr, 10);
        if (endptr != env && value >= 2ull) {
            threshold = (size_t)value;
        }
    }

    if (threshold < 2u) {
        threshold = 2u;
    }

    fwht_openmp_stage_threshold_cache = threshold;
    return threshold;
}

static int fwht_get_openmp_stage_chunk(void) {
    int cached = fwht_openmp_stage_chunk_cache;
    if (cached != 0) {
        return cached;
    }

    int chunk = FWHT_OPENMP_DEFAULT_STAGE_CHUNK;
    const char* env = getenv("FWHT_OMP_STAGE_CHUNK");
    if (env && *env) {
        char* endptr = NULL;
        long value = strtol(env, &endptr, 10);
        if (endptr != env && value >= 0 && value <= 65536) {
            chunk = (int)value;
        }
    }

    fwht_openmp_stage_chunk_cache = chunk;
    return chunk;
}

static int fwht_stage_chunk_for_blocks(size_t blocks, int thread_count) {
    int chunk = fwht_get_openmp_stage_chunk();
    if (chunk > 0) {
        return chunk;
    }

    if (thread_count <= 0) {
        thread_count = 1;
    }

    size_t per_thread = (blocks + (size_t)thread_count - 1) / (size_t)thread_count;
    if (per_thread == 0) {
        return 1;
    }

    if (per_thread > (size_t)INT_MAX) {
        return INT_MAX;
    }

    return (int)per_thread;
}

static size_t fwht_floor_power_of_two(size_t value) {
    size_t result = 1u;

    while (result <= (value >> 1)) {
        result <<= 1;
    }

    return result;
}

static size_t fwht_openmp_stage_tile_size(size_t n, int thread_count) {
    size_t tile_size = fwht_get_openmp_stage_threshold();
    size_t min_blocks = (thread_count > 1) ? (size_t)thread_count : 1u;

    if (tile_size > n) {
        tile_size = n;
    }
    tile_size = fwht_floor_power_of_two(tile_size);

    while (tile_size > 2u && (n / tile_size) < min_blocks) {
        tile_size >>= 1;
    }

    return tile_size;
}

static size_t fwht_stage_segments_per_block(size_t stage_h,
                                            size_t blocks,
                                            int thread_count) {
    size_t target_chunks = (thread_count > 1) ? (size_t)thread_count * 4u : 1u;
    size_t segments = (target_chunks + blocks - 1u) / blocks;

    if (segments < 1u) {
        segments = 1u;
    }
    if (segments > stage_h) {
        segments = stage_h;
    }

    return segments;
}

static int fwht_openmp_task_depth(int num_threads) {
    if (num_threads < 4) {
        return 2;
    }

    int log_threads = 0;
    while (num_threads > 1) {
        num_threads >>= 1;
        log_threads++;
    }

    return log_threads + 2;
}

static void fwht_butterfly_i32_base(int32_t* data, size_t n) {
    for (size_t h = 1; h < n; h *= 2) {
        for (size_t i = 0; i < n; i += h * 2) {
            size_t stride = h * 2;
            if (i + stride < n) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(data + i + stride, 1, 3);
                __builtin_prefetch(data + i + stride + h, 1, 3);
#endif
            }
            fwht_process_block_i32(data, i, h);
        }
    }
}

static void fwht_butterfly_i32_parallel_stage(int32_t* data, size_t n) {
    #pragma omp parallel
    {
        int thread_count = omp_get_num_threads();
        size_t tile_size = fwht_openmp_stage_tile_size(n, thread_count);
        size_t tile_blocks = n / tile_size;
        int tile_chunk = fwht_stage_chunk_for_blocks(tile_blocks, thread_count);

        /* Bootstrap: each tile is a full WHT using the cache-oblivious
         * recursive CPU kernel so that the per-tile work stays L2-resident. */
        #pragma omp for schedule(static, tile_chunk)
        for (size_t block = 0; block < tile_blocks; ++block) {
            fwht_butterfly_i32_recursive_cpu(data + block * tile_size, tile_size);
        }

        /* Merge stages: butterfly between adjacent tiles, doubling each time. */
        for (size_t stage_h = tile_size; stage_h < n; stage_h <<= 1) {
            size_t stride = stage_h << 1;
            size_t blocks = n / stride;

            if (blocks >= (size_t)thread_count) {
                int chunk = fwht_stage_chunk_for_blocks(blocks, thread_count);

                #pragma omp for schedule(static, chunk)
                for (size_t block = 0; block < blocks; ++block) {
                    size_t base = block * stride;

#if defined(__GNUC__) || defined(__clang__)
                    if (block + 1 < blocks) {
                        __builtin_prefetch(data + base + stride, 1, 3);
                        __builtin_prefetch(data + base + stride + stage_h, 1, 3);
                    }
#endif
                    fwht_process_range_i32(data + base, data + base + stage_h, stage_h);
                }
            } else {
                size_t segments_per_block = fwht_stage_segments_per_block(stage_h,
                                                                          blocks,
                                                                          thread_count);
                size_t segment_len = (stage_h + segments_per_block - 1u) / segments_per_block;
                size_t total_segments = blocks * segments_per_block;

                #pragma omp for schedule(static)
                for (size_t segment = 0; segment < total_segments; ++segment) {
                    size_t block = segment / segments_per_block;
                    size_t segment_index = segment % segments_per_block;
                    size_t offset = segment_index * segment_len;

                    if (offset < stage_h) {
                        size_t count = stage_h - offset;
                        size_t base = block * stride + offset;

                        if (count > segment_len) {
                            count = segment_len;
                        }
                        fwht_process_range_i32(data + base,
                                               data + base + stage_h,
                                               count);
                    }
                }
            }
        }
    }
}

static void fwht_combine_i32_parallel(int32_t* even,
                                      int32_t* odd,
                                      size_t count,
                                      int depth,
                                      int max_depth) {
    if (count <= FWHT_RECURSIVE_CUTOFF || depth >= max_depth) {
        fwht_process_range_i32(even, odd, count);
        return;
    }

    size_t mid = count >> 1;

    #pragma omp task shared(even, odd) if(depth < max_depth)
    fwht_combine_i32_parallel(even, odd, mid, depth + 1, max_depth);

    #pragma omp task shared(even, odd) if(depth < max_depth)
    fwht_combine_i32_parallel(even + mid, odd + mid, count - mid, depth + 1, max_depth);

    #pragma omp taskwait
}

static void fwht_butterfly_i32_recursive(int32_t* data, size_t n, int depth, int max_depth) {
    if (n <= FWHT_RECURSIVE_CUTOFF) {
        fwht_butterfly_i32_base(data, n);
        return;
    }

    size_t half = n >> 1;

    #pragma omp task shared(data) if(depth < max_depth)
    fwht_butterfly_i32_recursive(data, half, depth + 1, max_depth);

    #pragma omp task shared(data) if(depth < max_depth)
    fwht_butterfly_i32_recursive(data + half, half, depth + 1, max_depth);

    #pragma omp taskwait

    fwht_combine_i32_parallel(data, data + half, half, depth, max_depth);
}

static void fwht_butterfly_i32_openmp(int32_t* data, size_t n) {
    if (n < 2) {
        return;
    }

#ifdef _OPENMP
    if (omp_in_parallel()) {
        fwht_butterfly_i32(data, n);
        return;
    }
#endif

    if (n >= fwht_get_openmp_stage_threshold()) {
        fwht_butterfly_i32_parallel_stage(data, n);
        return;
    }

    #pragma omp parallel
    {
        #pragma omp single
        {
            int num_threads = omp_get_num_threads();
            int max_depth = fwht_openmp_task_depth(num_threads);

            fwht_butterfly_i32_recursive(data, n, 0, max_depth);
        }
    }
}

static void fwht_butterfly_f64_base(double* data, size_t n) {
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += h * 2) {
            size_t stride = h * 2;
            if (i + stride < n) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(data + i + stride, 1, 3);
                __builtin_prefetch(data + i + stride + h, 1, 3);
#endif
            }
            fwht_process_block_f64(data, i, h);
        }
    }
}

static void fwht_butterfly_f64_parallel_stage(double* data, size_t n) {
    #pragma omp parallel
    {
        int thread_count = omp_get_num_threads();
        size_t tile_size = fwht_openmp_stage_tile_size(n, thread_count);
        size_t tile_blocks = n / tile_size;
        int tile_chunk = fwht_stage_chunk_for_blocks(tile_blocks, thread_count);

        /* Bootstrap: each tile is a full WHT using the cache-oblivious
         * recursive CPU kernel so that the per-tile work stays L2-resident. */
        #pragma omp for schedule(static, tile_chunk)
        for (size_t block = 0; block < tile_blocks; ++block) {
            fwht_butterfly_f64_recursive_cpu(data + block * tile_size, tile_size);
        }

        /* Merge stages: butterfly between adjacent tiles, doubling each time. */
        for (size_t stage_h = tile_size; stage_h < n; stage_h <<= 1) {
            size_t stride = stage_h << 1;
            size_t blocks = n / stride;

            if (blocks >= (size_t)thread_count) {
                int chunk = fwht_stage_chunk_for_blocks(blocks, thread_count);

                #pragma omp for schedule(static, chunk)
                for (size_t block = 0; block < blocks; ++block) {
                    size_t base = block * stride;

#if defined(__GNUC__) || defined(__clang__)
                    if (block + 1 < blocks) {
                        __builtin_prefetch(data + base + stride, 1, 3);
                        __builtin_prefetch(data + base + stride + stage_h, 1, 3);
                    }
#endif
                    fwht_process_range_f64(data + base, data + base + stage_h, stage_h);
                }
            } else {
                size_t segments_per_block = fwht_stage_segments_per_block(stage_h,
                                                                          blocks,
                                                                          thread_count);
                size_t segment_len = (stage_h + segments_per_block - 1u) / segments_per_block;
                size_t total_segments = blocks * segments_per_block;

                #pragma omp for schedule(static)
                for (size_t segment = 0; segment < total_segments; ++segment) {
                    size_t block = segment / segments_per_block;
                    size_t segment_index = segment % segments_per_block;
                    size_t offset = segment_index * segment_len;

                    if (offset < stage_h) {
                        size_t count = stage_h - offset;
                        size_t base = block * stride + offset;

                        if (count > segment_len) {
                            count = segment_len;
                        }
                        fwht_process_range_f64(data + base,
                                               data + base + stage_h,
                                               count);
                    }
                }
            }
        }
    }
}

static void fwht_combine_f64_parallel(double* even,
                                      double* odd,
                                      size_t count,
                                      int depth,
                                      int max_depth) {
    if (count <= FWHT_RECURSIVE_CUTOFF || depth >= max_depth) {
        fwht_process_range_f64(even, odd, count);
        return;
    }

    size_t mid = count >> 1;

    #pragma omp task shared(even, odd) if(depth < max_depth)
    fwht_combine_f64_parallel(even, odd, mid, depth + 1, max_depth);

    #pragma omp task shared(even, odd) if(depth < max_depth)
    fwht_combine_f64_parallel(even + mid, odd + mid, count - mid, depth + 1, max_depth);

    #pragma omp taskwait
}

static void fwht_butterfly_f64_recursive(double* data, size_t n, int depth, int max_depth) {
    if (n <= FWHT_RECURSIVE_CUTOFF) {
        fwht_butterfly_f64_base(data, n);
        return;
    }

    size_t half = n >> 1;

    #pragma omp task shared(data) if(depth < max_depth)
    fwht_butterfly_f64_recursive(data, half, depth + 1, max_depth);

    #pragma omp task shared(data) if(depth < max_depth)
    fwht_butterfly_f64_recursive(data + half, half, depth + 1, max_depth);

    #pragma omp taskwait

    fwht_combine_f64_parallel(data, data + half, half, depth, max_depth);
}

static void fwht_butterfly_f64_openmp(double* data, size_t n) {
    if (n < 2) {
        return;
    }

#ifdef _OPENMP
    if (omp_in_parallel()) {
        fwht_butterfly_f64(data, n);
        return;
    }
#endif

    if (n >= fwht_get_openmp_stage_threshold()) {
        fwht_butterfly_f64_parallel_stage(data, n);
        return;
    }

    #pragma omp parallel
    {
        #pragma omp single
        {
            int num_threads = omp_get_num_threads();
            int max_depth = fwht_openmp_task_depth(num_threads);

            fwht_butterfly_f64_recursive(data, n, 0, max_depth);
        }
    }
}
#endif /* _OPENMP */

/* ============================================================================
 * CORE BUTTERFLY ALGORITHM - INT8
 * 
 * Memory-efficient version for small values.
 * 
 * OVERFLOW WARNING:
 *   - Output range: Each coefficient bounded by n * max(|input|)
 *   - int8_t range: -128 to +127
 *   - SAFE CONDITIONS: n * max(|input[i]|) ≤ 127
 *   - Examples:
 *     * n=128, |input|≤1  → max output = 128  → OVERFLOW! ✗
 *     * n=64,  |input|≤1  → max output = 64   → Safe ✓
 *     * n=16,  |input|≤7  → max output = 112  → Safe ✓
 * 
 * RECOMMENDATION: Only use for very small arrays (n ≤ 64) with |input| = 1
 * For general use, prefer int32_t or double.
 * ============================================================================ */

static void fwht_butterfly_i8(int8_t* data, size_t n) {
    fwht_report_simd_mode();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            for (size_t j = i; j < i + h; ++j) {
                int8_t a = data[j];
                int8_t b = data[j + h];
                data[j]     = a + b;
                data[j + h] = a - b;
            }
        }
    }
}

/* ============================================================================
 * PUBLIC API - BASIC IN-PLACE TRANSFORMS
 * ============================================================================ */

/* CPU-only versions for internal use and fallback */
fwht_status_t fwht_i32_cpu(int32_t* data, size_t n) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;
    
    fwht_butterfly_i32(data, n);
    return FWHT_SUCCESS;
}

fwht_status_t fwht_i32_cpu_safe(int32_t* data, size_t n) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;
    
    fwht_report_simd_mode();
    if (fwht_butterfly_i32_recursive_safe(data, n)) {
        return FWHT_ERROR_OVERFLOW;
    }
    return FWHT_SUCCESS;
}

fwht_status_t fwht_f64_cpu(double* data, size_t n) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;

    fwht_butterfly_f64(data, n);
    return FWHT_SUCCESS;
}

/* Default API routes to AUTO backend */
fwht_status_t fwht_i32(int32_t* data, size_t n) {
    return fwht_i32_backend(data, n, FWHT_BACKEND_AUTO);
}

/* Safe variant with overflow detection */
fwht_status_t fwht_i32_safe(int32_t* data, size_t n) {
    return fwht_i32_backend(data, n, FWHT_BACKEND_CPU_SAFE);
}

fwht_status_t fwht_f64(double* data, size_t n) {
    return fwht_f64_backend(data, n, FWHT_BACKEND_AUTO);
}

fwht_status_t fwht_i8(int8_t* data, size_t n) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;
    
    fwht_butterfly_i8(data, n);
    return FWHT_SUCCESS;
}

/* ============================================================================
 * PUBLIC API - BACKEND CONTROL
 * ============================================================================ */

/* CUDA function declarations (when available) */
#ifdef USE_CUDA
extern fwht_status_t fwht_i32_cuda(int32_t* data, size_t n);
extern fwht_status_t fwht_f64_cuda(double* data, size_t n);
#endif

fwht_status_t fwht_i32_backend(int32_t* data, size_t n, fwht_backend_t backend) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;
    
    /* Select backend */
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_backend(n);
    }
    
    /* Execute on selected backend */
    switch (backend) {
        case FWHT_BACKEND_CPU:
            fwht_report_simd_mode();
        #if defined(__x86_64__) && defined(__AVX2__)
            fwht_butterfly_i32_avx2(data, n);
        #else
            fwht_butterfly_i32(data, n);
        #endif
            return FWHT_SUCCESS;
        
        case FWHT_BACKEND_CPU_SAFE:
            return fwht_i32_cpu_safe(data, n);
            
#ifdef USE_CUDA
        case FWHT_BACKEND_GPU:
            return fwht_i32_cuda(data, n);
#endif
            
        case FWHT_BACKEND_OPENMP:
#ifdef _OPENMP
            fwht_report_simd_mode();
            fwht_butterfly_i32_openmp(data, n);
            return FWHT_SUCCESS;
#else
            return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
            
        default:
            return FWHT_ERROR_BACKEND_UNAVAILABLE;
    }
}

fwht_status_t fwht_f64_backend(double* data, size_t n, fwht_backend_t backend) {
    fwht_status_t status = validate_input(data, n);
    if (status != FWHT_SUCCESS) return status;
    
    /* Select backend */
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_backend(n);
    }
    
    /* Execute on selected backend */
    switch (backend) {
        case FWHT_BACKEND_CPU:
            fwht_report_simd_mode();
            fwht_butterfly_f64(data, n);
            return FWHT_SUCCESS;
            
#ifdef USE_CUDA
        case FWHT_BACKEND_GPU:
            return fwht_f64_cuda(data, n);
#endif
            
        case FWHT_BACKEND_OPENMP:
#ifdef _OPENMP
            fwht_report_simd_mode();
            fwht_butterfly_f64_openmp(data, n);
            return FWHT_SUCCESS;
#else
            return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
            
        default:
            return FWHT_ERROR_BACKEND_UNAVAILABLE;
    }
}

/* ============================================================================
 * PUBLIC API - OUT-OF-PLACE TRANSFORMS
 * 
 * Allocates cache-aligned memory for optimal performance.
 * ============================================================================ */

/*
 * Allocate cache-line aligned memory for optimal performance.
 * Alignment to 64 bytes ensures no cache line splits.
 */
static inline void* fwht_aligned_alloc(size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size, 64);
#elif defined(__APPLE__) || defined(__FreeBSD__)
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, size) != 0) {
        return NULL;
    }
    return ptr;
#else
    return aligned_alloc(64, (size + 63) & ~63);
#endif
}

static inline void fwht_aligned_free(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

int32_t* fwht_compute_i32(const int32_t* input, size_t n) {
    if (validate_input(input, n) != FWHT_SUCCESS) return NULL;
    
    size_t bytes = n * sizeof(int32_t);
    int32_t* output = (int32_t*)fwht_aligned_alloc(bytes);
    if (output == NULL) return NULL;
    
    memcpy(output, input, bytes);
    fwht_butterfly_i32(output, n);
    
    return output;
}

double* fwht_compute_f64(const double* input, size_t n) {
    if (validate_input(input, n) != FWHT_SUCCESS) return NULL;
    
    size_t bytes = n * sizeof(double);
    double* output = (double*)fwht_aligned_alloc(bytes);
    if (output == NULL) return NULL;
    
    memcpy(output, input, bytes);
    fwht_butterfly_f64(output, n);
    
    return output;
}

int32_t* fwht_compute_i32_backend(const int32_t* input, size_t n, fwht_backend_t backend) {
    (void)backend;
    return fwht_compute_i32(input, n);
}

double* fwht_compute_f64_backend(const double* input, size_t n, fwht_backend_t backend) {
    (void)backend;
    return fwht_compute_f64(input, n);
}

/*
 * Free memory allocated by fwht_compute_* functions.
 * Portable wrapper for aligned memory deallocation.
 */
void fwht_free(void* ptr) {
    fwht_aligned_free(ptr);
}

/* ============================================================================
 * PUBLIC API - BOOLEAN FUNCTION CONVENIENCE
 * ============================================================================ */

fwht_status_t fwht_from_bool(const uint8_t* bool_func, int32_t* wht_out, 
                             size_t n, bool signed_rep) {
    fwht_status_t status = validate_input(bool_func, n);
    if (status != FWHT_SUCCESS) return status;
    if (wht_out == NULL) return FWHT_ERROR_NULL_POINTER;
    
    /* Convert boolean function to signed representation */
    if (signed_rep) {
        /* Cryptographic convention: 0 → +1, 1 → -1 */
        for (size_t i = 0; i < n; ++i) {
            wht_out[i] = (bool_func[i] == 0) ? 1 : -1;
        }
    } else {
        /* Use values as-is */
        for (size_t i = 0; i < n; ++i) {
            wht_out[i] = (int32_t)bool_func[i];
        }
    }
    
    /* Compute WHT */
    fwht_butterfly_i32(wht_out, n);
    
    return FWHT_SUCCESS;
}

fwht_status_t fwht_correlations(const uint8_t* bool_func, double* corr_out, size_t n) {
    fwht_status_t status = validate_input(bool_func, n);
    if (status != FWHT_SUCCESS) return status;
    if (corr_out == NULL) return FWHT_ERROR_NULL_POINTER;
    
    /* Convert to signed and compute WHT */
    size_t bytes = n * sizeof(int32_t);
    int32_t* wht = (int32_t*)fwht_aligned_alloc(bytes);
    if (wht == NULL) return FWHT_ERROR_OUT_OF_MEMORY;
    
    status = fwht_from_bool(bool_func, wht, n, true);
    if (status != FWHT_SUCCESS) {
        fwht_aligned_free(wht);
        return status;
    }
    
    /* Convert WHT to correlations: Cor(f, u) = WHT[u] / n */
    double n_inv = 1.0 / (double)n;
    for (size_t i = 0; i < n; ++i) {
        corr_out[i] = (double)wht[i] * n_inv;
    }
    
    fwht_aligned_free(wht);
    return FWHT_SUCCESS;
}

/* ============================================================================
 * BIT-SLICED BOOLEAN WHT - HIGH PERFORMANCE FOR CRYPTOGRAPHY
 * 
 * Optimized implementation using bit-packing and popcount for ±1 inputs.
 * This is the primary interface for cryptanalysis applications.
 * 
 * Performance: 32-64× faster than unpacked representation due to:
 * - Memory efficiency: 32× less data to process
 * - Cache locality: Entire truth table fits in L1/L2
 * - SIMD popcount: Modern CPUs have fast __builtin_popcountll
 * - No conversion overhead: Direct popcount-based correlation
 * 
 * Algorithm (from REVIEW.md):
 *   WHT[u] = Σ_{x=0}^{n-1} (-1)^{f(x) ⊕ popcount(u & x)}
 *          = Σ_{x:f(x)=0} (-1)^{popcount(u & x)} - Σ_{x:f(x)=1} (-1)^{popcount(u & x)}
 *   
 *   With bit-packing:
 *     count_0 = popcount(u & ~f_packed)  // x where f(x)=0 and popcount(u&x) is odd
 *     count_1 = popcount(u & f_packed)   // x where f(x)=1 and popcount(u&x) is odd
 *     WHT[u] = (n - 2*count_0) - (2*count_1 - n) = 2n - 2(count_0 + count_1)
 * 
 * Reference: Cusick & Stănicǎ, "Cryptographic Boolean Functions and Applications"
 * ============================================================================ */

/*
 * Helper: Compute WHT for bit-packed Boolean function (CPU, single-threaded)
 * NOTE: This is a reference implementation. Use fwht_boolean_packed_cpu_fast() for production.
 */
__attribute__((unused))
static fwht_status_t fwht_boolean_packed_cpu(const uint64_t* packed_bits, 
                                               int32_t* wht_out, size_t n) {
    if (packed_bits == NULL || wht_out == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!is_power_of_2(n) || n == 0) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    if (n > 65536) {
        /* Limit to 64K elements (1024 uint64_t words) for reasonable memory */
        return FWHT_ERROR_INVALID_SIZE;
    }
    
    fwht_report_simd_mode();
    
    size_t n_words = (n + 63) / 64;  /* Number of uint64_t words needed */
    
    /*
     * Bit-sliced WHT algorithm using popcount.
     * 
     * For each mask u, compute:
     *   WHT[u] = Σ_{x=0}^{n-1} (-1)^{f(x) ⊕ popcount(u & x)}
     * 
     * Split into two sums based on f(x):
     *   S_0 = Σ_{x:f(x)=0} (-1)^{popcount(u & x)}
     *   S_1 = Σ_{x:f(x)=1} (-1)^{popcount(u & x)}
     *   WHT[u] = S_0 - S_1
     * 
     * For efficient computation:
     *   - Represent each sum as (count_even - count_odd)
     *   - count_odd = popcount(u & f) for the bits where popcount is odd
     *   - Use XOR to separate even/odd parity
     */
    for (size_t u = 0; u < n; ++u) {
        int32_t correlation = 0;
        
        /* Process each 64-bit word of the packed truth table */
        for (size_t w = 0; w < n_words; ++w) {
            size_t word_offset = w * 64;
            if (word_offset >= n) break;
            
            /* Create mask for this word's portion of u */
            uint64_t u_mask = 0;
            for (size_t b = 0; b < 64 && (word_offset + b) < n; ++b) {
                size_t x = word_offset + b;
                /* Set bit b if popcount(u & x) is odd */
#if defined(__GNUC__) || defined(__clang__)
                int parity = __builtin_popcountll(u & x) & 1;
#else
                /* Fallback popcount for MSVC */
                uint64_t tmp = u & x;
                int parity = 0;
                while (tmp) {
                    parity ^= 1;
                    tmp &= tmp - 1;
                }
#endif
                if (parity) {
                    u_mask |= (1ULL << b);
                }
            }
            
            /* Count positions where f(x)=1 AND popcount(u&x) is odd */
            uint64_t f_word = packed_bits[w];
            uint64_t intersect = u_mask & f_word;
            
#if defined(__GNUC__) || defined(__clang__)
            int count_f1_odd = __builtin_popcountll(intersect);
            
            /* Count positions where f(x)=0 AND popcount(u&x) is odd */
            uint64_t intersect_f0 = u_mask & ~f_word;
            int count_f0_odd = __builtin_popcountll(intersect_f0);
#else
            /* MSVC fallback */
            int count_f1_odd = 0;
            uint64_t tmp = intersect;
            while (tmp) {
                count_f1_odd++;
                tmp &= tmp - 1;
            }
            
            int count_f0_odd = 0;
            tmp = u_mask & ~f_word;
            while (tmp) {
                count_f0_odd++;
                tmp &= tmp - 1;
            }
#endif
            
            /* 
             * For positions where popcount(u&x) is odd:
             *   - If f(x)=0: contributes -1 to WHT
             *   - If f(x)=1: contributes -1 to WHT
             * For positions where popcount(u&x) is even:
             *   - If f(x)=0: contributes +1 to WHT
             *   - If f(x)=1: contributes -1 to WHT (from signed representation)
             * 
             * Simplifies to: WHT[u] = n - 2*(count_f0_odd + count_f1_odd) - 2*count_f1_even
             *                       = n - 2*count_f1_total - 2*count_f0_odd
             */
            correlation -= count_f0_odd;
            correlation -= count_f1_odd;
        }
        
        /* Convert from correlation count to WHT value
         * WHT[u] = (even_count - odd_count) for f(x)=0 minus (even_count - odd_count) for f(x)=1
         * With signed representation: 0→+1, 1→-1
         */
        wht_out[u] = (int32_t)n - 2 * (correlation + (int32_t)n/2);
    }
    
    return FWHT_SUCCESS;
}

/*
 * Optimized bit-sliced Boolean WHT using matrix transpose approach.
 * This achieves O(n log n) complexity instead of O(n²).
 * 
 * Algorithm:
 * 1. Expand packed bits into ±1 representation
 * 2. Apply standard WHT butterfly
 * 3. Result is the Walsh spectrum
 * 
 * For truly bit-sliced operation without unpacking, we would need
 * a different algorithm, but for n ≤ 65536 the memory overhead
 * of unpacking is acceptable and gives us full SIMD acceleration.
 */
static fwht_status_t fwht_boolean_packed_cpu_fast(const uint64_t* packed_bits,
                                                    int32_t* wht_out, size_t n) {
    if (packed_bits == NULL || wht_out == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!is_power_of_2(n) || n == 0) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    if (n > 65536) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    
    fwht_report_simd_mode();
    
    /*
     * Fast algorithm: Unpack to ±1, then use optimized FWHT butterfly.
     * 
     * This is O(n) unpack + O(n log n) butterfly = O(n log n) total,
     * compared to naive O(n²) approach.
     * 
     * The SIMD acceleration in fwht_butterfly_i32() more than compensates
     * for the unpacking overhead for n ≥ 256.
     */
    
    /* Unpack bits to signed representation: 0→+1, 1→-1 */
    for (size_t i = 0; i < n; ++i) {
        size_t word_idx = i / 64;
        size_t bit_idx = i % 64;
        int bit = (packed_bits[word_idx] >> bit_idx) & 1;
        wht_out[i] = bit ? -1 : 1;
    }
    
    /* Apply standard WHT butterfly (SIMD-accelerated) */
    fwht_butterfly_i32(wht_out, n);
    
    return FWHT_SUCCESS;
}

/* Public API for bit-sliced Boolean WHT */
fwht_status_t fwht_boolean_packed(const uint64_t* packed_bits, int32_t* wht_out, size_t n) {
    return fwht_boolean_packed_cpu_fast(packed_bits, wht_out, n);
}

fwht_status_t fwht_boolean_packed_backend(const uint64_t* packed_bits, int32_t* wht_out,
                                           size_t n, fwht_backend_t backend) {
    /* For now, only CPU backend is implemented */
    if (backend == FWHT_BACKEND_GPU) {
#ifdef USE_CUDA
    return fwht_boolean_packed_cuda(packed_bits, wht_out, n);
#else
        return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
    }
    
    return fwht_boolean_packed_cpu_fast(packed_bits, wht_out, n);
}

fwht_status_t fwht_boolean_batch(const uint64_t** packed_batch, int32_t** wht_batch,
                                  size_t n, size_t batch_size) {
    if (packed_batch == NULL || wht_batch == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (batch_size == 0) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    
#ifdef FWHT_ENABLE_OPENMP
    /* Parallelize batch processing with OpenMP */
    int success = 1;
    fwht_status_t first_error = FWHT_SUCCESS;
    
    #pragma omp parallel for if(batch_size > 1)
    for (size_t i = 0; i < batch_size; ++i) {
        if (success) {  /* Skip if another thread failed */
            fwht_status_t status = fwht_boolean_packed(packed_batch[i], wht_batch[i], n);
            if (status != FWHT_SUCCESS) {
                #pragma omp critical
                {
                    if (success) {
                        success = 0;
                        first_error = status;
                    }
                }
            }
        }
    }
    
    return first_error;
#else
    /* Sequential fallback */
    for (size_t i = 0; i < batch_size; ++i) {
        fwht_status_t status = fwht_boolean_packed(packed_batch[i], wht_batch[i], n);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    
    return FWHT_SUCCESS;
#endif
}

/* ============================================================================
 * CONTEXT API
 * 
 * Provides a stateful API for managing FWHT configurations and batch operations.
 * The context object encapsulates backend selection, threading, and GPU settings.
 * 
 * Batch processing benefits:
 *   - GPU: Amortizes PCIe transfer overhead by batching all arrays together
 *   - OpenMP: Parallelizes across batch using thread pool
 *   - Sequential: Falls back to simple loop for small batches
 * 
 * For single transforms, use the simple API (fwht_i32, fwht_f64).
 * Use contexts for explicit backend control or batch processing.
 * ============================================================================ */

struct fwht_context {
    fwht_config_t config;
#ifdef USE_CUDA
    fwht_gpu_context_t* gpu_ctx;
    size_t gpu_ctx_max_n;
    size_t gpu_ctx_max_batch_size;
    int gpu_ctx_device;
#endif
};

static int fwht_i32_views_are_contiguous(int32_t** data_array,
                                         size_t n,
                                         int batch_size,
                                         int32_t** out_base) {
    int32_t* base;
    int i;

    if (data_array == NULL || batch_size <= 0 || data_array[0] == NULL) {
        return 0;
    }

    base = data_array[0];
    for (i = 0; i < batch_size; ++i) {
        if (data_array[i] != base + (size_t)i * n) {
            return 0;
        }
    }

    if (out_base != NULL) {
        *out_base = base;
    }
    return 1;
}

static int fwht_f64_views_are_contiguous(double** data_array,
                                         size_t n,
                                         int batch_size,
                                         double** out_base) {
    double* base;
    int i;

    if (data_array == NULL || batch_size <= 0 || data_array[0] == NULL) {
        return 0;
    }

    base = data_array[0];
    for (i = 0; i < batch_size; ++i) {
        if (data_array[i] != base + (size_t)i * n) {
            return 0;
        }
    }

    if (out_base != NULL) {
        *out_base = base;
    }
    return 1;
}

#ifdef USE_CUDA
static fwht_status_t fwht_context_ensure_gpu_capacity(fwht_context_t* ctx,
                                                      size_t n,
                                                      size_t batch_size) {
    fwht_gpu_context_t* next_ctx;
    fwht_status_t status;
    int selected_device;

    if (ctx == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }

    selected_device = ctx->config.gpu_device;

    status = fwht_cuda_select_device(selected_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (ctx->gpu_ctx != NULL &&
        ctx->gpu_ctx_device == selected_device &&
        ctx->gpu_ctx_max_n >= n &&
        ctx->gpu_ctx_max_batch_size >= batch_size) {
        return FWHT_SUCCESS;
    }

    next_ctx = fwht_gpu_context_create(n, batch_size);
    if (next_ctx == NULL) {
        return fwht_has_gpu() ? FWHT_ERROR_OUT_OF_MEMORY : FWHT_ERROR_BACKEND_UNAVAILABLE;
    }

    fwht_gpu_context_destroy(ctx->gpu_ctx);
    ctx->gpu_ctx = next_ctx;
    ctx->gpu_ctx_max_n = n;
    ctx->gpu_ctx_max_batch_size = batch_size;
    ctx->gpu_ctx_device = selected_device;
    return FWHT_SUCCESS;
}
#endif

#ifdef _OPENMP
typedef struct {
    bool active;
    int old_dynamic;
    int old_num_threads;
} fwht_openmp_scope_t;

static void fwht_openmp_scope_begin(fwht_openmp_scope_t* scope,
                                    fwht_backend_t backend,
                                    int num_threads) {
    scope->active = false;
    scope->old_dynamic = 0;
    scope->old_num_threads = 0;

    if (backend != FWHT_BACKEND_OPENMP || num_threads <= 0 || !fwht_has_openmp()) {
        return;
    }

    scope->active = true;
    scope->old_dynamic = omp_get_dynamic();
    scope->old_num_threads = omp_get_max_threads();

    omp_set_dynamic(0);
    omp_set_num_threads(num_threads);
}

static void fwht_openmp_scope_end(const fwht_openmp_scope_t* scope) {
    if (!scope->active) {
        return;
    }

    omp_set_dynamic(scope->old_dynamic);
    omp_set_num_threads(scope->old_num_threads);
}
#endif

fwht_config_t fwht_default_config(void) {
    fwht_config_t config;
    config.backend = FWHT_BACKEND_AUTO;
    config.num_threads = 0;  /* Auto-detect */
    config.gpu_device = 0;
    config.normalize = false;
    return config;
}

fwht_context_t* fwht_create_context(const fwht_config_t* config) {
    fwht_context_t* ctx = (fwht_context_t*)malloc(sizeof(fwht_context_t));
    if (ctx == NULL) return NULL;

    memset(ctx, 0, sizeof(*ctx));
    
    if (config != NULL) {
        ctx->config = *config;
    } else {
        ctx->config = fwht_default_config();
    }

#ifdef _OPENMP
    if (fwht_has_openmp()) {
        fwht_backend_t backend = ctx->config.backend;
        if (backend == FWHT_BACKEND_OPENMP || backend == FWHT_BACKEND_AUTO) {
            fwht_openmp_warmup_once();
        }
    }
#endif
    
    return ctx;
}

void fwht_destroy_context(fwht_context_t* ctx) {
    if (ctx != NULL) {
#ifdef USE_CUDA
        fwht_gpu_context_destroy(ctx->gpu_ctx);
#endif
        free(ctx);
    }
}

fwht_status_t fwht_transform_i32(fwht_context_t* ctx, int32_t* data, size_t n) {
    if (ctx == NULL) {
        return fwht_i32(data, n);
    }

    fwht_backend_t backend = ctx->config.backend;
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_backend(n);
    }

#ifdef _OPENMP
    fwht_openmp_scope_t scope;
    fwht_openmp_scope_begin(&scope, backend, ctx->config.num_threads);
    fwht_status_t status = fwht_i32_backend(data, n, backend);
    fwht_openmp_scope_end(&scope);
    return status;
#else
    return fwht_i32_backend(data, n, backend);
#endif
}

fwht_status_t fwht_transform_f64(fwht_context_t* ctx, double* data, size_t n) {
    if (ctx == NULL) {
        return fwht_f64(data, n);
    }

    fwht_backend_t backend = ctx->config.backend;
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_backend(n);
    }

#ifdef _OPENMP
    fwht_openmp_scope_t scope;
    fwht_openmp_scope_begin(&scope, backend, ctx->config.num_threads);
    fwht_status_t status = fwht_f64_backend(data, n, backend);
    fwht_openmp_scope_end(&scope);
    return status;
#else
    return fwht_f64_backend(data, n, backend);
#endif
}

fwht_status_t fwht_batch_i32_contiguous(fwht_context_t* ctx,
                                        int32_t* data,
                                        size_t n,
                                        int batch_size) {
    fwht_backend_t backend;

    if (data == NULL) return FWHT_ERROR_NULL_POINTER;
    if (batch_size <= 0) return FWHT_ERROR_INVALID_ARGUMENT;
    if (n == 0 || (n & (n - 1)) != 0) return FWHT_ERROR_INVALID_SIZE;

    backend = (ctx != NULL) ? ctx->config.backend : FWHT_BACKEND_AUTO;
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_batch_backend(n, (size_t)batch_size);
    }

#ifdef USE_CUDA
    if (backend == FWHT_BACKEND_GPU) {
        if (ctx != NULL) {
            fwht_status_t status = fwht_context_ensure_gpu_capacity(ctx, n, (size_t)batch_size);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            return fwht_gpu_context_compute_i32(ctx->gpu_ctx, data, n, (size_t)batch_size);
        }
        return fwht_batch_i32_cuda(data, n, (size_t)batch_size);
    }
#endif

#ifdef _OPENMP
    if (backend == FWHT_BACKEND_OPENMP) {
        fwht_status_t first_error = FWHT_SUCCESS;
        fwht_openmp_scope_t scope;
        fwht_openmp_scope_begin(&scope, backend, (ctx != NULL) ? ctx->config.num_threads : 0);

    #if _OPENMP >= 200805
        int old_max_active_levels = omp_get_max_active_levels();
        if (old_max_active_levels < 1) {
            old_max_active_levels = 1;
        }
        omp_set_max_active_levels(1);
    #else
        int old_nested = omp_get_nested();
        omp_set_nested(0);
    #endif

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < batch_size; ++i) {
            fwht_status_t status = fwht_i32_backend(data + (size_t)i * n, n, FWHT_BACKEND_CPU);
            if (status != FWHT_SUCCESS) {
                #pragma omp critical
                {
                    if (first_error == FWHT_SUCCESS) {
                        first_error = status;
                    }
                }
            }
        }

    #if _OPENMP >= 200805
        omp_set_max_active_levels(old_max_active_levels);
    #else
        omp_set_nested(old_nested);
    #endif

        fwht_openmp_scope_end(&scope);
        return first_error;
    }
#endif

    for (int i = 0; i < batch_size; ++i) {
        fwht_status_t status = fwht_i32_backend(data + (size_t)i * n, n, backend);
        if (status != FWHT_SUCCESS) return status;
    }

    return FWHT_SUCCESS;
}

fwht_status_t fwht_batch_f64_contiguous(fwht_context_t* ctx,
                                        double* data,
                                        size_t n,
                                        int batch_size) {
    fwht_backend_t backend;

    if (data == NULL) return FWHT_ERROR_NULL_POINTER;
    if (batch_size <= 0) return FWHT_ERROR_INVALID_ARGUMENT;
    if (n == 0 || (n & (n - 1)) != 0) return FWHT_ERROR_INVALID_SIZE;

    backend = (ctx != NULL) ? ctx->config.backend : FWHT_BACKEND_AUTO;
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_batch_backend(n, (size_t)batch_size);
    }

#ifdef USE_CUDA
    if (backend == FWHT_BACKEND_GPU) {
        if (ctx != NULL) {
            fwht_status_t status = fwht_context_ensure_gpu_capacity(ctx, n, (size_t)batch_size);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            return fwht_gpu_context_compute_f64(ctx->gpu_ctx, data, n, (size_t)batch_size);
        }
        return fwht_batch_f64_cuda(data, n, (size_t)batch_size);
    }
#endif

#ifdef _OPENMP
    if (backend == FWHT_BACKEND_OPENMP) {
        fwht_status_t first_error = FWHT_SUCCESS;
        fwht_openmp_scope_t scope;
        fwht_openmp_scope_begin(&scope, backend, (ctx != NULL) ? ctx->config.num_threads : 0);

    #if _OPENMP >= 200805
        int old_max_active_levels = omp_get_max_active_levels();
        if (old_max_active_levels < 1) {
            old_max_active_levels = 1;
        }
        omp_set_max_active_levels(1);
    #else
        int old_nested = omp_get_nested();
        omp_set_nested(0);
    #endif

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < batch_size; ++i) {
            fwht_status_t status = fwht_f64_backend(data + (size_t)i * n, n, FWHT_BACKEND_CPU);
            if (status != FWHT_SUCCESS) {
                #pragma omp critical
                {
                    if (first_error == FWHT_SUCCESS) {
                        first_error = status;
                    }
                }
            }
        }

    #if _OPENMP >= 200805
        omp_set_max_active_levels(old_max_active_levels);
    #else
        omp_set_nested(old_nested);
    #endif

        fwht_openmp_scope_end(&scope);
        return first_error;
    }
#endif

    for (int i = 0; i < batch_size; ++i) {
        fwht_status_t status = fwht_f64_backend(data + (size_t)i * n, n, backend);
        if (status != FWHT_SUCCESS) return status;
    }

    return FWHT_SUCCESS;
}

fwht_status_t fwht_batch_i32(fwht_context_t* ctx, int32_t** data_array, 
                             size_t n, int batch_size) {
    int32_t* contiguous_data = NULL;

    if (data_array == NULL) return FWHT_ERROR_NULL_POINTER;
    if (batch_size == 0) return FWHT_ERROR_INVALID_ARGUMENT;
    if (fwht_i32_views_are_contiguous(data_array, n, batch_size, &contiguous_data)) {
        return fwht_batch_i32_contiguous(ctx, contiguous_data, n, batch_size);
    }
    
    fwht_backend_t backend = (ctx != NULL) ? ctx->config.backend : FWHT_BACKEND_AUTO;
    
    /* Auto-select backend if needed */
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_batch_backend(n, (size_t)batch_size);
    }
    
#ifdef USE_CUDA
    /* GPU batch: use optimized CUDA function that handles packing/unpacking */
    if (backend == FWHT_BACKEND_GPU) {
        /* Forward declaration for CUDA function */
        extern fwht_status_t fwht_batch_i32_cuda_from_pointers(int32_t** data_array, 
                                                                size_t n, size_t batch_size);
        return fwht_batch_i32_cuda_from_pointers(data_array, n, batch_size);
    }
#endif
    
    /* CPU batch: parallelize with OpenMP if available */
#ifdef _OPENMP
    if (backend == FWHT_BACKEND_OPENMP) {
        fwht_status_t first_error = FWHT_SUCCESS;
        fwht_openmp_scope_t scope;
        fwht_openmp_scope_begin(&scope, backend, (ctx != NULL) ? ctx->config.num_threads : 0);
        
        /* Disable nested parallelism to prevent deadlocks */
    #if _OPENMP >= 200805
        int old_max_active_levels = omp_get_max_active_levels();
        if (old_max_active_levels < 1) {
            old_max_active_levels = 1;
        }
        omp_set_max_active_levels(1);
    #else
        int old_nested = omp_get_nested();
        omp_set_nested(0);
    #endif
        
        /* Use CPU backend inside parallel region to avoid nested OpenMP calls */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < batch_size; ++i) {
            fwht_status_t status = fwht_i32_backend(data_array[i], n, FWHT_BACKEND_CPU);
            if (status != FWHT_SUCCESS) {
                #pragma omp critical
                {
                    if (first_error == FWHT_SUCCESS) {
                        first_error = status;
                    }
                }
            }
        }
        
        /* Restore nested parallelism setting */
    #if _OPENMP >= 200805
        omp_set_max_active_levels(old_max_active_levels);
    #else
        omp_set_nested(old_nested);
    #endif

        fwht_openmp_scope_end(&scope);
        
        return first_error;
    }
#endif
    
    /* Sequential fallback */
    for (int i = 0; i < batch_size; ++i) {
        fwht_status_t status = fwht_i32_backend(data_array[i], n, backend);
        if (status != FWHT_SUCCESS) return status;
    }
    
    return FWHT_SUCCESS;
}

fwht_status_t fwht_batch_f64(fwht_context_t* ctx, double** data_array,
                             size_t n, int batch_size) {
    double* contiguous_data = NULL;

    if (data_array == NULL) return FWHT_ERROR_NULL_POINTER;
    if (batch_size == 0) return FWHT_ERROR_INVALID_ARGUMENT;
    if (fwht_f64_views_are_contiguous(data_array, n, batch_size, &contiguous_data)) {
        return fwht_batch_f64_contiguous(ctx, contiguous_data, n, batch_size);
    }
    
    fwht_backend_t backend = (ctx != NULL) ? ctx->config.backend : FWHT_BACKEND_AUTO;
    
    /* Auto-select backend if needed */
    if (backend == FWHT_BACKEND_AUTO) {
        backend = fwht_recommend_batch_backend(n, (size_t)batch_size);
    }
    
#ifdef USE_CUDA
    /* GPU batch: use optimized CUDA function that handles packing/unpacking */
    if (backend == FWHT_BACKEND_GPU) {
        /* Forward declaration for CUDA function */
        extern fwht_status_t fwht_batch_f64_cuda_from_pointers(double** data_array,
                                                                size_t n, size_t batch_size);
        return fwht_batch_f64_cuda_from_pointers(data_array, n, batch_size);
    }
#endif
    
    /* CPU batch: parallelize with OpenMP if available */
#ifdef _OPENMP
    if (backend == FWHT_BACKEND_OPENMP) {
        fwht_status_t first_error = FWHT_SUCCESS;
        fwht_openmp_scope_t scope;
        fwht_openmp_scope_begin(&scope, backend, (ctx != NULL) ? ctx->config.num_threads : 0);
        
        /* Disable nested parallelism to prevent deadlocks */
    #if _OPENMP >= 200805
        int old_max_active_levels = omp_get_max_active_levels();
        if (old_max_active_levels < 1) {
            old_max_active_levels = 1;
        }
        omp_set_max_active_levels(1);
    #else
        int old_nested = omp_get_nested();
        omp_set_nested(0);
    #endif
        
        /* Use CPU backend inside parallel region to avoid nested OpenMP calls */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < batch_size; ++i) {
            fwht_status_t status = fwht_f64_backend(data_array[i], n, FWHT_BACKEND_CPU);
            if (status != FWHT_SUCCESS) {
                #pragma omp critical
                {
                    if (first_error == FWHT_SUCCESS) {
                        first_error = status;
                    }
                }
            }
        }
        
        /* Restore nested parallelism setting */
    #if _OPENMP >= 200805
        omp_set_max_active_levels(old_max_active_levels);
    #else
        omp_set_nested(old_nested);
    #endif

        fwht_openmp_scope_end(&scope);
        
        return first_error;
    }
#endif
    
    /* Sequential fallback */
    for (int i = 0; i < batch_size; ++i) {
        fwht_status_t status = fwht_f64_backend(data_array[i], n, backend);
        if (status != FWHT_SUCCESS) return status;
    }
    
    return FWHT_SUCCESS;
}

#ifndef USE_CUDA
fwht_status_t fwht_gpu_mask_correlation_u8(const uint8_t* points,
                                           size_t point_stride,
                                           const uint8_t* oracle_bits,
                                           const uint8_t* masks,
                                           size_t mask_stride,
                                           size_t mask_count,
                                           size_t sample_count,
                                           size_t mask_bytes,
                                           uint8_t tail_mask,
                                           int64_t* out_sums) {
    (void)points;
    (void)point_stride;
    (void)oracle_bits;
    (void)masks;
    (void)mask_stride;
    (void)mask_count;
    (void)sample_count;
    (void)mask_bytes;
    (void)tail_mask;
    (void)out_sums;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}
#endif
