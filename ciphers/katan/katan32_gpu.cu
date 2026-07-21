/* KATAN32 exact codebook CUDA helpers. */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "katan32_exact.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Katan32GpuRawCandidate {
    int64_t value;
    uint32_t mask;
    int valid;
};

struct Katan32GpuRmsCandidate {
    double sum_squared;
    uint32_t mask;
    int valid;
};

struct katan32_exact_gpu_context {
    size_t spectrum_length;
    size_t max_chunk_size;
    size_t max_top_k;
    int gpu_device;
    unsigned int max_grid_x;
    unsigned int top_stage_blocks;

    cudaStream_t stream;
    uint8_t* d_round_key_bits;
    uint32_t* d_codebook;
    int64_t* d_spectra;
    double* d_rms_accum;
    uint32_t* d_excluded_masks;
    Katan32GpuRawCandidate* d_raw_top_stage;
    Katan32GpuRawCandidate* d_raw_top_result;
    Katan32GpuRmsCandidate* d_rms_top_stage;
    Katan32GpuRmsCandidate* d_rms_top_result;

    uint8_t cached_round_key_bits[KATAN32_EXACT_ROUND_KEY_BITS];
    unsigned int cached_start_round;
    unsigned int cached_rounds;
    bool codebook_ready;
    bool codebook_inverse;
};

namespace {

constexpr unsigned int kKatan32CodebookThreads = 256u;
constexpr unsigned int kKatan32FwhtThreads = 256u;
constexpr unsigned int kKatan32LocalFwhtBits = 8u;
constexpr unsigned int kKatan32TopKMax = 64u;
constexpr unsigned int kKatan32TopStageBlockCap = 65535u;
constexpr uint64_t kKatan32DomainSize = UINT64_C(1) << KATAN32_EXACT_BLOCK_BITS;
constexpr double kKatan32Normalization = 1.0 / 4294967296.0;

__device__ __constant__ uint8_t kKatan32Ir[KATAN32_EXACT_MAX_ROUNDS] = {
    1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0,
    0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1,
    0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1,
    1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1,
    1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0,
    0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0,
    0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 1, 0,
};

static fwht_status_t katan32_gpu_error(cudaError_t error, const char* file, int line) {
    fprintf(stderr, "KATAN32 GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
    return FWHT_ERROR_CUDA;
}

__device__ __forceinline__ uint32_t katan32_gpu_bit(uint32_t value, unsigned int bit_index) {
    return (value >> bit_index) & 1u;
}

__device__ __forceinline__ uint32_t katan32_gpu_encrypt_device(const uint8_t* round_key_bits,
                                                                 unsigned int start_round,
                                                                 unsigned int rounds,
                                                                 uint32_t plaintext) {
    uint32_t l1 = plaintext >> 19u;
    uint32_t l2 = plaintext & UINT32_C(0x7ffff);

    for (unsigned int round_offset = 0u; round_offset < rounds; ++round_offset) {
        const unsigned int round_index = start_round + round_offset;
        const uint32_t fa = katan32_gpu_bit(l1, 12u) ^
                            katan32_gpu_bit(l1, 7u) ^
                            (katan32_gpu_bit(l1, 8u) & katan32_gpu_bit(l1, 5u)) ^
                            (katan32_gpu_bit(l1, 3u) & kKatan32Ir[round_index]) ^
                            round_key_bits[2u * round_index];
        const uint32_t fb = katan32_gpu_bit(l2, 18u) ^
                            katan32_gpu_bit(l2, 7u) ^
                            (katan32_gpu_bit(l2, 12u) & katan32_gpu_bit(l2, 10u)) ^
                            (katan32_gpu_bit(l2, 8u) & katan32_gpu_bit(l2, 3u)) ^
                            round_key_bits[2u * round_index + 1u];

        l1 = ((l1 << 1u) & UINT32_C(0x1fff)) | fb;
        l2 = ((l2 << 1u) & UINT32_C(0x7ffff)) | fa;
    }

    return (l1 << 19u) | l2;
}

__device__ __forceinline__ uint32_t katan32_gpu_decrypt_device(const uint8_t* round_key_bits,
                                                                 unsigned int start_round,
                                                                 unsigned int rounds,
                                                                 uint32_t ciphertext) {
    uint32_t l1 = ciphertext >> 19u;
    uint32_t l2 = ciphertext & UINT32_C(0x7ffff);

    for (unsigned int round_offset = rounds; round_offset > 0u; --round_offset) {
        const unsigned int round_index = start_round + round_offset - 1u;
        const uint32_t next_l1 = l1 & UINT32_C(0x1fff);
        const uint32_t next_l2 = l2 & UINT32_C(0x7ffff);
        const uint32_t previous_l1 = next_l1 >> 1u;
        const uint32_t previous_l2 = next_l2 >> 1u;
        const uint32_t previous_l1_high = (next_l2 & 1u) ^
                                          katan32_gpu_bit(previous_l1, 7u) ^
                                          (katan32_gpu_bit(previous_l1, 8u) & katan32_gpu_bit(previous_l1, 5u)) ^
                                          (katan32_gpu_bit(previous_l1, 3u) & kKatan32Ir[round_index]) ^
                                          round_key_bits[2u * round_index];
        const uint32_t previous_l2_high = (next_l1 & 1u) ^
                                          katan32_gpu_bit(previous_l2, 7u) ^
                                          (katan32_gpu_bit(previous_l2, 12u) & katan32_gpu_bit(previous_l2, 10u)) ^
                                          (katan32_gpu_bit(previous_l2, 8u) & katan32_gpu_bit(previous_l2, 3u)) ^
                                          round_key_bits[2u * round_index + 1u];

        l1 = previous_l1 | (previous_l1_high << 12u);
        l2 = previous_l2 | (previous_l2_high << 18u);
    }

    return (l1 << 19u) | l2;
}

template <bool Inverse>
__global__ void katan32_gpu_codebook_kernel(const uint8_t* round_key_bits,
                                             unsigned int start_round,
                                             unsigned int rounds,
                                             uint32_t* codebook,
                                             uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        codebook[static_cast<size_t>(index)] = Inverse
            ? katan32_gpu_decrypt_device(round_key_bits, start_round, rounds, point)
            : katan32_gpu_encrypt_device(round_key_bits, start_round, rounds, point);
        index += stride;
    }
}

static fwht_status_t katan32_gpu_build_codebook(const katan32_exact_key_t* schedule,
                                                 uint32_t* codebook,
                                                 size_t codebook_length,
                                                 int gpu_device,
                                                 bool inverse) {
    fwht_status_t status;
    uint8_t* d_round_key_bits = NULL;
    uint32_t* d_codebook = NULL;
    cudaDeviceProp properties;
    uint64_t needed_blocks;
    unsigned int grid_size;
    cudaError_t error;

    if (schedule == NULL || codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!katan32_exact_round_window_supported(schedule->start_round, schedule->rounds) ||
        codebook_length != static_cast<size_t>(kKatan32DomainSize)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }

    needed_blocks = (kKatan32DomainSize + kKatan32CodebookThreads - 1u) / kKatan32CodebookThreads;
    grid_size = needed_blocks > static_cast<uint64_t>(properties.maxGridSize[0])
        ? static_cast<unsigned int>(properties.maxGridSize[0])
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_round_key_bits),
                       KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*d_round_key_bits));
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_codebook),
                       codebook_length * sizeof(*d_codebook));
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpy(d_round_key_bits,
                       schedule->round_key_bits,
                       KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*d_round_key_bits),
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    if (inverse) {
        katan32_gpu_codebook_kernel<true><<<grid_size, kKatan32CodebookThreads>>>(
            d_round_key_bits, schedule->start_round, schedule->rounds, d_codebook, kKatan32DomainSize);
    } else {
        katan32_gpu_codebook_kernel<false><<<grid_size, kKatan32CodebookThreads>>>(
            d_round_key_bits, schedule->start_round, schedule->rounds, d_codebook, kKatan32DomainSize);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpy(codebook,
                       d_codebook,
                       codebook_length * sizeof(*d_codebook),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    status = FWHT_SUCCESS;

cleanup:
    if (d_codebook != NULL) {
        cudaFree(d_codebook);
    }
    if (d_round_key_bits != NULL) {
        cudaFree(d_round_key_bits);
    }
    return status;
}

static unsigned int katan32_gpu_grid_size(const katan32_exact_gpu_context_t* ctx,
                                          uint64_t work_items) {
    const uint64_t needed_blocks = (work_items + kKatan32FwhtThreads - 1u) /
        kKatan32FwhtThreads;
    uint64_t block_limit = ctx->max_grid_x;

    if (block_limit > kKatan32TopStageBlockCap) {
        block_limit = kKatan32TopStageBlockCap;
    }
    if (block_limit == 0u) {
        block_limit = 1u;
    }
    if (needed_blocks < block_limit) {
        block_limit = needed_blocks;
    }
    return static_cast<unsigned int>(block_limit == 0u ? 1u : block_limit);
}

static bool katan32_gpu_schedule_matches(const katan32_exact_gpu_context_t* ctx,
                                         const katan32_exact_key_t* schedule,
                                         bool inverse) {
    return ctx->codebook_ready && ctx->codebook_inverse == inverse &&
           ctx->cached_start_round == schedule->start_round &&
           ctx->cached_rounds == schedule->rounds &&
           memcmp(ctx->cached_round_key_bits,
                  schedule->round_key_bits,
                  KATAN32_EXACT_ROUND_KEY_BITS) == 0;
}

static fwht_status_t katan32_gpu_ensure_codebook(katan32_exact_gpu_context_t* ctx,
                                                  const katan32_exact_key_t* schedule,
                                                  bool inverse) {
    const unsigned int grid_size = katan32_gpu_grid_size(ctx, kKatan32DomainSize);
    cudaError_t error;

    if (katan32_gpu_schedule_matches(ctx, schedule, inverse)) {
        return FWHT_SUCCESS;
    }

    error = cudaMemcpyAsync(ctx->d_round_key_bits,
                            schedule->round_key_bits,
                            KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*ctx->d_round_key_bits),
                            cudaMemcpyHostToDevice,
                            ctx->stream);
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    if (inverse) {
        katan32_gpu_codebook_kernel<true><<<grid_size, kKatan32CodebookThreads, 0u, ctx->stream>>>(
            ctx->d_round_key_bits,
            schedule->start_round,
            schedule->rounds,
            ctx->d_codebook,
            kKatan32DomainSize);
    } else {
        katan32_gpu_codebook_kernel<false><<<grid_size, kKatan32CodebookThreads, 0u, ctx->stream>>>(
            ctx->d_round_key_bits,
            schedule->start_round,
            schedule->rounds,
            ctx->d_codebook,
            kKatan32DomainSize);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }

    memcpy(ctx->cached_round_key_bits, schedule->round_key_bits, KATAN32_EXACT_ROUND_KEY_BITS);
    ctx->cached_start_round = schedule->start_round;
    ctx->cached_rounds = schedule->rounds;
    ctx->codebook_ready = true;
    ctx->codebook_inverse = inverse;
    return FWHT_SUCCESS;
}

__global__ void katan32_gpu_fill_linear_kernel(const uint32_t* codebook,
                                                uint32_t fixed_mask,
                                                int64_t* spectrum,
                                                uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t mapped_value = codebook[static_cast<size_t>(index)];
        spectrum[static_cast<size_t>(index)] = (__popc(mapped_value & fixed_mask) & 1u) != 0u
            ? -INT64_C(1)
            : INT64_C(1);
        index += stride;
    }
}

__device__ __forceinline__ uint64_t katan32_gpu_expand_zero_bit(uint64_t compressed_value,
                                                                  unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

__global__ void katan32_gpu_fill_dl_histogram_kernel(const uint32_t* forward_codebook,
                                                      uint32_t input_difference,
                                                      int64_t* histogram,
                                                      uint64_t pair_count) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const unsigned int split_bit = __ffs(static_cast<int>(input_difference)) - 1;

    while (pair_index < pair_count) {
        const uint64_t value = katan32_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t output_difference = forward_codebook[static_cast<size_t>(value)] ^
            forward_codebook[static_cast<size_t>(paired)];

        atomicAdd(reinterpret_cast<unsigned long long*>(histogram + output_difference), 2ULL);
        pair_index += stride;
    }
}

__global__ void katan32_gpu_fwht_local_kernel(int64_t* values, uint64_t length) {
    __shared__ int64_t tile[1u << kKatan32LocalFwhtBits];
    const uint64_t tile_count = length >> kKatan32LocalFwhtBits;
    uint64_t tile_index = blockIdx.x;

    while (tile_index < tile_count) {
        const uint64_t base = tile_index << kKatan32LocalFwhtBits;
        const unsigned int lane = threadIdx.x;

        tile[lane] = values[static_cast<size_t>(base + lane)];
        __syncthreads();
        for (unsigned int half = 1u; half < (1u << kKatan32LocalFwhtBits); half <<= 1u) {
            if ((lane & half) == 0u) {
                const int64_t left = tile[lane];
                const int64_t right = tile[lane + half];

                tile[lane] = left + right;
                tile[lane + half] = left - right;
            }
            __syncthreads();
        }
        values[static_cast<size_t>(base + lane)] = tile[lane];
        __syncthreads();
        tile_index += gridDim.x;
    }
}

__global__ void katan32_gpu_fwht_global_stage_kernel(int64_t* values,
                                                      uint64_t length,
                                                      uint64_t half) {
    uint64_t butterfly_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t butterfly_count = length >> 1u;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (butterfly_index < butterfly_count) {
        const uint64_t group = butterfly_index / half;
        const uint64_t offset = butterfly_index - group * half;
        const uint64_t left_index = group * (half << 1u) + offset;
        const uint64_t right_index = left_index + half;
        const int64_t left = values[static_cast<size_t>(left_index)];
        const int64_t right = values[static_cast<size_t>(right_index)];

        values[static_cast<size_t>(left_index)] = left + right;
        values[static_cast<size_t>(right_index)] = left - right;
        butterfly_index += stride;
    }
}

static fwht_status_t katan32_gpu_transform_i64(katan32_exact_gpu_context_t* ctx,
                                                int64_t* spectrum) {
    cudaError_t error;
    const unsigned int local_grid = katan32_gpu_grid_size(ctx,
                                                           kKatan32DomainSize >> kKatan32LocalFwhtBits);
    const unsigned int global_grid = katan32_gpu_grid_size(ctx, kKatan32DomainSize >> 1u);

    katan32_gpu_fwht_local_kernel<<<local_grid, kKatan32FwhtThreads, 0u, ctx->stream>>>(
        spectrum, kKatan32DomainSize);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    for (unsigned int bit = kKatan32LocalFwhtBits; bit < KATAN32_EXACT_BLOCK_BITS; ++bit) {
        katan32_gpu_fwht_global_stage_kernel<<<global_grid, kKatan32FwhtThreads, 0u, ctx->stream>>>(
            spectrum, kKatan32DomainSize, UINT64_C(1) << bit);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
    }
    return FWHT_SUCCESS;
}

__global__ void katan32_gpu_accumulate_rms_kernel(double* sum_squared,
                                                   const int64_t* spectrum,
                                                   uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const double normalized = static_cast<double>(spectrum[static_cast<size_t>(index)]) *
            kKatan32Normalization;

        sum_squared[static_cast<size_t>(index)] += normalized * normalized;
        index += stride;
    }
}

__device__ __forceinline__ Katan32GpuRawCandidate katan32_gpu_invalid_raw_candidate(void) {
    Katan32GpuRawCandidate candidate;

    candidate.value = 0;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool katan32_gpu_raw_better(Katan32GpuRawCandidate left,
                                                        Katan32GpuRawCandidate right) {
    const uint64_t left_score = left.value < 0
        ? static_cast<uint64_t>(-left.value)
        : static_cast<uint64_t>(left.value);
    const uint64_t right_score = right.value < 0
        ? static_cast<uint64_t>(-right.value)
        : static_cast<uint64_t>(right.value);

    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    return left_score > right_score || (left_score == right_score && left.mask < right.mask);
}

__device__ __forceinline__ Katan32GpuRmsCandidate katan32_gpu_invalid_rms_candidate(void) {
    Katan32GpuRmsCandidate candidate;

    candidate.sum_squared = 0.0;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool katan32_gpu_rms_better(Katan32GpuRmsCandidate left,
                                                        Katan32GpuRmsCandidate right) {
    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    return left.sum_squared > right.sum_squared ||
        (left.sum_squared == right.sum_squared && left.mask < right.mask);
}

__device__ __forceinline__ bool katan32_gpu_is_excluded(uint32_t mask,
                                                         const uint32_t* excluded_masks,
                                                         unsigned int excluded_count) {
    for (unsigned int index = 0u; index < excluded_count; ++index) {
        if (excluded_masks[index] == mask) {
            return true;
        }
    }
    return false;
}

__global__ void katan32_gpu_raw_top_stage_kernel(const int64_t* spectrum,
                                                  uint64_t length,
                                                  const uint32_t* excluded_masks,
                                                  unsigned int excluded_count,
                                                  int skip_zero,
                                                  Katan32GpuRawCandidate* out_candidates) {
    __shared__ Katan32GpuRawCandidate candidates[kKatan32FwhtThreads];
    Katan32GpuRawCandidate best = katan32_gpu_invalid_raw_candidate();
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t mask = static_cast<uint32_t>(index);

        if ((!skip_zero || mask != 0u) &&
            !katan32_gpu_is_excluded(mask, excluded_masks, excluded_count)) {
            Katan32GpuRawCandidate candidate;

            candidate.value = spectrum[static_cast<size_t>(index)];
            candidate.mask = mask;
            candidate.valid = 1;
            if (katan32_gpu_raw_better(candidate, best)) {
                best = candidate;
            }
        }
        index += stride;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            katan32_gpu_raw_better(candidates[threadIdx.x + offset], candidates[threadIdx.x])) {
            candidates[threadIdx.x] = candidates[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_candidates[blockIdx.x] = candidates[0];
    }
}

__global__ void katan32_gpu_raw_top_finalize_kernel(const Katan32GpuRawCandidate* candidates,
                                                     unsigned int candidate_count,
                                                     Katan32GpuRawCandidate* out_candidate) {
    __shared__ Katan32GpuRawCandidate reduced[kKatan32FwhtThreads];
    Katan32GpuRawCandidate best = katan32_gpu_invalid_raw_candidate();

    for (unsigned int index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const Katan32GpuRawCandidate candidate = candidates[index];

        if (katan32_gpu_raw_better(candidate, best)) {
            best = candidate;
        }
    }
    reduced[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            katan32_gpu_raw_better(reduced[threadIdx.x + offset], reduced[threadIdx.x])) {
            reduced[threadIdx.x] = reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        *out_candidate = reduced[0];
    }
}

__global__ void katan32_gpu_rms_top_stage_kernel(const double* sum_squared,
                                                  uint64_t length,
                                                  const uint32_t* excluded_masks,
                                                  unsigned int excluded_count,
                                                  int skip_zero,
                                                  Katan32GpuRmsCandidate* out_candidates) {
    __shared__ Katan32GpuRmsCandidate candidates[kKatan32FwhtThreads];
    Katan32GpuRmsCandidate best = katan32_gpu_invalid_rms_candidate();
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t mask = static_cast<uint32_t>(index);

        if ((!skip_zero || mask != 0u) &&
            !katan32_gpu_is_excluded(mask, excluded_masks, excluded_count)) {
            Katan32GpuRmsCandidate candidate;

            candidate.sum_squared = sum_squared[static_cast<size_t>(index)];
            candidate.mask = mask;
            candidate.valid = 1;
            if (katan32_gpu_rms_better(candidate, best)) {
                best = candidate;
            }
        }
        index += stride;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            katan32_gpu_rms_better(candidates[threadIdx.x + offset], candidates[threadIdx.x])) {
            candidates[threadIdx.x] = candidates[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_candidates[blockIdx.x] = candidates[0];
    }
}

__global__ void katan32_gpu_rms_top_finalize_kernel(const Katan32GpuRmsCandidate* candidates,
                                                     unsigned int candidate_count,
                                                     Katan32GpuRmsCandidate* out_candidate) {
    __shared__ Katan32GpuRmsCandidate reduced[kKatan32FwhtThreads];
    Katan32GpuRmsCandidate best = katan32_gpu_invalid_rms_candidate();

    for (unsigned int index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const Katan32GpuRmsCandidate candidate = candidates[index];

        if (katan32_gpu_rms_better(candidate, best)) {
            best = candidate;
        }
    }
    reduced[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            katan32_gpu_rms_better(reduced[threadIdx.x + offset], reduced[threadIdx.x])) {
            reduced[threadIdx.x] = reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        *out_candidate = reduced[0];
    }
}

static fwht_status_t katan32_gpu_find_raw_topk(katan32_exact_gpu_context_t* ctx,
                                               const int64_t* spectrum,
                                               size_t top_k,
                                               bool skip_zero,
                                               katan32_exact_top_entry_t* out_entries) {
    for (size_t rank = 0u; rank < top_k; ++rank) {
        Katan32GpuRawCandidate candidate;
        cudaError_t error;

        katan32_gpu_raw_top_stage_kernel<<<ctx->top_stage_blocks,
                                            kKatan32FwhtThreads,
                                            0u,
                                            ctx->stream>>>(spectrum,
                                                           kKatan32DomainSize,
                                                           ctx->d_excluded_masks,
                                                           static_cast<unsigned int>(rank),
                                                           skip_zero ? 1 : 0,
                                                           ctx->d_raw_top_stage);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        katan32_gpu_raw_top_finalize_kernel<<<1u, kKatan32FwhtThreads, 0u, ctx->stream>>>(
            ctx->d_raw_top_stage, ctx->top_stage_blocks, ctx->d_raw_top_result);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaMemcpyAsync(&candidate,
                                ctx->d_raw_top_result,
                                sizeof(candidate),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        if (!candidate.valid) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        error = cudaMemcpyAsync(ctx->d_excluded_masks + rank,
                                &candidate.mask,
                                sizeof(candidate.mask),
                                cudaMemcpyHostToDevice,
                                ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        out_entries[rank].mask = candidate.mask;
        out_entries[rank].value = static_cast<double>(candidate.value) * kKatan32Normalization;
        out_entries[rank].score = fabs(out_entries[rank].value);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_find_rms_topk(katan32_exact_gpu_context_t* ctx,
                                               const double* sum_squared,
                                               size_t key_count,
                                               size_t top_k,
                                               bool skip_zero,
                                               katan32_exact_top_entry_t* out_entries) {
    for (size_t rank = 0u; rank < top_k; ++rank) {
        Katan32GpuRmsCandidate candidate;
        cudaError_t error;

        katan32_gpu_rms_top_stage_kernel<<<ctx->top_stage_blocks,
                                            kKatan32FwhtThreads,
                                            0u,
                                            ctx->stream>>>(sum_squared,
                                                           kKatan32DomainSize,
                                                           ctx->d_excluded_masks,
                                                           static_cast<unsigned int>(rank),
                                                           skip_zero ? 1 : 0,
                                                           ctx->d_rms_top_stage);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        katan32_gpu_rms_top_finalize_kernel<<<1u, kKatan32FwhtThreads, 0u, ctx->stream>>>(
            ctx->d_rms_top_stage, ctx->top_stage_blocks, ctx->d_rms_top_result);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaMemcpyAsync(&candidate,
                                ctx->d_rms_top_result,
                                sizeof(candidate),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        if (!candidate.valid) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        error = cudaMemcpyAsync(ctx->d_excluded_masks + rank,
                                &candidate.mask,
                                sizeof(candidate.mask),
                                cudaMemcpyHostToDevice,
                                ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        out_entries[rank].mask = candidate.mask;
        out_entries[rank].value = sqrt(candidate.sum_squared / static_cast<double>(key_count));
        out_entries[rank].score = out_entries[rank].value;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_ensure_rms_buffer(katan32_exact_gpu_context_t* ctx) {
    cudaError_t error;
    size_t rms_bytes;

    if (ctx->d_rms_accum != NULL) {
        return FWHT_SUCCESS;
    }
    if (ctx->max_chunk_size > SIZE_MAX / kKatan32DomainSize ||
        ctx->max_chunk_size * static_cast<size_t>(kKatan32DomainSize) >
            SIZE_MAX / sizeof(*ctx->d_rms_accum)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    rms_bytes = ctx->max_chunk_size * static_cast<size_t>(kKatan32DomainSize) *
        sizeof(*ctx->d_rms_accum);
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_rms_accum), rms_bytes);
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_sweep_chunk(katan32_exact_gpu_context_t* ctx,
                                              const katan32_exact_key_t* schedules,
                                              size_t key_count,
                                              int fixed_input_side,
                                              const uint32_t* selectors,
                                              size_t selector_count,
                                              size_t top_k,
                                              bool differential_linear,
                                              katan32_exact_top_entry_t* out_top_entries) {
    const bool use_rms = key_count > 1u;
    const bool inverse_codebook = !differential_linear && fixed_input_side != 0;
    const unsigned int fill_grid = katan32_gpu_grid_size(ctx, kKatan32DomainSize);
    const unsigned int pair_grid = katan32_gpu_grid_size(ctx, kKatan32DomainSize >> 1u);
    fwht_status_t status;

    if (ctx == NULL || schedules == NULL || selectors == NULL || out_top_entries == NULL ||
        key_count == 0u || selector_count == 0u || selector_count > ctx->max_chunk_size ||
        top_k == 0u || top_k > ctx->max_top_k || top_k > kKatan32TopKMax ||
        (fixed_input_side != 0 && fixed_input_side != 1)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        if (!katan32_exact_round_window_supported(schedules[key_index].start_round,
                                                  schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }
    if (use_rms) {
        size_t rms_bytes;
        cudaError_t error;

        status = katan32_gpu_ensure_rms_buffer(ctx);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        rms_bytes = selector_count * static_cast<size_t>(kKatan32DomainSize) *
            sizeof(*ctx->d_rms_accum);
        error = cudaMemsetAsync(ctx->d_rms_accum, 0, rms_bytes, ctx->stream);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = katan32_gpu_ensure_codebook(ctx, &schedules[key_index], inverse_codebook);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra + selector_index * static_cast<size_t>(kKatan32DomainSize);
            cudaError_t error;

            if (differential_linear) {
                error = cudaMemsetAsync(spectrum,
                                        0,
                                        static_cast<size_t>(kKatan32DomainSize) * sizeof(*spectrum),
                                        ctx->stream);
                if (error != cudaSuccess) {
                    return katan32_gpu_error(error, __FILE__, __LINE__);
                }
                katan32_gpu_fill_dl_histogram_kernel<<<pair_grid,
                                                        kKatan32FwhtThreads,
                                                        0u,
                                                        ctx->stream>>>(ctx->d_codebook,
                                                                       selectors[selector_index],
                                                                       spectrum,
                                                                       kKatan32DomainSize >> 1u);
            } else {
                katan32_gpu_fill_linear_kernel<<<fill_grid,
                                                 kKatan32FwhtThreads,
                                                 0u,
                                                 ctx->stream>>>(ctx->d_codebook,
                                                                selectors[selector_index],
                                                                spectrum,
                                                                kKatan32DomainSize);
            }
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                return katan32_gpu_error(error, __FILE__, __LINE__);
            }
            status = katan32_gpu_transform_i64(ctx, spectrum);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            if (use_rms) {
                katan32_gpu_accumulate_rms_kernel<<<fill_grid,
                                                     kKatan32FwhtThreads,
                                                     0u,
                                                     ctx->stream>>>(
                    ctx->d_rms_accum + selector_index * static_cast<size_t>(kKatan32DomainSize),
                    spectrum,
                    kKatan32DomainSize);
                error = cudaGetLastError();
                if (error != cudaSuccess) {
                    return katan32_gpu_error(error, __FILE__, __LINE__);
                }
            }
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        katan32_exact_top_entry_t* entries = out_top_entries + selector_index * top_k;

        status = use_rms
            ? katan32_gpu_find_rms_topk(ctx,
                                        ctx->d_rms_accum +
                                            selector_index * static_cast<size_t>(kKatan32DomainSize),
                                        key_count,
                                        top_k,
                                        differential_linear,
                                        entries)
            : katan32_gpu_find_raw_topk(ctx,
                                        ctx->d_spectra +
                                            selector_index * static_cast<size_t>(kKatan32DomainSize),
                                        top_k,
                                        differential_linear,
                                        entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    return FWHT_SUCCESS;
}

} /* namespace */

extern "C" {

void fwht_katan32_gpu_context_destroy(katan32_exact_gpu_context_t* ctx);

fwht_status_t fwht_katan32_gpu_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return katan32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, false);
}

fwht_status_t fwht_katan32_gpu_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return katan32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, true);
}

katan32_exact_gpu_context_t* fwht_katan32_gpu_context_create(size_t spectrum_length,
                                                              size_t max_chunk_size,
                                                              size_t max_top_k,
                                                              int gpu_device) {
    katan32_exact_gpu_context_t* ctx;
    cudaDeviceProp properties;
    size_t spectrum_bytes;
    size_t fixed_bytes;
    cudaError_t error;

    if (spectrum_length != static_cast<size_t>(kKatan32DomainSize) || max_chunk_size == 0u ||
        max_top_k == 0u || max_top_k > kKatan32TopKMax ||
        max_chunk_size > SIZE_MAX / spectrum_length ||
        max_chunk_size * spectrum_length > SIZE_MAX / sizeof(*ctx->d_spectra)) {
        return NULL;
    }
    if (fwht_cuda_select_device(gpu_device) != FWHT_SUCCESS) {
        return NULL;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        katan32_gpu_error(error, __FILE__, __LINE__);
        return NULL;
    }
    ctx = static_cast<katan32_exact_gpu_context_t*>(calloc(1u, sizeof(*ctx)));
    if (ctx == NULL) {
        return NULL;
    }
    ctx->spectrum_length = spectrum_length;
    ctx->max_chunk_size = max_chunk_size;
    ctx->max_top_k = max_top_k;
    ctx->gpu_device = gpu_device;
    ctx->max_grid_x = static_cast<unsigned int>(properties.maxGridSize[0]);
    ctx->top_stage_blocks = ctx->max_grid_x > kKatan32TopStageBlockCap
        ? kKatan32TopStageBlockCap
        : ctx->max_grid_x;
    if (ctx->top_stage_blocks == 0u) {
        ctx->top_stage_blocks = 1u;
    }
    spectrum_bytes = max_chunk_size * spectrum_length * sizeof(*ctx->d_spectra);
    fixed_bytes = static_cast<size_t>(kKatan32DomainSize) * sizeof(*ctx->d_codebook);

    error = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
        katan32_gpu_error(error, __FILE__, __LINE__);
        fwht_katan32_gpu_context_destroy(ctx);
        return NULL;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_round_key_bits),
                       KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*ctx->d_round_key_bits));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_codebook), fixed_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_spectra), spectrum_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_excluded_masks),
                           max_top_k * sizeof(*ctx->d_excluded_masks));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_raw_top_stage),
                           ctx->top_stage_blocks * sizeof(*ctx->d_raw_top_stage));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_raw_top_result),
                           sizeof(*ctx->d_raw_top_result));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_rms_top_stage),
                           ctx->top_stage_blocks * sizeof(*ctx->d_rms_top_stage));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_rms_top_result),
                           sizeof(*ctx->d_rms_top_result));
    }
    if (error != cudaSuccess) {
        katan32_gpu_error(error, __FILE__, __LINE__);
        fwht_katan32_gpu_context_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void fwht_katan32_gpu_context_destroy(katan32_exact_gpu_context_t* ctx) {
    if (ctx == NULL) {
        return;
    }
    if (ctx->d_rms_top_result != NULL) {
        cudaFree(ctx->d_rms_top_result);
    }
    if (ctx->d_rms_top_stage != NULL) {
        cudaFree(ctx->d_rms_top_stage);
    }
    if (ctx->d_raw_top_result != NULL) {
        cudaFree(ctx->d_raw_top_result);
    }
    if (ctx->d_raw_top_stage != NULL) {
        cudaFree(ctx->d_raw_top_stage);
    }
    if (ctx->d_excluded_masks != NULL) {
        cudaFree(ctx->d_excluded_masks);
    }
    if (ctx->d_rms_accum != NULL) {
        cudaFree(ctx->d_rms_accum);
    }
    if (ctx->d_spectra != NULL) {
        cudaFree(ctx->d_spectra);
    }
    if (ctx->d_codebook != NULL) {
        cudaFree(ctx->d_codebook);
    }
    if (ctx->d_round_key_bits != NULL) {
        cudaFree(ctx->d_round_key_bits);
    }
    if (ctx->stream != NULL) {
        cudaStreamDestroy(ctx->stream);
    }
    free(ctx);
}

fwht_status_t fwht_katan32_gpu_linear_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_sweep_chunk(ctx,
                                   schedules,
                                   key_count,
                                   fixed_input_side,
                                   fixed_masks,
                                   mask_count,
                                   top_k,
                                   false,
                                   out_top_entries);
}

fwht_status_t fwht_katan32_gpu_dl_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_sweep_chunk(ctx,
                                   schedules,
                                   key_count,
                                   0,
                                   input_differences,
                                   difference_count,
                                   top_k,
                                   true,
                                   out_top_entries);
}

} /* extern "C" */