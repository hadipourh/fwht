/* KATAN32 exact codebook CUDA helpers. */

#include "../../src/fwht_internal.h"
#include "katan32_exact.h"

#include <cuda_runtime.h>

#include <float.h>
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

struct Katan32GpuStableCandidate {
    float score;
    float mean_abs;
    float stddev_abs;
    uint32_t mask;
    int valid;
};

struct Katan32GpuAuxCandidate {
    katan32_exact_aux_v2_entry_t entry;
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
    float* d_stable_mean_abs;
    float* d_stable_m2_abs;
    float* d_lower_tail;
    size_t lower_tail_capacity;
    uint32_t* d_excluded_masks;
    Katan32GpuRawCandidate* d_raw_top_stage;
    Katan32GpuRawCandidate* d_raw_top_result;
    Katan32GpuRmsCandidate* d_rms_top_stage;
    Katan32GpuRmsCandidate* d_rms_top_result;
    Katan32GpuStableCandidate* d_stable_top_stage;
    Katan32GpuStableCandidate* d_stable_top_result;
    uint64_t* d_aux_zero_survivors;
    uint8_t* d_aux_min_walsh_v2;
    uint8_t* d_aux_count_at_min_v2;
    uint32_t* d_aux_excluded_masks;
    Katan32GpuAuxCandidate* d_aux_top_stage;
    Katan32GpuAuxCandidate* d_aux_top_result;
    size_t aux_v2_top_capacity;

    uint8_t cached_round_key_bits[KATAN32_EXACT_ROUND_KEY_BITS];
    unsigned int cached_start_round;
    unsigned int cached_rounds;
    bool codebook_ready;
    bool codebook_inverse;
};

namespace {

constexpr unsigned int kKatan32CodebookThreads = 256u;
constexpr unsigned int kKatan32FwhtThreads = 256u;
constexpr unsigned int kKatan32CubeThreads = 256u;
constexpr unsigned int kKatan32CubeMaxBlocks = 4096u;
constexpr unsigned int kKatan32LocalFwhtBits = 8u;
constexpr unsigned int kKatan32TopKMax = 64u;
constexpr unsigned int kKatan32AuxTopKMax = 256u;
constexpr unsigned int kKatan32TopStageBlockCap = 65535u;
constexpr unsigned int kKatan32PinnedThreads = 256u;
constexpr unsigned int kKatan32PinnedMaxBlocksPerKey = 1024u;
constexpr unsigned int kKatan32PinnedTargetBlocks = 65536u;
constexpr uint64_t kKatan32DomainSize = UINT64_C(1) << KATAN32_EXACT_BLOCK_BITS;
constexpr double kKatan32Normalization = 1.0 / 4294967296.0;
constexpr float kKatan32StableScale = 65536.0f;
constexpr double kKatan32StableScaleInverse = 1.0 / 65536.0;
constexpr uint8_t kKatan32DiscoveryV2Unseen = UINT8_C(0xfe);
constexpr uint8_t kKatan32IntegralV2Unseen = UINT8_C(0xfe);

static_assert(sizeof(Katan32GpuAuxCandidate) == KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES,
              "KATAN32 auxiliary memory accounting must match the reduction candidate size");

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

template <unsigned int StartRound, unsigned int Rounds>
__device__ __forceinline__ uint32_t katan32_gpu_encrypt_fixed_device(
    const uint8_t* round_key_bits,
    uint32_t plaintext) {
    uint32_t l1 = plaintext >> 19u;
    uint32_t l2 = plaintext & UINT32_C(0x7ffff);
    #pragma unroll
    for (unsigned int round_offset = 0u; round_offset < Rounds; ++round_offset) {
        const unsigned int round_index = StartRound + round_offset;
        const uint32_t fa = katan32_gpu_bit(l1, 12u) ^ katan32_gpu_bit(l1, 7u) ^
            (katan32_gpu_bit(l1, 8u) & katan32_gpu_bit(l1, 5u)) ^
            (katan32_gpu_bit(l1, 3u) & kKatan32Ir[round_index]) ^
            round_key_bits[2u * round_index];
        const uint32_t fb = katan32_gpu_bit(l2, 18u) ^ katan32_gpu_bit(l2, 7u) ^
            (katan32_gpu_bit(l2, 12u) & katan32_gpu_bit(l2, 10u)) ^
            (katan32_gpu_bit(l2, 8u) & katan32_gpu_bit(l2, 3u)) ^
            round_key_bits[2u * round_index + 1u];
        l1 = ((l1 << 1u) & UINT32_C(0x1fff)) | fb;
        l2 = ((l2 << 1u) & UINT32_C(0x7ffff)) | fa;
    }
    return (l1 << 19u) | l2;
}

template <unsigned int StartRound, unsigned int Rounds>
__device__ __forceinline__ uint32_t katan32_gpu_decrypt_fixed_device(
    const uint8_t* round_key_bits,
    uint32_t ciphertext) {
    uint32_t l1 = ciphertext >> 19u;
    uint32_t l2 = ciphertext & UINT32_C(0x7ffff);
    #pragma unroll
    for (unsigned int round_offset = Rounds; round_offset > 0u; --round_offset) {
        const unsigned int round_index = StartRound + round_offset - 1u;
        const uint32_t previous_l1 = l1 >> 1u;
        const uint32_t previous_l2 = l2 >> 1u;
        const uint32_t previous_l1_high = (l2 & 1u) ^ katan32_gpu_bit(previous_l1, 7u) ^
            (katan32_gpu_bit(previous_l1, 8u) & katan32_gpu_bit(previous_l1, 5u)) ^
            (katan32_gpu_bit(previous_l1, 3u) & kKatan32Ir[round_index]) ^
            round_key_bits[2u * round_index];
        const uint32_t previous_l2_high = (l1 & 1u) ^ katan32_gpu_bit(previous_l2, 7u) ^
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

__device__ __forceinline__ uint32_t katan32_gpu_cube_plaintext(uint64_t cube_index,
                                                                 uint32_t cube_base,
                                                                 uint32_t cube_mask) {
    uint32_t plaintext = cube_base;

    while (cube_mask != 0u) {
        const uint32_t free_bit = cube_mask & (~cube_mask + 1u);

        if ((cube_index & UINT64_C(1)) != 0u) {
            plaintext |= free_bit;
        }
        cube_index >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return plaintext;
}

__global__ void katan32_gpu_cube_output_xor_kernel(const uint8_t* round_key_bits,
                                                    unsigned int start_round,
                                                    unsigned int rounds,
                                                    uint32_t cube_base,
                                                    uint32_t cube_mask,
                                                    uint64_t cube_size,
                                                    uint32_t* block_output_xors) {
    __shared__ uint32_t partial_xors[kKatan32CubeThreads];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t partial_output_xor = 0u;

    while (cube_index < cube_size) {
        partial_output_xor ^= katan32_gpu_encrypt_device(
            round_key_bits,
            start_round,
            rounds,
            katan32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));
        cube_index += stride;
    }
    partial_xors[threadIdx.x] = partial_output_xor;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            partial_xors[threadIdx.x] ^= partial_xors[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        block_output_xors[blockIdx.x] = partial_xors[0];
    }
}

__global__ void katan32_gpu_cube_output_histogram_kernel(const uint8_t* round_key_bits,
                                                          unsigned int start_round,
                                                          unsigned int rounds,
                                                          uint32_t cube_base,
                                                          uint32_t cube_mask,
                                                          uint64_t cube_size,
                                                          double* histogram) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (cube_index < cube_size) {
        const uint32_t ciphertext = katan32_gpu_encrypt_device(
            round_key_bits,
            start_round,
            rounds,
            katan32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));

        atomicAdd(histogram + ciphertext, 1.0);
        cube_index += stride;
    }
}

__device__ __forceinline__ uint64_t katan32_gpu_component_one_count(double walsh,
                                                                       uint64_t cube_size) {
    const int64_t signed_walsh = static_cast<int64_t>(walsh);

    return static_cast<uint64_t>((static_cast<int64_t>(cube_size) - signed_walsh) / 2);
}

__global__ void katan32_gpu_cube_update_count_v2_kernel(const double* walsh,
                                                         uint64_t cube_size,
                                                         uint8_t* min_count_v2,
                                                         uint8_t* key_count_at_min_v2) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t output_mask = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (output_mask < kKatan32DomainSize) {
        if (output_mask != 0u) {
            const uint64_t one_count = katan32_gpu_component_one_count(walsh[output_mask], cube_size);

            if (one_count != 0u) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(
                    static_cast<long long>(one_count)) - 1);
                const uint8_t previous = min_count_v2[output_mask];

                if (previous == kKatan32IntegralV2Unseen || valuation < previous) {
                    min_count_v2[output_mask] = valuation;
                    key_count_at_min_v2[output_mask] = 1u;
                } else if (valuation == previous) {
                    ++key_count_at_min_v2[output_mask];
                }
            }
        }
        output_mask += stride;
    }
}

__global__ void katan32_gpu_cube_update_zero_count_kernel(const double* walsh,
                                                           uint64_t cube_size,
                                                           uint64_t* zero_count_survivors,
                                                           uint64_t zero_word_count) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (word_index < zero_word_count) {
        const uint64_t first_mask = word_index * 64u;
        const uint64_t end_mask = first_mask + 64u < kKatan32DomainSize
            ? first_mask + 64u
            : kKatan32DomainSize;
        uint64_t survivors = zero_count_survivors[word_index];

        for (uint64_t output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            if (output_mask != 0u &&
                katan32_gpu_component_one_count(walsh[output_mask], cube_size) != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        zero_count_survivors[word_index] = survivors;
        word_index += stride;
    }
}

__global__ void katan32_gpu_cube_output_xor_from_walsh_kernel(const double* walsh,
                                                               uint64_t cube_size,
                                                               uint32_t* out_output_xor) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t output_xor = 0u;

        for (unsigned int bit_index = 0u; bit_index < KATAN32_EXACT_BLOCK_BITS; ++bit_index) {
            const uint64_t one_count = katan32_gpu_component_one_count(
                walsh[UINT32_C(1) << bit_index], cube_size);

            if ((one_count & UINT64_C(1)) != 0u) {
                output_xor |= UINT32_C(1) << bit_index;
            }
        }
        *out_output_xor = output_xor;
    }
}

static fwht_status_t katan32_gpu_cube_output_xor(const katan32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device) {
    fwht_status_t status;
    uint8_t* d_round_key_bits = NULL;
    uint32_t* d_block_output_xors = NULL;
    uint32_t* block_output_xors = NULL;
    cudaDeviceProp properties;
    cudaError_t error;
    const uint64_t cube_size = UINT64_C(1) << katan32_exact_hamming_weight(cube_mask);
    const uint64_t needed_blocks = (cube_size + kKatan32CubeThreads - 1u) / kKatan32CubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    uint32_t output_xor = 0u;

    if (schedule == NULL || out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!katan32_exact_round_window_supported(schedule->start_round, schedule->rounds) ||
        (cube_base & cube_mask) != 0u) {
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
    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kKatan32CubeMaxBlocks) {
        maximum_blocks = kKatan32CubeMaxBlocks;
    }
    grid_size = needed_blocks > maximum_blocks
        ? static_cast<unsigned int>(maximum_blocks)
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_round_key_bits),
                       KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*d_round_key_bits));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_block_output_xors),
                           grid_size * sizeof(*d_block_output_xors));
    }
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

    katan32_gpu_cube_output_xor_kernel<<<grid_size, kKatan32CubeThreads>>>(
        d_round_key_bits,
        schedule->start_round,
        schedule->rounds,
        cube_base,
        cube_mask,
        cube_size,
        d_block_output_xors);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    block_output_xors = static_cast<uint32_t*>(malloc(grid_size * sizeof(*block_output_xors)));
    if (block_output_xors == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    error = cudaMemcpy(block_output_xors,
                       d_block_output_xors,
                       grid_size * sizeof(*block_output_xors),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    for (unsigned int block_index = 0u; block_index < grid_size; ++block_index) {
        output_xor ^= block_output_xors[block_index];
    }
    *out_output_xor = output_xor;
    status = FWHT_SUCCESS;

cleanup:
    free(block_output_xors);
    if (d_block_output_xors != NULL) {
        cudaFree(d_block_output_xors);
    }
    if (d_round_key_bits != NULL) {
        cudaFree(d_round_key_bits);
    }
    return status;
}

static fwht_status_t katan32_gpu_cube_divisibility(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device) {
    fwht_status_t status;
    uint8_t* d_round_key_bits = NULL;
    double* d_walsh = NULL;
    uint8_t* d_min_count_v2 = NULL;
    uint8_t* d_key_count_at_min_v2 = NULL;
    uint64_t* d_zero_count_survivors = NULL;
    uint32_t* d_output_xors = NULL;
    cudaDeviceProp properties;
    cudaError_t error;
    const uint64_t cube_size = UINT64_C(1) << katan32_exact_hamming_weight(cube_mask);
    const uint64_t expected_zero_words = (kKatan32DomainSize + 63u) / 64u;
    const uint64_t needed_blocks = (cube_size + kKatan32CubeThreads - 1u) / kKatan32CubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    const uint64_t initial_zero_survivor = ~UINT64_C(1);

    if (schedules == NULL || key_count == 0u || out_output_xors == NULL ||
        (cube_base & cube_mask) != 0u ||
        (track_count_v2 && (out_min_count_v2 == NULL || out_key_count_at_min_v2 == NULL)) ||
        (track_zero_counts &&
         (out_zero_count_survivors == NULL || zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        if (!katan32_exact_round_window_supported(schedules[key_index].start_round,
                                                  schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kKatan32CubeMaxBlocks) {
        maximum_blocks = kKatan32CubeMaxBlocks;
    }
    grid_size = needed_blocks > maximum_blocks
        ? static_cast<unsigned int>(maximum_blocks)
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_round_key_bits),
                       KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*d_round_key_bits));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_walsh),
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_walsh));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_output_xors),
                           key_count * sizeof(*d_output_xors));
    }
    if (error == cudaSuccess && track_count_v2) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_min_count_v2),
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_min_count_v2));
    }
    if (error == cudaSuccess && track_count_v2) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_key_count_at_min_v2),
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_key_count_at_min_v2));
    }
    if (error == cudaSuccess && track_zero_counts) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_zero_count_survivors),
                           static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors));
    }
    if (error != cudaSuccess) {
        status = error == cudaErrorMemoryAllocation ? FWHT_ERROR_OUT_OF_MEMORY
                                                     : katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    if (track_count_v2) {
        error = cudaMemset(d_min_count_v2,
                           kKatan32IntegralV2Unseen,
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_min_count_v2));
        if (error == cudaSuccess) {
            error = cudaMemset(d_key_count_at_min_v2,
                               0,
                               static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_key_count_at_min_v2));
        }
    }
    if (error == cudaSuccess && track_zero_counts) {
        error = cudaMemset(d_zero_count_survivors,
                           0xff,
                           static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors));
        if (error == cudaSuccess) {
            error = cudaMemcpy(d_zero_count_survivors,
                               &initial_zero_survivor,
                               sizeof(initial_zero_survivor),
                               cudaMemcpyHostToDevice);
        }
    }
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        const katan32_exact_key_t* schedule = schedules + key_index;

        error = cudaMemset(d_walsh,
                           0,
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*d_walsh));
        if (error == cudaSuccess) {
            error = cudaMemcpy(d_round_key_bits,
                               schedule->round_key_bits,
                               KATAN32_EXACT_ROUND_KEY_BITS * sizeof(*d_round_key_bits),
                               cudaMemcpyHostToDevice);
        }
        if (error != cudaSuccess) {
            status = katan32_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        katan32_gpu_cube_output_histogram_kernel<<<grid_size, kKatan32CubeThreads>>>(
            d_round_key_bits,
            schedule->start_round,
            schedule->rounds,
            cube_base,
            cube_mask,
            cube_size,
            d_walsh);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = katan32_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        status = fwht_batch_f64_cuda_device_async(d_walsh,
                                                   static_cast<size_t>(kKatan32DomainSize),
                                                   1u,
                                                   0);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        if (track_count_v2) {
            katan32_gpu_cube_update_count_v2_kernel<<<grid_size, kKatan32CubeThreads>>>(
                d_walsh,
                cube_size,
                d_min_count_v2,
                d_key_count_at_min_v2);
        }
        if (track_zero_counts) {
            katan32_gpu_cube_update_zero_count_kernel<<<grid_size, kKatan32CubeThreads>>>(
                d_walsh,
                cube_size,
                d_zero_count_survivors,
                expected_zero_words);
        }
        katan32_gpu_cube_output_xor_from_walsh_kernel<<<1u, 1u>>>(
            d_walsh,
            cube_size,
            d_output_xors + key_index);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = katan32_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }

    error = cudaMemcpy(out_output_xors,
                       d_output_xors,
                       key_count * sizeof(*out_output_xors),
                       cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && track_count_v2) {
        error = cudaMemcpy(out_min_count_v2,
                           d_min_count_v2,
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*out_min_count_v2),
                           cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess && track_count_v2) {
        error = cudaMemcpy(out_key_count_at_min_v2,
                           d_key_count_at_min_v2,
                           static_cast<size_t>(kKatan32DomainSize) * sizeof(*out_key_count_at_min_v2),
                           cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess && track_zero_counts) {
        error = cudaMemcpy(out_zero_count_survivors,
                           d_zero_count_survivors,
                           static_cast<size_t>(expected_zero_words) * sizeof(*out_zero_count_survivors),
                           cudaMemcpyDeviceToHost);
    }
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = FWHT_SUCCESS;

cleanup:
    if (d_output_xors != NULL) {
        cudaFree(d_output_xors);
    }
    if (d_zero_count_survivors != NULL) {
        cudaFree(d_zero_count_survivors);
    }
    if (d_key_count_at_min_v2 != NULL) {
        cudaFree(d_key_count_at_min_v2);
    }
    if (d_min_count_v2 != NULL) {
        cudaFree(d_min_count_v2);
    }
    if (d_walsh != NULL) {
        cudaFree(d_walsh);
    }
    if (d_round_key_bits != NULL) {
        cudaFree(d_round_key_bits);
    }
    return status;
}

template <bool Inverse, unsigned int StartRound, unsigned int Rounds>
__global__ void katan32_gpu_codebook_fixed_kernel(const uint8_t* round_key_bits,
                                                   uint32_t* codebook,
                                                   uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        codebook[static_cast<size_t>(index)] = Inverse
            ? katan32_gpu_decrypt_fixed_device<StartRound, Rounds>(round_key_bits, point)
            : katan32_gpu_encrypt_fixed_device<StartRound, Rounds>(round_key_bits, point);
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

    if (schedule->start_round == 0u && schedule->rounds == 84u && inverse) {
        katan32_gpu_codebook_fixed_kernel<true, 0u, 84u><<<grid_size, kKatan32CodebookThreads>>>(
            d_round_key_bits, d_codebook, kKatan32DomainSize);
    } else if (schedule->start_round == 0u && schedule->rounds == 84u) {
        katan32_gpu_codebook_fixed_kernel<false, 0u, 84u><<<grid_size, kKatan32CodebookThreads>>>(
            d_round_key_bits, d_codebook, kKatan32DomainSize);
    } else if (inverse) {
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
    if (schedule->start_round == 0u && schedule->rounds == 84u && inverse) {
        katan32_gpu_codebook_fixed_kernel<true, 0u, 84u>
            <<<grid_size, kKatan32CodebookThreads, 0u, ctx->stream>>>(
                ctx->d_round_key_bits, ctx->d_codebook, kKatan32DomainSize);
    } else if (schedule->start_round == 0u && schedule->rounds == 84u) {
        katan32_gpu_codebook_fixed_kernel<false, 0u, 84u>
            <<<grid_size, kKatan32CodebookThreads, 0u, ctx->stream>>>(
                ctx->d_round_key_bits, ctx->d_codebook, kKatan32DomainSize);
    } else if (inverse) {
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

template <bool DifferentialLinear>
__global__ void katan32_gpu_pinned_coefficient_kernel(const katan32_exact_key_t* schedules,
                                                       uint32_t input_value,
                                                       uint32_t output_mask,
                                                       unsigned int split_bit,
                                                       unsigned int blocks_per_key,
                                                       int64_t* partial_sums) {
    __shared__ int64_t reduced[kKatan32PinnedThreads];
    const uint64_t block_index = static_cast<uint64_t>(blockIdx.x);
    const size_t key_index = static_cast<size_t>(block_index / blocks_per_key);
    const unsigned int key_block_index = static_cast<unsigned int>(block_index % blocks_per_key);
    const katan32_exact_key_t* schedule = schedules + key_index;
    const uint64_t work_length = DifferentialLinear
        ? (kKatan32DomainSize >> 1u)
        : kKatan32DomainSize;
    uint64_t work_index = static_cast<uint64_t>(key_block_index) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blocks_per_key) * blockDim.x;
    int64_t sum = 0;

    while (work_index < work_length) {
        uint32_t value;
        unsigned int parity;

        if (DifferentialLinear) {
            const uint64_t input = katan32_gpu_expand_zero_bit(work_index, split_bit);
            const uint32_t output_difference =
                katan32_gpu_encrypt_device(schedule->round_key_bits,
                                           schedule->start_round,
                                           schedule->rounds,
                                           static_cast<uint32_t>(input)) ^
                katan32_gpu_encrypt_device(schedule->round_key_bits,
                                           schedule->start_round,
                                           schedule->rounds,
                                           static_cast<uint32_t>(input ^ input_value));

            parity = __popc(output_difference & output_mask) & 1u;
            sum += parity != 0u ? -INT64_C(2) : INT64_C(2);
        } else {
            const uint32_t output = katan32_gpu_encrypt_device(schedule->round_key_bits,
                                                                 schedule->start_round,
                                                                 schedule->rounds,
                                                                 static_cast<uint32_t>(work_index));

            value = static_cast<uint32_t>(work_index);
            parity = (__popc(value & input_value) ^ __popc(output & output_mask)) & 1u;
            sum += parity != 0u ? -INT64_C(1) : INT64_C(1);
        }
        work_index += stride;
    }
    reduced[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            reduced[threadIdx.x] += reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        partial_sums[static_cast<size_t>(block_index)] = reduced[0];
    }
}

__global__ void katan32_gpu_pinned_reduce_kernel(const int64_t* partial_sums,
                                                  size_t key_count,
                                                  unsigned int blocks_per_key,
                                                  double* out_values) {
    __shared__ int64_t reduced[kKatan32PinnedThreads];
    const size_t key_index = static_cast<size_t>(blockIdx.x);
    int64_t sum = 0;

    if (key_index >= key_count) {
        return;
    }
    for (unsigned int partial_index = threadIdx.x;
         partial_index < blocks_per_key;
         partial_index += blockDim.x) {
        sum += partial_sums[key_index * blocks_per_key + partial_index];
    }
    reduced[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            reduced[threadIdx.x] += reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_values[key_index] = static_cast<double>(reduced[0]) * kKatan32Normalization;
    }
}

static fwht_status_t katan32_gpu_pinned_coefficients(const katan32_exact_key_t* schedules,
                                                      size_t key_count,
                                                      uint32_t input_value,
                                                      uint32_t output_mask,
                                                      bool differential_linear,
                                                      double* out_values,
                                                      int gpu_device) {
    katan32_exact_key_t* d_schedules = NULL;
    int64_t* d_partial_sums = NULL;
    double* d_values = NULL;
    cudaDeviceProp properties;
    cudaError_t error;
    fwht_status_t status = FWHT_SUCCESS;
    size_t partial_count;
    size_t schedule_bytes;
    size_t partial_bytes;
    size_t value_bytes;
    unsigned int blocks_per_key;
    unsigned int split_bit = 0u;
    uint64_t direct_grid_size;

    if (schedules == NULL || out_values == NULL || key_count == 0u) {
        return FWHT_ERROR_NULL_POINTER;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        if (!katan32_exact_round_window_supported(schedules[key_index].start_round,
                                                  schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }
    if (differential_linear && input_value == 0u) {
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            out_values[key_index] = 1.0;
        }
        return FWHT_SUCCESS;
    }
    if (differential_linear) {
        split_bit = static_cast<unsigned int>(__builtin_ctz(input_value));
    }
    if (key_count > SIZE_MAX / sizeof(*d_schedules) ||
        key_count > SIZE_MAX / sizeof(*d_values)) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    if (key_count > static_cast<size_t>(properties.maxGridSize[0])) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    blocks_per_key = static_cast<unsigned int>(kKatan32PinnedTargetBlocks / key_count);
    if (blocks_per_key == 0u) {
        blocks_per_key = 1u;
    }
    if (blocks_per_key > kKatan32PinnedMaxBlocksPerKey) {
        blocks_per_key = kKatan32PinnedMaxBlocksPerKey;
    }
    if (key_count > SIZE_MAX / blocks_per_key) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    partial_count = key_count * blocks_per_key;
    if (partial_count > SIZE_MAX / sizeof(*d_partial_sums)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    direct_grid_size = static_cast<uint64_t>(partial_count);
    if (direct_grid_size > static_cast<uint64_t>(properties.maxGridSize[0])) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    schedule_bytes = key_count * sizeof(*d_schedules);
    partial_bytes = partial_count * sizeof(*d_partial_sums);
    value_bytes = key_count * sizeof(*d_values);
    error = cudaMalloc(reinterpret_cast<void**>(&d_schedules), schedule_bytes);
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_partial_sums), partial_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_values), value_bytes);
    }
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpy(d_schedules, schedules, schedule_bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    if (differential_linear) {
        katan32_gpu_pinned_coefficient_kernel<true><<<static_cast<unsigned int>(direct_grid_size),
                                                       kKatan32PinnedThreads>>>(d_schedules,
                                                                                 input_value,
                                                                                 output_mask,
                                                                                 split_bit,
                                                                                 blocks_per_key,
                                                                                 d_partial_sums);
    } else {
        katan32_gpu_pinned_coefficient_kernel<false><<<static_cast<unsigned int>(direct_grid_size),
                                                        kKatan32PinnedThreads>>>(d_schedules,
                                                                                  input_value,
                                                                                  output_mask,
                                                                                  0u,
                                                                                  blocks_per_key,
                                                                                  d_partial_sums);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    katan32_gpu_pinned_reduce_kernel<<<static_cast<unsigned int>(key_count),
                                        kKatan32PinnedThreads>>>(d_partial_sums,
                                                                  key_count,
                                                                  blocks_per_key,
                                                                  d_values);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpy(out_values, d_values, value_bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        status = katan32_gpu_error(error, __FILE__, __LINE__);
    }

cleanup:
    if (d_values != NULL) {
        cudaFree(d_values);
    }
    if (d_partial_sums != NULL) {
        cudaFree(d_partial_sums);
    }
    if (d_schedules != NULL) {
        cudaFree(d_schedules);
    }
    return status;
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

__global__ void katan32_gpu_accumulate_stable_kernel(float* mean_abs,
                                                      float* m2_abs,
                                                      const int64_t* spectrum,
                                                      size_t sample_count,
                                                      uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const int64_t raw_value = spectrum[static_cast<size_t>(index)];
        const uint64_t magnitude = raw_value < 0
            ? static_cast<uint64_t>(-raw_value)
            : static_cast<uint64_t>(raw_value);
        const float scaled_magnitude = static_cast<float>(magnitude) / kKatan32StableScale;

        const float previous_mean = mean_abs[static_cast<size_t>(index)];
        const float delta = scaled_magnitude - previous_mean;
        const float next_mean = previous_mean + delta / static_cast<float>(sample_count);

        mean_abs[static_cast<size_t>(index)] = next_mean;
        m2_abs[static_cast<size_t>(index)] += delta * (scaled_magnitude - next_mean);
        index += stride;
    }
}

__global__ void katan32_gpu_initialize_lower_tail_kernel(float* lower_tail,
                                                          uint64_t length,
                                                          size_t selector_count,
                                                          size_t tail_key_count) {
    const size_t selector_index = static_cast<size_t>(blockIdx.y);
    const size_t batch_elements = selector_count * static_cast<size_t>(length);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector_index >= selector_count) return;
    while (index < length) {
        const size_t value_index = selector_index * static_cast<size_t>(length) +
            static_cast<size_t>(index);

        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            lower_tail[tail_index * batch_elements + value_index] = FLT_MAX;
        }
        index += stride;
    }
}

__global__ void katan32_gpu_accumulate_lower_tail_kernel(float* lower_tail,
                                                          const int64_t* spectrum,
                                                          uint64_t length,
                                                          size_t selector_index,
                                                          size_t selector_count,
                                                          size_t tail_key_count) {
    const size_t batch_elements = selector_count * static_cast<size_t>(length);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const int64_t raw_value = spectrum[static_cast<size_t>(index)];
        const uint64_t magnitude = raw_value < 0
            ? static_cast<uint64_t>(-(raw_value + 1)) + UINT64_C(1)
            : static_cast<uint64_t>(raw_value);
        float displaced = static_cast<float>(magnitude) / kKatan32StableScale;
        const size_t value_index = selector_index * static_cast<size_t>(length) +
            static_cast<size_t>(index);

        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            float* slot = lower_tail + tail_index * batch_elements + value_index;
            const float retained = *slot;

            if (displaced < retained) {
                *slot = displaced;
                displaced = retained;
            }
        }
        index += stride;
    }
}

__global__ void katan32_gpu_finalize_lower_tail_kernel(float* mean_abs,
                                                        const float* lower_tail,
                                                        uint64_t length,
                                                        size_t selector_count,
                                                        size_t tail_key_count) {
    const size_t selector_index = static_cast<size_t>(blockIdx.y);
    const size_t batch_elements = selector_count * static_cast<size_t>(length);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector_index >= selector_count) return;
    while (index < length) {
        const size_t value_index = selector_index * static_cast<size_t>(length) +
            static_cast<size_t>(index);
        float sum = 0.0f;

        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            sum += lower_tail[tail_index * batch_elements + value_index];
        }
        mean_abs[value_index] = sum / static_cast<float>(tail_key_count);
        index += stride;
    }
}

__global__ void katan32_gpu_update_auxiliary_kernel(uint64_t* zero_survivors,
                                                     uint8_t* min_walsh_v2,
                                                     uint8_t* count_at_min_v2,
                                                     const int64_t* spectrum,
                                                     uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const size_t offset = static_cast<size_t>(index);
        const int64_t walsh = spectrum[offset];

        if (index != 0u && walsh != 0) {
            const uint64_t magnitude = walsh < 0
                ? static_cast<uint64_t>(-(walsh + 1)) + UINT64_C(1)
                : static_cast<uint64_t>(walsh);
            const uint8_t valuation = static_cast<uint8_t>(__ffsll(static_cast<long long>(magnitude)) - 1);
            const uint8_t previous_floor = min_walsh_v2[offset];

            atomicAnd(reinterpret_cast<unsigned long long*>(zero_survivors + (index >> 6u)),
                      ~(UINT64_C(1) << (index & 63u)));
            if (previous_floor == kKatan32DiscoveryV2Unseen || valuation < previous_floor) {
                min_walsh_v2[offset] = valuation;
                count_at_min_v2[offset] = 1u;
            } else if (valuation == previous_floor) {
                ++count_at_min_v2[offset];
            }
        }
        index += stride;
    }
}

__device__ __forceinline__ Katan32GpuAuxCandidate katan32_gpu_invalid_aux_candidate(void) {
    Katan32GpuAuxCandidate candidate;

    candidate.entry.fixed_mask = 0u;
    candidate.entry.free_mask = 0u;
    candidate.entry.min_walsh_v2 = 0u;
    candidate.entry.keys_above_min_v2 = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool katan32_gpu_aux_better(Katan32GpuAuxCandidate left,
                                                        Katan32GpuAuxCandidate right) {
    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    if (left.entry.min_walsh_v2 != right.entry.min_walsh_v2) {
        return left.entry.min_walsh_v2 > right.entry.min_walsh_v2;
    }
    if (left.entry.keys_above_min_v2 != right.entry.keys_above_min_v2) {
        return left.entry.keys_above_min_v2 > right.entry.keys_above_min_v2;
    }
    if (left.entry.fixed_mask != right.entry.fixed_mask) {
        return left.entry.fixed_mask < right.entry.fixed_mask;
    }
    return left.entry.free_mask < right.entry.free_mask;
}

__device__ __forceinline__ void katan32_gpu_aux_insert(
    Katan32GpuAuxCandidate candidate,
    Katan32GpuAuxCandidate* entries,
    unsigned int top_k) {
    if (!katan32_gpu_aux_better(candidate, entries[top_k - 1u])) return;
    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!katan32_gpu_aux_better(entries[index], entries[index - 1])) break;
        const Katan32GpuAuxCandidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ void katan32_gpu_aux_sort(Katan32GpuAuxCandidate* candidates) {
    const unsigned int lane = threadIdx.x;
    for (unsigned int width = 2u; width <= kKatan32FwhtThreads; width <<= 1u) {
        for (unsigned int distance = width >> 1u; distance > 0u; distance >>= 1u) {
            const unsigned int partner = lane ^ distance;
            if (partner > lane) {
                const bool descending = (lane & width) == 0u;
                const bool partner_better = katan32_gpu_aux_better(candidates[partner], candidates[lane]);
                const bool lane_better = katan32_gpu_aux_better(candidates[lane], candidates[partner]);
                if ((descending && partner_better) || (!descending && lane_better)) {
                    const Katan32GpuAuxCandidate saved = candidates[lane];
                    candidates[lane] = candidates[partner];
                    candidates[partner] = saved;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ Katan32GpuAuxCandidate katan32_gpu_make_aux_candidate(
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    uint64_t index) {
    Katan32GpuAuxCandidate candidate = katan32_gpu_invalid_aux_candidate();
    const uint8_t floor = min_walsh_v2[static_cast<size_t>(index)];
    if (index != 0u && floor != kKatan32DiscoveryV2Unseen) {
        candidate.entry.fixed_mask = fixed_mask;
        candidate.entry.free_mask = static_cast<uint32_t>(index);
        candidate.entry.min_walsh_v2 = floor;
        candidate.entry.keys_above_min_v2 =
            static_cast<uint8_t>(key_count - count_at_min_v2[static_cast<size_t>(index)]);
        candidate.valid = 1;
    }
    return candidate;
}

__global__ void katan32_gpu_aux_topk_stage_filtered_kernel(
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    uint64_t length,
    size_t top_k,
    Katan32GpuAuxCandidate* stage) {
    __shared__ Katan32GpuAuxCandidate candidates[kKatan32FwhtThreads];
    __shared__ Katan32GpuAuxCandidate fallback[kKatan32AuxTopKMax];
    __shared__ Katan32GpuAuxCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    Katan32GpuAuxCandidate best = katan32_gpu_invalid_aux_candidate();
    if (count == 0u || count > kKatan32AuxTopKMax) return;
    for (uint64_t index = first; index < length; index += stride) {
        const Katan32GpuAuxCandidate candidate = katan32_gpu_make_aux_candidate(
            min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
        if (katan32_gpu_aux_better(candidate, best)) best = candidate;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    katan32_gpu_aux_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (uint64_t index = first; index < length; index += stride) {
        const Katan32GpuAuxCandidate candidate = katan32_gpu_make_aux_candidate(
            min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
        if (candidate.valid && !katan32_gpu_aux_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kKatan32FwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kKatan32FwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kKatan32FwhtThreads; index += blockDim.x)
            candidates[index] = katan32_gpu_invalid_aux_candidate();
        __syncthreads();
        katan32_gpu_aux_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = katan32_gpu_invalid_aux_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (uint64_t index = first; index < length; index += stride) {
            const Katan32GpuAuxCandidate candidate = katan32_gpu_make_aux_candidate(
                min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
            if (candidate.valid && !katan32_gpu_aux_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                katan32_gpu_aux_insert(candidate, fallback, count);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        __syncthreads();
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            candidates[index] = fallback[index];
    }
    __syncthreads();
    const size_t base = static_cast<size_t>(blockIdx.x) * top_k;
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
        stage[base + index] = candidates[index];
}

__global__ void katan32_gpu_aux_topk_merge_filtered_kernel(
    const Katan32GpuAuxCandidate* stage,
    size_t candidate_total,
    size_t top_k,
    Katan32GpuAuxCandidate* result) {
    __shared__ Katan32GpuAuxCandidate candidates[kKatan32FwhtThreads];
    __shared__ Katan32GpuAuxCandidate fallback[kKatan32AuxTopKMax];
    __shared__ Katan32GpuAuxCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    Katan32GpuAuxCandidate best = katan32_gpu_invalid_aux_candidate();
    if (count == 0u || count > kKatan32AuxTopKMax) return;
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x)
        if (katan32_gpu_aux_better(stage[index], best)) best = stage[index];
    candidates[threadIdx.x] = best;
    __syncthreads();
    katan32_gpu_aux_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
        const Katan32GpuAuxCandidate candidate = stage[index];
        if (candidate.valid && !katan32_gpu_aux_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kKatan32FwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kKatan32FwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kKatan32FwhtThreads; index += blockDim.x)
            candidates[index] = katan32_gpu_invalid_aux_candidate();
        __syncthreads();
        katan32_gpu_aux_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = katan32_gpu_invalid_aux_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
            const Katan32GpuAuxCandidate candidate = stage[index];
            if (candidate.valid && !katan32_gpu_aux_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                katan32_gpu_aux_insert(candidate, fallback, count);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        __syncthreads();
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            candidates[index] = fallback[index];
    }
    __syncthreads();
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
        result[index] = candidates[index];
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

__device__ __forceinline__ Katan32GpuStableCandidate katan32_gpu_invalid_stable_candidate(void) {
    Katan32GpuStableCandidate candidate;

    candidate.score = 0.0f;
    candidate.mean_abs = 0.0f;
    candidate.stddev_abs = 0.0f;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ Katan32GpuStableCandidate katan32_gpu_make_stable_candidate(
    float mean_abs,
    float m2_abs,
    size_t key_count,
    uint32_t mask) {
    Katan32GpuStableCandidate candidate;
    const float variance = m2_abs > 0.0f
        ? m2_abs / static_cast<float>(key_count - 1u)
        : 0.0f;

    candidate.mean_abs = mean_abs;
    candidate.stddev_abs = sqrtf(variance);
    candidate.score = candidate.mean_abs - candidate.stddev_abs;
    candidate.mask = mask;
    candidate.valid = 1;
    return candidate;
}

__device__ __forceinline__ bool katan32_gpu_stable_better(Katan32GpuStableCandidate left,
                                                           Katan32GpuStableCandidate right) {
    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    return left.score > right.score || (left.score == right.score && left.mask < right.mask);
}

__device__ __forceinline__ void katan32_gpu_stable_insert(
    Katan32GpuStableCandidate candidate,
    Katan32GpuStableCandidate* entries,
    unsigned int top_k) {
    if (!katan32_gpu_stable_better(candidate, entries[top_k - 1u])) {
        return;
    }
    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!katan32_gpu_stable_better(entries[index], entries[index - 1])) {
            break;
        }
        const Katan32GpuStableCandidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ void katan32_gpu_stable_sort(
    Katan32GpuStableCandidate* candidates) {
    const unsigned int lane = threadIdx.x;
    for (unsigned int width = 2u; width <= kKatan32FwhtThreads; width <<= 1u) {
        for (unsigned int distance = width >> 1u; distance > 0u; distance >>= 1u) {
            const unsigned int partner = lane ^ distance;
            if (partner > lane) {
                const bool descending = (lane & width) == 0u;
                const bool partner_better =
                    katan32_gpu_stable_better(candidates[partner], candidates[lane]);
                const bool lane_better =
                    katan32_gpu_stable_better(candidates[lane], candidates[partner]);
                if ((descending && partner_better) || (!descending && lane_better)) {
                    const Katan32GpuStableCandidate saved = candidates[lane];
                    candidates[lane] = candidates[partner];
                    candidates[partner] = saved;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void katan32_gpu_stable_topk_stage_filtered_kernel(
    const float* mean_abs,
    const float* m2_abs,
    uint64_t length,
    size_t key_count,
    size_t top_k,
    int skip_zero,
    Katan32GpuStableCandidate* stage) {
    __shared__ Katan32GpuStableCandidate candidates[kKatan32FwhtThreads];
    __shared__ Katan32GpuStableCandidate fallback[kKatan32TopKMax];
    __shared__ Katan32GpuStableCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    Katan32GpuStableCandidate best = katan32_gpu_invalid_stable_candidate();

    if (count == 0u || count > kKatan32TopKMax) return;
    for (uint64_t index = first; index < length; index += stride) {
        const uint32_t mask = static_cast<uint32_t>(index);
        if (!skip_zero || mask != 0u) {
            const Katan32GpuStableCandidate candidate = katan32_gpu_make_stable_candidate(
                mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                key_count, mask);
            if (katan32_gpu_stable_better(candidate, best)) best = candidate;
        }
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    katan32_gpu_stable_sort(candidates);
    if (threadIdx.x == 0u) {
        threshold = candidates[count - 1u];
        candidate_count = 0u;
    }
    __syncthreads();

    for (uint64_t index = first; index < length; index += stride) {
        const uint32_t mask = static_cast<uint32_t>(index);
        if (!skip_zero || mask != 0u) {
            const Katan32GpuStableCandidate candidate = katan32_gpu_make_stable_candidate(
                mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                key_count, mask);
            if (!katan32_gpu_stable_better(threshold, candidate)) {
                const unsigned int position = atomicAdd(&candidate_count, 1u);
                if (position < kKatan32FwhtThreads) candidates[position] = candidate;
            }
        }
    }
    __syncthreads();
    if (candidate_count <= kKatan32FwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kKatan32FwhtThreads; index += blockDim.x) {
            candidates[index] = katan32_gpu_invalid_stable_candidate();
        }
        __syncthreads();
        katan32_gpu_stable_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = katan32_gpu_invalid_stable_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (uint64_t index = first; index < length; index += stride) {
            const uint32_t mask = static_cast<uint32_t>(index);
            if (!skip_zero || mask != 0u) {
                const Katan32GpuStableCandidate candidate = katan32_gpu_make_stable_candidate(
                    mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                    key_count, mask);
                if (!katan32_gpu_stable_better(threshold, candidate)) {
                    while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                    katan32_gpu_stable_insert(candidate, fallback, count);
                    __threadfence_block();
                    atomicExch(&lock_flag, 0);
                }
            }
        }
        __syncthreads();
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            candidates[index] = fallback[index];
    }
    __syncthreads();
    const size_t base = static_cast<size_t>(blockIdx.x) * top_k;
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
        stage[base + index] = candidates[index];
}

__global__ void katan32_gpu_stable_topk_merge_filtered_kernel(
    const Katan32GpuStableCandidate* stage,
    size_t candidate_total,
    size_t top_k,
    Katan32GpuStableCandidate* result) {
    __shared__ Katan32GpuStableCandidate candidates[kKatan32FwhtThreads];
    __shared__ Katan32GpuStableCandidate fallback[kKatan32TopKMax];
    __shared__ Katan32GpuStableCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    Katan32GpuStableCandidate best = katan32_gpu_invalid_stable_candidate();
    if (count == 0u || count > kKatan32TopKMax) return;
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x)
        if (katan32_gpu_stable_better(stage[index], best)) best = stage[index];
    candidates[threadIdx.x] = best;
    __syncthreads();
    katan32_gpu_stable_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
        const Katan32GpuStableCandidate candidate = stage[index];
        if (candidate.valid && !katan32_gpu_stable_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kKatan32FwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kKatan32FwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kKatan32FwhtThreads; index += blockDim.x)
            candidates[index] = katan32_gpu_invalid_stable_candidate();
        __syncthreads();
        katan32_gpu_stable_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = katan32_gpu_invalid_stable_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
            const Katan32GpuStableCandidate candidate = stage[index];
            if (candidate.valid && !katan32_gpu_stable_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                katan32_gpu_stable_insert(candidate, fallback, count);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        __syncthreads();
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            candidates[index] = fallback[index];
    }
    __syncthreads();
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
        result[index] = candidates[index];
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

static fwht_status_t katan32_gpu_find_stable_topk(katan32_exact_gpu_context_t* ctx,
                                                   const float* mean_abs,
                                                   const float* m2_abs,
                                                   size_t key_count,
                                                   size_t top_k,
                                                   bool skip_zero,
                                                   katan32_exact_top_entry_t* out_entries) {
    Katan32GpuStableCandidate candidates[kKatan32TopKMax];
    cudaError_t error;
    katan32_gpu_stable_topk_stage_filtered_kernel<<<ctx->top_stage_blocks,
                                                    kKatan32FwhtThreads, 0u, ctx->stream>>>(
        mean_abs, m2_abs, kKatan32DomainSize, key_count, top_k,
        skip_zero ? 1 : 0, ctx->d_stable_top_stage);
    error = cudaGetLastError();
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    katan32_gpu_stable_topk_merge_filtered_kernel<<<1u, kKatan32FwhtThreads, 0u, ctx->stream>>>(
        ctx->d_stable_top_stage, ctx->top_stage_blocks * top_k, top_k,
        ctx->d_stable_top_result);
    error = cudaGetLastError();
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    error = cudaMemcpyAsync(candidates, ctx->d_stable_top_result,
                            top_k * sizeof(*candidates), cudaMemcpyDeviceToHost, ctx->stream);
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    error = cudaStreamSynchronize(ctx->stream);
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    for (size_t rank = 0u; rank < top_k; ++rank) {
        if (!candidates[rank].valid) return FWHT_ERROR_INVALID_ARGUMENT;
        out_entries[rank].mask = candidates[rank].mask;
        out_entries[rank].value = static_cast<double>(candidates[rank].score) * kKatan32StableScaleInverse;
        out_entries[rank].score = out_entries[rank].value;
        out_entries[rank].mean_abs = static_cast<double>(candidates[rank].mean_abs) * kKatan32StableScaleInverse;
        out_entries[rank].stddev_abs = static_cast<double>(candidates[rank].stddev_abs) * kKatan32StableScaleInverse;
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

static fwht_status_t katan32_gpu_ensure_stable_buffers(katan32_exact_gpu_context_t* ctx) {
    cudaError_t error;
    size_t stable_bytes;

    if (ctx->d_stable_mean_abs != NULL && ctx->d_stable_m2_abs != NULL) {
        return FWHT_SUCCESS;
    }
    if (ctx->max_chunk_size > SIZE_MAX / kKatan32DomainSize ||
        ctx->max_chunk_size * static_cast<size_t>(kKatan32DomainSize) >
            SIZE_MAX / sizeof(*ctx->d_stable_mean_abs)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    stable_bytes = ctx->max_chunk_size * static_cast<size_t>(kKatan32DomainSize) *
        sizeof(*ctx->d_stable_mean_abs);
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_mean_abs), stable_bytes);
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_m2_abs), stable_bytes);
    }
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_ensure_lower_tail_buffer(katan32_exact_gpu_context_t* ctx,
                                                           size_t required_elements) {
    cudaError_t error;

    if (required_elements == 0u || required_elements > SIZE_MAX / sizeof(*ctx->d_lower_tail)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    if (ctx->d_lower_tail != NULL && ctx->lower_tail_capacity >= required_elements) {
        return FWHT_SUCCESS;
    }
    if (ctx->d_lower_tail != NULL) {
        error = cudaFree(ctx->d_lower_tail);
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
        ctx->d_lower_tail = NULL;
        ctx->lower_tail_capacity = 0u;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_lower_tail),
                       required_elements * sizeof(*ctx->d_lower_tail));
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    ctx->lower_tail_capacity = required_elements;
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_ensure_auxiliary_buffers(katan32_exact_gpu_context_t* ctx,
                                                           size_t v2_top_k) {
    const size_t zero_words = static_cast<size_t>(kKatan32DomainSize >> 6u);
    const size_t metadata_bytes = katan32_exact_gpu_auxiliary_metadata_bytes(ctx->max_chunk_size);
    const size_t reduction_bytes = katan32_exact_gpu_auxiliary_reduction_bytes(v2_top_k);
    const size_t zero_bytes = ctx->max_chunk_size * zero_words * sizeof(*ctx->d_aux_zero_survivors);
    const size_t per_mask_bytes = ctx->max_chunk_size * static_cast<size_t>(kKatan32DomainSize);
    cudaError_t error;

    if (ctx->d_aux_zero_survivors != NULL && ctx->d_aux_min_walsh_v2 != NULL &&
        ctx->d_aux_count_at_min_v2 != NULL && ctx->d_aux_excluded_masks != NULL &&
        ctx->d_aux_top_stage != NULL && ctx->d_aux_top_result != NULL) {
        return v2_top_k <= ctx->aux_v2_top_capacity ? FWHT_SUCCESS : FWHT_ERROR_INVALID_SIZE;
    }
    if (v2_top_k == 0u || v2_top_k > UINT_MAX || metadata_bytes == 0u || reduction_bytes == 0u ||
        zero_bytes > metadata_bytes || per_mask_bytes > metadata_bytes - zero_bytes ||
        per_mask_bytes > metadata_bytes - zero_bytes - per_mask_bytes) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_zero_survivors), zero_bytes);
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_min_walsh_v2), per_mask_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_count_at_min_v2), per_mask_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_excluded_masks),
                           v2_top_k * sizeof(*ctx->d_aux_excluded_masks));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_top_stage),
                           ctx->top_stage_blocks * v2_top_k *
                               sizeof(*ctx->d_aux_top_stage));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_aux_top_result),
                           v2_top_k * sizeof(*ctx->d_aux_top_result));
    }
    if (error != cudaSuccess) {
        if (ctx->d_aux_top_result != NULL) cudaFree(ctx->d_aux_top_result);
        if (ctx->d_aux_top_stage != NULL) cudaFree(ctx->d_aux_top_stage);
        if (ctx->d_aux_excluded_masks != NULL) cudaFree(ctx->d_aux_excluded_masks);
        if (ctx->d_aux_count_at_min_v2 != NULL) cudaFree(ctx->d_aux_count_at_min_v2);
        if (ctx->d_aux_min_walsh_v2 != NULL) cudaFree(ctx->d_aux_min_walsh_v2);
        if (ctx->d_aux_zero_survivors != NULL) cudaFree(ctx->d_aux_zero_survivors);
        ctx->d_aux_top_result = NULL;
        ctx->d_aux_top_stage = NULL;
        ctx->d_aux_excluded_masks = NULL;
        ctx->d_aux_count_at_min_v2 = NULL;
        ctx->d_aux_min_walsh_v2 = NULL;
        ctx->d_aux_zero_survivors = NULL;
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    ctx->aux_v2_top_capacity = v2_top_k;
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_prepare_auxiliary(katan32_exact_gpu_context_t* ctx,
                                                    size_t selector_count,
                                                    size_t v2_top_k,
                                                    uint64_t* out_zero_survivors,
                                                    size_t zero_words_per_selector,
                                                    katan32_exact_aux_v2_entry_t* out_v2_entries,
                                                    size_t* out_v2_counts) {
    const size_t zero_words = static_cast<size_t>(kKatan32DomainSize >> 6u);
    const size_t zero_bytes = selector_count * zero_words * sizeof(*ctx->d_aux_zero_survivors);
    const size_t per_mask_bytes = selector_count * static_cast<size_t>(kKatan32DomainSize);
    fwht_status_t status;
    cudaError_t error;

    if (out_zero_survivors == NULL || out_v2_entries == NULL || out_v2_counts == NULL ||
        zero_words_per_selector != zero_words || selector_count == 0u ||
        selector_count > ctx->max_chunk_size || v2_top_k == 0u || v2_top_k > UINT_MAX) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = katan32_gpu_ensure_auxiliary_buffers(ctx, v2_top_k);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaMemsetAsync(ctx->d_aux_zero_survivors, 0xff, zero_bytes, ctx->stream);
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_aux_min_walsh_v2,
                                kKatan32DiscoveryV2Unseen,
                                per_mask_bytes,
                                ctx->stream);
    }
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_aux_count_at_min_v2, 0, per_mask_bytes, ctx->stream);
    }
    return error == cudaSuccess ? FWHT_SUCCESS : katan32_gpu_error(error, __FILE__, __LINE__);
}

static fwht_status_t katan32_gpu_update_auxiliary(katan32_exact_gpu_context_t* ctx,
                                                   size_t selector_index,
                                                   const int64_t* spectrum) {
    const size_t zero_words = static_cast<size_t>(kKatan32DomainSize >> 6u);
    const unsigned int grid_size = katan32_gpu_grid_size(ctx, kKatan32DomainSize);
    cudaError_t error;

    katan32_gpu_update_auxiliary_kernel<<<grid_size, kKatan32FwhtThreads, 0u, ctx->stream>>>(
        ctx->d_aux_zero_survivors + selector_index * zero_words,
        ctx->d_aux_min_walsh_v2 + selector_index * static_cast<size_t>(kKatan32DomainSize),
        ctx->d_aux_count_at_min_v2 + selector_index * static_cast<size_t>(kKatan32DomainSize),
        spectrum,
        kKatan32DomainSize);
    error = cudaGetLastError();
    return error == cudaSuccess ? FWHT_SUCCESS : katan32_gpu_error(error, __FILE__, __LINE__);
}

static fwht_status_t katan32_gpu_find_auxiliary_topk(
    katan32_exact_gpu_context_t* ctx,
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_entries,
    size_t* out_entry_count) {
    *out_entry_count = 0u;
    if (v2_top_k > kKatan32AuxTopKMax) return FWHT_ERROR_INVALID_SIZE;
    Katan32GpuAuxCandidate candidates[kKatan32AuxTopKMax];
    cudaError_t error;
    katan32_gpu_aux_topk_stage_filtered_kernel<<<ctx->top_stage_blocks,
                                                 kKatan32FwhtThreads, 0u, ctx->stream>>>(
        min_walsh_v2, count_at_min_v2, key_count, fixed_mask,
        kKatan32DomainSize, v2_top_k, ctx->d_aux_top_stage);
    error = cudaGetLastError();
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    katan32_gpu_aux_topk_merge_filtered_kernel<<<1u, kKatan32FwhtThreads, 0u, ctx->stream>>>(
        ctx->d_aux_top_stage, ctx->top_stage_blocks * v2_top_k,
        v2_top_k, ctx->d_aux_top_result);
    error = cudaGetLastError();
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    error = cudaMemcpyAsync(candidates, ctx->d_aux_top_result,
                            v2_top_k * sizeof(*candidates),
                            cudaMemcpyDeviceToHost, ctx->stream);
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    error = cudaStreamSynchronize(ctx->stream);
    if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
    for (size_t rank = 0u; rank < v2_top_k && candidates[rank].valid; ++rank) {
        out_entries[rank] = candidates[rank].entry;
        *out_entry_count = rank + 1u;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_finish_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const uint32_t* selectors,
    size_t selector_count,
    size_t key_count,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    const size_t zero_words = static_cast<size_t>(kKatan32DomainSize >> 6u);

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        fwht_status_t status = katan32_gpu_find_auxiliary_topk(
            ctx,
            ctx->d_aux_min_walsh_v2 + selector_index * static_cast<size_t>(kKatan32DomainSize),
            ctx->d_aux_count_at_min_v2 + selector_index * static_cast<size_t>(kKatan32DomainSize),
            key_count,
            selectors[selector_index],
            v2_top_k,
            out_v2_entries + selector_index * v2_top_k,
            out_v2_counts + selector_index);
        cudaError_t error;

        if (status != FWHT_SUCCESS) return status;
        error = cudaMemcpyAsync(out_zero_survivors + selector_index * zero_words_per_selector,
                                ctx->d_aux_zero_survivors + selector_index * zero_words,
                                zero_words * sizeof(*out_zero_survivors),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) return katan32_gpu_error(error, __FILE__, __LINE__);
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
                                              katan32_exact_top_entry_t* out_top_entries,
                                              uint64_t* out_zero_survivors,
                                              size_t zero_words_per_selector,
                                              size_t v2_top_k,
                                              katan32_exact_aux_v2_entry_t* out_v2_entries,
                                              size_t* out_v2_counts) {
    const bool use_rms = key_count > 1u;
    const bool use_auxiliary = out_zero_survivors != NULL || out_v2_entries != NULL ||
        out_v2_counts != NULL;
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
    if (use_auxiliary && (out_zero_survivors == NULL || out_v2_entries == NULL ||
                          out_v2_counts == NULL || v2_top_k == 0u ||
                          selector_count > SIZE_MAX / v2_top_k)) {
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
    if (use_auxiliary) {
        status = katan32_gpu_prepare_auxiliary(ctx,
                                                selector_count,
                                                v2_top_k,
                                                out_zero_survivors,
                                                zero_words_per_selector,
                                                out_v2_entries,
                                                out_v2_counts);
        if (status != FWHT_SUCCESS) {
            return status;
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
            if (use_auxiliary) {
                status = katan32_gpu_update_auxiliary(ctx, selector_index, spectrum);
                if (status != FWHT_SUCCESS) {
                    return status;
                }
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
    if (use_auxiliary) {
        status = katan32_gpu_finish_auxiliary(ctx,
                                               selectors,
                                               selector_count,
                                               key_count,
                                               out_zero_survivors,
                                               zero_words_per_selector,
                                               v2_top_k,
                                               out_v2_entries,
                                               out_v2_counts);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_gpu_fill_and_transform_spectrum(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedule,
    uint32_t selector,
    int fixed_input_side,
    bool differential_linear,
    int64_t* spectrum) {
    const bool inverse_codebook = !differential_linear && fixed_input_side != 0;
    const unsigned int fill_grid = katan32_gpu_grid_size(ctx, kKatan32DomainSize);
    const unsigned int pair_grid = katan32_gpu_grid_size(ctx, kKatan32DomainSize >> 1u);
    fwht_status_t status;
    cudaError_t error;

    status = katan32_gpu_ensure_codebook(ctx, schedule, inverse_codebook);
    if (status != FWHT_SUCCESS) {
        return status;
    }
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
                                                               selector,
                                                               spectrum,
                                                               kKatan32DomainSize >> 1u);
    } else {
        katan32_gpu_fill_linear_kernel<<<fill_grid,
                                         kKatan32FwhtThreads,
                                         0u,
                                         ctx->stream>>>(ctx->d_codebook,
                                                        selector,
                                                        spectrum,
                                                        kKatan32DomainSize);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    return katan32_gpu_transform_i64(ctx, spectrum);
}

static fwht_status_t katan32_gpu_discovery_chunk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    bool differential_linear,
    bool lower_tail,
    size_t tail_key_count,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    fwht_status_t status = FWHT_SUCCESS;
    cudaError_t error;
    const bool use_auxiliary = out_zero_survivors != NULL || out_v2_entries != NULL ||
        out_v2_counts != NULL;

    if (ctx == NULL || schedules == NULL || selectors == NULL || out_top_entries == NULL ||
        selector_count == 0u || selector_count > ctx->max_chunk_size ||
        (!lower_tail && key_count < 2u) ||
        (lower_tail && (tail_key_count == 0u || tail_key_count > key_count ||
                        selector_count > SIZE_MAX / static_cast<size_t>(kKatan32DomainSize) ||
                        tail_key_count > SIZE_MAX /
                            (selector_count * static_cast<size_t>(kKatan32DomainSize)))) ||
        top_k == 0u || top_k > ctx->max_top_k || top_k > kKatan32TopKMax ||
        (fixed_input_side != 0 && fixed_input_side != 1) ||
        selector_count > SIZE_MAX / top_k) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary && (out_zero_survivors == NULL || out_v2_entries == NULL ||
                          out_v2_counts == NULL || v2_top_k == 0u ||
                          selector_count > SIZE_MAX / v2_top_k)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        if (!katan32_exact_round_window_supported(schedules[key_index].start_round,
                                                  schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = katan32_gpu_ensure_stable_buffers(ctx);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (lower_tail) {
        status = katan32_gpu_ensure_lower_tail_buffer(
            ctx, tail_key_count * selector_count * static_cast<size_t>(kKatan32DomainSize));
        if (status != FWHT_SUCCESS) {
            return status;
        }
        katan32_gpu_initialize_lower_tail_kernel<<<
            dim3(katan32_gpu_grid_size(ctx, kKatan32DomainSize), static_cast<unsigned int>(selector_count)),
            kKatan32FwhtThreads, 0u, ctx->stream>>>(ctx->d_lower_tail,
                                                     kKatan32DomainSize,
                                                     selector_count,
                                                     tail_key_count);
        error = cudaGetLastError();
    } else {
        error = cudaMemsetAsync(ctx->d_stable_mean_abs,
                                0,
                                selector_count * static_cast<size_t>(kKatan32DomainSize) *
                                    sizeof(*ctx->d_stable_mean_abs),
                                ctx->stream);
        if (error == cudaSuccess) {
            error = cudaMemsetAsync(ctx->d_stable_m2_abs,
                                    0,
                                    selector_count * static_cast<size_t>(kKatan32DomainSize) *
                                        sizeof(*ctx->d_stable_m2_abs),
                                    ctx->stream);
        }
    }
    if (error != cudaSuccess) {
        return katan32_gpu_error(error, __FILE__, __LINE__);
    }
    if (use_auxiliary) {
        status = katan32_gpu_prepare_auxiliary(ctx,
                                                selector_count,
                                                v2_top_k,
                                                out_zero_survivors,
                                                zero_words_per_selector,
                                                out_v2_entries,
                                                out_v2_counts);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra + selector_index * static_cast<size_t>(kKatan32DomainSize);

            status = katan32_gpu_fill_and_transform_spectrum(ctx,
                                                             &schedules[key_index],
                                                             selectors[selector_index],
                                                             fixed_input_side,
                                                             differential_linear,
                                                             spectrum);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            if (use_auxiliary) {
                status = katan32_gpu_update_auxiliary(ctx, selector_index, spectrum);
                if (status != FWHT_SUCCESS) {
                    return status;
                }
            }
            if (lower_tail) {
                katan32_gpu_accumulate_lower_tail_kernel<<<katan32_gpu_grid_size(ctx, kKatan32DomainSize),
                                                            kKatan32FwhtThreads,
                                                            0u,
                                                            ctx->stream>>>(ctx->d_lower_tail,
                                                                           spectrum,
                                                                           kKatan32DomainSize,
                                                                           selector_index,
                                                                           selector_count,
                                                                           tail_key_count);
            } else {
                katan32_gpu_accumulate_stable_kernel<<<katan32_gpu_grid_size(ctx, kKatan32DomainSize),
                                                      kKatan32FwhtThreads,
                                                      0u,
                                                      ctx->stream>>>(
                    ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kKatan32DomainSize),
                    ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kKatan32DomainSize),
                    spectrum,
                    key_index + 1u,
                    kKatan32DomainSize);
            }
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                return katan32_gpu_error(error, __FILE__, __LINE__);
            }
        }
    }

    if (lower_tail) {
        katan32_gpu_finalize_lower_tail_kernel<<<
            dim3(katan32_gpu_grid_size(ctx, kKatan32DomainSize), static_cast<unsigned int>(selector_count)),
            kKatan32FwhtThreads, 0u, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                     ctx->d_lower_tail,
                                                     kKatan32DomainSize,
                                                     selector_count,
                                                     tail_key_count);
        error = cudaGetLastError();
        if (error == cudaSuccess) {
            error = cudaMemsetAsync(ctx->d_stable_m2_abs,
                                    0,
                                    selector_count * static_cast<size_t>(kKatan32DomainSize) *
                                        sizeof(*ctx->d_stable_m2_abs),
                                    ctx->stream);
        }
        if (error != cudaSuccess) {
            return katan32_gpu_error(error, __FILE__, __LINE__);
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        katan32_exact_top_entry_t* entries = out_top_entries + selector_index * top_k;

        status = katan32_gpu_find_stable_topk(
            ctx,
            ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kKatan32DomainSize),
            ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kKatan32DomainSize),
            key_count,
            top_k,
            differential_linear,
            entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_auxiliary) {
        status = katan32_gpu_finish_auxiliary(ctx,
                                               selectors,
                                               selector_count,
                                               key_count,
                                               out_zero_survivors,
                                               zero_words_per_selector,
                                               v2_top_k,
                                               out_v2_entries,
                                               out_v2_counts);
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

fwht_status_t fwht_katan32_gpu_cube_output_xor(const katan32_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device) {
    return katan32_gpu_cube_output_xor(schedule,
                                       cube_base,
                                       cube_mask,
                                       out_output_xor,
                                       gpu_device);
}

fwht_status_t fwht_katan32_gpu_cube_divisibility(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device) {
    return katan32_gpu_cube_divisibility(schedules,
                                         key_count,
                                         cube_base,
                                         cube_mask,
                                         track_count_v2,
                                         track_zero_counts,
                                         out_min_count_v2,
                                         out_key_count_at_min_v2,
                                         out_zero_count_survivors,
                                         zero_count_survivor_words,
                                         out_output_xors,
                                         gpu_device);
}

fwht_status_t fwht_katan32_gpu_pinned_linear_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    int gpu_device) {
    return katan32_gpu_pinned_coefficients(schedules,
                                            key_count,
                                            input_mask,
                                            output_mask,
                                            false,
                                            out_values,
                                            gpu_device);
}

fwht_status_t fwht_katan32_gpu_pinned_dl_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    int gpu_device) {
    return katan32_gpu_pinned_coefficients(schedules,
                                            key_count,
                                            input_difference,
                                            output_mask,
                                            true,
                                            out_values,
                                            gpu_device);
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
    fwht_status_t status;

    if (spectrum_length != static_cast<size_t>(kKatan32DomainSize) || max_chunk_size == 0u ||
        max_top_k == 0u || max_top_k > kKatan32TopKMax ||
        max_chunk_size > SIZE_MAX / spectrum_length ||
        max_chunk_size * spectrum_length > SIZE_MAX / sizeof(*ctx->d_spectra)) {
        return NULL;
    }
    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "KATAN32 GPU context: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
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
    ctx->top_stage_blocks = static_cast<unsigned int>(properties.multiProcessorCount) * 8u;
    if (ctx->top_stage_blocks < 128u) ctx->top_stage_blocks = 128u;
    if (ctx->top_stage_blocks > ctx->max_grid_x) ctx->top_stage_blocks = ctx->max_grid_x;
    if (ctx->top_stage_blocks > kKatan32TopStageBlockCap)
        ctx->top_stage_blocks = kKatan32TopStageBlockCap;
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
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_top_stage),
                           ctx->top_stage_blocks * max_top_k * sizeof(*ctx->d_stable_top_stage));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_top_result),
                           max_top_k * sizeof(*ctx->d_stable_top_result));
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
    if (ctx->d_aux_top_result != NULL) {
        cudaFree(ctx->d_aux_top_result);
    }
    if (ctx->d_aux_top_stage != NULL) {
        cudaFree(ctx->d_aux_top_stage);
    }
    if (ctx->d_aux_excluded_masks != NULL) {
        cudaFree(ctx->d_aux_excluded_masks);
    }
    if (ctx->d_aux_count_at_min_v2 != NULL) {
        cudaFree(ctx->d_aux_count_at_min_v2);
    }
    if (ctx->d_aux_min_walsh_v2 != NULL) {
        cudaFree(ctx->d_aux_min_walsh_v2);
    }
    if (ctx->d_aux_zero_survivors != NULL) {
        cudaFree(ctx->d_aux_zero_survivors);
    }
    if (ctx->d_stable_top_result != NULL) {
        cudaFree(ctx->d_stable_top_result);
    }
    if (ctx->d_stable_top_stage != NULL) {
        cudaFree(ctx->d_stable_top_stage);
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
    if (ctx->d_stable_m2_abs != NULL) {
        cudaFree(ctx->d_stable_m2_abs);
    }
    if (ctx->d_lower_tail != NULL) {
        cudaFree(ctx->d_lower_tail);
    }
    if (ctx->d_stable_mean_abs != NULL) {
        cudaFree(ctx->d_stable_mean_abs);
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
                                   out_top_entries,
                                   NULL,
                                   0u,
                                   0u,
                                   NULL,
                                   NULL);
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
                                   out_top_entries,
                                   NULL,
                                   0u,
                                   0u,
                                   NULL,
                                   NULL);
}

fwht_status_t fwht_katan32_gpu_linear_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_discovery_chunk(ctx,
                                       schedules,
                                       key_count,
                                       fixed_input_side,
                                       fixed_masks,
                                       mask_count,
                                       top_k,
                                       false,
                                       false,
                                       0u,
                                       out_top_entries,
                                       NULL,
                                       0u,
                                       0u,
                                       NULL,
                                       NULL);
}

fwht_status_t fwht_katan32_gpu_dl_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_discovery_chunk(ctx,
                                       schedules,
                                       key_count,
                                       0,
                                       input_differences,
                                       difference_count,
                                       top_k,
                                       true,
                                       false,
                                       0u,
                                       out_top_entries,
                                       NULL,
                                       0u,
                                       0u,
                                       NULL,
                                       NULL);
}

fwht_status_t fwht_katan32_gpu_linear_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_discovery_chunk(ctx, schedules, key_count, fixed_input_side,
                                       fixed_masks, mask_count, top_k, false, true,
                                       tail_key_count, out_top_entries, NULL, 0u, 0u, NULL, NULL);
}

fwht_status_t fwht_katan32_gpu_dl_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
    return katan32_gpu_discovery_chunk(ctx, schedules, key_count, 0, input_differences,
                                       difference_count, top_k, true, true, tail_key_count,
                                       out_top_entries, NULL, 0u, 0u, NULL, NULL);
}

fwht_status_t fwht_katan32_gpu_auxiliary_chunk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    size_t tail_key_count,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    if (key_count == 0u || key_count > UINT8_MAX ||
        (differential_linear != 0 && differential_linear != 1)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    switch (primary_mode) {
        case 0:
            return katan32_gpu_sweep_chunk(ctx, schedules, key_count, fixed_input_side,
                                            selectors, selector_count, top_k,
                                            differential_linear != 0, out_top_entries,
                                            out_zero_survivors, zero_words_per_selector, v2_top_k,
                                            out_v2_entries, out_v2_counts);
        case 1:
            return katan32_gpu_discovery_chunk(ctx, schedules, key_count, fixed_input_side,
                                               selectors, selector_count, top_k,
                                               differential_linear != 0, false, 0u, out_top_entries,
                                               out_zero_survivors, zero_words_per_selector, v2_top_k,
                                               out_v2_entries, out_v2_counts);
        case 2:
            return katan32_gpu_discovery_chunk(ctx, schedules, key_count, fixed_input_side,
                                               selectors, selector_count, top_k,
                                               differential_linear != 0, true, tail_key_count,
                                               out_top_entries, out_zero_survivors,
                                               zero_words_per_selector, v2_top_k,
                                               out_v2_entries, out_v2_counts);
        default:
            return FWHT_ERROR_INVALID_ARGUMENT;
    }
}

} /* extern "C" */
