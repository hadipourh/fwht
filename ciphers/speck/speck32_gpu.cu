/*
 * Speck32 exact-analysis GPU pipeline helpers
 *
 * Keeps Speck linear and differential-linear sweep pipelines on device:
 * table/histogram synthesis -> FWHT -> normalization -> RMS/top-k reduction.
 */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "fwht_cuda.h"
#include "speck32_exact.h"

#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

struct SpeckGpuCandidate {
    uint32_t mask;
    double value;
    double score;
};

typedef speck32_exact_v2_entry_t SpeckGpuV2Candidate;

typedef speck32_exact_zero_entry_t SpeckGpuZeroCandidate;

struct speck32_exact_gpu_context {
    size_t spectrum_length;
    size_t max_chunk_size;
    size_t max_top_k;
    int gpu_device;

    int sm_count;
    unsigned int max_grid_x;

    cudaStream_t stream;
    bool stream_created;

    uint16_t* d_round_keys;
    size_t d_round_keys_capacity;

    uint32_t* d_codebook;
    size_t d_codebook_capacity;
    bool codebook_ready;
    bool codebook_inverse;

    uint32_t* d_fixed_values;
    size_t d_fixed_values_capacity;

    double* d_spectra;
    size_t d_spectra_capacity;

    uint32_t* d_dl_pair_counts;
    size_t d_dl_pair_counts_capacity;

    double* d_rms_accum;
    size_t d_rms_accum_capacity;
    float* d_stable_mean_abs;
    size_t d_stable_mean_abs_capacity;
    float* d_stable_m2_abs;
    size_t d_stable_m2_abs_capacity;
    uint8_t* d_correlation_sign_states;
    size_t d_correlation_sign_states_capacity;

    uint64_t* d_zero_survivors;
    size_t d_zero_survivors_capacity;
    uint8_t* d_min_walsh_v2;
    size_t d_min_walsh_v2_capacity;
    uint8_t* d_key_count_at_min_v2;
    size_t d_key_count_at_min_v2_capacity;

    uint64_t* d_ddt_zero_survivors;
    size_t d_ddt_zero_survivors_capacity;
    uint8_t* d_ddt_min_v2;
    size_t d_ddt_min_v2_capacity;
    uint8_t* d_ddt_key_count_at_min_v2;
    size_t d_ddt_key_count_at_min_v2_capacity;

    SpeckGpuZeroCandidate* d_ddt_zero_stage;
    size_t d_ddt_zero_stage_capacity;
    SpeckGpuZeroCandidate* d_ddt_zero_per_selector;
    size_t d_ddt_zero_per_selector_capacity;
    SpeckGpuZeroCandidate* d_ddt_zero_entries;
    size_t d_ddt_zero_entries_capacity;
    uint64_t* d_ddt_zero_counts;
    size_t d_ddt_zero_counts_capacity;

    SpeckGpuV2Candidate* d_v2_stage;
    size_t d_v2_stage_capacity;
    SpeckGpuV2Candidate* d_v2_per_selector;
    size_t d_v2_per_selector_capacity;
    SpeckGpuV2Candidate* d_v2_entries;
    size_t d_v2_entries_capacity;

    speck32_exact_top_entry_t* d_top_entries;
    size_t d_top_entries_capacity;

    SpeckGpuCandidate* d_top_stage;
    size_t d_top_stage_capacity;
    unsigned int top_stage_blocks;

    long long* d_scalar_sum;
    size_t d_scalar_sum_capacity;

    speck32_exact_top_entry_t* h_top_entries;
    size_t h_top_entries_capacity;
    bool h_top_entries_pinned;
};

namespace {

constexpr unsigned int kThreadsPerBlock = 256u;
constexpr unsigned int kTopKMax = 64u;
constexpr unsigned int kV2TopKMax = 256u;
constexpr unsigned int kDlSharedHashSize = 4096u;
constexpr double kNormalization = 1.0 / 4294967296.0;
constexpr double kStableScale = 65536.0;
constexpr uint64_t kSpeckBlockDomainSize = UINT64_C(1) << 32;
constexpr unsigned int kSpeckCubeThreads = 256u;
constexpr unsigned int kSpeckCubeMaxBlocks = 4096u;
constexpr uint8_t kSpeckIntegralV2Unseen = UINT8_C(0xfe);

enum SpeckDiscoveryMode {
    kSpeckDiscoveryRms = 0,
    kSpeckDiscoveryStable = 1,
    kSpeckDiscoveryLowerTail = 2
};

static bool speck32_use_legacy_dl_shared_hash(void) {
    static int use_shared_hash = -1;
    if (use_shared_hash < 0) {
        const char* mode = getenv("FWHT_DL_HISTOGRAM_MODE");
        use_shared_hash = mode != NULL && strcmp(mode, "shared") == 0;
        fprintf(stderr, "[libfwht] SPECK32 DL histogram: %s\n",
                use_shared_hash ? "legacy shared hash" : "direct global atomics");
    }
    return use_shared_hash != 0;
}

static fwht_status_t speck32_gpu_report(cudaError_t err, const char* file, int line) {
    fprintf(stderr, "Speck32 GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(err));
    return FWHT_ERROR_CUDA;
}

#define SPECK32_GPU_CUDA_CHECK(call)                                                   \
    do {                                                                                \
        cudaError_t speck32_gpu_err__ = (call);                                         \
        if (speck32_gpu_err__ != cudaSuccess) {                                         \
            return speck32_gpu_report(speck32_gpu_err__, __FILE__, __LINE__);          \
        }                                                                               \
    } while (0)

#define SPECK32_GPU_CUDA_CHECK_STATUS(call, status_var)                                 \
    do {                                                                                 \
        cudaError_t speck32_gpu_err__ = (call);                                          \
        if (speck32_gpu_err__ != cudaSuccess) {                                          \
            status_var = speck32_gpu_report(speck32_gpu_err__, __FILE__, __LINE__);     \
            goto cleanup;                                                                \
        }                                                                                \
    } while (0)

static bool speck32_is_power_of_2(size_t n) {
    return n != 0u && (n & (n - 1u)) == 0u;
}

static bool speck32_rounds_supported(unsigned int rounds) {
    return rounds >= 1u && rounds <= SPECK32_EXACT_MAX_ROUNDS;
}

static uint16_t speck32_rotl16_host(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return static_cast<uint16_t>((value << amount) | (value >> (16u - amount)));
}

static uint16_t speck32_rotr16_host(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return static_cast<uint16_t>((value >> amount) | (value << (16u - amount)));
}

static int speck32_init_round_keys_from_le64(uint64_t master_key,
                                              unsigned int rounds,
                                              uint16_t out_round_keys[SPECK32_EXACT_MAX_ROUNDS]) {
    uint16_t key_words[4];
    uint16_t l_schedule[SPECK32_EXACT_MAX_ROUNDS + 3u];
    unsigned int round_index;

    if (!speck32_rounds_supported(rounds) || out_round_keys == NULL) {
        return 0;
    }

    for (round_index = 0u; round_index < 4u; ++round_index) {
        key_words[round_index] = static_cast<uint16_t>((master_key >> (16u * round_index)) & 0xFFFFu);
    }

    out_round_keys[0] = key_words[0];
    l_schedule[0] = key_words[1];
    l_schedule[1] = key_words[2];
    l_schedule[2] = key_words[3];

    for (round_index = 0u; round_index + 1u < rounds; ++round_index) {
        uint16_t x = l_schedule[round_index];
        uint16_t y = out_round_keys[round_index];

        x = speck32_rotr16_host(x, 7u);
        x = static_cast<uint16_t>(x + y);
        x ^= static_cast<uint16_t>(round_index);
        y = static_cast<uint16_t>(speck32_rotl16_host(y, 2u) ^ x);

        l_schedule[round_index + 3u] = x;
        out_round_keys[round_index + 1u] = y;
    }

    return 1;
}

__device__ __forceinline__ uint16_t speck32_rotl16_device(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return static_cast<uint16_t>((value << amount) | (value >> (16u - amount)));
}

__device__ __forceinline__ uint16_t speck32_rotr16_device(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return static_cast<uint16_t>((value >> amount) | (value << (16u - amount)));
}

__device__ __forceinline__ uint32_t speck32_encrypt_device(const uint16_t* round_keys,
                                                            unsigned int rounds,
                                                            uint32_t plaintext) {
    uint16_t y = static_cast<uint16_t>(plaintext & 0xFFFFu);
    uint16_t x = static_cast<uint16_t>(plaintext >> 16);

    for (unsigned int round_index = 0u; round_index < rounds; ++round_index) {
        x = speck32_rotr16_device(x, 7u);
        x = static_cast<uint16_t>(x + y);
        x ^= round_keys[round_index];
        y = static_cast<uint16_t>(speck32_rotl16_device(y, 2u) ^ x);
    }

    return static_cast<uint32_t>(y) | (static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ uint32_t speck32_decrypt_device(const uint16_t* round_keys,
                                                            unsigned int rounds,
                                                            uint32_t ciphertext) {
    uint16_t y = static_cast<uint16_t>(ciphertext & 0xFFFFu);
    uint16_t x = static_cast<uint16_t>(ciphertext >> 16);

    for (unsigned int round_index = rounds; round_index > 0u; --round_index) {
        y = speck32_rotr16_device(static_cast<uint16_t>(y ^ x), 2u);
        x = speck32_rotl16_device(static_cast<uint16_t>((x ^ round_keys[round_index - 1u]) - y), 7u);
    }

    return static_cast<uint32_t>(y) | (static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ uint64_t speck32_expand_zero_bit_device(uint64_t compressed_value,
                                                                    unsigned int zero_bit_index) {
    const uint64_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

template <bool Inverse>
__global__ void speck32_codebook_kernel(const uint16_t* round_keys,
                                        unsigned int rounds,
                                        uint32_t* codebook,
                                        uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const uint32_t point = static_cast<uint32_t>(idx);
        codebook[static_cast<size_t>(idx)] = Inverse
            ? speck32_decrypt_device(round_keys, rounds, point)
            : speck32_encrypt_device(round_keys, rounds, point);
        idx += stride;
    }
}

template <bool FixedInputSide, bool UseCodebook>
__global__ void speck32_linear_fill_kernel(const uint16_t* round_keys,
                                           unsigned int rounds,
                                           const uint32_t* codebook,
                                           const uint32_t* fixed_masks,
                                           uint64_t n,
                                           double* spectra) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const uint32_t fixed_mask = fixed_masks[spectrum_index];
    double* spectrum = spectra + spectrum_index * static_cast<size_t>(n);

    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const uint32_t point = static_cast<uint32_t>(idx);
        uint32_t value;

        if (FixedInputSide) {
            value = UseCodebook
                ? codebook[static_cast<size_t>(idx)]
                : speck32_decrypt_device(round_keys, rounds, point);
        } else {
            value = UseCodebook
                ? codebook[static_cast<size_t>(idx)]
                : speck32_encrypt_device(round_keys, rounds, point);
        }

        const unsigned int bit = __popc(value & fixed_mask) & 1u;
        spectrum[static_cast<size_t>(idx)] = bit ? -1.0 : 1.0;
        idx += stride;
    }
}

template <bool UseCodebook, bool UseSharedHash>
__global__ void speck32_dl_histogram_kernel(const uint16_t* round_keys,
                                            unsigned int rounds,
                                            const uint32_t* codebook,
                                            const uint32_t* input_differences,
                                            uint64_t n,
                                            uint32_t* pair_histograms) {
    __shared__ uint32_t local_keys[kDlSharedHashSize];
    __shared__ uint32_t local_counts[kDlSharedHashSize];

    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const uint32_t input_difference = input_differences[spectrum_index];
    uint32_t* pair_histogram = pair_histograms + spectrum_index * static_cast<size_t>(n);
    const uint64_t pair_count_64 = n >> 1u;
    const uint32_t pair_count = static_cast<uint32_t>(pair_count_64);

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            pair_histogram[0] = pair_count;
        }
        return;
    }

    if constexpr (UseSharedHash) {
        for (unsigned int i = threadIdx.x; i < kDlSharedHashSize; i += blockDim.x) {
            local_keys[i] = 0xFFFFFFFFu;
            local_counts[i] = 0u;
        }
        __syncthreads();
    }

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (pair_index < pair_count_64) {
        const uint64_t left_point = speck32_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_point = left_point ^ static_cast<uint64_t>(input_difference);

        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(left_point)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_point));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(right_point)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_point));
        const uint32_t derivative = left ^ right;

        if constexpr (UseSharedHash) {
            const uint32_t hash_seed = derivative * 2654435761u;
            bool inserted = false;
            for (uint32_t probe = 0u; probe < kDlSharedHashSize; ++probe) {
                const uint32_t slot = (hash_seed + probe) & (kDlSharedHashSize - 1u);
                const uint32_t prev = atomicCAS(&local_keys[slot], 0xFFFFFFFFu, derivative);
                if (prev == 0xFFFFFFFFu || prev == derivative) {
                    atomicAdd(&local_counts[slot], 1u);
                    inserted = true;
                    break;
                }
            }

            if (!inserted) {
                atomicAdd(pair_histogram + static_cast<size_t>(derivative), 1u);
            }
        } else {
            atomicAdd(pair_histogram + static_cast<size_t>(derivative), 1u);
        }

        pair_index += stride;
    }

    if constexpr (UseSharedHash) {
        __syncthreads();
        for (unsigned int i = threadIdx.x; i < kDlSharedHashSize; i += blockDim.x) {
            const uint32_t key = local_keys[i];
            if (key != 0xFFFFFFFFu) {
                atomicAdd(pair_histogram + static_cast<size_t>(key), local_counts[i]);
            }
        }
    }
}

template <bool UseCodebook>
__global__ void speck32_dl_full_histogram_kernel(const uint16_t* round_keys,
                                                  unsigned int rounds,
                                                  const uint32_t* codebook,
                                                  uint32_t input_difference,
                                                  uint64_t n,
                                                  double* histogram) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            histogram[0] = static_cast<double>(n);
        }
        return;
    }

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    while (pair_index < (n >> 1u)) {
        const uint64_t left_index = speck32_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_index = left_index ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(left_index)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_index));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(right_index)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_index));

        atomicAdd(histogram + static_cast<size_t>(left ^ right), 2.0);
        pair_index += stride;
    }
}

template <bool UseCodebook>
__global__ void speck32_dl_direct_histogram_kernel(const uint16_t* round_keys,
                                                    unsigned int rounds,
                                                    const uint32_t* codebook,
                                                    const uint32_t* input_differences,
                                                    uint64_t n,
                                                    double* histograms) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const uint32_t input_difference = input_differences[spectrum_index];
    double* histogram = histograms + spectrum_index * static_cast<size_t>(n);
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            histogram[0] = static_cast<double>(n);
        }
        return;
    }

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    while (pair_index < (n >> 1u)) {
        const uint64_t left_index = speck32_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_index = left_index ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(left_index)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_index));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(right_index)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_index));

        atomicAdd(histogram + static_cast<size_t>(left ^ right), 2.0);
        pair_index += stride;
    }
}

template <bool UseCodebook, bool UseSharedHash>
__global__ void speck32_boomerang_linear_histogram_kernel(
    const uint16_t* round_keys,
    unsigned int rounds,
    const uint32_t* codebook,
    const uint32_t* input_differences,
    const uint32_t* output_differences,
    uint64_t n,
    uint32_t* pair_histograms) {
    __shared__ uint32_t local_keys[kDlSharedHashSize];
    __shared__ uint32_t local_counts[kDlSharedHashSize];

    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const uint32_t input_difference = input_differences[spectrum_index];
    const uint32_t output_difference = output_differences[spectrum_index];
    uint32_t* pair_histogram = pair_histograms + spectrum_index * static_cast<size_t>(n);
    const uint64_t pair_count_64 = n >> 1u;
    const uint32_t pair_count = static_cast<uint32_t>(pair_count_64);

    if (input_difference == 0u || output_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            pair_histogram[0] = pair_count;
        }
        return;
    }

    if constexpr (UseSharedHash) {
        for (unsigned int i = threadIdx.x; i < kDlSharedHashSize; i += blockDim.x) {
            local_keys[i] = 0xFFFFFFFFu;
            local_counts[i] = 0u;
        }
        __syncthreads();
    }

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (pair_index < pair_count_64) {
        const uint64_t left_plaintext = speck32_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_plaintext = left_plaintext ^ static_cast<uint64_t>(input_difference);
        const uint32_t left_ciphertext = UseCodebook
            ? codebook[static_cast<size_t>(left_plaintext)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_plaintext));
        const uint32_t right_ciphertext = UseCodebook
            ? codebook[static_cast<size_t>(right_plaintext)]
            : speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_plaintext));
        const uint32_t returned_left = speck32_decrypt_device(
            round_keys, rounds, left_ciphertext ^ output_difference);
        const uint32_t returned_right = speck32_decrypt_device(
            round_keys, rounds, right_ciphertext ^ output_difference);
        const uint32_t error = returned_left ^ returned_right ^ input_difference;

        if constexpr (UseSharedHash) {
            const uint32_t hash_seed = error * 2654435761u;
            bool inserted = false;

            for (uint32_t probe = 0u; probe < kDlSharedHashSize; ++probe) {
                const uint32_t slot = (hash_seed + probe) & (kDlSharedHashSize - 1u);
                const uint32_t previous = atomicCAS(&local_keys[slot], 0xFFFFFFFFu, error);
                if (previous == 0xFFFFFFFFu || previous == error) {
                    atomicAdd(&local_counts[slot], 1u);
                    inserted = true;
                    break;
                }
            }
            if (!inserted) {
                atomicAdd(pair_histogram + static_cast<size_t>(error), 1u);
            }
        } else {
            atomicAdd(pair_histogram + static_cast<size_t>(error), 1u);
        }
        pair_index += stride;
    }

    if constexpr (UseSharedHash) {
        __syncthreads();
        for (unsigned int i = threadIdx.x; i < kDlSharedHashSize; i += blockDim.x) {
            if (local_keys[i] != 0xFFFFFFFFu) {
                atomicAdd(pair_histogram + static_cast<size_t>(local_keys[i]), local_counts[i]);
            }
        }
    }
}

static void speck32_launch_boomerang_linear_histogram(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    int use_codebook,
    const uint32_t* input_differences,
    const uint32_t* output_differences,
    uint64_t n,
    size_t difference_count,
    unsigned int grid_x) {
    const bool use_shared_hash = speck32_use_legacy_dl_shared_hash();
    const dim3 grid(grid_x, static_cast<unsigned int>(difference_count));

    if (use_codebook && use_shared_hash) {
        speck32_boomerang_linear_histogram_kernel<true, true><<<grid, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, rounds, ctx->d_codebook, input_differences,
            output_differences, n, ctx->d_dl_pair_counts);
    } else if (use_codebook) {
        speck32_boomerang_linear_histogram_kernel<true, false><<<grid, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, rounds, ctx->d_codebook, input_differences,
            output_differences, n, ctx->d_dl_pair_counts);
    } else if (use_shared_hash) {
        speck32_boomerang_linear_histogram_kernel<false, true><<<grid, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, rounds, NULL, input_differences,
            output_differences, n, ctx->d_dl_pair_counts);
    } else {
        speck32_boomerang_linear_histogram_kernel<false, false><<<grid, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, rounds, NULL, input_differences,
            output_differences, n, ctx->d_dl_pair_counts);
    }
}

__global__ void speck32_dl_expand_pair_counts_kernel(const uint32_t* pair_histograms,
                                                      uint64_t n,
                                                      size_t batch,
                                                      double* histograms) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) {
        return;
    }

    const uint32_t* src = pair_histograms + spectrum_index * static_cast<size_t>(n);
    double* dst = histograms + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        dst[static_cast<size_t>(idx)] = 2.0 * static_cast<double>(src[static_cast<size_t>(idx)]);
        idx += stride;
    }
}

__global__ void speck32_scale_kernel(double* spectra,
                                     uint64_t n,
                                     size_t batch,
                                     double factor) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) {
        return;
    }

    double* spectrum = spectra + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        spectrum[static_cast<size_t>(idx)] *= factor;
        idx += stride;
    }
}

__global__ void speck32_auxiliary_initialize_zero_kernel(uint64_t* zero_survivors,
                                                          size_t words_per_selector,
                                                          size_t batch) {
    const size_t selector = static_cast<size_t>(blockIdx.y);
    size_t word = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

    if (selector >= batch) {
        return;
    }
    while (word < words_per_selector) {
        zero_survivors[selector * words_per_selector + word] = UINT64_MAX;
        word += stride;
    }
}

__global__ void speck32_auxiliary_initialize_v2_kernel(uint8_t* min_walsh_v2,
                                                        uint8_t* key_count_at_min_v2,
                                                        uint64_t n,
                                                        size_t batch) {
    const size_t selector = static_cast<size_t>(blockIdx.y);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector >= batch) {
        return;
    }

    uint8_t* min_values = min_walsh_v2 + selector * static_cast<size_t>(n);
    uint8_t* counts = key_count_at_min_v2 + selector * static_cast<size_t>(n);
    while (index < n) {
        min_values[static_cast<size_t>(index)] = UINT8_MAX;
        counts[static_cast<size_t>(index)] = 0u;
        index += stride;
    }
}

__global__ void speck32_auxiliary_update_kernel(uint64_t* zero_survivors,
                                                 size_t words_per_selector,
                                                 uint8_t* min_walsh_v2,
                                                 uint8_t* key_count_at_min_v2,
                                                 const double* raw_spectra,
                                                 uint64_t n,
                                                 size_t batch) {
    const size_t selector = static_cast<size_t>(blockIdx.y);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector >= batch) {
        return;
    }

    uint64_t* zero_words = zero_survivors + selector * words_per_selector;
    uint8_t* min_values = min_walsh_v2 + selector * static_cast<size_t>(n);
    uint8_t* counts = key_count_at_min_v2 + selector * static_cast<size_t>(n);
    const double* spectrum = raw_spectra + selector * static_cast<size_t>(n);

    while (index < n) {
        if (index != 0u) {
            const long long signed_walsh = static_cast<long long>(spectrum[static_cast<size_t>(index)]);
            if (signed_walsh != 0LL) {
                const unsigned long long magnitude = signed_walsh < 0LL
                    ? static_cast<unsigned long long>(-signed_walsh)
                    : static_cast<unsigned long long>(signed_walsh);
                const uint8_t floor = static_cast<uint8_t>(__ffsll(static_cast<long long>(magnitude)) - 1);
                const size_t value_index = static_cast<size_t>(index);
                const uint8_t previous_floor = min_values[value_index];

                atomicAnd(reinterpret_cast<unsigned long long*>(zero_words + index / 64u),
                          ~(UINT64_C(1) << (index & 63u)));
                if (floor < previous_floor) {
                    min_values[value_index] = floor;
                    counts[value_index] = 1u;
                } else if (floor == previous_floor) {
                    counts[value_index] = static_cast<uint8_t>(counts[value_index] + 1u);
                }
            }
        }
        index += stride;
    }
}

__global__ void speck32_ddt_auxiliary_update_kernel(uint64_t* zero_survivors,
                                                     size_t words_per_selector,
                                                     uint8_t* min_ddt_v2,
                                                     uint8_t* key_count_at_min_ddt_v2,
                                                     const uint32_t* pair_histograms,
                                                     uint64_t n,
                                                     size_t batch) {
    const size_t selector = static_cast<size_t>(blockIdx.y);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector >= batch) {
        return;
    }

    uint64_t* zero_words = zero_survivors != NULL
        ? zero_survivors + selector * words_per_selector : NULL;
    uint8_t* floors = min_ddt_v2 != NULL
        ? min_ddt_v2 + selector * static_cast<size_t>(n) : NULL;
    uint8_t* counts = key_count_at_min_ddt_v2 != NULL
        ? key_count_at_min_ddt_v2 + selector * static_cast<size_t>(n) : NULL;
    const uint32_t* pair_counts = pair_histograms + selector * static_cast<size_t>(n);

    while (index < n) {
        if (index != 0u) {
            const uint32_t pair_count = pair_counts[static_cast<size_t>(index)];

            if (pair_count != 0u) {
                if (zero_words != NULL) {
                    atomicAnd(reinterpret_cast<unsigned long long*>(zero_words + index / 64u),
                              ~(UINT64_C(1) << (index & 63u)));
                }
                if (floors != NULL) {
                    const uint8_t floor = static_cast<uint8_t>(__ffs(static_cast<int>(pair_count)));
                    const size_t value_index = static_cast<size_t>(index);
                    const uint8_t previous_floor = floors[value_index];

                    if (floor < previous_floor) {
                        floors[value_index] = floor;
                        counts[value_index] = 1u;
                    } else if (floor == previous_floor) {
                        counts[value_index] = static_cast<uint8_t>(counts[value_index] + 1u);
                    }
                }
            }
        }
        index += stride;
    }
}

__global__ void speck32_accumulate_squared_kernel(double* accum,
                                                  const double* spectra,
                                                  uint64_t n,
                                                  size_t batch) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) {
        return;
    }

    double* dst = accum + spectrum_index * static_cast<size_t>(n);
    const double* src = spectra + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const double value = src[static_cast<size_t>(idx)];
        dst[static_cast<size_t>(idx)] += value * value;
        idx += stride;
    }
}

__global__ void speck32_finalize_rms_kernel(double* spectra,
/*

                                            __global__ void speck32_accumulate_stable_kernel(float* mean_abs,
                                                                                             float* m2_abs,
                                                                                             const double* spectra,
                                                                                             uint64_t n,
                                                                                             size_t batch,
                                                                                             size_t sample_count) {
                                                const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
                                                if (spectrum_index >= batch) {
                                                    return;
                                                }

                                                float* mean = mean_abs + spectrum_index * static_cast<size_t>(n);
                                                float* m2 = m2_abs + spectrum_index * static_cast<size_t>(n);
                                                const double* src = spectra + spectrum_index * static_cast<size_t>(n);
                                                uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                                                const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

                                                while (idx < n) {
                                                    const size_t value_index = static_cast<size_t>(idx);
                                                    const float value = static_cast<float>(fabs(src[value_index]) * kNormalization * kStableScale);
                                                    const float previous_mean = mean[value_index];
                                                    const float delta = value - previous_mean;
                                                    const float next_mean = previous_mean + delta / static_cast<float>(sample_count);

                                                    mean[value_index] = next_mean;
                                                    m2[value_index] += delta * (value - next_mean);
                                                    idx += stride;
                                                }
                                            }

                                            __global__ void speck32_finalize_stable_kernel(double* scores,
                                                                                            const float* mean_abs,
                                                                                            const float* m2_abs,
                                                                                            uint64_t n,
                                                                                            size_t batch,
                                                                                            size_t key_count) {
                                                const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
                                                if (spectrum_index >= batch) {
                                                    return;
                                                }

                                                double* dst = scores + spectrum_index * static_cast<size_t>(n);
                                                const float* mean = mean_abs + spectrum_index * static_cast<size_t>(n);
                                                const float* m2 = m2_abs + spectrum_index * static_cast<size_t>(n);
                                                uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                                                const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

                                                while (idx < n) {
                                                    const size_t value_index = static_cast<size_t>(idx);
                                                    const double mean_value = static_cast<double>(mean[value_index]) / kStableScale;
                                                    const double stddev_value = sqrt(m2[value_index] > 0.0f
                                                        ? static_cast<double>(m2[value_index]) / static_cast<double>(key_count - 1u)
                                                        : 0.0) / kStableScale;

                                                    dst[value_index] = mean_value - stddev_value;
                                                    idx += stride;
                                                }
                                            }

                                            __global__ void speck32_decorate_stable_top_entries_kernel(speck32_exact_top_entry_t* entries,
                                                                                                        const float* mean_abs,
                                                                                                        const float* m2_abs,
                                                                                                        size_t top_k,
                                                                                                        size_t batch,
                                                                                                        size_t key_count) {
                                                const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                                                const size_t entry_count = batch * top_k;

                                                if (entry_index < entry_count) {
                                                    speck32_exact_top_entry_t* entry = entries + entry_index;
                                                    const size_t spectrum_index = entry_index / top_k;
                                                    const size_t value_index = static_cast<size_t>(entry->mask);
                                                    const float mean = mean_abs[spectrum_index * static_cast<size_t>(kSpeckBlockDomainSize) + value_index];
                                                    const float m2 = m2_abs[spectrum_index * static_cast<size_t>(kSpeckBlockDomainSize) + value_index];

                                                    entry->mean_abs = static_cast<double>(mean) / kStableScale;
                                                    entry->stddev_abs = sqrt(m2 > 0.0f
                                                        ? static_cast<double>(m2) / static_cast<double>(key_count - 1u)
                                                        : 0.0) / kStableScale;
                                                }
                                            }
*/
                                            const double* accum,
                                            uint64_t n,
                                            size_t batch,
                                            double inv_key_count,
                                            double output_scale) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) {
        return;
    }

    double* dst = spectra + spectrum_index * static_cast<size_t>(n);
    const double* src = accum + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        dst[static_cast<size_t>(idx)] = sqrt(src[static_cast<size_t>(idx)] * inv_key_count) * output_scale;
        idx += stride;
    }
}

__global__ void speck32_accumulate_stable_kernel(float* mean_abs,
                                                 float* m2_abs,
                                                 const double* spectra,
                                                 uint64_t n,
                                                 size_t batch,
                                                 size_t sample_count) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) return;
    float* mean = mean_abs + spectrum_index * static_cast<size_t>(n);
    float* m2 = m2_abs + spectrum_index * static_cast<size_t>(n);
    const double* src = spectra + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (idx < n) {
        const size_t value_index = static_cast<size_t>(idx);
        const float value = static_cast<float>(fabs(src[value_index]) * kNormalization * kStableScale);
        const float delta = value - mean[value_index];
        const float next_mean = mean[value_index] + delta / static_cast<float>(sample_count);
        mean[value_index] = next_mean;
        m2[value_index] += delta * (value - next_mean);
        idx += stride;
    }
}

__global__ void speck32_initialize_lower_tail_kernel(float* lower_tail,
                                                      uint64_t n,
                                                      size_t batch,
                                                      size_t tail_key_count) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const size_t batch_elements = batch * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (spectrum_index >= batch) return;
    while (idx < n) {
        const size_t value_index = spectrum_index * static_cast<size_t>(n) + static_cast<size_t>(idx);
        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            lower_tail[tail_index * batch_elements + value_index] = FLT_MAX;
        }
        idx += stride;
    }
}

__global__ void speck32_accumulate_lower_tail_kernel(float* lower_tail,
                                                      const double* spectra,
                                                      uint64_t n,
                                                      size_t batch,
                                                      size_t tail_key_count) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const size_t batch_elements = batch * static_cast<size_t>(n);
    const double* src = spectra + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (spectrum_index >= batch) return;
    while (idx < n) {
        const size_t value_index = spectrum_index * static_cast<size_t>(n) + static_cast<size_t>(idx);
        float displaced = static_cast<float>(fabs(src[static_cast<size_t>(idx)]) *
                                             kNormalization * kStableScale);
        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            float* slot = lower_tail + tail_index * batch_elements + value_index;
            const float retained = *slot;
            if (displaced < retained) {
                *slot = displaced;
                displaced = retained;
            }
        }
        idx += stride;
    }
}

__global__ void speck32_accumulate_correlation_signs_kernel(uint8_t* sign_states,
                                                             const double* spectra,
                                                             uint64_t n,
                                                             size_t sample_count) {
    uint64_t byte_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t byte_count = n / 4u;

    while (byte_index < byte_count) {
        uint8_t packed = sample_count == 1u ? 0u : sign_states[byte_index];

        for (unsigned int offset = 0u; offset < 4u; ++offset) {
            const double value = spectra[byte_index * 4u + offset];
            const uint8_t observed = value > 0.0
                ? SPECK32_EXACT_CORRELATION_SIGN_POSITIVE
                : value < 0.0 ? SPECK32_EXACT_CORRELATION_SIGN_NEGATIVE
                              : SPECK32_EXACT_CORRELATION_SIGN_MIXED;
            const unsigned int shift = offset * 2u;
            const uint8_t previous = static_cast<uint8_t>((packed >> shift) & 0x3u);
            const uint8_t combined = sample_count == 1u || previous == observed
                ? observed
                : SPECK32_EXACT_CORRELATION_SIGN_MIXED;

            packed = static_cast<uint8_t>((packed & ~(0x3u << shift)) | (combined << shift));
        }
        sign_states[byte_index] = packed;
        byte_index += stride;
    }
}

__global__ void speck32_finalize_stable_kernel(double* scores,
                                                const float* mean_abs,
                                                const float* m2_abs,
                                                uint64_t n,
                                                size_t batch,
                                                size_t key_count) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (spectrum_index >= batch) return;
    double* dst = scores + spectrum_index * static_cast<size_t>(n);
    const float* mean = mean_abs + spectrum_index * static_cast<size_t>(n);
    const float* m2 = m2_abs + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (idx < n) {
        const size_t value_index = static_cast<size_t>(idx);
        const double mean_value = static_cast<double>(mean[value_index]) / kStableScale;
        const double stddev_value = sqrt(m2[value_index] > 0.0f
            ? static_cast<double>(m2[value_index]) / static_cast<double>(key_count - 1u) : 0.0) / kStableScale;
        dst[value_index] = mean_value - stddev_value;
        idx += stride;
    }
}

__global__ void speck32_finalize_lower_tail_kernel(double* scores,
                                                    const float* lower_tail,
                                                    uint64_t n,
                                                    size_t batch,
                                                    size_t tail_key_count) {
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    const size_t batch_elements = batch * static_cast<size_t>(n);
    double* dst = scores + spectrum_index * static_cast<size_t>(n);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (spectrum_index >= batch) return;
    while (idx < n) {
        const size_t value_index = spectrum_index * static_cast<size_t>(n) + static_cast<size_t>(idx);
        double sum = 0.0;
        for (size_t tail_index = 0u; tail_index < tail_key_count; ++tail_index) {
            sum += static_cast<double>(lower_tail[tail_index * batch_elements + value_index]);
        }
        dst[static_cast<size_t>(idx)] = sum / static_cast<double>(tail_key_count) / kStableScale;
        idx += stride;
    }
}

__global__ void speck32_decorate_stable_top_entries_kernel(speck32_exact_top_entry_t* entries,
                                                            const float* mean_abs,
                                                            const float* m2_abs,
                                                            uint64_t n,
                                                            size_t top_k,
                                                            size_t batch,
                                                            size_t key_count) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (entry_index < batch * top_k) {
        speck32_exact_top_entry_t* entry = entries + entry_index;
        const size_t spectrum_index = entry_index / top_k;
        const size_t value_index = static_cast<size_t>(entry->mask);
        const float mean = mean_abs[spectrum_index * static_cast<size_t>(n) + value_index];
        const float m2 = m2_abs[spectrum_index * static_cast<size_t>(n) + value_index];
        entry->mean_abs = static_cast<double>(mean) / kStableScale;
        entry->stddev_abs = sqrt(m2 > 0.0f
            ? static_cast<double>(m2) / static_cast<double>(key_count - 1u) : 0.0) / kStableScale;
    }
}

__global__ void speck32_decorate_top_entry_signs_kernel(speck32_exact_top_entry_t* entries,
                                                         const uint8_t* sign_states,
                                                         size_t top_k) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (entry_index < top_k) {
        const uint32_t mask = entries[entry_index].mask;
        const uint8_t packed = sign_states[static_cast<size_t>(mask) / 4u];
        const uint8_t sign = static_cast<uint8_t>((packed >> ((mask % 4u) * 2u)) & 0x3u);

        entries[entry_index].sign = sign <= SPECK32_EXACT_CORRELATION_SIGN_MIXED
            ? sign
            : SPECK32_EXACT_CORRELATION_SIGN_MIXED;
    }
}

__device__ __forceinline__ void speck32_topk_insert(double score,
                                                    double value,
                                                    uint32_t mask,
                                                    double* scores,
                                                    double* values,
                                                    uint32_t* masks,
                                                    unsigned int top_k) {
    if (top_k == 0u || score <= scores[top_k - 1u]) {
        return;
    }

    scores[top_k - 1u] = score;
    values[top_k - 1u] = value;
    masks[top_k - 1u] = mask;

    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (scores[index] <= scores[index - 1]) {
            break;
        }

        const double tmp_score = scores[index - 1];
        const double tmp_value = values[index - 1];
        const uint32_t tmp_mask = masks[index - 1];

        scores[index - 1] = scores[index];
        values[index - 1] = values[index];
        masks[index - 1] = masks[index];

        scores[index] = tmp_score;
        values[index] = tmp_value;
        masks[index] = tmp_mask;
    }
}


__device__ __forceinline__ bool speck32_candidate_better(double lhs_score,
                                                          uint32_t lhs_mask,
                                                          double rhs_score,
                                                          uint32_t rhs_mask) {
    return lhs_score > rhs_score || (lhs_score == rhs_score && lhs_mask < rhs_mask);
}

__device__ __forceinline__ void speck32_block_sort_candidates(double* scores,
                                                               double* values,
                                                               uint32_t* masks) {
    const unsigned int index = threadIdx.x;
    for (unsigned int size = 2u; size <= kThreadsPerBlock; size <<= 1u) {
        for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const unsigned int partner = index ^ stride;
            if (partner > index) {
                const bool descending = (index & size) == 0u;
                const bool partner_better = speck32_candidate_better(
                    scores[partner], masks[partner], scores[index], masks[index]);
                const bool index_better = speck32_candidate_better(
                    scores[index], masks[index], scores[partner], masks[partner]);
                if ((descending && partner_better) || (!descending && index_better)) {
                    const double score = scores[index];
                    const double value = values[index];
                    const uint32_t mask = masks[index];
                    scores[index] = scores[partner];
                    values[index] = values[partner];
                    masks[index] = masks[partner];
                    scores[partner] = score;
                    values[partner] = value;
                    masks[partner] = mask;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void speck32_topk_stage_filtered_kernel(const double* spectra,
                                                    uint64_t n,
                                                    size_t batch,
                                                    size_t top_k,
                                                    SpeckGpuCandidate* stage,
                                                    size_t stage_blocks,
                                                    bool exclude_zero_mask,
                                                    bool direct_score) {
    __shared__ double candidate_scores[kThreadsPerBlock];
    __shared__ double candidate_values[kThreadsPerBlock];
    __shared__ uint32_t candidate_masks[kThreadsPerBlock];
    __shared__ unsigned int candidate_count;
    __shared__ double filter_threshold;
    __shared__ double fallback_scores[kTopKMax];
    __shared__ double fallback_values[kTopKMax];
    __shared__ uint32_t fallback_masks[kTopKMax];
    __shared__ int lock_flag;

    const unsigned int k = static_cast<unsigned int>(top_k);
    const size_t spectrum_index = static_cast<size_t>(blockIdx.y);
    if (k == 0u || k > kTopKMax || spectrum_index >= batch) {
        return;
    }

    const double sentinel = direct_score ? -DBL_MAX : -1.0;
    const double* spectrum = spectra + spectrum_index * static_cast<size_t>(n);
    const uint64_t first_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t grid_stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    double local_score = sentinel;
    double local_value = 0.0;
    uint32_t local_mask = UINT32_MAX;
    for (uint64_t idx = first_idx; idx < n; idx += grid_stride) {
        const double value = spectrum[static_cast<size_t>(idx)];
        const double score = direct_score ? value : fabs(value);
        const uint32_t mask = static_cast<uint32_t>(idx);
        if ((!exclude_zero_mask || idx != 0u) &&
            speck32_candidate_better(score, mask, local_score, local_mask)) {
            local_score = score;
            local_value = value;
            local_mask = mask;
        }
    }

    candidate_scores[threadIdx.x] = local_score;
    candidate_values[threadIdx.x] = local_value;
    candidate_masks[threadIdx.x] = local_mask;
    __syncthreads();
    speck32_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);

    if (threadIdx.x == 0u) {
        filter_threshold = candidate_scores[k - 1u];
        candidate_count = 0u;
    }
    __syncthreads();

    for (uint64_t idx = first_idx; idx < n; idx += grid_stride) {
        const double value = spectrum[static_cast<size_t>(idx)];
        const double score = direct_score ? value : fabs(value);
        if ((!exclude_zero_mask || idx != 0u) && score >= filter_threshold) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kThreadsPerBlock) {
                candidate_scores[position] = score;
                candidate_values[position] = value;
                candidate_masks[position] = static_cast<uint32_t>(idx);
            }
        }
    }
    __syncthreads();

    if (candidate_count <= kThreadsPerBlock) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kThreadsPerBlock;
             index += blockDim.x) {
            candidate_scores[index] = sentinel;
            candidate_values[index] = 0.0;
            candidate_masks[index] = UINT32_MAX;
        }
        __syncthreads();
        speck32_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);
    } else {
        for (unsigned int index = threadIdx.x; index < k; index += blockDim.x) {
            fallback_scores[index] = sentinel;
            fallback_values[index] = 0.0;
            fallback_masks[index] = UINT32_MAX;
        }
        if (threadIdx.x == 0u) {
            lock_flag = 0;
        }
        __syncthreads();

        for (uint64_t idx = first_idx; idx < n; idx += grid_stride) {
            const double value = spectrum[static_cast<size_t>(idx)];
            const double score = direct_score ? value : fabs(value);
            if ((!exclude_zero_mask || idx != 0u) && score >= filter_threshold) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {
                }
                speck32_topk_insert(score,
                                    value,
                                    static_cast<uint32_t>(idx),
                                    fallback_scores,
                                    fallback_values,
                                    fallback_masks,
                                    k);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        __syncthreads();

        for (unsigned int index = threadIdx.x; index < k; index += blockDim.x) {
            candidate_scores[index] = fallback_scores[index];
            candidate_values[index] = fallback_values[index];
            candidate_masks[index] = fallback_masks[index];
        }
    }
    __syncthreads();

    const size_t out_base =
        (spectrum_index * stage_blocks + static_cast<size_t>(blockIdx.x)) * top_k;
    for (unsigned int index = threadIdx.x; index < k; index += blockDim.x) {
        stage[out_base + index].mask = candidate_masks[index];
        stage[out_base + index].value = candidate_values[index];
        stage[out_base + index].score = candidate_scores[index];
    }
}


__device__ __forceinline__ bool speck32_v2_candidate_is_valid(const SpeckGpuV2Candidate& candidate) {
    return candidate.min_walsh_v2 != UINT8_MAX;
}

__global__ void speck32_topk_merge_filtered_kernel(const SpeckGpuCandidate* stage,
                                          size_t stage_blocks,
                                          size_t top_k,
                                          size_t batch,
                                          speck32_exact_top_entry_t* out_top_entries,
                                          bool direct_score) {
    __shared__ double top_scores[kTopKMax];
    __shared__ double top_values[kTopKMax];
    __shared__ uint32_t top_masks[kTopKMax];
    __shared__ int lock_flag;
    __shared__ double filter_threshold;

    const unsigned int k = static_cast<unsigned int>(top_k);
    if (k == 0u || k > kTopKMax) {
        return;
    }

    for (unsigned int i = threadIdx.x; i < k; i += blockDim.x) {
        top_scores[i] = direct_score ? -DBL_MAX : -1.0;
        top_values[i] = 0.0;
        top_masks[i] = 0u;
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    const size_t spectrum_index = static_cast<size_t>(blockIdx.x);
    if (spectrum_index >= batch) {
        return;
    }

    const SpeckGpuCandidate* src = stage + spectrum_index * stage_blocks * top_k;
    const size_t candidate_count = stage_blocks * top_k;

    double local_score = direct_score ? -DBL_MAX : -1.0;
    double local_value = 0.0;
    uint32_t local_mask = 0u;
    for (size_t idx = threadIdx.x; idx < candidate_count; idx += blockDim.x) {
        const SpeckGpuCandidate candidate = src[idx];
        if (candidate.score > local_score) {
            local_score = candidate.score;
            local_value = candidate.value;
            local_mask = candidate.mask;
        }
    }

    while (atomicCAS(&lock_flag, 0, 1) != 0) {
    }
    speck32_topk_insert(local_score,
                        local_value,
                        local_mask,
                        top_scores,
                        top_values,
                        top_masks,
                        k);
    __threadfence_block();
    atomicExch(&lock_flag, 0);
    __syncthreads();

    if (threadIdx.x == 0u) {
        filter_threshold = top_scores[k - 1u];
        lock_flag = 0;
    }
    for (unsigned int i = threadIdx.x; i < k; i += blockDim.x) {
        top_scores[i] = direct_score ? -DBL_MAX : -1.0;
        top_values[i] = 0.0;
        top_masks[i] = 0u;
    }
    __syncthreads();

    for (size_t idx = threadIdx.x; idx < candidate_count; idx += blockDim.x) {
        const SpeckGpuCandidate candidate = src[idx];
        if (candidate.score >= filter_threshold) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            speck32_topk_insert(candidate.score,
                                candidate.value,
                                candidate.mask,
                                top_scores,
                                top_values,
                                top_masks,
                                k);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }

    __syncthreads();

    const size_t out_base = spectrum_index * top_k;
    for (unsigned int i = threadIdx.x; i < k; i += blockDim.x) {
        out_top_entries[out_base + i].mask = top_masks[i];
        out_top_entries[out_base + i].value = top_values[i];
        out_top_entries[out_base + i].score = top_scores[i];
        out_top_entries[out_base + i].mean_abs = 0.0;
        out_top_entries[out_base + i].stddev_abs = 0.0;
        out_top_entries[out_base + i].sign = SPECK32_EXACT_CORRELATION_SIGN_MIXED;
    }
}

__device__ __forceinline__ bool speck32_v2_candidate_better(const SpeckGpuV2Candidate& left,
                                                             const SpeckGpuV2Candidate& right,
                                                             uint8_t key_count) {
    const bool left_valid = speck32_v2_candidate_is_valid(left);
    const bool right_valid = speck32_v2_candidate_is_valid(right);
    if (left_valid != right_valid) {
        return left_valid;
    }
    if (!left_valid) {
        return false;
    }
    if (left.min_walsh_v2 != right.min_walsh_v2) {
        return left.min_walsh_v2 > right.min_walsh_v2;
    }
    const uint8_t left_support = static_cast<uint8_t>(key_count - left.key_count_at_min_v2);
    const uint8_t right_support = static_cast<uint8_t>(key_count - right.key_count_at_min_v2);
    if (left_support != right_support) {
        return left_support > right_support;
    }
    if (left.fixed_mask != right.fixed_mask) {
        return left.fixed_mask < right.fixed_mask;
    }
    return left.free_mask < right.free_mask;
}

__device__ __forceinline__ void speck32_v2_insert(const SpeckGpuV2Candidate& candidate,
                                                   SpeckGpuV2Candidate* entries,
                                                   unsigned int top_k,
                                                   uint8_t key_count) {
    if (!speck32_v2_candidate_better(candidate, entries[top_k - 1u], key_count)) {
        return;
    }

    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!speck32_v2_candidate_better(entries[index], entries[index - 1], key_count)) {
            break;
        }
        const SpeckGpuV2Candidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ SpeckGpuV2Candidate speck32_v2_empty_candidate(void) {
    SpeckGpuV2Candidate candidate;
    candidate.fixed_mask = UINT32_MAX;
    candidate.free_mask = UINT32_MAX;
    candidate.min_walsh_v2 = UINT8_MAX;
    candidate.key_count_at_min_v2 = 0u;
    candidate.reserved = 0u;
    return candidate;
}

__global__ void speck32_v2_stage_kernel(const uint8_t* min_walsh_v2,
                                         const uint8_t* key_count_at_min_v2,
                                         const uint32_t* fixed_masks,
                                         uint64_t n,
                                         size_t batch,
                                         size_t top_k,
                                         SpeckGpuV2Candidate* stage,
                                         size_t stage_blocks,
                                         uint8_t key_count) {
    __shared__ SpeckGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.y);

    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = speck32_v2_empty_candidate();
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    const uint8_t* floors = min_walsh_v2 + selector * static_cast<size_t>(n);
    const uint8_t* counts = key_count_at_min_v2 + selector * static_cast<size_t>(n);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (index < n) {
        if (index != 0u && floors[static_cast<size_t>(index)] != UINT8_MAX) {
            SpeckGpuV2Candidate candidate;
            candidate.fixed_mask = fixed_masks[selector];
            candidate.free_mask = static_cast<uint32_t>(index);
            candidate.min_walsh_v2 = floors[static_cast<size_t>(index)];
            candidate.key_count_at_min_v2 = counts[static_cast<size_t>(index)];
            candidate.reserved = 0u;
            if (speck32_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {
                }
                speck32_v2_insert(candidate, entries, count, key_count);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        index += stride;
    }
    __syncthreads();

    const size_t out_base = (selector * stage_blocks + static_cast<size_t>(blockIdx.x)) * top_k;
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        stage[out_base + entry] = entries[entry];
    }
}

__global__ void speck32_v2_merge_selector_kernel(const SpeckGpuV2Candidate* stage,
                                                  size_t stage_blocks,
                                                  size_t top_k,
                                                  size_t batch,
                                                  uint8_t key_count,
                                                  SpeckGpuV2Candidate* out_entries) {
    __shared__ SpeckGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.x);
    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = speck32_v2_empty_candidate();
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    const SpeckGpuV2Candidate* candidates = stage + selector * stage_blocks * top_k;
    const size_t candidate_count = stage_blocks * top_k;
    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const SpeckGpuV2Candidate candidate = candidates[index];
        if (speck32_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            speck32_v2_insert(candidate, entries, count, key_count);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();

    SpeckGpuV2Candidate* dst = out_entries + selector * top_k;
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        dst[entry] = entries[entry];
    }
}

__global__ void speck32_v2_merge_global_kernel(const SpeckGpuV2Candidate* candidates,
                                                size_t candidate_count,
                                                size_t top_k,
                                                uint8_t key_count,
                                                SpeckGpuV2Candidate* out_entries) {
    __shared__ SpeckGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    if (count == 0u || count > kV2TopKMax) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = speck32_v2_empty_candidate();
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const SpeckGpuV2Candidate candidate = candidates[index];
        if (speck32_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            speck32_v2_insert(candidate, entries, count, key_count);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();

    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        out_entries[entry] = entries[entry];
    }
}

__device__ __forceinline__ SpeckGpuZeroCandidate speck32_zero_empty_candidate(void) {
    SpeckGpuZeroCandidate candidate;

    candidate.fixed_mask = UINT32_MAX;
    candidate.free_mask = UINT32_MAX;
    candidate.reserved = 0u;
    return candidate;
}

__device__ __forceinline__ bool speck32_zero_candidate_better(
    const SpeckGpuZeroCandidate& left,
    const SpeckGpuZeroCandidate& right) {
    if ((left.reserved != 0u) != (right.reserved != 0u)) {
        return left.reserved != 0u;
    }
    if (left.reserved == 0u) {
        return false;
    }
    if (left.fixed_mask != right.fixed_mask) {
        return left.fixed_mask < right.fixed_mask;
    }
    return left.free_mask < right.free_mask;
}

__device__ __forceinline__ void speck32_zero_insert(const SpeckGpuZeroCandidate& candidate,
                                                     SpeckGpuZeroCandidate* entries,
                                                     unsigned int top_k) {
    if (!speck32_zero_candidate_better(candidate, entries[top_k - 1u])) {
        return;
    }
    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!speck32_zero_candidate_better(entries[index], entries[index - 1])) {
            break;
        }
        const SpeckGpuZeroCandidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__global__ void speck32_zero_stage_kernel(const uint64_t* zero_survivors,
                                          const uint32_t* fixed_masks,
                                          uint64_t n,
                                          size_t words_per_selector,
                                          size_t batch,
                                          size_t top_k,
                                          SpeckGpuZeroCandidate* stage,
                                          size_t stage_blocks,
                                          uint64_t* zero_counts) {
    __shared__ SpeckGpuZeroCandidate thread_candidates[kThreadsPerBlock];
    __shared__ SpeckGpuZeroCandidate entries[kV2TopKMax];
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.y);
    uint64_t local_count = 0u;

    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    const uint64_t* words = zero_survivors + selector * words_per_selector;
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    SpeckGpuZeroCandidate first = speck32_zero_empty_candidate();
    while (index < n) {
        if (index != 0u && (words[index >> 6u] & (UINT64_C(1) << (index & 63u))) != 0u) {
            ++local_count;
            if (first.reserved == 0u) {
                first.fixed_mask = fixed_masks[selector];
                first.free_mask = static_cast<uint32_t>(index);
                first.reserved = 1u;
            }
        }
        index += stride;
    }
    thread_candidates[threadIdx.x] = first;
    __syncthreads();

    if (threadIdx.x == 0u) {
        for (unsigned int entry = 0u; entry < count; ++entry) {
            entries[entry] = speck32_zero_empty_candidate();
        }
        for (unsigned int thread = 0u; thread < blockDim.x; ++thread) {
            speck32_zero_insert(thread_candidates[thread], entries, count);
        }
    }
    if (local_count != 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(zero_counts + selector),
                  static_cast<unsigned long long>(local_count));
    }
    __syncthreads();

    const size_t out_base = (selector * stage_blocks + static_cast<size_t>(blockIdx.x)) * top_k;
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        stage[out_base + entry] = entries[entry];
    }
}

__global__ void speck32_zero_merge_selector_kernel(const SpeckGpuZeroCandidate* stage,
                                                    size_t stage_blocks,
                                                    size_t top_k,
                                                    size_t batch,
                                                    SpeckGpuZeroCandidate* per_selector) {
    __shared__ SpeckGpuZeroCandidate entries[kV2TopKMax];
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.x);

    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    const SpeckGpuZeroCandidate* candidates = stage + selector * stage_blocks * top_k;
    if (threadIdx.x == 0u) {
        for (unsigned int entry = 0u; entry < count; ++entry) {
            entries[entry] = speck32_zero_empty_candidate();
        }
        for (size_t index = 0u; index < stage_blocks * top_k; ++index) {
            speck32_zero_insert(candidates[index], entries, count);
        }
    }
    __syncthreads();

    SpeckGpuZeroCandidate* dst = per_selector + selector * top_k;
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        dst[entry] = entries[entry];
    }
}


__global__ void speck32_dl_pinned_sum_kernel(const uint16_t* round_keys,
                                             unsigned int rounds,
                                             uint32_t input_difference,
                                             uint32_t output_mask,
                                             uint64_t pair_count,
                                             long long* out_sum) {
    __shared__ long long partial[kThreadsPerBlock];

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    long long local_sum = 0;

    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (pair_index < pair_count) {
        const uint64_t left_point = speck32_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_point = left_point ^ static_cast<uint64_t>(input_difference);

        const uint32_t left = speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_point));
        const uint32_t right = speck32_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_point));
        const uint32_t derivative = left ^ right;
        const unsigned int bit = __popc(derivative & output_mask) & 1u;

        local_sum += bit ? -2LL : 2LL;
        pair_index += stride;
    }

    partial[threadIdx.x] = local_sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_sum),
                  static_cast<unsigned long long>(partial[0]));
    }
}

static unsigned int speck32_choose_grid_x(const speck32_exact_gpu_context_t* ctx,
                                          uint64_t work_items,
                                          unsigned int multiplier,
                                          unsigned int floor_blocks) {
    const uint64_t needed = (work_items + kThreadsPerBlock - 1u) / kThreadsPerBlock;
    unsigned int target = static_cast<unsigned int>(ctx->sm_count > 0
        ? static_cast<unsigned int>(ctx->sm_count) * multiplier
        : floor_blocks);

    if (target < floor_blocks) {
        target = floor_blocks;
    }
    if (needed != 0u && target > needed) {
        target = static_cast<unsigned int>(needed);
    }
    if (target == 0u) {
        target = 1u;
    }
    if (target > ctx->max_grid_x) {
        target = ctx->max_grid_x;
    }
    if (target == 0u) {
        target = 1u;
    }

    return target;
}

template <typename T>
static fwht_status_t speck32_reserve_device_buffer(T** ptr,
                                                    size_t* capacity,
                                                    size_t required) {
    if (required == 0u) {
        return FWHT_SUCCESS;
    }
    if (*capacity >= required && *ptr != NULL) {
        return FWHT_SUCCESS;
    }

    if (*ptr != NULL) {
        cudaFree(*ptr);
        *ptr = NULL;
        *capacity = 0u;
    }

    if (required > (SIZE_MAX / sizeof(T))) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    const size_t bytes = required * sizeof(T);
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (err != cudaSuccess) {
        return speck32_gpu_report(err, __FILE__, __LINE__);
    }

    *capacity = required;
    return FWHT_SUCCESS;
}

static void speck32_release_host_top_entries(speck32_exact_gpu_context_t* ctx) {
    if (ctx->h_top_entries == NULL) {
        return;
    }

    if (ctx->h_top_entries_pinned) {
        fwht_gpu_host_free(ctx->h_top_entries);
    } else {
        free(ctx->h_top_entries);
    }

    ctx->h_top_entries = NULL;
    ctx->h_top_entries_capacity = 0u;
    ctx->h_top_entries_pinned = false;
}

static fwht_status_t speck32_reserve_host_top_entries(speck32_exact_gpu_context_t* ctx,
                                                       size_t required_entries) {
    fwht_status_t status;

    if (required_entries == 0u) {
        return FWHT_SUCCESS;
    }
    if (ctx->h_top_entries_capacity >= required_entries && ctx->h_top_entries != NULL) {
        return FWHT_SUCCESS;
    }

    speck32_release_host_top_entries(ctx);

    if (required_entries > (SIZE_MAX / sizeof(speck32_exact_top_entry_t))) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    status = fwht_gpu_host_alloc(reinterpret_cast<void**>(&ctx->h_top_entries),
                                 required_entries * sizeof(speck32_exact_top_entry_t));
    if (status == FWHT_SUCCESS && ctx->h_top_entries != NULL) {
        ctx->h_top_entries_pinned = true;
        ctx->h_top_entries_capacity = required_entries;
        return FWHT_SUCCESS;
    }

    ctx->h_top_entries = static_cast<speck32_exact_top_entry_t*>(
        malloc(required_entries * sizeof(speck32_exact_top_entry_t)));
    if (ctx->h_top_entries == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }

    ctx->h_top_entries_pinned = false;
    ctx->h_top_entries_capacity = required_entries;
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_upload_round_keys(speck32_exact_gpu_context_t* ctx,
                                               uint64_t master_key,
                                               unsigned int rounds) {
    uint16_t host_round_keys[SPECK32_EXACT_MAX_ROUNDS] = {0};

    if (!speck32_init_round_keys_from_le64(master_key, rounds, host_round_keys)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_round_keys,
                                           host_round_keys,
                                           rounds * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));

    return FWHT_SUCCESS;
}

static fwht_status_t speck32_upload_schedule_round_keys(
    speck32_exact_gpu_context_t* ctx,
    const speck32_exact_key_t* schedule) {
    if (ctx == NULL || schedule == NULL || !speck32_rounds_supported(schedule->rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_round_keys,
                                           schedule->round_keys,
                                           schedule->rounds * sizeof(*schedule->round_keys),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));
    ctx->codebook_ready = false;
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_prepare_codebook(speck32_exact_gpu_context_t* ctx,
                                              unsigned int rounds,
                                              bool inverse) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = speck32_choose_grid_x(ctx, n, 32u, 512u);

    status = speck32_reserve_device_buffer(&ctx->d_codebook,
                                           &ctx->d_codebook_capacity,
                                           ctx->spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (inverse) {
        speck32_codebook_kernel<true><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys,
            rounds,
            ctx->d_codebook,
            n);
    } else {
        speck32_codebook_kernel<false><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys,
            rounds,
            ctx->d_codebook,
            n);
    }

    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());

    ctx->codebook_ready = true;
    ctx->codebook_inverse = inverse;
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_reduce_topk(speck32_exact_gpu_context_t* ctx,
                                         const double* values,
                                         size_t batch,
                                         size_t top_k,
                                         bool exclude_zero_mask,
                                         bool direct_score) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int blocks_for_n = speck32_choose_grid_x(ctx, n, 8u, 128u);
    const unsigned int stage_blocks = std::min(blocks_for_n, ctx->top_stage_blocks);
    const size_t stage_entries = batch * static_cast<size_t>(stage_blocks) * top_k;

    status = speck32_reserve_device_buffer(&ctx->d_top_stage,
                                           &ctx->d_top_stage_capacity,
                                           stage_entries);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    speck32_topk_stage_filtered_kernel<<<dim3(stage_blocks, static_cast<unsigned int>(batch)),
                                 kThreadsPerBlock,
                                 0,
                                 ctx->stream>>>(values,
                                                n,
                                                batch,
                                                top_k,
                                                ctx->d_top_stage,
                                                stage_blocks,
                                                exclude_zero_mask,
                                                direct_score);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());

    speck32_topk_merge_filtered_kernel<<<static_cast<unsigned int>(batch),
                                 kThreadsPerBlock,
                                 0,
                                 ctx->stream>>>(ctx->d_top_stage,
                                                stage_blocks,
                                                top_k,
                                                batch,
                                                ctx->d_top_entries,
                                                direct_score);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());

    return FWHT_SUCCESS;
}

static fwht_status_t speck32_copy_topk_to_host(speck32_exact_gpu_context_t* ctx,
                                                size_t batch,
                                                size_t top_k,
                                                speck32_exact_top_entry_t* out_top_entries) {
    const size_t entry_count = batch * top_k;
    fwht_status_t status = speck32_reserve_host_top_entries(ctx, entry_count);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->h_top_entries,
                                           ctx->d_top_entries,
                                           entry_count * sizeof(speck32_exact_top_entry_t),
                                           cudaMemcpyDeviceToHost,
                                           ctx->stream));
    SPECK32_GPU_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    memcpy(out_top_entries,
           ctx->h_top_entries,
           entry_count * sizeof(speck32_exact_top_entry_t));
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_prepare_auxiliary_buffers(speck32_exact_gpu_context_t* ctx,
                                                        size_t batch,
                                                        size_t zero_words_per_selector) {
    fwht_status_t status;
    const size_t spectrum_elements = batch * ctx->spectrum_length;
    const unsigned int zero_grid_x = speck32_choose_grid_x(
        ctx, static_cast<uint64_t>(zero_words_per_selector), 8u, 128u);
    const unsigned int spectrum_grid_x = speck32_choose_grid_x(
        ctx, static_cast<uint64_t>(ctx->spectrum_length), 8u, 128u);

    status = speck32_reserve_device_buffer(&ctx->d_zero_survivors,
                                           &ctx->d_zero_survivors_capacity,
                                           batch * zero_words_per_selector);
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_min_walsh_v2,
                                               &ctx->d_min_walsh_v2_capacity,
                                               spectrum_elements);
    }
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_key_count_at_min_v2,
                                               &ctx->d_key_count_at_min_v2_capacity,
                                               spectrum_elements);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }

    speck32_auxiliary_initialize_zero_kernel<<<dim3(zero_grid_x, static_cast<unsigned int>(batch)),
                                                     kThreadsPerBlock,
                                                     0,
                                                     ctx->stream>>>(ctx->d_zero_survivors,
                                                                    zero_words_per_selector,
                                                                    batch);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    speck32_auxiliary_initialize_v2_kernel<<<dim3(spectrum_grid_x, static_cast<unsigned int>(batch)),
                                                   kThreadsPerBlock,
                                                   0,
                                                   ctx->stream>>>(ctx->d_min_walsh_v2,
                                                                  ctx->d_key_count_at_min_v2,
                                                                  static_cast<uint64_t>(ctx->spectrum_length),
                                                                  batch);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_prepare_ddt_auxiliary_buffers(
    speck32_exact_gpu_context_t* ctx,
    size_t batch,
    size_t zero_words_per_selector,
    bool track_v2,
    bool track_zero) {
    fwht_status_t status = FWHT_SUCCESS;
    const size_t spectrum_elements = batch * ctx->spectrum_length;
    const unsigned int zero_grid_x = speck32_choose_grid_x(
        ctx, static_cast<uint64_t>(zero_words_per_selector), 8u, 128u);
    const unsigned int spectrum_grid_x = speck32_choose_grid_x(
        ctx, static_cast<uint64_t>(ctx->spectrum_length), 8u, 128u);

    if (track_zero) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_zero_survivors,
                                               &ctx->d_ddt_zero_survivors_capacity,
                                               batch * zero_words_per_selector);
    }
    if (status == FWHT_SUCCESS && track_v2) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_min_v2,
                                               &ctx->d_ddt_min_v2_capacity,
                                               spectrum_elements);
    }
    if (status == FWHT_SUCCESS && track_v2) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_key_count_at_min_v2,
                                               &ctx->d_ddt_key_count_at_min_v2_capacity,
                                               spectrum_elements);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (track_zero) {
        speck32_auxiliary_initialize_zero_kernel<<<dim3(zero_grid_x, static_cast<unsigned int>(batch)),
                                                         kThreadsPerBlock,
                                                         0,
                                                         ctx->stream>>>(ctx->d_ddt_zero_survivors,
                                                                        zero_words_per_selector,
                                                                        batch);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (track_v2) {
        speck32_auxiliary_initialize_v2_kernel<<<dim3(spectrum_grid_x, static_cast<unsigned int>(batch)),
                                                       kThreadsPerBlock,
                                                       0,
                                                       ctx->stream>>>(ctx->d_ddt_min_v2,
                                                                      ctx->d_ddt_key_count_at_min_v2,
                                                                      static_cast<uint64_t>(ctx->spectrum_length),
                                                                      batch);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_reduce_v2_topk_from_buffers(speck32_exact_gpu_context_t* ctx,
                                                          const uint8_t* min_values,
                                                          const uint8_t* counts_at_min,
                                                          size_t batch,
                                                          size_t top_k,
                                                          uint8_t key_count) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int blocks_for_n = speck32_choose_grid_x(ctx, n, 8u, 128u);
    const unsigned int stage_blocks = std::min(blocks_for_n, ctx->top_stage_blocks);
    const size_t stage_entries = batch * static_cast<size_t>(stage_blocks) * top_k;

    if (top_k == 0u || top_k > kV2TopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = speck32_reserve_device_buffer(&ctx->d_v2_stage,
                                           &ctx->d_v2_stage_capacity,
                                           stage_entries);
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_v2_per_selector,
                                               &ctx->d_v2_per_selector_capacity,
                                               batch * top_k);
    }
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_v2_entries,
                                               &ctx->d_v2_entries_capacity,
                                               top_k);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }

    speck32_v2_stage_kernel<<<dim3(stage_blocks, static_cast<unsigned int>(batch)),
                              kThreadsPerBlock,
                              0,
                              ctx->stream>>>(min_values,
                                             counts_at_min,
                                             ctx->d_fixed_values,
                                             n,
                                             batch,
                                             top_k,
                                             ctx->d_v2_stage,
                                             stage_blocks,
                                             key_count);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    speck32_v2_merge_selector_kernel<<<static_cast<unsigned int>(batch),
                                        kThreadsPerBlock,
                                        0,
                                        ctx->stream>>>(ctx->d_v2_stage,
                                                       stage_blocks,
                                                       top_k,
                                                       batch,
                                                       key_count,
                                                       ctx->d_v2_per_selector);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    speck32_v2_merge_global_kernel<<<1u, kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_v2_per_selector,
                                                                               batch * top_k,
                                                                               top_k,
                                                                               key_count,
                                                                               ctx->d_v2_entries);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_reduce_v2_topk(speck32_exact_gpu_context_t* ctx,
                                             size_t batch,
                                             size_t top_k,
                                             uint8_t key_count) {
    return speck32_reduce_v2_topk_from_buffers(ctx,
                                               ctx->d_min_walsh_v2,
                                               ctx->d_key_count_at_min_v2,
                                               batch,
                                               top_k,
                                               key_count);
}

static fwht_status_t speck32_reduce_ddt_zero_topk(speck32_exact_gpu_context_t* ctx,
                                                   size_t batch,
                                                   size_t zero_words_per_selector,
                                                   size_t top_k) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int blocks_for_n = speck32_choose_grid_x(ctx, n, 8u, 128u);
    const unsigned int stage_blocks = std::min(blocks_for_n, ctx->top_stage_blocks);
    const size_t stage_entries = batch * static_cast<size_t>(stage_blocks) * top_k;

    if (top_k == 0u || top_k > kV2TopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = speck32_reserve_device_buffer(&ctx->d_ddt_zero_stage,
                                           &ctx->d_ddt_zero_stage_capacity,
                                           stage_entries);
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_zero_per_selector,
                                               &ctx->d_ddt_zero_per_selector_capacity,
                                               batch * top_k);
    }
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_zero_entries,
                                               &ctx->d_ddt_zero_entries_capacity,
                                               batch * top_k);
    }
    if (status == FWHT_SUCCESS) {
        status = speck32_reserve_device_buffer(&ctx->d_ddt_zero_counts,
                                               &ctx->d_ddt_zero_counts_capacity,
                                               batch);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }
    SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_ddt_zero_counts,
                                           0,
                                           batch * sizeof(*ctx->d_ddt_zero_counts),
                                           ctx->stream));
    speck32_zero_stage_kernel<<<dim3(stage_blocks, static_cast<unsigned int>(batch)),
                                     kThreadsPerBlock,
                                     0,
                                     ctx->stream>>>(ctx->d_ddt_zero_survivors,
                                                    ctx->d_fixed_values,
                                                    n,
                                                    zero_words_per_selector,
                                                    batch,
                                                    top_k,
                                                    ctx->d_ddt_zero_stage,
                                                    stage_blocks,
                                                    ctx->d_ddt_zero_counts);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    speck32_zero_merge_selector_kernel<<<static_cast<unsigned int>(batch),
                                              kThreadsPerBlock,
                                              0,
                                              ctx->stream>>>(ctx->d_ddt_zero_stage,
                                                             stage_blocks,
                                                             top_k,
                                                             batch,
                                                             ctx->d_ddt_zero_per_selector);
    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_ddt_zero_entries,
                                           ctx->d_ddt_zero_per_selector,
                                           batch * top_k * sizeof(*ctx->d_ddt_zero_entries),
                                           cudaMemcpyDeviceToDevice,
                                           ctx->stream));
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_copy_auxiliary_to_host(speck32_exact_gpu_context_t* ctx,
                                                     size_t batch,
                                                     size_t zero_words_per_selector,
                                                     uint64_t* out_zero_survivors,
                                                     size_t v2_top_k,
                                                     speck32_exact_v2_entry_t* out_v2_entries) {
    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(out_zero_survivors,
                                           ctx->d_zero_survivors,
                                           batch * zero_words_per_selector * sizeof(uint64_t),
                                           cudaMemcpyDeviceToHost,
                                           ctx->stream));
    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(out_v2_entries,
                                           ctx->d_v2_entries,
                                           v2_top_k * sizeof(*out_v2_entries),
                                           cudaMemcpyDeviceToHost,
                                           ctx->stream));
    SPECK32_GPU_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_copy_ddt_auxiliary_to_host(
    speck32_exact_gpu_context_t* ctx,
    size_t batch,
    size_t ddt_top_k,
    bool copy_v2,
    speck32_exact_v2_entry_t* out_v2_entries,
    bool copy_zero,
    speck32_exact_zero_entry_t* out_zero_entries,
    uint64_t* out_zero_counts) {
    if (copy_v2) {
        SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(out_v2_entries,
                                               ctx->d_v2_entries,
                                               ddt_top_k * sizeof(*out_v2_entries),
                                               cudaMemcpyDeviceToHost,
                                               ctx->stream));
    }
    if (copy_zero) {
        SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(out_zero_entries,
                                               ctx->d_ddt_zero_entries,
                                               batch * ddt_top_k * sizeof(SpeckGpuZeroCandidate),
                                               cudaMemcpyDeviceToHost,
                                               ctx->stream));
        SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(out_zero_counts,
                                               ctx->d_ddt_zero_counts,
                                               batch * sizeof(*out_zero_counts),
                                               cudaMemcpyDeviceToHost,
                                               ctx->stream));
    }
    SPECK32_GPU_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_prepare_common_buffers(speck32_exact_gpu_context_t* ctx,
                                                    size_t batch,
                                                    size_t top_k,
                                                    bool need_spectra,
                                                    bool need_top_entries,
                                                    bool need_rms_accum,
                                                    bool need_dl_pair_counts) {
    fwht_status_t status;
    const size_t spectrum_elements = batch * ctx->spectrum_length;

    status = speck32_reserve_device_buffer(&ctx->d_fixed_values,
                                           &ctx->d_fixed_values_capacity,
                                           batch);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (need_spectra) {
        status = speck32_reserve_device_buffer(&ctx->d_spectra,
                                               &ctx->d_spectra_capacity,
                                               spectrum_elements);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (need_rms_accum) {
        status = speck32_reserve_device_buffer(&ctx->d_rms_accum,
                                               &ctx->d_rms_accum_capacity,
                                               spectrum_elements);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (need_dl_pair_counts) {
        status = speck32_reserve_device_buffer(&ctx->d_dl_pair_counts,
                                               &ctx->d_dl_pair_counts_capacity,
                                               spectrum_elements);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (need_top_entries) {
        status = speck32_reserve_device_buffer(&ctx->d_top_entries,
                                               &ctx->d_top_entries_capacity,
                                               batch * top_k);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = speck32_reserve_device_buffer(&ctx->d_round_keys,
                                           &ctx->d_round_keys_capacity,
                                           SPECK32_EXACT_MAX_ROUNDS);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = speck32_reserve_device_buffer(&ctx->d_scalar_sum,
                                           &ctx->d_scalar_sum_capacity,
                                           1u);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    return FWHT_SUCCESS;
}

static bool speck32_should_use_direct_dl_histogram(
    const speck32_exact_gpu_context_t* ctx,
    speck32_exact_gpu_dl_histogram_mode_t requested_mode,
    bool use_ddt,
    bool use_boomerang,
    bool use_rms,
    bool use_stable,
    bool use_lower_tail,
    size_t tail_key_count,
    bool use_auxiliary,
    bool use_codebook,
    size_t batch,
    size_t zero_words_per_selector) {
    size_t free_bytes;
    size_t total_bytes;
    size_t required_bytes = 0u;
    const size_t spectrum_bytes = batch * ctx->spectrum_length * sizeof(double);
    const size_t pair_bytes = batch * ctx->spectrum_length * sizeof(uint32_t);
    const size_t auxiliary_bytes = batch * (zero_words_per_selector * sizeof(uint64_t) +
                                             2u * ctx->spectrum_length * sizeof(uint8_t));
    const size_t codebook_bytes = ctx->spectrum_length * sizeof(uint32_t);
    const size_t safety_margin = UINT64_C(1) << 30;

    if (requested_mode == SPECK32_EXACT_GPU_DL_HISTOGRAM_DIRECT) {
        return true;
    }
    if (requested_mode == SPECK32_EXACT_GPU_DL_HISTOGRAM_PAIR || use_ddt || use_boomerang) {
        return false;
    }
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return false;
    }
    if (use_rms && ctx->d_rms_accum == NULL) {
        required_bytes += spectrum_bytes;
    }
    if (use_stable && ctx->d_stable_mean_abs == NULL) {
        required_bytes += 2u * batch * ctx->spectrum_length * sizeof(float);
    }
    if (use_lower_tail && ctx->d_stable_mean_abs == NULL) {
        required_bytes += tail_key_count * batch * ctx->spectrum_length * sizeof(float);
    }
    if (use_auxiliary && ctx->d_zero_survivors == NULL) {
        required_bytes += auxiliary_bytes;
    }
    if (use_codebook && ctx->d_codebook == NULL) {
        required_bytes += codebook_bytes;
    }
    if (required_bytes > SIZE_MAX - pair_bytes ||
        required_bytes + pair_bytes > SIZE_MAX - safety_margin) {
        return true;
    }
    return free_bytes < required_bytes + pair_bytes + safety_margin;
}

__device__ __forceinline__ uint32_t speck32_gpu_cube_plaintext(uint64_t cube_index,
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

__global__ void speck32_gpu_cube_output_xor_kernel(const uint16_t* round_keys,
                                                    unsigned int rounds,
                                                    uint32_t cube_base,
                                                    uint32_t cube_mask,
                                                    uint64_t cube_size,
                                                    uint32_t* block_output_xors) {
    __shared__ uint32_t partial_xors[kSpeckCubeThreads];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t partial_output_xor = 0u;

    while (cube_index < cube_size) {
        partial_output_xor ^= speck32_encrypt_device(
            round_keys,
            rounds,
            speck32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));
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

__global__ void speck32_gpu_cube_output_histogram_kernel(const uint16_t* round_keys,
                                                          unsigned int rounds,
                                                          uint32_t cube_base,
                                                          uint32_t cube_mask,
                                                          uint64_t cube_size,
                                                          double* histogram) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (cube_index < cube_size) {
        const uint32_t ciphertext = speck32_encrypt_device(
            round_keys,
            rounds,
            speck32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));

        atomicAdd(histogram + ciphertext, 1.0);
        cube_index += stride;
    }
}

__device__ __forceinline__ uint64_t speck32_gpu_component_one_count(double walsh,
                                                                       uint64_t cube_size) {
    const int64_t signed_walsh = static_cast<int64_t>(walsh);

    return static_cast<uint64_t>((static_cast<int64_t>(cube_size) - signed_walsh) / 2);
}

__global__ void speck32_gpu_cube_update_count_v2_kernel(const double* walsh,
                                                         uint64_t cube_size,
                                                         uint8_t* min_count_v2,
                                                         uint8_t* key_count_at_min_v2) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t output_mask = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (output_mask < kSpeckBlockDomainSize) {
        if (output_mask != 0u) {
            const uint64_t one_count = speck32_gpu_component_one_count(walsh[output_mask], cube_size);

            if (one_count != 0u) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(
                    static_cast<long long>(one_count)) - 1);
                const uint8_t previous = min_count_v2[output_mask];

                if (previous == kSpeckIntegralV2Unseen || valuation < previous) {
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

__global__ void speck32_gpu_cube_update_zero_count_kernel(const double* walsh,
                                                           uint64_t cube_size,
                                                           uint64_t* zero_count_survivors,
                                                           uint64_t zero_word_count) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (word_index < zero_word_count) {
        const uint64_t first_mask = word_index * 64u;
        const uint64_t end_mask = first_mask + 64u < kSpeckBlockDomainSize
            ? first_mask + 64u
            : kSpeckBlockDomainSize;
        uint64_t survivors = zero_count_survivors[word_index];

        for (uint64_t output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            if (output_mask != 0u &&
                speck32_gpu_component_one_count(walsh[output_mask], cube_size) != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        zero_count_survivors[word_index] = survivors;
        word_index += stride;
    }
}

__global__ void speck32_gpu_cube_output_xor_from_walsh_kernel(const double* walsh,
                                                               uint64_t cube_size,
                                                               uint32_t* out_output_xor) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t output_xor = 0u;

        for (unsigned int bit_index = 0u; bit_index < SPECK32_EXACT_BLOCK_BITS; ++bit_index) {
            const uint64_t one_count = speck32_gpu_component_one_count(
                walsh[UINT32_C(1) << bit_index], cube_size);

            if ((one_count & UINT64_C(1)) != 0u) {
                output_xor |= UINT32_C(1) << bit_index;
            }
        }
        *out_output_xor = output_xor;
    }
}

static fwht_status_t speck32_gpu_cube_output_xor(const speck32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device) {
    fwht_status_t status;
    uint16_t* d_round_keys = NULL;
    uint32_t* d_block_output_xors = NULL;
    uint32_t* block_output_xors = NULL;
    cudaDeviceProp properties;
    const uint64_t cube_size = UINT64_C(1) << speck32_exact_hamming_weight(cube_mask);
    const uint64_t needed_blocks = (cube_size + kSpeckCubeThreads - 1u) / kSpeckCubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    uint32_t output_xor = 0u;

    if (schedule == NULL || out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!speck32_exact_rounds_supported(schedule->rounds) || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return FWHT_ERROR_CUDA;
    }

    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kSpeckCubeMaxBlocks) {
        maximum_blocks = kSpeckCubeMaxBlocks;
    }
    grid_size = needed_blocks > maximum_blocks
        ? static_cast<unsigned int>(maximum_blocks)
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    if (cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                   schedule->rounds * sizeof(*d_round_keys)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_block_output_xors),
                   grid_size * sizeof(*d_block_output_xors)) != cudaSuccess) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    if (cudaMemcpy(d_round_keys,
                   schedule->round_keys,
                   schedule->rounds * sizeof(*d_round_keys),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        status = FWHT_ERROR_CUDA;
        goto cleanup;
    }

    speck32_gpu_cube_output_xor_kernel<<<grid_size, kSpeckCubeThreads>>>(
        d_round_keys,
        schedule->rounds,
        cube_base,
        cube_mask,
        cube_size,
        d_block_output_xors);
    if (cudaGetLastError() != cudaSuccess) {
        status = FWHT_ERROR_CUDA;
        goto cleanup;
    }

    block_output_xors = static_cast<uint32_t*>(malloc(grid_size * sizeof(*block_output_xors)));
    if (block_output_xors == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    if (cudaMemcpy(block_output_xors,
                   d_block_output_xors,
                   grid_size * sizeof(*block_output_xors),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        status = FWHT_ERROR_CUDA;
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
    if (d_round_keys != NULL) {
        cudaFree(d_round_keys);
    }
    return status;
}

static fwht_status_t speck32_gpu_cube_divisibility(
    const speck32_exact_key_t* schedules,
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
    uint16_t* d_round_keys = NULL;
    double* d_walsh = NULL;
    uint8_t* d_min_count_v2 = NULL;
    uint8_t* d_key_count_at_min_v2 = NULL;
    uint64_t* d_zero_count_survivors = NULL;
    uint32_t* d_output_xors = NULL;
    cudaDeviceProp properties;
    const uint64_t cube_size = UINT64_C(1) << speck32_exact_hamming_weight(cube_mask);
    const uint64_t expected_zero_words = (kSpeckBlockDomainSize + 63u) / 64u;
    const uint64_t needed_blocks = (cube_size + kSpeckCubeThreads - 1u) / kSpeckCubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    const uint64_t initial_zero_survivor = ~UINT64_C(1);

    if (schedules == NULL || key_count == 0u || out_output_xors == NULL ||
        !speck32_exact_rounds_supported(schedules[0].rounds) ||
        (cube_base & cube_mask) != 0u ||
        (track_count_v2 && (out_min_count_v2 == NULL || out_key_count_at_min_v2 == NULL)) ||
        (track_zero_counts &&
         (out_zero_count_survivors == NULL || zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 1u; key_index < key_count; ++key_index) {
        if (!speck32_exact_rounds_supported(schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return FWHT_ERROR_CUDA;
    }
    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kSpeckCubeMaxBlocks) {
        maximum_blocks = kSpeckCubeMaxBlocks;
    }
    grid_size = needed_blocks > maximum_blocks
        ? static_cast<unsigned int>(maximum_blocks)
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    if (cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                   SPECK32_EXACT_MAX_ROUNDS * sizeof(*d_round_keys)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_walsh),
                   static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_walsh)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_output_xors),
                   key_count * sizeof(*d_output_xors)) != cudaSuccess ||
        (track_count_v2 &&
         (cudaMalloc(reinterpret_cast<void**>(&d_min_count_v2),
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_min_count_v2)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_key_count_at_min_v2),
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_key_count_at_min_v2)) != cudaSuccess)) ||
        (track_zero_counts &&
         cudaMalloc(reinterpret_cast<void**>(&d_zero_count_survivors),
                    static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors)) != cudaSuccess)) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    if ((track_count_v2 &&
         (cudaMemset(d_min_count_v2,
                     kSpeckIntegralV2Unseen,
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_min_count_v2)) != cudaSuccess ||
          cudaMemset(d_key_count_at_min_v2,
                     0,
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_key_count_at_min_v2)) != cudaSuccess)) ||
        (track_zero_counts &&
         (cudaMemset(d_zero_count_survivors,
                     0xff,
                     static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors)) != cudaSuccess ||
          cudaMemcpy(d_zero_count_survivors,
                     &initial_zero_survivor,
                     sizeof(initial_zero_survivor),
                     cudaMemcpyHostToDevice) != cudaSuccess))) {
        status = FWHT_ERROR_CUDA;
        goto cleanup;
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        const speck32_exact_key_t* schedule = schedules + key_index;

        if (cudaMemset(d_walsh,
                       0,
                       static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*d_walsh)) != cudaSuccess ||
            cudaMemcpy(d_round_keys,
                       schedule->round_keys,
                       schedule->rounds * sizeof(*d_round_keys),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            status = FWHT_ERROR_CUDA;
            goto cleanup;
        }
        speck32_gpu_cube_output_histogram_kernel<<<grid_size, kSpeckCubeThreads>>>(
            d_round_keys,
            schedule->rounds,
            cube_base,
            cube_mask,
            cube_size,
            d_walsh);
        if (cudaGetLastError() != cudaSuccess) {
            status = FWHT_ERROR_CUDA;
            goto cleanup;
        }
        status = fwht_batch_f64_cuda_device_async(d_walsh,
                                                   static_cast<size_t>(kSpeckBlockDomainSize),
                                                   1u,
                                                   0);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        if (track_count_v2) {
            speck32_gpu_cube_update_count_v2_kernel<<<grid_size, kSpeckCubeThreads>>>(
                d_walsh,
                cube_size,
                d_min_count_v2,
                d_key_count_at_min_v2);
        }
        if (track_zero_counts) {
            speck32_gpu_cube_update_zero_count_kernel<<<grid_size, kSpeckCubeThreads>>>(
                d_walsh,
                cube_size,
                d_zero_count_survivors,
                expected_zero_words);
        }
        speck32_gpu_cube_output_xor_from_walsh_kernel<<<1u, 1u>>>(
            d_walsh,
            cube_size,
            d_output_xors + key_index);
        if (cudaGetLastError() != cudaSuccess) {
            status = FWHT_ERROR_CUDA;
            goto cleanup;
        }
    }

    if (cudaMemcpy(out_output_xors,
                   d_output_xors,
                   key_count * sizeof(*out_output_xors),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        (track_count_v2 &&
         (cudaMemcpy(out_min_count_v2,
                     d_min_count_v2,
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*out_min_count_v2),
                     cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(out_key_count_at_min_v2,
                     d_key_count_at_min_v2,
                     static_cast<size_t>(kSpeckBlockDomainSize) * sizeof(*out_key_count_at_min_v2),
                     cudaMemcpyDeviceToHost) != cudaSuccess)) ||
        (track_zero_counts &&
         cudaMemcpy(out_zero_count_survivors,
                    d_zero_count_survivors,
                    static_cast<size_t>(expected_zero_words) * sizeof(*out_zero_count_survivors),
                    cudaMemcpyDeviceToHost) != cudaSuccess)) {
        status = FWHT_ERROR_CUDA;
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
    if (d_round_keys != NULL) {
        cudaFree(d_round_keys);
    }
    return status;
}

} /* namespace */

#ifdef __cplusplus
extern "C" {
#endif

void fwhtc_speck32_gpu_context_destroy(speck32_exact_gpu_context_t* ctx);

speck32_exact_gpu_context_t* fwhtc_speck32_gpu_context_create(size_t spectrum_length,
                                                             size_t max_chunk_size,
                                                             size_t max_top_k,
                                                             int gpu_device) {
    fwht_status_t status;
    speck32_exact_gpu_context_t* ctx = NULL;
    cudaDeviceProp props;

    if (!speck32_is_power_of_2(spectrum_length) || spectrum_length == 0u) {
        return NULL;
    }
    if (static_cast<uint64_t>(spectrum_length) > kSpeckBlockDomainSize) {
        return NULL;
    }
    if (max_chunk_size == 0u || max_top_k == 0u || max_top_k > kTopKMax) {
        return NULL;
    }

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "Speck32 GPU context: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
        return NULL;
    }

    const cudaError_t device_properties_status = cudaGetDeviceProperties(&props, gpu_device);
    if (device_properties_status != cudaSuccess) {
        speck32_gpu_report(device_properties_status, __FILE__, __LINE__);
        return NULL;
    }

    ctx = static_cast<speck32_exact_gpu_context_t*>(calloc(1u, sizeof(*ctx)));
    if (ctx == NULL) {
        return NULL;
    }

    ctx->spectrum_length = spectrum_length;
    ctx->max_chunk_size = max_chunk_size;
    ctx->max_top_k = max_top_k;
    ctx->gpu_device = gpu_device;
    ctx->sm_count = props.multiProcessorCount;
    ctx->max_grid_x = (props.maxGridSize[0] > 0)
        ? static_cast<unsigned int>(props.maxGridSize[0])
        : 65535u;
    ctx->top_stage_blocks = std::max(128u, static_cast<unsigned int>(ctx->sm_count * 8));
    if (ctx->top_stage_blocks > ctx->max_grid_x) {
        ctx->top_stage_blocks = ctx->max_grid_x;
    }

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) == cudaSuccess) {
        ctx->stream_created = true;
    } else {
        ctx->stream = NULL;
        ctx->stream_created = false;
        cudaGetLastError();
    }

    status = speck32_prepare_common_buffers(ctx, max_chunk_size, max_top_k,
                                            false, false, false, false);
    if (status != FWHT_SUCCESS) {
        fwhtc_speck32_gpu_context_destroy(ctx);
        return NULL;
    }

    return ctx;
}

void fwhtc_speck32_gpu_context_destroy(speck32_exact_gpu_context_t* ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->stream_created && ctx->stream != NULL) {
        cudaStreamSynchronize(ctx->stream);
        cudaStreamDestroy(ctx->stream);
    }

    if (ctx->d_round_keys != NULL) {
        cudaFree(ctx->d_round_keys);
    }
    if (ctx->d_codebook != NULL) {
        cudaFree(ctx->d_codebook);
    }
    if (ctx->d_fixed_values != NULL) {
        cudaFree(ctx->d_fixed_values);
    }
    if (ctx->d_spectra != NULL) {
        cudaFree(ctx->d_spectra);
    }
    if (ctx->d_dl_pair_counts != NULL) {
        cudaFree(ctx->d_dl_pair_counts);
    }
    if (ctx->d_rms_accum != NULL) {
        cudaFree(ctx->d_rms_accum);
    }
    if (ctx->d_stable_mean_abs != NULL) {
        cudaFree(ctx->d_stable_mean_abs);
    }
    if (ctx->d_stable_m2_abs != NULL) {
        cudaFree(ctx->d_stable_m2_abs);
    }
    if (ctx->d_correlation_sign_states != NULL) {
        cudaFree(ctx->d_correlation_sign_states);
    }
    if (ctx->d_zero_survivors != NULL) {
        cudaFree(ctx->d_zero_survivors);
    }
    if (ctx->d_min_walsh_v2 != NULL) {
        cudaFree(ctx->d_min_walsh_v2);
    }
    if (ctx->d_key_count_at_min_v2 != NULL) {
        cudaFree(ctx->d_key_count_at_min_v2);
    }
    if (ctx->d_ddt_zero_survivors != NULL) {
        cudaFree(ctx->d_ddt_zero_survivors);
    }
    if (ctx->d_ddt_min_v2 != NULL) {
        cudaFree(ctx->d_ddt_min_v2);
    }
    if (ctx->d_ddt_key_count_at_min_v2 != NULL) {
        cudaFree(ctx->d_ddt_key_count_at_min_v2);
    }
    if (ctx->d_ddt_zero_stage != NULL) {
        cudaFree(ctx->d_ddt_zero_stage);
    }
    if (ctx->d_ddt_zero_per_selector != NULL) {
        cudaFree(ctx->d_ddt_zero_per_selector);
    }
    if (ctx->d_ddt_zero_entries != NULL) {
        cudaFree(ctx->d_ddt_zero_entries);
    }
    if (ctx->d_ddt_zero_counts != NULL) {
        cudaFree(ctx->d_ddt_zero_counts);
    }
    if (ctx->d_v2_stage != NULL) {
        cudaFree(ctx->d_v2_stage);
    }
    if (ctx->d_v2_per_selector != NULL) {
        cudaFree(ctx->d_v2_per_selector);
    }
    if (ctx->d_v2_entries != NULL) {
        cudaFree(ctx->d_v2_entries);
    }
    if (ctx->d_top_entries != NULL) {
        cudaFree(ctx->d_top_entries);
    }
    if (ctx->d_top_stage != NULL) {
        cudaFree(ctx->d_top_stage);
    }
    if (ctx->d_scalar_sum != NULL) {
        cudaFree(ctx->d_scalar_sum);
    }

    speck32_release_host_top_entries(ctx);

    free(ctx);
}

fwht_status_t fwhtc_speck32_gpu_dl_output_spectrum_from_input_difference(
    const speck32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    speck32_exact_gpu_context_t* ctx = NULL;
    fwht_status_t status;
    cudaError_t error;
    const uint64_t n = kSpeckBlockDomainSize;
    unsigned int grid_x;

    if (schedule == NULL || spectrum == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!speck32_rounds_supported(schedule->rounds) ||
        spectrum_length != static_cast<size_t>(kSpeckBlockDomainSize) ||
        (use_codebook != 0 && use_codebook != 1)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    ctx = fwhtc_speck32_gpu_context_create(spectrum_length, 1u, 1u, gpu_device);
    if (ctx == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }
    status = speck32_upload_schedule_round_keys(ctx, schedule);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    if (use_codebook != 0) {
        status = speck32_prepare_codebook(ctx, schedule->rounds, false);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
    }

    error = cudaMemsetAsync(ctx->d_spectra,
                            0,
                            spectrum_length * sizeof(*ctx->d_spectra),
                            ctx->stream);
    if (error != cudaSuccess) {
        status = speck32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    grid_x = speck32_choose_grid_x(ctx, n, 32u, 512u);
    if (use_codebook != 0) {
        speck32_dl_full_histogram_kernel<true><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, schedule->rounds, ctx->d_codebook, input_difference, n, ctx->d_spectra);
    } else {
        speck32_dl_full_histogram_kernel<false><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys, schedule->rounds, NULL, input_difference, n, ctx->d_spectra);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = speck32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = fwht_batch_f64_cuda_device_async(ctx->d_spectra, spectrum_length, 1u, ctx->stream);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    speck32_scale_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
        ctx->d_spectra, n, 1u, kNormalization);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = speck32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpyAsync(spectrum,
                            ctx->d_spectra,
                            spectrum_length * sizeof(*spectrum),
                            cudaMemcpyDeviceToHost,
                            ctx->stream);
    if (error != cudaSuccess) {
        status = speck32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaStreamSynchronize(ctx->stream);
    status = error == cudaSuccess ? FWHT_SUCCESS : speck32_gpu_report(error, __FILE__, __LINE__);

cleanup:
    fwhtc_speck32_gpu_context_destroy(ctx);
    return status;
}

fwht_status_t fwhtc_speck32_gpu_dl_window_topk(
    const speck32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    speck32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    speck32_exact_gpu_context_t* ctx = NULL;
    fwht_status_t status = FWHT_SUCCESS;
    cudaError_t error;
    const bool use_rms = discovery_mode == SPECK32_EXACT_DISCOVERY_RMS && key_count > 1u;
    const bool use_stable = discovery_mode == SPECK32_EXACT_DISCOVERY_STABLE;
    const uint64_t n = kSpeckBlockDomainSize;
    unsigned int grid_x;
    unsigned int sign_blocks;

    if (schedules == NULL || out_top_entries == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || top_k == 0u || top_k > kTopKMax ||
        (use_codebook != 0 && use_codebook != 1) ||
        (discovery_mode != SPECK32_EXACT_DISCOVERY_RMS && !use_stable) ||
        (use_stable && key_count < 2u) ||
        !speck32_rounds_supported(schedules[0].rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 1u; key_index < key_count; ++key_index) {
        if (!speck32_rounds_supported(schedules[key_index].rounds) ||
            schedules[key_index].rounds != schedules[0].rounds) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    ctx = fwhtc_speck32_gpu_context_create(static_cast<size_t>(n), 1u, top_k, gpu_device);
    if (ctx == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }
    grid_x = speck32_choose_grid_x(ctx, n, 32u, 512u);
    status = speck32_reserve_device_buffer(&ctx->d_correlation_sign_states,
                                           &ctx->d_correlation_sign_states_capacity,
                                           ctx->spectrum_length / 4u);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    if (use_rms) {
        status = speck32_reserve_device_buffer(&ctx->d_rms_accum,
                                               &ctx->d_rms_accum_capacity,
                                               ctx->spectrum_length);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        error = cudaMemsetAsync(ctx->d_rms_accum,
                                0,
                                ctx->spectrum_length * sizeof(*ctx->d_rms_accum),
                                ctx->stream);
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    if (use_stable) {
        status = speck32_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               ctx->spectrum_length);
        if (status == FWHT_SUCCESS) {
            status = speck32_reserve_device_buffer(&ctx->d_stable_m2_abs,
                                                   &ctx->d_stable_m2_abs_capacity,
                                                   ctx->spectrum_length);
        }
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        error = cudaMemsetAsync(ctx->d_stable_mean_abs,
                                0,
                                ctx->spectrum_length * sizeof(*ctx->d_stable_mean_abs),
                                ctx->stream);
        if (error == cudaSuccess) {
            error = cudaMemsetAsync(ctx->d_stable_m2_abs,
                                    0,
                                    ctx->spectrum_length * sizeof(*ctx->d_stable_m2_abs),
                                    ctx->stream);
        }
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = speck32_upload_schedule_round_keys(ctx, schedules + key_index);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        if (use_codebook != 0) {
            status = speck32_prepare_codebook(ctx, schedules[key_index].rounds, false);
            if (status != FWHT_SUCCESS) {
                goto cleanup;
            }
        }
        error = cudaMemsetAsync(ctx->d_spectra,
                                0,
                                ctx->spectrum_length * sizeof(*ctx->d_spectra),
                                ctx->stream);
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
        if (use_codebook != 0) {
            speck32_dl_full_histogram_kernel<true><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
                ctx->d_round_keys,
                schedules[key_index].rounds,
                ctx->d_codebook,
                input_difference,
                n,
                ctx->d_spectra);
        } else {
            speck32_dl_full_histogram_kernel<false><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
                ctx->d_round_keys,
                schedules[key_index].rounds,
                NULL,
                input_difference,
                n,
                ctx->d_spectra);
        }
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
        status = fwht_batch_f64_cuda_device_async(ctx->d_spectra,
                                                  ctx->spectrum_length,
                                                  1u,
                                                  ctx->stream);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        speck32_accumulate_correlation_signs_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_correlation_sign_states, ctx->d_spectra, n, key_index + 1u);
        if (use_rms) {
            speck32_accumulate_squared_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
                ctx->d_rms_accum, ctx->d_spectra, n, 1u);
        } else if (use_stable) {
            speck32_accumulate_stable_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
                ctx->d_stable_mean_abs,
                ctx->d_stable_m2_abs,
                ctx->d_spectra,
                n,
                1u,
                key_index + 1u);
        } else {
            speck32_scale_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
                ctx->d_spectra, n, 1u, kNormalization);
        }
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }

    if (use_rms) {
        speck32_finalize_rms_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_spectra,
            ctx->d_rms_accum,
            n,
            1u,
            1.0 / static_cast<double>(key_count),
            kNormalization);
    } else if (use_stable) {
        speck32_finalize_stable_kernel<<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_spectra,
            ctx->d_stable_mean_abs,
            ctx->d_stable_m2_abs,
            n,
            1u,
            key_count);
    }
    if (use_rms || use_stable) {
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    status = speck32_reduce_topk(ctx,
                                 ctx->d_spectra,
                                 1u,
                                 top_k,
                                 true,
                                 use_stable);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    if (use_stable) {
        const unsigned int blocks = static_cast<unsigned int>(
            (top_k + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        speck32_decorate_stable_top_entries_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_top_entries,
            ctx->d_stable_mean_abs,
            ctx->d_stable_m2_abs,
            n,
            top_k,
            1u,
            key_count);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = speck32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    sign_blocks = static_cast<unsigned int>((top_k + kThreadsPerBlock - 1u) / kThreadsPerBlock);
    speck32_decorate_top_entry_signs_kernel<<<sign_blocks, kThreadsPerBlock, 0, ctx->stream>>>(
        ctx->d_top_entries, ctx->d_correlation_sign_states, top_k);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = speck32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = speck32_copy_topk_to_host(ctx, 1u, top_k, out_top_entries);

cleanup:
    fwhtc_speck32_gpu_context_destroy(ctx);
    return status;
}

static fwht_status_t speck32_gpu_linear_sweep_chunk_mode(speck32_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint64_t* master_keys,
                                                          size_t key_count,
                                                          int fixed_input_side,
                                                          const uint32_t* fixed_masks,
                                                          size_t mask_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          speck32_exact_top_entry_t* out_top_entries,
                                                          SpeckDiscoveryMode discovery_mode,
                                                          size_t tail_key_count,
                                                          bool use_auxiliary,
                                                          uint64_t* out_zero_survivors,
                                                          size_t zero_words_per_selector,
                                                          size_t v2_top_k,
                                                          speck32_exact_v2_entry_t* out_v2_entries) {
    fwht_status_t status;
    const bool use_rms = discovery_mode == kSpeckDiscoveryRms && key_count > 1u;
    const bool use_stable = discovery_mode == kSpeckDiscoveryStable;
    const bool use_lower_tail = discovery_mode == kSpeckDiscoveryLowerTail;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = speck32_choose_grid_x(ctx, n, 32u, 512u);

    if (ctx == NULL || master_keys == NULL || fixed_masks == NULL || out_top_entries == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || mask_count == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary &&
        (key_count > UINT8_MAX || out_zero_survivors == NULL || out_v2_entries == NULL ||
         zero_words_per_selector != (ctx->spectrum_length + 63u) / 64u ||
         v2_top_k == 0u || v2_top_k > kV2TopKMax)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if ((use_stable && key_count < 2u) ||
        (use_lower_tail && (tail_key_count == 0u || tail_key_count > key_count ||
                            mask_count > SIZE_MAX / ctx->spectrum_length ||
                            tail_key_count > SIZE_MAX / (mask_count * ctx->spectrum_length))) ||
        (discovery_mode != kSpeckDiscoveryRms && !use_stable && !use_lower_tail)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (!speck32_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (mask_count > ctx->max_chunk_size || top_k == 0u || top_k > ctx->max_top_k || top_k > kTopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_gpu_select_device(ctx->gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = speck32_prepare_common_buffers(ctx, mask_count, top_k,
                                            true, true, use_rms, false);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_fixed_values,
                                           fixed_masks,
                                           mask_count * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));

    if (use_auxiliary) {
        status = speck32_prepare_auxiliary_buffers(ctx, mask_count, zero_words_per_selector);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (use_rms) {
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_rms_accum,
                                               0,
                                               mask_count * ctx->spectrum_length * sizeof(double),
                                               ctx->stream));
    }
    if (use_stable) {
        status = speck32_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               mask_count * ctx->spectrum_length);
        if (status == FWHT_SUCCESS) {
            status = speck32_reserve_device_buffer(&ctx->d_stable_m2_abs,
                                                   &ctx->d_stable_m2_abs_capacity,
                                                   mask_count * ctx->spectrum_length);
        }
        if (status != FWHT_SUCCESS) return status;
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_mean_abs, 0,
                                               mask_count * ctx->spectrum_length * sizeof(float), ctx->stream));
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_m2_abs, 0,
                                               mask_count * ctx->spectrum_length * sizeof(float), ctx->stream));
    }
    if (use_lower_tail) {
        const size_t lower_tail_elements = tail_key_count * mask_count * ctx->spectrum_length;

        status = speck32_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               lower_tail_elements);
        if (status != FWHT_SUCCESS) return status;
        speck32_initialize_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   n, mask_count, tail_key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    ctx->codebook_ready = false;

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = speck32_upload_round_keys(ctx, master_keys[key_index], rounds);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_codebook) {
            const bool need_inverse = (fixed_input_side != 0);
            status = speck32_prepare_codebook(ctx, rounds, need_inverse);
            if (status != FWHT_SUCCESS) {
                return status;
            }
        }

        if (fixed_input_side != 0) {
            if (use_codebook) {
                speck32_linear_fill_kernel<true, true><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                        kThreadsPerBlock,
                                                        0,
                                                        ctx->stream>>>(ctx->d_round_keys,
                                                                       rounds,
                                                                       ctx->d_codebook,
                                                                       ctx->d_fixed_values,
                                                                       n,
                                                                       ctx->d_spectra);
            } else {
                speck32_linear_fill_kernel<true, false><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                         kThreadsPerBlock,
                                                         0,
                                                         ctx->stream>>>(ctx->d_round_keys,
                                                                        rounds,
                                                                        NULL,
                                                                        ctx->d_fixed_values,
                                                                        n,
                                                                        ctx->d_spectra);
            }
        } else {
            if (use_codebook) {
                speck32_linear_fill_kernel<false, true><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                         kThreadsPerBlock,
                                                         0,
                                                         ctx->stream>>>(ctx->d_round_keys,
                                                                        rounds,
                                                                        ctx->d_codebook,
                                                                        ctx->d_fixed_values,
                                                                        n,
                                                                        ctx->d_spectra);
            } else {
                speck32_linear_fill_kernel<false, false><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                          kThreadsPerBlock,
                                                          0,
                                                          ctx->stream>>>(ctx->d_round_keys,
                                                                         rounds,
                                                                         NULL,
                                                                         ctx->d_fixed_values,
                                                                         n,
                                                                         ctx->d_spectra);
            }
        }

        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());

        status = fwht_batch_f64_cuda_device_async(ctx->d_spectra,
                                                  ctx->spectrum_length,
                                                  mask_count,
                                                  ctx->stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_auxiliary) {
            speck32_auxiliary_update_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                             kThreadsPerBlock,
                                             0,
                                             ctx->stream>>>(ctx->d_zero_survivors,
                                                            zero_words_per_selector,
                                                            ctx->d_min_walsh_v2,
                                                            ctx->d_key_count_at_min_v2,
                                                            ctx->d_spectra,
                                                            n,
                                                            mask_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        }

        if (use_rms) {
            speck32_accumulate_squared_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_rms_accum,
                                                               ctx->d_spectra,
                                                               n,
                                                               mask_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_stable) {
            speck32_accumulate_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   ctx->d_stable_m2_abs,
                                                                                   ctx->d_spectra, n, mask_count,
                                                                                   key_index + 1u);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_lower_tail) {
            speck32_accumulate_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                   kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                       ctx->d_spectra, n, mask_count,
                                                                                       tail_key_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else {
            speck32_scale_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                   kThreadsPerBlock,
                                   0,
                                   ctx->stream>>>(ctx->d_spectra,
                                                  n,
                                                  mask_count,
                                                  kNormalization);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (use_rms) {
        const double inv_key_count = 1.0 / static_cast<double>(key_count);
        speck32_finalize_rms_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                      kThreadsPerBlock,
                                      0,
                                      ctx->stream>>>(ctx->d_spectra,
                                                     ctx->d_rms_accum,
                                                     n,
                                                     mask_count,
                                                     inv_key_count,
                                                     kNormalization);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_stable) {
        speck32_finalize_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                        kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                            ctx->d_stable_mean_abs,
                                                                            ctx->d_stable_m2_abs,
                                                                            n, mask_count, key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (use_lower_tail) {
        speck32_finalize_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                            kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                                ctx->d_stable_mean_abs,
                                                                                n, mask_count, tail_key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (use_auxiliary) {
        status = speck32_reduce_v2_topk(ctx, mask_count, v2_top_k, static_cast<uint8_t>(key_count));
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = speck32_reduce_topk(ctx,
                                 ctx->d_spectra,
                                 mask_count,
                                 top_k,
                                 false,
                                 use_stable || use_lower_tail);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (use_stable) {
        const size_t entry_count = mask_count * top_k;
        const unsigned int blocks = static_cast<unsigned int>((entry_count + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        speck32_decorate_stable_top_entries_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_top_entries, ctx->d_stable_mean_abs, ctx->d_stable_m2_abs, n, top_k, mask_count, key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_auxiliary) {
        status = speck32_copy_auxiliary_to_host(ctx,
                                                mask_count,
                                                zero_words_per_selector,
                                                out_zero_survivors,
                                                v2_top_k,
                                                out_v2_entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    return speck32_copy_topk_to_host(ctx, mask_count, top_k, out_top_entries);
}

static fwht_status_t speck32_gpu_dl_sweep_chunk_mode(speck32_exact_gpu_context_t* ctx,
                                                      unsigned int rounds,
                                                      const uint64_t* master_keys,
                                                      size_t key_count,
                                                      const uint32_t* input_differences,
                                                      const uint32_t* output_differences,
                                                      size_t difference_count,
                                                      int use_codebook,
                                                      size_t top_k,
                                                      speck32_exact_top_entry_t* out_top_entries,
                                                      SpeckDiscoveryMode discovery_mode,
                                                      size_t tail_key_count,
                                                      bool use_auxiliary,
                                                      uint64_t* out_zero_survivors,
                                                      size_t zero_words_per_selector,
                                                      size_t v2_top_k,
                                                      speck32_exact_v2_entry_t* out_v2_entries,
                                                      bool use_ddt_v2,
                                                      bool use_ddt_zero,
                                                      size_t ddt_top_k,
                                                      speck32_exact_v2_entry_t* out_ddt_v2_entries,
                                                      speck32_exact_zero_entry_t* out_ddt_zero_entries,
                                                      uint64_t* out_ddt_zero_counts,
                                                      speck32_exact_gpu_dl_histogram_mode_t histogram_mode =
                                                          SPECK32_EXACT_GPU_DL_HISTOGRAM_AUTO) {
    fwht_status_t status;
    bool use_direct_histogram;
    const bool use_ddt = use_ddt_v2 || use_ddt_zero;
    const bool ddt_only = use_ddt && out_top_entries == NULL && top_k == 0u;
    const bool use_rms = !ddt_only && discovery_mode == kSpeckDiscoveryRms && key_count > 1u;
    const bool use_stable = !ddt_only && discovery_mode == kSpeckDiscoveryStable;
    const bool use_lower_tail = !ddt_only && discovery_mode == kSpeckDiscoveryLowerTail;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = speck32_choose_grid_x(ctx, n, 32u, 512u);

    if (ctx == NULL || master_keys == NULL || input_differences == NULL ||
        (!ddt_only && out_top_entries == NULL)) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || difference_count == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary &&
        (key_count > UINT8_MAX || out_zero_survivors == NULL || out_v2_entries == NULL ||
         zero_words_per_selector != (ctx->spectrum_length + 63u) / 64u ||
         v2_top_k == 0u || v2_top_k > kV2TopKMax)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_ddt &&
        (key_count > UINT8_MAX || ddt_top_k == 0u || ddt_top_k > kV2TopKMax ||
         (use_ddt_v2 && out_ddt_v2_entries == NULL) ||
         (use_ddt_zero && (out_ddt_zero_entries == NULL || out_ddt_zero_counts == NULL ||
                           zero_words_per_selector != (ctx->spectrum_length + 63u) / 64u)))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (histogram_mode != SPECK32_EXACT_GPU_DL_HISTOGRAM_AUTO &&
        histogram_mode != SPECK32_EXACT_GPU_DL_HISTOGRAM_PAIR &&
        histogram_mode != SPECK32_EXACT_GPU_DL_HISTOGRAM_DIRECT) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (histogram_mode == SPECK32_EXACT_GPU_DL_HISTOGRAM_DIRECT &&
        (use_ddt || output_differences != NULL)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if ((use_stable && key_count < 2u) ||
        (use_lower_tail && (tail_key_count == 0u || tail_key_count > key_count ||
                            difference_count > SIZE_MAX / ctx->spectrum_length ||
                            tail_key_count > SIZE_MAX / (difference_count * ctx->spectrum_length))) ||
        (discovery_mode != kSpeckDiscoveryRms && !use_stable && !use_lower_tail)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (!speck32_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (difference_count > ctx->max_chunk_size ||
        (!ddt_only && (top_k == 0u || top_k > ctx->max_top_k || top_k > kTopKMax))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (static_cast<uint64_t>(ctx->spectrum_length) > kSpeckBlockDomainSize) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    status = fwht_gpu_select_device(ctx->gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    use_direct_histogram = speck32_should_use_direct_dl_histogram(
        ctx, histogram_mode, use_ddt, output_differences != NULL, use_rms, use_stable,
        use_lower_tail, tail_key_count, use_auxiliary, use_codebook != 0, difference_count,
        zero_words_per_selector);
    status = speck32_prepare_common_buffers(ctx,
                                            difference_count,
                                            top_k,
                                            !ddt_only,
                                            !ddt_only,
                                            use_rms,
                                            !use_direct_histogram);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (output_differences != NULL) {
        status = speck32_reserve_device_buffer(&ctx->d_fixed_values,
                                               &ctx->d_fixed_values_capacity,
                                               2u * difference_count);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_fixed_values,
                                           input_differences,
                                           difference_count * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));
    if (output_differences != NULL) {
        SPECK32_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_fixed_values + difference_count,
                                               output_differences,
                                               difference_count * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice,
                                               ctx->stream));
    }

    if (use_auxiliary) {
        status = speck32_prepare_auxiliary_buffers(ctx, difference_count, zero_words_per_selector);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_ddt) {
        status = speck32_prepare_ddt_auxiliary_buffers(ctx,
                                                       difference_count,
                                                       zero_words_per_selector,
                                                       use_ddt_v2,
                                                       use_ddt_zero);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (use_rms) {
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_rms_accum,
                                               0,
                                               difference_count * ctx->spectrum_length * sizeof(double),
                                               ctx->stream));
    }
    if (use_stable) {
        status = speck32_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               difference_count * ctx->spectrum_length);
        if (status == FWHT_SUCCESS) {
            status = speck32_reserve_device_buffer(&ctx->d_stable_m2_abs,
                                                   &ctx->d_stable_m2_abs_capacity,
                                                   difference_count * ctx->spectrum_length);
        }
        if (status != FWHT_SUCCESS) return status;
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_mean_abs, 0,
                                               difference_count * ctx->spectrum_length * sizeof(float), ctx->stream));
        SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_m2_abs, 0,
                                               difference_count * ctx->spectrum_length * sizeof(float), ctx->stream));
    }
    if (use_lower_tail) {
        const size_t lower_tail_elements = tail_key_count * difference_count * ctx->spectrum_length;

        status = speck32_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               lower_tail_elements);
        if (status != FWHT_SUCCESS) return status;
        speck32_initialize_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   n, difference_count, tail_key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = speck32_upload_round_keys(ctx, master_keys[key_index], rounds);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_codebook) {
            status = speck32_prepare_codebook(ctx, rounds, false);
            if (status != FWHT_SUCCESS) {
                return status;
            }
        }

        if (use_direct_histogram) {
            SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_spectra,
                                                   0,
                                                   difference_count * ctx->spectrum_length * sizeof(double),
                                                   ctx->stream));
            if (use_codebook) {
                speck32_dl_direct_histogram_kernel<true><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                           kThreadsPerBlock,
                                                           0,
                                                           ctx->stream>>>(ctx->d_round_keys,
                                                                          rounds,
                                                                          ctx->d_codebook,
                                                                          ctx->d_fixed_values,
                                                                          n,
                                                                          ctx->d_spectra);
            } else {
                speck32_dl_direct_histogram_kernel<false><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                            kThreadsPerBlock,
                                                            0,
                                                            ctx->stream>>>(ctx->d_round_keys,
                                                                           rounds,
                                                                           NULL,
                                                                           ctx->d_fixed_values,
                                                                           n,
                                                                           ctx->d_spectra);
            }
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else {
            SPECK32_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_dl_pair_counts,
                                                   0,
                                                   difference_count * ctx->spectrum_length * sizeof(uint32_t),
                                                   ctx->stream));

            if (output_differences != NULL) {
                speck32_launch_boomerang_linear_histogram(
                    ctx, rounds, use_codebook, ctx->d_fixed_values,
                    ctx->d_fixed_values + difference_count, n, difference_count, grid_x);
            } else {
            const bool use_shared_hash = speck32_use_legacy_dl_shared_hash();
            if (use_codebook && use_shared_hash) {
                speck32_dl_histogram_kernel<true, true><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                   kThreadsPerBlock,
                                                   0,
                                                   ctx->stream>>>(ctx->d_round_keys,
                                                                  rounds,
                                                                  ctx->d_codebook,
                                                                  ctx->d_fixed_values,
                                                                  n,
                                                                  ctx->d_dl_pair_counts);
            } else if (use_codebook) {
                speck32_dl_histogram_kernel<true, false><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                    kThreadsPerBlock,
                                                    0,
                                                    ctx->stream>>>(ctx->d_round_keys,
                                                                   rounds,
                                                                   ctx->d_codebook,
                                                                   ctx->d_fixed_values,
                                                                   n,
                                                                   ctx->d_dl_pair_counts);
            } else if (use_shared_hash) {
                speck32_dl_histogram_kernel<false, true><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                    kThreadsPerBlock,
                                                    0,
                                                    ctx->stream>>>(ctx->d_round_keys,
                                                                   rounds,
                                                                   NULL,
                                                                   ctx->d_fixed_values,
                                                                   n,
                                                                   ctx->d_dl_pair_counts);
            } else {
                speck32_dl_histogram_kernel<false, false><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                     kThreadsPerBlock,
                                                     0,
                                                     ctx->stream>>>(ctx->d_round_keys,
                                                                    rounds,
                                                                    NULL,
                                                                    ctx->d_fixed_values,
                                                                    n,
                                                                    ctx->d_dl_pair_counts);
            }
                }
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());

                if (use_ddt) {
                    speck32_ddt_auxiliary_update_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                               kThreadsPerBlock,
                                                               0,
                                                               ctx->stream>>>(
                        use_ddt_zero ? ctx->d_ddt_zero_survivors : NULL,
                        zero_words_per_selector,
                        use_ddt_v2 ? ctx->d_ddt_min_v2 : NULL,
                        use_ddt_v2 ? ctx->d_ddt_key_count_at_min_v2 : NULL,
                        ctx->d_dl_pair_counts,
                        n,
                        difference_count);
                    SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
                }

                if (ddt_only) {
                    continue;
                }

                speck32_dl_expand_pair_counts_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                        kThreadsPerBlock,
                                                        0,
                                                        ctx->stream>>>(ctx->d_dl_pair_counts,
                                                                       n,
                                                                       difference_count,
                                                                       ctx->d_spectra);
                SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
            }

        status = fwht_batch_f64_cuda_device_async(ctx->d_spectra,
                                                  ctx->spectrum_length,
                                                  difference_count,
                                                  ctx->stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_auxiliary) {
            speck32_auxiliary_update_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                             kThreadsPerBlock,
                                             0,
                                             ctx->stream>>>(ctx->d_zero_survivors,
                                                            zero_words_per_selector,
                                                            ctx->d_min_walsh_v2,
                                                            ctx->d_key_count_at_min_v2,
                                                            ctx->d_spectra,
                                                            n,
                                                            difference_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        }

        if (use_rms) {
            speck32_accumulate_squared_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_rms_accum,
                                                               ctx->d_spectra,
                                                               n,
                                                               difference_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_stable) {
            speck32_accumulate_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   ctx->d_stable_m2_abs,
                                                                                   ctx->d_spectra, n, difference_count,
                                                                                   key_index + 1u);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_lower_tail) {
            speck32_accumulate_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                   kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                       ctx->d_spectra, n, difference_count,
                                                                                       tail_key_count);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        } else {
            speck32_scale_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                   kThreadsPerBlock,
                                   0,
                                   ctx->stream>>>(ctx->d_spectra,
                                                  n,
                                                  difference_count,
                                                  kNormalization);
            SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (use_rms) {
        const double inv_key_count = 1.0 / static_cast<double>(key_count);
        speck32_finalize_rms_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                      kThreadsPerBlock,
                                      0,
                                      ctx->stream>>>(ctx->d_spectra,
                                                     ctx->d_rms_accum,
                                                     n,
                                                     difference_count,
                                                     inv_key_count,
                                                     kNormalization);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_stable) {
        speck32_finalize_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                        kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                            ctx->d_stable_mean_abs,
                                                                            ctx->d_stable_m2_abs,
                                                                            n, difference_count, key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (use_lower_tail) {
        speck32_finalize_lower_tail_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                            kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                                ctx->d_stable_mean_abs,
                                                                                n, difference_count, tail_key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (use_ddt_v2) {
        status = speck32_reduce_v2_topk_from_buffers(ctx,
                                                      ctx->d_ddt_min_v2,
                                                      ctx->d_ddt_key_count_at_min_v2,
                                                      difference_count,
                                                      ddt_top_k,
                                                      static_cast<uint8_t>(key_count));
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_ddt_zero) {
        status = speck32_reduce_ddt_zero_topk(ctx,
                                               difference_count,
                                               zero_words_per_selector,
                                               ddt_top_k);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_ddt) {
        status = speck32_copy_ddt_auxiliary_to_host(ctx,
                                                     difference_count,
                                                     ddt_top_k,
                                                     use_ddt_v2,
                                                     out_ddt_v2_entries,
                                                     use_ddt_zero,
                                                     out_ddt_zero_entries,
                                                     out_ddt_zero_counts);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (ddt_only) {
        return FWHT_SUCCESS;
    }
    if (use_auxiliary) {
        status = speck32_reduce_v2_topk(ctx, difference_count, v2_top_k, static_cast<uint8_t>(key_count));
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = speck32_reduce_topk(ctx,
                                 ctx->d_spectra,
                                 difference_count,
                                 top_k,
                                 true,
                                 use_stable || use_lower_tail);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (use_stable) {
        const size_t entry_count = difference_count * top_k;
        const unsigned int blocks = static_cast<unsigned int>((entry_count + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        speck32_decorate_stable_top_entries_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_top_entries, ctx->d_stable_mean_abs, ctx->d_stable_m2_abs, n, top_k, difference_count, key_count);
        SPECK32_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_auxiliary) {
        status = speck32_copy_auxiliary_to_host(ctx,
                                                difference_count,
                                                zero_words_per_selector,
                                                out_zero_survivors,
                                                v2_top_k,
                                                out_v2_entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    return speck32_copy_topk_to_host(ctx, difference_count, top_k, out_top_entries);
}

fwht_status_t fwhtc_speck32_gpu_linear_sweep_chunk_topk(speck32_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint64_t* master_keys,
                                                        size_t key_count,
                                                        int fixed_input_side,
                                                        const uint32_t* fixed_masks,
                                                        size_t mask_count,
                                                        int use_codebook,
                                                        size_t top_k,
                                                        speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_linear_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                                fixed_input_side, fixed_masks, mask_count,
                                                use_codebook, top_k, out_top_entries,
                                                kSpeckDiscoveryRms,
                                                0u,
                                                false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwhtc_speck32_gpu_dl_sweep_chunk_topk(speck32_exact_gpu_context_t* ctx,
                                                    unsigned int rounds,
                                                    const uint64_t* master_keys,
                                                    size_t key_count,
                                                    const uint32_t* input_differences,
                                                    size_t difference_count,
                                                    int use_codebook,
                                                    size_t top_k,
                                                    speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                            input_differences, NULL, difference_count,
                                            use_codebook, top_k, out_top_entries,
                                            kSpeckDiscoveryRms,
                                            0u,
                                            false, NULL, 0u, 0u, NULL,
                                            false, false, 0u, NULL, NULL, NULL);
}

fwht_status_t fwhtc_speck32_gpu_boomerang_linear_sweep_chunk_topk(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    const uint32_t* output_differences,
    size_t pair_count,
    int use_codebook,
    speck32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, output_differences,
        pair_count, use_codebook, top_k, out_top_entries,
        static_cast<SpeckDiscoveryMode>(discovery_mode),
        0u,
        false, NULL, 0u, 0u, NULL,
        false, false, 0u, NULL, NULL, NULL);
}

fwht_status_t fwhtc_speck32_gpu_linear_sweep_chunk_aux(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    speck32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    speck32_exact_v2_entry_t* out_v2_entries) {
    return speck32_gpu_linear_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, top_k, out_top_entries, static_cast<SpeckDiscoveryMode>(discovery_mode),
        0u,
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries);
}

fwht_status_t fwhtc_speck32_gpu_dl_sweep_chunk_aux(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    speck32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    speck32_exact_v2_entry_t* out_v2_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, NULL, difference_count,
        use_codebook, top_k, out_top_entries, static_cast<SpeckDiscoveryMode>(discovery_mode),
        0u,
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries,
        false, false, 0u, NULL, NULL, NULL);
}

    fwht_status_t fwhtc_speck32_gpu_dl_sweep_chunk_aux_ddt(
        speck32_exact_gpu_context_t* ctx,
        unsigned int rounds,
        const uint64_t* master_keys,
        size_t key_count,
        const uint32_t* input_differences,
        size_t difference_count,
        int use_codebook,
        speck32_exact_discovery_mode_t discovery_mode,
        size_t tail_key_count,
        size_t top_k,
        speck32_exact_top_entry_t* out_top_entries,
        uint64_t* out_zero_survivors,
        size_t zero_words_per_selector,
        size_t v2_top_k,
        speck32_exact_v2_entry_t* out_v2_entries,
        int track_ddt_v2,
        int track_ddt_zero,
        size_t ddt_top_k,
        speck32_exact_v2_entry_t* out_ddt_v2_entries,
        speck32_exact_zero_entry_t* out_ddt_zero_entries,
        uint64_t* out_ddt_zero_counts,
        speck32_exact_gpu_dl_histogram_mode_t histogram_mode) {
        return speck32_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, NULL, difference_count,
        use_codebook, top_k, out_top_entries, static_cast<SpeckDiscoveryMode>(discovery_mode),
        tail_key_count, out_zero_survivors != NULL || out_v2_entries != NULL,
        out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries,
        track_ddt_v2 != 0, track_ddt_zero != 0, ddt_top_k,
        out_ddt_v2_entries, out_ddt_zero_entries, out_ddt_zero_counts, histogram_mode);
    }

fwht_status_t fwhtc_speck32_gpu_linear_sweep_chunk_aux_lower_tail(
    speck32_exact_gpu_context_t* ctx, unsigned int rounds, const uint64_t* master_keys,
    size_t key_count, int fixed_input_side, const uint32_t* fixed_masks, size_t mask_count,
    int use_codebook, size_t tail_key_count, size_t top_k,
    speck32_exact_top_entry_t* out_top_entries, uint64_t* out_zero_survivors,
    size_t zero_words_per_selector, size_t v2_top_k, speck32_exact_v2_entry_t* out_v2_entries) {
    return speck32_gpu_linear_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, top_k, out_top_entries, kSpeckDiscoveryLowerTail, tail_key_count,
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries);
}

fwht_status_t fwhtc_speck32_gpu_dl_sweep_chunk_aux_lower_tail(
    speck32_exact_gpu_context_t* ctx, unsigned int rounds, const uint64_t* master_keys,
    size_t key_count, const uint32_t* input_differences, size_t difference_count,
    int use_codebook, size_t tail_key_count, size_t top_k,
    speck32_exact_top_entry_t* out_top_entries, uint64_t* out_zero_survivors,
    size_t zero_words_per_selector, size_t v2_top_k, speck32_exact_v2_entry_t* out_v2_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, NULL, difference_count,
        use_codebook, top_k, out_top_entries, kSpeckDiscoveryLowerTail, tail_key_count,
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries,
        false, false, 0u, NULL, NULL, NULL);
}

fwht_status_t fwhtc_speck32_gpu_linear_discovery_chunk_stable(speck32_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint64_t* master_keys,
                                                              size_t key_count,
                                                              int fixed_input_side,
                                                              const uint32_t* fixed_masks,
                                                              size_t mask_count,
                                                              int use_codebook,
                                                              size_t top_k,
                                                              speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_linear_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                                fixed_input_side, fixed_masks, mask_count,
                                                use_codebook, top_k, out_top_entries,
                                                kSpeckDiscoveryStable,
                                                0u,
                                                false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwhtc_speck32_gpu_dl_discovery_chunk_stable(speck32_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint64_t* master_keys,
                                                          size_t key_count,
                                                          const uint32_t* input_differences,
                                                          size_t difference_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                            input_differences, NULL, difference_count,
                                            use_codebook, top_k, out_top_entries,
                                            kSpeckDiscoveryStable,
                                            0u,
                                            false, NULL, 0u, 0u, NULL,
                                            false, false, 0u, NULL, NULL, NULL);
}

fwht_status_t fwhtc_speck32_gpu_linear_discovery_chunk_lower_tail(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_linear_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, top_k, out_top_entries, kSpeckDiscoveryLowerTail, tail_key_count,
        false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwhtc_speck32_gpu_dl_discovery_chunk_lower_tail(
    speck32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    speck32_exact_top_entry_t* out_top_entries) {
    return speck32_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, NULL, difference_count,
        use_codebook, top_k, out_top_entries, kSpeckDiscoveryLowerTail, tail_key_count,
        false, NULL, 0u, 0u, NULL,
        false, false, 0u, NULL, NULL, NULL);
}

size_t fwhtc_speck32_gpu_auxiliary_temporary_bytes(size_t selector_count, size_t v2_top_k) {
    cudaDeviceProp props;
    unsigned int stage_blocks;
    size_t candidate_count;
    int gpu_device;

    if (selector_count == 0u || v2_top_k == 0u || v2_top_k > kV2TopKMax ||
        cudaGetDevice(&gpu_device) != cudaSuccess ||
        fwht_gpu_select_device(gpu_device) != FWHT_SUCCESS ||
        cudaGetDeviceProperties(&props, gpu_device) != cudaSuccess) {
        return 0u;
    }
    stage_blocks = std::max(128u, static_cast<unsigned int>(props.multiProcessorCount * 8));
    if (props.maxGridSize[0] > 0 && stage_blocks > static_cast<unsigned int>(props.maxGridSize[0])) {
        stage_blocks = static_cast<unsigned int>(props.maxGridSize[0]);
    }
    if (selector_count > SIZE_MAX / v2_top_k ||
        selector_count * v2_top_k > SIZE_MAX / (static_cast<size_t>(stage_blocks) + 1u)) {
        return SIZE_MAX;
    }
    candidate_count = selector_count * v2_top_k * (static_cast<size_t>(stage_blocks) + 1u);
    if (candidate_count > (SIZE_MAX - v2_top_k) / sizeof(SpeckGpuV2Candidate)) {
        return SIZE_MAX;
    }
    return (candidate_count + v2_top_k) * sizeof(SpeckGpuV2Candidate);
}

fwht_status_t fwhtc_speck32_gpu_dl_pinned_coefficients(speck32_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint64_t* master_keys,
                                                       size_t key_count,
                                                       uint32_t input_difference,
                                                       uint32_t output_mask,
                                                       double* out_values,
                                                       double* out_rms,
                                                       int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    cudaStream_t stream = NULL;
    bool stream_created = false;
    uint16_t* d_round_keys = NULL;
    long long* d_scalar_sum = NULL;
    double sum_squared = 0.0;

    if (master_keys == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (!speck32_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    if (ctx != NULL) {
        status = fwht_gpu_select_device(ctx->gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        stream = ctx->stream_created ? ctx->stream : 0;
        status = speck32_reserve_device_buffer(&ctx->d_round_keys,
                                               &ctx->d_round_keys_capacity,
                                               SPECK32_EXACT_MAX_ROUNDS);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        status = speck32_reserve_device_buffer(&ctx->d_scalar_sum,
                                               &ctx->d_scalar_sum_capacity,
                                               1u);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        d_round_keys = ctx->d_round_keys;
        d_scalar_sum = ctx->d_scalar_sum;
    } else {
        status = fwht_gpu_select_device(gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        SPECK32_GPU_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        stream_created = true;

        SPECK32_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                                          SPECK32_EXACT_MAX_ROUNDS * sizeof(uint16_t)));
        SPECK32_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scalar_sum),
                                          sizeof(long long)));
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        uint16_t host_round_keys[SPECK32_EXACT_MAX_ROUNDS] = {0};
        long long host_sum = 0;
        double value;

        if (!speck32_init_round_keys_from_le64(master_keys[key_index], rounds, host_round_keys)) {
            status = FWHT_ERROR_INVALID_ARGUMENT;
            goto cleanup;
        }

        SPECK32_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(d_round_keys,
                                                      host_round_keys,
                                                      rounds * sizeof(uint16_t),
                                                      cudaMemcpyHostToDevice,
                                                      stream),
                                      status);

        if (input_difference == 0u) {
            value = 1.0;
        } else {
            const uint64_t pair_count = UINT64_C(1) << 31;
            const unsigned int grid_x = (ctx != NULL)
                ? speck32_choose_grid_x(ctx, pair_count, 32u, 512u)
                : 2048u;

            SPECK32_GPU_CUDA_CHECK_STATUS(cudaMemsetAsync(d_scalar_sum,
                                                          0,
                                                          sizeof(long long),
                                                          stream),
                                          status);

            speck32_dl_pinned_sum_kernel<<<grid_x, kThreadsPerBlock, 0, stream>>>(d_round_keys,
                                                                                   rounds,
                                                                                   input_difference,
                                                                                   output_mask,
                                                                                   pair_count,
                                                                                   d_scalar_sum);
            SPECK32_GPU_CUDA_CHECK_STATUS(cudaGetLastError(), status);

            SPECK32_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(&host_sum,
                                                          d_scalar_sum,
                                                          sizeof(host_sum),
                                                          cudaMemcpyDeviceToHost,
                                                          stream),
                                          status);
            SPECK32_GPU_CUDA_CHECK_STATUS(cudaStreamSynchronize(stream), status);

            value = static_cast<double>(host_sum) * kNormalization;
        }

        if (out_values != NULL) {
            out_values[key_index] = value;
        }
        sum_squared += value * value;
    }

    if (out_rms != NULL) {
        *out_rms = sqrt(sum_squared / static_cast<double>(key_count));
    }

cleanup:
    if (ctx == NULL) {
        if (d_scalar_sum != NULL) {
            cudaFree(d_scalar_sum);
        }
        if (d_round_keys != NULL) {
            cudaFree(d_round_keys);
        }
        if (stream_created && stream != NULL) {
            cudaStreamDestroy(stream);
        }
    }

    return status;
}

fwht_status_t fwhtc_speck32_gpu_cube_output_xor(const speck32_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device) {
    return speck32_gpu_cube_output_xor(schedule,
                                       cube_base,
                                       cube_mask,
                                       out_output_xor,
                                       gpu_device);
}

fwht_status_t fwhtc_speck32_gpu_cube_divisibility(
    const speck32_exact_key_t* schedules,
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
    return speck32_gpu_cube_divisibility(schedules,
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

#ifdef __cplusplus
}
#endif
