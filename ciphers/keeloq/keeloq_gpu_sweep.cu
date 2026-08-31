/*
 * KeeLoq exact-analysis GPU pipeline helpers. The KeeLoq round function was
 * adapted on 2026-08-01 from GPL-3.0 hadipourh/KeeLoq revision 58485b2.
 *
 * Keeps KEELOQ linear and differential-linear sweep pipelines on device:
 * table/histogram synthesis -> FWHT -> normalization -> RMS/top-k reduction.
 */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "keeloq_exact.h"

#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

struct KeeLoqGpuCandidate {
    uint32_t mask;
    double value;
    double score;
};

typedef keeloq_exact_v2_entry_t KeeLoqGpuV2Candidate;

struct keeloq_exact_gpu_context {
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

    uint64_t* d_zero_survivors;
    size_t d_zero_survivors_capacity;
    uint8_t* d_min_walsh_v2;
    size_t d_min_walsh_v2_capacity;
    uint8_t* d_key_count_at_min_v2;
    size_t d_key_count_at_min_v2_capacity;

    KeeLoqGpuV2Candidate* d_v2_stage;
    size_t d_v2_stage_capacity;
    KeeLoqGpuV2Candidate* d_v2_per_selector;
    size_t d_v2_per_selector_capacity;
    KeeLoqGpuV2Candidate* d_v2_entries;
    size_t d_v2_entries_capacity;

    keeloq_exact_top_entry_t* d_top_entries;
    size_t d_top_entries_capacity;

    KeeLoqGpuCandidate* d_top_stage;
    size_t d_top_stage_capacity;
    unsigned int top_stage_blocks;

    long long* d_scalar_sum;
    size_t d_scalar_sum_capacity;

    keeloq_exact_top_entry_t* h_top_entries;
    size_t h_top_entries_capacity;
    bool h_top_entries_pinned;
};

namespace {

constexpr unsigned int kThreadsPerBlock = 256u;
constexpr unsigned int kTopKMax = 128u;
constexpr unsigned int kV2TopKMax = 256u;
constexpr unsigned int kDlSharedHashSize = 4096u;
constexpr double kNormalization = 1.0 / 4294967296.0;
constexpr double kStableScale = 65536.0;
constexpr uint64_t kKeeLoqBlockDomainSize = UINT64_C(1) << 32;

enum KeeLoqDiscoveryMode {
    kKeeLoqDiscoveryRms = 0,
    kKeeLoqDiscoveryStable = 1
};

static bool keeloq_use_legacy_dl_shared_hash(void) {
    static int use_shared_hash = -1;
    if (use_shared_hash < 0) {
        const char* mode = getenv("FWHT_DL_HISTOGRAM_MODE");
        use_shared_hash = mode != NULL && strcmp(mode, "shared") == 0;
        fprintf(stderr, "[libfwht] KeeLoq DL histogram: %s\n",
                use_shared_hash ? "legacy shared hash" : "direct global atomics");
    }
    return use_shared_hash != 0;
}

static fwht_status_t keeloq_gpu_report(cudaError_t err, const char* file, int line) {
    fprintf(stderr, "KeeLoq GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(err));
    return FWHT_ERROR_CUDA;
}

#define KEELOQ_GPU_CUDA_CHECK(call)                                                   \
    do {                                                                                \
        cudaError_t keeloq_gpu_err__ = (call);                                         \
        if (keeloq_gpu_err__ != cudaSuccess) {                                         \
            return keeloq_gpu_report(keeloq_gpu_err__, __FILE__, __LINE__);          \
        }                                                                               \
    } while (0)

#define KEELOQ_GPU_CUDA_CHECK_STATUS(call, status_var)                                 \
    do {                                                                                 \
        cudaError_t keeloq_gpu_err__ = (call);                                          \
        if (keeloq_gpu_err__ != cudaSuccess) {                                          \
            status_var = keeloq_gpu_report(keeloq_gpu_err__, __FILE__, __LINE__);     \
            goto cleanup;                                                                \
        }                                                                                \
    } while (0)

static bool keeloq_is_power_of_2(size_t n) {
    return n != 0u && (n & (n - 1u)) == 0u;
}

static bool keeloq_rounds_supported(unsigned int rounds) {
    return rounds >= 1u && rounds <= KEELOQ_EXACT_MAX_ROUNDS;
}

static int keeloq_init_round_keys_from_le64(uint64_t master_key,
                                              unsigned int rounds,
                                              uint16_t out_round_keys[KEELOQ_EXACT_MAX_ROUNDS]) {
    if (!keeloq_rounds_supported(rounds) || out_round_keys == NULL) {
        return 0;
    }
    memcpy(out_round_keys, &master_key, sizeof(master_key));
    return 1;
}

__device__ __forceinline__ unsigned int keeloq_nlf_device(uint32_t state, bool inverse) {
    const uint32_t input = inverse
        ? (((state >> 30u) & 1u) << 4u) | (((state >> 25u) & 1u) << 3u) |
          (((state >> 19u) & 1u) << 2u) | (((state >> 8u) & 1u) << 1u) | (state & 1u)
        : (((state >> 31u) & 1u) << 4u) | (((state >> 26u) & 1u) << 3u) |
          (((state >> 20u) & 1u) << 2u) | (((state >> 9u) & 1u) << 1u) |
          ((state >> 1u) & 1u);
    return (KEELOQ_EXACT_NLF >> input) & 1u;
}

__device__ __forceinline__ uint32_t keeloq_encrypt_device(const uint16_t* round_keys,
                                                             unsigned int rounds,
                                                             uint32_t plaintext) {
    uint32_t state = plaintext;
    const uint64_t master_key = *reinterpret_cast<const uint64_t*>(round_keys);
    for (unsigned int round_index = 0u; round_index < rounds; ++round_index) {
        const unsigned int feedback = static_cast<unsigned int>((master_key >> (round_index & 63u)) & 1u) ^
            ((state >> 16u) & 1u) ^
            (state & 1u) ^ keeloq_nlf_device(state, false);
        state = (state >> 1u) | (feedback << 31u);
    }
    return state;
}

__device__ __forceinline__ uint32_t keeloq_decrypt_device(const uint16_t* round_keys,
                                                             unsigned int rounds,
                                                             uint32_t ciphertext) {
    uint32_t state = ciphertext;
    const uint64_t master_key = *reinterpret_cast<const uint64_t*>(round_keys);
    for (unsigned int round_index = 0u; round_index < rounds; ++round_index) {
        const unsigned int key_index = (rounds - 1u - round_index) & 63u;
        const unsigned int feedback = static_cast<unsigned int>((master_key >> key_index) & 1u) ^
            ((state >> 31u) & 1u) ^ ((state >> 15u) & 1u) ^ keeloq_nlf_device(state, true);
        state = (state << 1u) | feedback;
    }
    return state;
}

__device__ __forceinline__ uint64_t keeloq_expand_zero_bit_device(uint64_t compressed_value,
                                                                    unsigned int zero_bit_index) {
    const uint64_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

template <bool Inverse>
__global__ void keeloq_codebook_kernel(const uint16_t* round_keys,
                                        unsigned int rounds,
                                        uint32_t* codebook,
                                        uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const uint32_t point = static_cast<uint32_t>(idx);
        codebook[static_cast<size_t>(idx)] = Inverse
            ? keeloq_decrypt_device(round_keys, rounds, point)
            : keeloq_encrypt_device(round_keys, rounds, point);
        idx += stride;
    }
}

template <bool FixedInputSide, bool UseCodebook>
__global__ void keeloq_linear_fill_kernel(const uint16_t* round_keys,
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
                : keeloq_decrypt_device(round_keys, rounds, point);
        } else {
            value = UseCodebook
                ? codebook[static_cast<size_t>(idx)]
                : keeloq_encrypt_device(round_keys, rounds, point);
        }

        const unsigned int bit = __popc(value & fixed_mask) & 1u;
        spectrum[static_cast<size_t>(idx)] = bit ? -1.0 : 1.0;
        idx += stride;
    }
}

template <bool UseCodebook, bool UseSharedHash>
__global__ void keeloq_dl_histogram_kernel(const uint16_t* round_keys,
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
        const uint64_t left_point = keeloq_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_point = left_point ^ static_cast<uint64_t>(input_difference);

        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(left_point)]
            : keeloq_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_point));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(right_point)]
            : keeloq_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_point));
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

__global__ void keeloq_dl_expand_pair_counts_kernel(const uint32_t* pair_histograms,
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

__global__ void keeloq_scale_kernel(double* spectra,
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

__global__ void keeloq_auxiliary_initialize_zero_kernel(uint64_t* zero_survivors,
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

__global__ void keeloq_auxiliary_initialize_v2_kernel(uint8_t* min_walsh_v2,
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

__global__ void keeloq_auxiliary_update_kernel(uint64_t* zero_survivors,
                                                 size_t words_per_selector,
                                                 uint8_t* min_walsh_v2,
                                                 uint8_t* key_count_at_min_v2,
                                                 const double* raw_spectra,
                                                 uint64_t n,
                                                 size_t batch,
                                                 bool track_zero,
                                                 bool track_v2) {
    const size_t selector = static_cast<size_t>(blockIdx.y);
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (selector >= batch) {
        return;
    }

    uint64_t* zero_words = track_zero
        ? zero_survivors + selector * words_per_selector : NULL;
    uint8_t* min_values = track_v2
        ? min_walsh_v2 + selector * static_cast<size_t>(n) : NULL;
    uint8_t* counts = track_v2
        ? key_count_at_min_v2 + selector * static_cast<size_t>(n) : NULL;
    const double* spectrum = raw_spectra + selector * static_cast<size_t>(n);

    while (index < n) {
        if (index != 0u) {
            const long long signed_walsh = static_cast<long long>(spectrum[static_cast<size_t>(index)]);
            if (signed_walsh != 0LL) {
                const unsigned long long magnitude = signed_walsh < 0LL
                    ? static_cast<unsigned long long>(-signed_walsh)
                    : static_cast<unsigned long long>(signed_walsh);
                if (track_zero) {
                    atomicAnd(reinterpret_cast<unsigned long long*>(zero_words + index / 64u),
                              ~(UINT64_C(1) << (index & 63u)));
                }
                if (track_v2) {
                    const uint8_t floor = static_cast<uint8_t>(
                        __ffsll(static_cast<long long>(magnitude)) - 1);
                    const size_t value_index = static_cast<size_t>(index);
                    const uint8_t previous_floor = min_values[value_index];

                    if (floor < previous_floor) {
                        min_values[value_index] = floor;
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

__global__ void keeloq_accumulate_squared_kernel(double* accum,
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

__global__ void keeloq_finalize_rms_kernel(double* spectra,
/*

                                            __global__ void keeloq_accumulate_stable_kernel(float* mean_abs,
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

                                            __global__ void keeloq_finalize_stable_kernel(double* scores,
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

                                            __global__ void keeloq_decorate_stable_top_entries_kernel(keeloq_exact_top_entry_t* entries,
                                                                                                        const float* mean_abs,
                                                                                                        const float* m2_abs,
                                                                                                        size_t top_k,
                                                                                                        size_t batch,
                                                                                                        size_t key_count) {
                                                const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                                                const size_t entry_count = batch * top_k;

                                                if (entry_index < entry_count) {
                                                    keeloq_exact_top_entry_t* entry = entries + entry_index;
                                                    const size_t spectrum_index = entry_index / top_k;
                                                    const size_t value_index = static_cast<size_t>(entry->mask);
                                                    const float mean = mean_abs[spectrum_index * static_cast<size_t>(kKeeLoqBlockDomainSize) + value_index];
                                                    const float m2 = m2_abs[spectrum_index * static_cast<size_t>(kKeeLoqBlockDomainSize) + value_index];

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

__global__ void keeloq_accumulate_stable_kernel(float* mean_abs,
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

__global__ void keeloq_finalize_stable_kernel(double* scores,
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

__global__ void keeloq_decorate_stable_top_entries_kernel(keeloq_exact_top_entry_t* entries,
                                                            const float* mean_abs,
                                                            const float* m2_abs,
                                                            uint64_t n,
                                                            size_t top_k,
                                                            size_t batch,
                                                            size_t key_count) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (entry_index < batch * top_k) {
        keeloq_exact_top_entry_t* entry = entries + entry_index;
        const size_t spectrum_index = entry_index / top_k;
        const size_t value_index = static_cast<size_t>(entry->mask);
        const float mean = mean_abs[spectrum_index * static_cast<size_t>(n) + value_index];
        const float m2 = m2_abs[spectrum_index * static_cast<size_t>(n) + value_index];
        entry->mean_abs = static_cast<double>(mean) / kStableScale;
        entry->stddev_abs = sqrt(m2 > 0.0f
            ? static_cast<double>(m2) / static_cast<double>(key_count - 1u) : 0.0) / kStableScale;
    }
}

__device__ __forceinline__ void keeloq_topk_insert(double score,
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


__device__ __forceinline__ bool keeloq_candidate_better(double lhs_score,
                                                          uint32_t lhs_mask,
                                                          double rhs_score,
                                                          uint32_t rhs_mask) {
    return lhs_score > rhs_score || (lhs_score == rhs_score && lhs_mask < rhs_mask);
}

__device__ __forceinline__ void keeloq_block_sort_candidates(double* scores,
                                                               double* values,
                                                               uint32_t* masks) {
    const unsigned int index = threadIdx.x;
    for (unsigned int size = 2u; size <= kThreadsPerBlock; size <<= 1u) {
        for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const unsigned int partner = index ^ stride;
            if (partner > index) {
                const bool descending = (index & size) == 0u;
                const bool partner_better = keeloq_candidate_better(
                    scores[partner], masks[partner], scores[index], masks[index]);
                const bool index_better = keeloq_candidate_better(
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

__global__ void keeloq_topk_stage_filtered_kernel(const double* spectra,
                                                    uint64_t n,
                                                    size_t batch,
                                                    size_t top_k,
                                                    KeeLoqGpuCandidate* stage,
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
            keeloq_candidate_better(score, mask, local_score, local_mask)) {
            local_score = score;
            local_value = value;
            local_mask = mask;
        }
    }

    candidate_scores[threadIdx.x] = local_score;
    candidate_values[threadIdx.x] = local_value;
    candidate_masks[threadIdx.x] = local_mask;
    __syncthreads();
    keeloq_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);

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
        keeloq_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);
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
                keeloq_topk_insert(score,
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


__device__ __forceinline__ bool keeloq_v2_candidate_is_valid(const KeeLoqGpuV2Candidate& candidate) {
    return candidate.min_walsh_v2 != UINT8_MAX;
}

__global__ void keeloq_topk_merge_filtered_kernel(const KeeLoqGpuCandidate* stage,
                                          size_t stage_blocks,
                                          size_t top_k,
                                          size_t batch,
                                          keeloq_exact_top_entry_t* out_top_entries,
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

    const KeeLoqGpuCandidate* src = stage + spectrum_index * stage_blocks * top_k;
    const size_t candidate_count = stage_blocks * top_k;

    double local_score = direct_score ? -DBL_MAX : -1.0;
    double local_value = 0.0;
    uint32_t local_mask = 0u;
    for (size_t idx = threadIdx.x; idx < candidate_count; idx += blockDim.x) {
        const KeeLoqGpuCandidate candidate = src[idx];
        if (candidate.score > local_score) {
            local_score = candidate.score;
            local_value = candidate.value;
            local_mask = candidate.mask;
        }
    }

    while (atomicCAS(&lock_flag, 0, 1) != 0) {
    }
    keeloq_topk_insert(local_score,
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
        const KeeLoqGpuCandidate candidate = src[idx];
        if (candidate.score >= filter_threshold) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            keeloq_topk_insert(candidate.score,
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
    }
}

__device__ __forceinline__ bool keeloq_v2_candidate_better(const KeeLoqGpuV2Candidate& left,
                                                             const KeeLoqGpuV2Candidate& right,
                                                             uint8_t key_count) {
    const bool left_valid = keeloq_v2_candidate_is_valid(left);
    const bool right_valid = keeloq_v2_candidate_is_valid(right);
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

__device__ __forceinline__ void keeloq_v2_insert(const KeeLoqGpuV2Candidate& candidate,
                                                   KeeLoqGpuV2Candidate* entries,
                                                   unsigned int top_k,
                                                   uint8_t key_count) {
    if (!keeloq_v2_candidate_better(candidate, entries[top_k - 1u], key_count)) {
        return;
    }

    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!keeloq_v2_candidate_better(entries[index], entries[index - 1], key_count)) {
            break;
        }
        const KeeLoqGpuV2Candidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ KeeLoqGpuV2Candidate keeloq_v2_empty_candidate(void) {
    KeeLoqGpuV2Candidate candidate;
    candidate.fixed_mask = UINT32_MAX;
    candidate.free_mask = UINT32_MAX;
    candidate.min_walsh_v2 = UINT8_MAX;
    candidate.key_count_at_min_v2 = 0u;
    candidate.reserved = 0u;
    return candidate;
}

__global__ void keeloq_v2_stage_kernel(const uint8_t* min_walsh_v2,
                                         const uint8_t* key_count_at_min_v2,
                                         const uint32_t* fixed_masks,
                                         uint64_t n,
                                         size_t batch,
                                         size_t top_k,
                                         KeeLoqGpuV2Candidate* stage,
                                         size_t stage_blocks,
                                         uint8_t key_count) {
    __shared__ KeeLoqGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.y);

    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = keeloq_v2_empty_candidate();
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
            KeeLoqGpuV2Candidate candidate;
            candidate.fixed_mask = fixed_masks[selector];
            candidate.free_mask = static_cast<uint32_t>(index);
            candidate.min_walsh_v2 = floors[static_cast<size_t>(index)];
            candidate.key_count_at_min_v2 = counts[static_cast<size_t>(index)];
            candidate.reserved = 0u;
            if (keeloq_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {
                }
                keeloq_v2_insert(candidate, entries, count, key_count);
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

__global__ void keeloq_v2_merge_selector_kernel(const KeeLoqGpuV2Candidate* stage,
                                                  size_t stage_blocks,
                                                  size_t top_k,
                                                  size_t batch,
                                                  uint8_t key_count,
                                                  KeeLoqGpuV2Candidate* out_entries) {
    __shared__ KeeLoqGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t selector = static_cast<size_t>(blockIdx.x);
    if (count == 0u || count > kV2TopKMax || selector >= batch) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = keeloq_v2_empty_candidate();
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    const KeeLoqGpuV2Candidate* candidates = stage + selector * stage_blocks * top_k;
    const size_t candidate_count = stage_blocks * top_k;
    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const KeeLoqGpuV2Candidate candidate = candidates[index];
        if (keeloq_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            keeloq_v2_insert(candidate, entries, count, key_count);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();

    KeeLoqGpuV2Candidate* dst = out_entries + selector * top_k;
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        dst[entry] = entries[entry];
    }
}

__global__ void keeloq_v2_merge_global_kernel(const KeeLoqGpuV2Candidate* candidates,
                                                size_t candidate_count,
                                                size_t top_k,
                                                uint8_t key_count,
                                                KeeLoqGpuV2Candidate* out_entries) {
    __shared__ KeeLoqGpuV2Candidate entries[kV2TopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    if (count == 0u || count > kV2TopKMax) {
        return;
    }
    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        entries[entry] = keeloq_v2_empty_candidate();
    }
    if (threadIdx.x == 0u) {
        lock_flag = 0;
    }
    __syncthreads();

    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const KeeLoqGpuV2Candidate candidate = candidates[index];
        if (keeloq_v2_candidate_better(candidate, entries[count - 1u], key_count)) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            keeloq_v2_insert(candidate, entries, count, key_count);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();

    for (unsigned int entry = threadIdx.x; entry < count; entry += blockDim.x) {
        out_entries[entry] = entries[entry];
    }
}

__global__ void keeloq_dl_pinned_sum_kernel(const uint16_t* round_keys,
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
        const uint64_t left_point = keeloq_expand_zero_bit_device(pair_index, split_bit);
        const uint64_t right_point = left_point ^ static_cast<uint64_t>(input_difference);

        const uint32_t left = keeloq_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_point));
        const uint32_t right = keeloq_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_point));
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

__global__ void keeloq_linear_pinned_sum_kernel(const uint16_t* round_keys,
                                                 unsigned int rounds,
                                                 uint32_t input_mask,
                                                 uint32_t output_mask,
                                                 uint64_t domain_size,
                                                 long long* out_sum) {
    __shared__ long long partial[kThreadsPerBlock];
    long long local_sum = 0;
    uint64_t point = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (point < domain_size) {
        const uint32_t plaintext = static_cast<uint32_t>(point);
        const uint32_t ciphertext = keeloq_encrypt_device(round_keys, rounds, plaintext);
        const unsigned int bit = (__popc(plaintext & input_mask) ^
                                  __popc(ciphertext & output_mask)) & 1u;

        local_sum += bit ? -1LL : 1LL;
        point += stride;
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

static unsigned int keeloq_choose_grid_x(const keeloq_exact_gpu_context_t* ctx,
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
static fwht_status_t keeloq_reserve_device_buffer(T** ptr,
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
        return keeloq_gpu_report(err, __FILE__, __LINE__);
    }

    *capacity = required;
    return FWHT_SUCCESS;
}

static void keeloq_release_host_top_entries(keeloq_exact_gpu_context_t* ctx) {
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

static fwht_status_t keeloq_reserve_host_top_entries(keeloq_exact_gpu_context_t* ctx,
                                                       size_t required_entries) {
    fwht_status_t status;

    if (required_entries == 0u) {
        return FWHT_SUCCESS;
    }
    if (ctx->h_top_entries_capacity >= required_entries && ctx->h_top_entries != NULL) {
        return FWHT_SUCCESS;
    }

    keeloq_release_host_top_entries(ctx);

    if (required_entries > (SIZE_MAX / sizeof(keeloq_exact_top_entry_t))) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    status = fwht_gpu_host_alloc(reinterpret_cast<void**>(&ctx->h_top_entries),
                                 required_entries * sizeof(keeloq_exact_top_entry_t));
    if (status == FWHT_SUCCESS && ctx->h_top_entries != NULL) {
        ctx->h_top_entries_pinned = true;
        ctx->h_top_entries_capacity = required_entries;
        return FWHT_SUCCESS;
    }

    ctx->h_top_entries = static_cast<keeloq_exact_top_entry_t*>(
        malloc(required_entries * sizeof(keeloq_exact_top_entry_t)));
    if (ctx->h_top_entries == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }

    ctx->h_top_entries_pinned = false;
    ctx->h_top_entries_capacity = required_entries;
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_upload_round_keys(keeloq_exact_gpu_context_t* ctx,
                                               uint64_t master_key,
                                               unsigned int rounds) {
    uint16_t host_round_keys[KEELOQ_EXACT_MAX_ROUNDS] = {0};

    if (!keeloq_init_round_keys_from_le64(master_key, rounds, host_round_keys)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_round_keys,
                                           host_round_keys,
                                           sizeof(master_key),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));

    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_prepare_codebook(keeloq_exact_gpu_context_t* ctx,
                                              unsigned int rounds,
                                              bool inverse) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = keeloq_choose_grid_x(ctx, n, 32u, 512u);

    status = keeloq_reserve_device_buffer(&ctx->d_codebook,
                                           &ctx->d_codebook_capacity,
                                           ctx->spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (inverse) {
        keeloq_codebook_kernel<true><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys,
            rounds,
            ctx->d_codebook,
            n);
    } else {
        keeloq_codebook_kernel<false><<<grid_x, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_round_keys,
            rounds,
            ctx->d_codebook,
            n);
    }

    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

    ctx->codebook_ready = true;
    ctx->codebook_inverse = inverse;
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_reduce_topk(keeloq_exact_gpu_context_t* ctx,
                                         const double* values,
                                         size_t batch,
                                         size_t top_k,
                                         bool exclude_zero_mask,
                                         bool direct_score) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int blocks_for_n = keeloq_choose_grid_x(ctx, n, 8u, 128u);
    const unsigned int stage_blocks = std::min(blocks_for_n, ctx->top_stage_blocks);
    const size_t stage_entries = batch * static_cast<size_t>(stage_blocks) * top_k;

    status = keeloq_reserve_device_buffer(&ctx->d_top_stage,
                                           &ctx->d_top_stage_capacity,
                                           stage_entries);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    keeloq_topk_stage_filtered_kernel<<<dim3(stage_blocks, static_cast<unsigned int>(batch)),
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
    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

    keeloq_topk_merge_filtered_kernel<<<static_cast<unsigned int>(batch),
                                 kThreadsPerBlock,
                                 0,
                                 ctx->stream>>>(ctx->d_top_stage,
                                                stage_blocks,
                                                top_k,
                                                batch,
                                                ctx->d_top_entries,
                                                direct_score);
    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_copy_topk_to_host(keeloq_exact_gpu_context_t* ctx,
                                                size_t batch,
                                                size_t top_k,
                                                keeloq_exact_top_entry_t* out_top_entries) {
    const size_t entry_count = batch * top_k;
    fwht_status_t status = keeloq_reserve_host_top_entries(ctx, entry_count);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->h_top_entries,
                                           ctx->d_top_entries,
                                           entry_count * sizeof(keeloq_exact_top_entry_t),
                                           cudaMemcpyDeviceToHost,
                                           ctx->stream));
    KEELOQ_GPU_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    memcpy(out_top_entries,
           ctx->h_top_entries,
           entry_count * sizeof(keeloq_exact_top_entry_t));
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_prepare_auxiliary_buffers(keeloq_exact_gpu_context_t* ctx,
                                                        size_t batch,
                                                        size_t zero_words_per_selector,
                                                        bool track_zero,
                                                        bool track_v2) {
    fwht_status_t status;
    const size_t spectrum_elements = batch * ctx->spectrum_length;
    const unsigned int zero_grid_x = keeloq_choose_grid_x(
        ctx, static_cast<uint64_t>(zero_words_per_selector), 8u, 128u);
    const unsigned int spectrum_grid_x = keeloq_choose_grid_x(
        ctx, static_cast<uint64_t>(ctx->spectrum_length), 8u, 128u);

    status = FWHT_SUCCESS;
    if (track_zero) {
        status = keeloq_reserve_device_buffer(&ctx->d_zero_survivors,
                                               &ctx->d_zero_survivors_capacity,
                                               batch * zero_words_per_selector);
    }
    if (status == FWHT_SUCCESS && track_v2) {
        status = keeloq_reserve_device_buffer(&ctx->d_min_walsh_v2,
                                               &ctx->d_min_walsh_v2_capacity,
                                               spectrum_elements);
    }
    if (status == FWHT_SUCCESS && track_v2) {
        status = keeloq_reserve_device_buffer(&ctx->d_key_count_at_min_v2,
                                               &ctx->d_key_count_at_min_v2_capacity,
                                               spectrum_elements);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (track_zero) {
        keeloq_auxiliary_initialize_zero_kernel<<<dim3(zero_grid_x, static_cast<unsigned int>(batch)),
                                                         kThreadsPerBlock,
                                                         0,
                                                         ctx->stream>>>(ctx->d_zero_survivors,
                                                                        zero_words_per_selector,
                                                                        batch);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (track_v2) {
        keeloq_auxiliary_initialize_v2_kernel<<<dim3(spectrum_grid_x, static_cast<unsigned int>(batch)),
                                                       kThreadsPerBlock,
                                                       0,
                                                       ctx->stream>>>(ctx->d_min_walsh_v2,
                                                                      ctx->d_key_count_at_min_v2,
                                                                      static_cast<uint64_t>(ctx->spectrum_length),
                                                                      batch);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_reduce_v2_topk(keeloq_exact_gpu_context_t* ctx,
                                             size_t batch,
                                             size_t top_k,
                                             uint8_t key_count) {
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int blocks_for_n = keeloq_choose_grid_x(ctx, n, 8u, 128u);
    const unsigned int stage_blocks = std::min(blocks_for_n, ctx->top_stage_blocks);
    const size_t stage_entries = batch * static_cast<size_t>(stage_blocks) * top_k;

    if (top_k == 0u || top_k > kV2TopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = keeloq_reserve_device_buffer(&ctx->d_v2_stage,
                                           &ctx->d_v2_stage_capacity,
                                           stage_entries);
    if (status == FWHT_SUCCESS) {
        status = keeloq_reserve_device_buffer(&ctx->d_v2_per_selector,
                                               &ctx->d_v2_per_selector_capacity,
                                               batch * top_k);
    }
    if (status == FWHT_SUCCESS) {
        status = keeloq_reserve_device_buffer(&ctx->d_v2_entries,
                                               &ctx->d_v2_entries_capacity,
                                               top_k);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }

    keeloq_v2_stage_kernel<<<dim3(stage_blocks, static_cast<unsigned int>(batch)),
                              kThreadsPerBlock,
                              0,
                              ctx->stream>>>(ctx->d_min_walsh_v2,
                                             ctx->d_key_count_at_min_v2,
                                             ctx->d_fixed_values,
                                             n,
                                             batch,
                                             top_k,
                                             ctx->d_v2_stage,
                                             stage_blocks,
                                             key_count);
    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    keeloq_v2_merge_selector_kernel<<<static_cast<unsigned int>(batch),
                                        kThreadsPerBlock,
                                        0,
                                        ctx->stream>>>(ctx->d_v2_stage,
                                                       stage_blocks,
                                                       top_k,
                                                       batch,
                                                       key_count,
                                                       ctx->d_v2_per_selector);
    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    keeloq_v2_merge_global_kernel<<<1u, kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_v2_per_selector,
                                                                               batch * top_k,
                                                                               top_k,
                                                                               key_count,
                                                                               ctx->d_v2_entries);
    KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_copy_auxiliary_to_host(keeloq_exact_gpu_context_t* ctx,
                                                     size_t batch,
                                                     size_t zero_words_per_selector,
                                                     uint64_t* out_zero_survivors,
                                                     size_t v2_top_k,
                                                     keeloq_exact_v2_entry_t* out_v2_entries) {
    if (out_zero_survivors != NULL) {
        KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(out_zero_survivors,
                                               ctx->d_zero_survivors,
                                               batch * zero_words_per_selector * sizeof(uint64_t),
                                               cudaMemcpyDeviceToHost,
                                               ctx->stream));
    }
    if (out_v2_entries != NULL) {
        KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(out_v2_entries,
                                               ctx->d_v2_entries,
                                               v2_top_k * sizeof(*out_v2_entries),
                                               cudaMemcpyDeviceToHost,
                                               ctx->stream));
    }
    KEELOQ_GPU_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return FWHT_SUCCESS;
}

static fwht_status_t keeloq_prepare_common_buffers(keeloq_exact_gpu_context_t* ctx,
                                                    size_t batch,
                                                    size_t top_k,
                                                    bool need_rms_accum,
                                                    bool need_dl_pair_counts) {
    fwht_status_t status;
    const size_t spectrum_elements = batch * ctx->spectrum_length;

    status = keeloq_reserve_device_buffer(&ctx->d_fixed_values,
                                           &ctx->d_fixed_values_capacity,
                                           batch);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = keeloq_reserve_device_buffer(&ctx->d_spectra,
                                           &ctx->d_spectra_capacity,
                                           spectrum_elements);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (need_rms_accum) {
        status = keeloq_reserve_device_buffer(&ctx->d_rms_accum,
                                               &ctx->d_rms_accum_capacity,
                                               spectrum_elements);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (need_dl_pair_counts) {
        status = keeloq_reserve_device_buffer(&ctx->d_dl_pair_counts,
                                               &ctx->d_dl_pair_counts_capacity,
                                               spectrum_elements);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = keeloq_reserve_device_buffer(&ctx->d_top_entries,
                                           &ctx->d_top_entries_capacity,
                                           batch * top_k);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = keeloq_reserve_device_buffer(&ctx->d_round_keys,
                                           &ctx->d_round_keys_capacity,
                                           KEELOQ_EXACT_MAX_ROUNDS);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = keeloq_reserve_device_buffer(&ctx->d_scalar_sum,
                                           &ctx->d_scalar_sum_capacity,
                                           1u);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    return FWHT_SUCCESS;
}

} /* namespace */

#ifdef __cplusplus
extern "C" {
#endif

void fwht_keeloq_gpu_context_destroy(keeloq_exact_gpu_context_t* ctx);

keeloq_exact_gpu_context_t* fwht_keeloq_gpu_context_create(size_t spectrum_length,
                                                             size_t max_chunk_size,
                                                             size_t max_top_k,
                                                             int gpu_device) {
    fwht_status_t status;
    keeloq_exact_gpu_context_t* ctx = NULL;
    cudaDeviceProp props;

    if (!keeloq_is_power_of_2(spectrum_length) || spectrum_length == 0u) {
        return NULL;
    }
    if (static_cast<uint64_t>(spectrum_length) > kKeeLoqBlockDomainSize) {
        return NULL;
    }
    if (max_chunk_size == 0u || max_top_k == 0u || max_top_k > kTopKMax) {
        return NULL;
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "KeeLoq GPU context: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
        return NULL;
    }

    const cudaError_t device_properties_status = cudaGetDeviceProperties(&props, gpu_device);
    if (device_properties_status != cudaSuccess) {
        keeloq_gpu_report(device_properties_status, __FILE__, __LINE__);
        return NULL;
    }

    ctx = static_cast<keeloq_exact_gpu_context_t*>(calloc(1u, sizeof(*ctx)));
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

    status = keeloq_prepare_common_buffers(ctx, max_chunk_size, max_top_k, false, false);
    if (status != FWHT_SUCCESS) {
        fwht_keeloq_gpu_context_destroy(ctx);
        return NULL;
    }

    return ctx;
}

void fwht_keeloq_gpu_context_destroy(keeloq_exact_gpu_context_t* ctx) {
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
    if (ctx->d_zero_survivors != NULL) {
        cudaFree(ctx->d_zero_survivors);
    }
    if (ctx->d_min_walsh_v2 != NULL) {
        cudaFree(ctx->d_min_walsh_v2);
    }
    if (ctx->d_key_count_at_min_v2 != NULL) {
        cudaFree(ctx->d_key_count_at_min_v2);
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

    keeloq_release_host_top_entries(ctx);

    free(ctx);
}

static fwht_status_t keeloq_gpu_linear_sweep_chunk_mode(keeloq_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint64_t* master_keys,
                                                          size_t key_count,
                                                          int fixed_input_side,
                                                          const uint32_t* fixed_masks,
                                                          size_t mask_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          keeloq_exact_top_entry_t* out_top_entries,
                                                          KeeLoqDiscoveryMode discovery_mode,
                                                          bool use_auxiliary,
                                                          uint64_t* out_zero_survivors,
                                                          size_t zero_words_per_selector,
                                                          size_t v2_top_k,
                                                          keeloq_exact_v2_entry_t* out_v2_entries) {
    fwht_status_t status;
    const bool track_zero = use_auxiliary && out_zero_survivors != NULL;
    const bool track_v2 = use_auxiliary && out_v2_entries != NULL;
    const bool use_rms = discovery_mode == kKeeLoqDiscoveryRms && key_count > 1u;
    const bool use_stable = discovery_mode == kKeeLoqDiscoveryStable;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = keeloq_choose_grid_x(ctx, n, 32u, 512u);

    if (ctx == NULL || master_keys == NULL || fixed_masks == NULL || out_top_entries == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || mask_count == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary &&
        (key_count > UINT8_MAX || (!track_zero && !track_v2) ||
         (track_zero && zero_words_per_selector != (ctx->spectrum_length + 63u) / 64u) ||
         (track_v2 && (v2_top_k == 0u || v2_top_k > kV2TopKMax)))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if ((use_stable && key_count < 2u) ||
        (discovery_mode != kKeeLoqDiscoveryRms && !use_stable)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (!keeloq_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (mask_count > ctx->max_chunk_size || top_k == 0u || top_k > ctx->max_top_k || top_k > kTopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_cuda_select_device(ctx->gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = keeloq_prepare_common_buffers(ctx, mask_count, top_k, use_rms, false);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_fixed_values,
                                           fixed_masks,
                                           mask_count * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));

    if (use_auxiliary) {
        status = keeloq_prepare_auxiliary_buffers(ctx, mask_count, zero_words_per_selector,
                               track_zero, track_v2);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (use_rms) {
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_rms_accum,
                                               0,
                                               mask_count * ctx->spectrum_length * sizeof(double),
                                               ctx->stream));
    }
    if (use_stable) {
        status = keeloq_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               mask_count * ctx->spectrum_length);
        if (status == FWHT_SUCCESS) {
            status = keeloq_reserve_device_buffer(&ctx->d_stable_m2_abs,
                                                   &ctx->d_stable_m2_abs_capacity,
                                                   mask_count * ctx->spectrum_length);
        }
        if (status != FWHT_SUCCESS) return status;
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_mean_abs, 0,
                                               mask_count * ctx->spectrum_length * sizeof(float), ctx->stream));
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_m2_abs, 0,
                                               mask_count * ctx->spectrum_length * sizeof(float), ctx->stream));
    }
    ctx->codebook_ready = false;

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = keeloq_upload_round_keys(ctx, master_keys[key_index], rounds);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_codebook) {
            const bool need_inverse = (fixed_input_side != 0);
            status = keeloq_prepare_codebook(ctx, rounds, need_inverse);
            if (status != FWHT_SUCCESS) {
                return status;
            }
        }

        if (fixed_input_side != 0) {
            if (use_codebook) {
                keeloq_linear_fill_kernel<true, true><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                        kThreadsPerBlock,
                                                        0,
                                                        ctx->stream>>>(ctx->d_round_keys,
                                                                       rounds,
                                                                       ctx->d_codebook,
                                                                       ctx->d_fixed_values,
                                                                       n,
                                                                       ctx->d_spectra);
            } else {
                keeloq_linear_fill_kernel<true, false><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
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
                keeloq_linear_fill_kernel<false, true><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                         kThreadsPerBlock,
                                                         0,
                                                         ctx->stream>>>(ctx->d_round_keys,
                                                                        rounds,
                                                                        ctx->d_codebook,
                                                                        ctx->d_fixed_values,
                                                                        n,
                                                                        ctx->d_spectra);
            } else {
                keeloq_linear_fill_kernel<false, false><<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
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

        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

        status = fwht_batch_f64_cuda_device_async(ctx->d_spectra,
                                                  ctx->spectrum_length,
                                                  mask_count,
                                                  ctx->stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_auxiliary) {
            keeloq_auxiliary_update_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                             kThreadsPerBlock,
                                             0,
                                             ctx->stream>>>(ctx->d_zero_survivors,
                                                            zero_words_per_selector,
                                                            ctx->d_min_walsh_v2,
                                                            ctx->d_key_count_at_min_v2,
                                                            ctx->d_spectra,
                                                            n,
                                                            mask_count,
                                                            track_zero,
                                                            track_v2);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        }

        if (use_rms) {
            keeloq_accumulate_squared_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_rms_accum,
                                                               ctx->d_spectra,
                                                               n,
                                                               mask_count);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_stable) {
            keeloq_accumulate_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   ctx->d_stable_m2_abs,
                                                                                   ctx->d_spectra, n, mask_count,
                                                                                   key_index + 1u);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        } else {
            keeloq_scale_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                   kThreadsPerBlock,
                                   0,
                                   ctx->stream>>>(ctx->d_spectra,
                                                  n,
                                                  mask_count,
                                                  kNormalization);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (use_rms) {
        const double inv_key_count = 1.0 / static_cast<double>(key_count);
        keeloq_finalize_rms_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                      kThreadsPerBlock,
                                      0,
                                      ctx->stream>>>(ctx->d_spectra,
                                                     ctx->d_rms_accum,
                                                     n,
                                                     mask_count,
                                                     inv_key_count,
                                                     kNormalization);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_stable) {
        keeloq_finalize_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(mask_count)),
                                        kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                            ctx->d_stable_mean_abs,
                                                                            ctx->d_stable_m2_abs,
                                                                            n, mask_count, key_count);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (track_v2) {
        status = keeloq_reduce_v2_topk(ctx, mask_count, v2_top_k, static_cast<uint8_t>(key_count));
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = keeloq_reduce_topk(ctx,
                                 ctx->d_spectra,
                                 mask_count,
                                 top_k,
                                 false,
                                 use_stable);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (use_stable) {
        const size_t entry_count = mask_count * top_k;
        const unsigned int blocks = static_cast<unsigned int>((entry_count + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        keeloq_decorate_stable_top_entries_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_top_entries, ctx->d_stable_mean_abs, ctx->d_stable_m2_abs, n, top_k, mask_count, key_count);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_auxiliary) {
        status = keeloq_copy_auxiliary_to_host(ctx,
                                                mask_count,
                                                zero_words_per_selector,
                                                out_zero_survivors,
                                                v2_top_k,
                                                out_v2_entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    return keeloq_copy_topk_to_host(ctx, mask_count, top_k, out_top_entries);
}

static fwht_status_t keeloq_gpu_dl_sweep_chunk_mode(keeloq_exact_gpu_context_t* ctx,
                                                      unsigned int rounds,
                                                      const uint64_t* master_keys,
                                                      size_t key_count,
                                                      const uint32_t* input_differences,
                                                      size_t difference_count,
                                                      int use_codebook,
                                                      size_t top_k,
                                                      keeloq_exact_top_entry_t* out_top_entries,
                                                      KeeLoqDiscoveryMode discovery_mode,
                                                      bool use_auxiliary,
                                                      uint64_t* out_zero_survivors,
                                                      size_t zero_words_per_selector,
                                                      size_t v2_top_k,
                                                      keeloq_exact_v2_entry_t* out_v2_entries) {
    fwht_status_t status;
    const bool track_zero = use_auxiliary && out_zero_survivors != NULL;
    const bool track_v2 = use_auxiliary && out_v2_entries != NULL;
    const bool use_rms = discovery_mode == kKeeLoqDiscoveryRms && key_count > 1u;
    const bool use_stable = discovery_mode == kKeeLoqDiscoveryStable;
    const uint64_t n = static_cast<uint64_t>(ctx->spectrum_length);
    const unsigned int grid_x = keeloq_choose_grid_x(ctx, n, 32u, 512u);

    if (ctx == NULL || master_keys == NULL || input_differences == NULL || out_top_entries == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || difference_count == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary &&
        (key_count > UINT8_MAX || (!track_zero && !track_v2) ||
         (track_zero && zero_words_per_selector != (ctx->spectrum_length + 63u) / 64u) ||
         (track_v2 && (v2_top_k == 0u || v2_top_k > kV2TopKMax)))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if ((use_stable && key_count < 2u) ||
        (discovery_mode != kKeeLoqDiscoveryRms && !use_stable)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (!keeloq_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (difference_count > ctx->max_chunk_size || top_k == 0u || top_k > ctx->max_top_k || top_k > kTopKMax) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (static_cast<uint64_t>(ctx->spectrum_length) > kKeeLoqBlockDomainSize) {
        return FWHT_ERROR_INVALID_SIZE;
    }

    status = fwht_cuda_select_device(ctx->gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    status = keeloq_prepare_common_buffers(ctx, difference_count, top_k, use_rms, true);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    KEELOQ_GPU_CUDA_CHECK(cudaMemcpyAsync(ctx->d_fixed_values,
                                           input_differences,
                                           difference_count * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice,
                                           ctx->stream));

    if (use_auxiliary) {
        status = keeloq_prepare_auxiliary_buffers(ctx, difference_count, zero_words_per_selector,
                               track_zero, track_v2);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    if (use_rms) {
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_rms_accum,
                                               0,
                                               difference_count * ctx->spectrum_length * sizeof(double),
                                               ctx->stream));
    }
    if (use_stable) {
        status = keeloq_reserve_device_buffer(&ctx->d_stable_mean_abs,
                                               &ctx->d_stable_mean_abs_capacity,
                                               difference_count * ctx->spectrum_length);
        if (status == FWHT_SUCCESS) {
            status = keeloq_reserve_device_buffer(&ctx->d_stable_m2_abs,
                                                   &ctx->d_stable_m2_abs_capacity,
                                                   difference_count * ctx->spectrum_length);
        }
        if (status != FWHT_SUCCESS) return status;
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_mean_abs, 0,
                                               difference_count * ctx->spectrum_length * sizeof(float), ctx->stream));
        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_stable_m2_abs, 0,
                                               difference_count * ctx->spectrum_length * sizeof(float), ctx->stream));
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = keeloq_upload_round_keys(ctx, master_keys[key_index], rounds);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_codebook) {
            status = keeloq_prepare_codebook(ctx, rounds, false);
            if (status != FWHT_SUCCESS) {
                return status;
            }
        }

        KEELOQ_GPU_CUDA_CHECK(cudaMemsetAsync(ctx->d_dl_pair_counts,
                                               0,
                               difference_count * ctx->spectrum_length * sizeof(uint32_t),
                                               ctx->stream));

        const bool use_shared_hash = keeloq_use_legacy_dl_shared_hash();
        if (use_codebook && use_shared_hash) {
            keeloq_dl_histogram_kernel<true, true><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                               kThreadsPerBlock,
                                               0,
                                               ctx->stream>>>(ctx->d_round_keys,
                                                              rounds,
                                                              ctx->d_codebook,
                                                              ctx->d_fixed_values,
                                                              n,
                                                              ctx->d_dl_pair_counts);
        } else if (use_codebook) {
            keeloq_dl_histogram_kernel<true, false><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_round_keys,
                                                               rounds,
                                                               ctx->d_codebook,
                                                               ctx->d_fixed_values,
                                                               n,
                                                               ctx->d_dl_pair_counts);
        } else if (use_shared_hash) {
            keeloq_dl_histogram_kernel<false, true><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_round_keys,
                                                               rounds,
                                                               NULL,
                                                               ctx->d_fixed_values,
                                                               n,
                                                               ctx->d_dl_pair_counts);
        } else {
            keeloq_dl_histogram_kernel<false, false><<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_round_keys,
                                                               rounds,
                                                               NULL,
                                                               ctx->d_fixed_values,
                                                               n,
                                                               ctx->d_dl_pair_counts);
        }

        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

        keeloq_dl_expand_pair_counts_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_dl_pair_counts,
                                                               n,
                                                               difference_count,
                                                               ctx->d_spectra);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());

        status = fwht_batch_f64_cuda_device_async(ctx->d_spectra,
                                                  ctx->spectrum_length,
                                                  difference_count,
                                                  ctx->stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        if (use_auxiliary) {
            keeloq_auxiliary_update_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                             kThreadsPerBlock,
                                             0,
                                             ctx->stream>>>(ctx->d_zero_survivors,
                                                            zero_words_per_selector,
                                                            ctx->d_min_walsh_v2,
                                                            ctx->d_key_count_at_min_v2,
                                                            ctx->d_spectra,
                                                            n,
                                                            difference_count,
                                                            track_zero,
                                                            track_v2);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        }

        if (use_rms) {
            keeloq_accumulate_squared_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                                kThreadsPerBlock,
                                                0,
                                                ctx->stream>>>(ctx->d_rms_accum,
                                                               ctx->d_spectra,
                                                               n,
                                                               difference_count);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        } else if (use_stable) {
            keeloq_accumulate_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                               kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_stable_mean_abs,
                                                                                   ctx->d_stable_m2_abs,
                                                                                   ctx->d_spectra, n, difference_count,
                                                                                   key_index + 1u);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        } else {
            keeloq_scale_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                   kThreadsPerBlock,
                                   0,
                                   ctx->stream>>>(ctx->d_spectra,
                                                  n,
                                                  difference_count,
                                                  kNormalization);
            KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (use_rms) {
        const double inv_key_count = 1.0 / static_cast<double>(key_count);
        keeloq_finalize_rms_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                      kThreadsPerBlock,
                                      0,
                                      ctx->stream>>>(ctx->d_spectra,
                                                     ctx->d_rms_accum,
                                                     n,
                                                     difference_count,
                                                     inv_key_count,
                                                     kNormalization);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_stable) {
        keeloq_finalize_stable_kernel<<<dim3(grid_x, static_cast<unsigned int>(difference_count)),
                                        kThreadsPerBlock, 0, ctx->stream>>>(ctx->d_spectra,
                                                                            ctx->d_stable_mean_abs,
                                                                            ctx->d_stable_m2_abs,
                                                                            n, difference_count, key_count);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }
    if (track_v2) {
        status = keeloq_reduce_v2_topk(ctx, difference_count, v2_top_k, static_cast<uint8_t>(key_count));
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    status = keeloq_reduce_topk(ctx,
                                 ctx->d_spectra,
                                 difference_count,
                                 top_k,
                                 true,
                                 use_stable);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (use_stable) {
        const size_t entry_count = difference_count * top_k;
        const unsigned int blocks = static_cast<unsigned int>((entry_count + kThreadsPerBlock - 1u) / kThreadsPerBlock);
        keeloq_decorate_stable_top_entries_kernel<<<blocks, kThreadsPerBlock, 0, ctx->stream>>>(
            ctx->d_top_entries, ctx->d_stable_mean_abs, ctx->d_stable_m2_abs, n, top_k, difference_count, key_count);
        KEELOQ_GPU_CUDA_CHECK(cudaGetLastError());
    }

    if (use_auxiliary) {
        status = keeloq_copy_auxiliary_to_host(ctx,
                                                difference_count,
                                                zero_words_per_selector,
                                                out_zero_survivors,
                                                v2_top_k,
                                                out_v2_entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }

    return keeloq_copy_topk_to_host(ctx, difference_count, top_k, out_top_entries);
}

fwht_status_t fwht_keeloq_gpu_linear_sweep_chunk_topk(keeloq_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint64_t* master_keys,
                                                        size_t key_count,
                                                        int fixed_input_side,
                                                        const uint32_t* fixed_masks,
                                                        size_t mask_count,
                                                        int use_codebook,
                                                        size_t top_k,
                                                        keeloq_exact_top_entry_t* out_top_entries) {
    return keeloq_gpu_linear_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                                fixed_input_side, fixed_masks, mask_count,
                                                use_codebook, top_k, out_top_entries,
                                                kKeeLoqDiscoveryRms,
                                                false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwht_keeloq_gpu_dl_sweep_chunk_topk(keeloq_exact_gpu_context_t* ctx,
                                                    unsigned int rounds,
                                                    const uint64_t* master_keys,
                                                    size_t key_count,
                                                    const uint32_t* input_differences,
                                                    size_t difference_count,
                                                    int use_codebook,
                                                    size_t top_k,
                                                    keeloq_exact_top_entry_t* out_top_entries) {
    return keeloq_gpu_dl_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                            input_differences, difference_count,
                                            use_codebook, top_k, out_top_entries,
                                            kKeeLoqDiscoveryRms,
                                            false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwht_keeloq_gpu_linear_sweep_chunk_aux(
    keeloq_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    keeloq_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    keeloq_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    keeloq_exact_v2_entry_t* out_v2_entries) {
    return keeloq_gpu_linear_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, top_k, out_top_entries, static_cast<KeeLoqDiscoveryMode>(discovery_mode),
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries);
}

fwht_status_t fwht_keeloq_gpu_dl_sweep_chunk_aux(
    keeloq_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    keeloq_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    keeloq_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    keeloq_exact_v2_entry_t* out_v2_entries) {
    return keeloq_gpu_dl_sweep_chunk_mode(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, top_k, out_top_entries, static_cast<KeeLoqDiscoveryMode>(discovery_mode),
        true, out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries);
}

fwht_status_t fwht_keeloq_gpu_linear_discovery_chunk_stable(keeloq_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint64_t* master_keys,
                                                              size_t key_count,
                                                              int fixed_input_side,
                                                              const uint32_t* fixed_masks,
                                                              size_t mask_count,
                                                              int use_codebook,
                                                              size_t top_k,
                                                              keeloq_exact_top_entry_t* out_top_entries) {
    return keeloq_gpu_linear_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                                fixed_input_side, fixed_masks, mask_count,
                                                use_codebook, top_k, out_top_entries,
                                                kKeeLoqDiscoveryStable,
                                                false, NULL, 0u, 0u, NULL);
}

fwht_status_t fwht_keeloq_gpu_dl_discovery_chunk_stable(keeloq_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint64_t* master_keys,
                                                          size_t key_count,
                                                          const uint32_t* input_differences,
                                                          size_t difference_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          keeloq_exact_top_entry_t* out_top_entries) {
    return keeloq_gpu_dl_sweep_chunk_mode(ctx, rounds, master_keys, key_count,
                                            input_differences, difference_count,
                                            use_codebook, top_k, out_top_entries,
                                            kKeeLoqDiscoveryStable,
                                            false, NULL, 0u, 0u, NULL);
}

size_t fwht_keeloq_gpu_auxiliary_temporary_bytes(size_t selector_count, size_t v2_top_k) {
    cudaDeviceProp props;
    unsigned int stage_blocks;
    size_t candidate_count;
    int gpu_device;

    if (selector_count == 0u || v2_top_k == 0u || v2_top_k > kV2TopKMax ||
        cudaGetDevice(&gpu_device) != cudaSuccess ||
        fwht_cuda_select_device(gpu_device) != FWHT_SUCCESS ||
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
    if (candidate_count > (SIZE_MAX - v2_top_k) / sizeof(KeeLoqGpuV2Candidate)) {
        return SIZE_MAX;
    }
    return (candidate_count + v2_top_k) * sizeof(KeeLoqGpuV2Candidate);
}

fwht_status_t fwht_keeloq_gpu_linear_pinned_correlations(
    keeloq_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    uint32_t input_mask,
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

    if (master_keys == NULL || key_count == 0u || !keeloq_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (ctx != NULL) {
        status = fwht_cuda_select_device(ctx->gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        stream = ctx->stream_created ? ctx->stream : 0;
        status = keeloq_reserve_device_buffer(&ctx->d_round_keys,
                                               &ctx->d_round_keys_capacity,
                                               KEELOQ_EXACT_MAX_ROUNDS);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        status = keeloq_reserve_device_buffer(&ctx->d_scalar_sum,
                                               &ctx->d_scalar_sum_capacity,
                                               1u);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        d_round_keys = ctx->d_round_keys;
        d_scalar_sum = ctx->d_scalar_sum;
    } else {
        status = fwht_cuda_select_device(gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        KEELOQ_GPU_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        stream_created = true;
        KEELOQ_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                                          KEELOQ_EXACT_MAX_ROUNDS * sizeof(uint16_t)));
        KEELOQ_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scalar_sum),
                                          sizeof(long long)));
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        uint16_t host_round_keys[KEELOQ_EXACT_MAX_ROUNDS] = {0};
        long long host_sum = 0;
        const unsigned int grid_x = (ctx != NULL)
            ? keeloq_choose_grid_x(ctx, kKeeLoqBlockDomainSize, 32u, 512u)
            : 2048u;

        if (!keeloq_init_round_keys_from_le64(master_keys[key_index], rounds, host_round_keys)) {
            status = FWHT_ERROR_INVALID_ARGUMENT;
            goto cleanup;
        }
        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(d_round_keys,
                                                      host_round_keys,
                                                      sizeof(master_keys[key_index]),
                                                      cudaMemcpyHostToDevice,
                                                      stream),
                                      status);
        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemsetAsync(d_scalar_sum,
                                                      0,
                                                      sizeof(long long),
                                                      stream),
                                      status);
        keeloq_linear_pinned_sum_kernel<<<grid_x, kThreadsPerBlock, 0, stream>>>(
            d_round_keys, rounds, input_mask, output_mask, kKeeLoqBlockDomainSize, d_scalar_sum);
        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaGetLastError(), status);
        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(&host_sum,
                                                      d_scalar_sum,
                                                      sizeof(host_sum),
                                                      cudaMemcpyDeviceToHost,
                                                      stream),
                                      status);
        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaStreamSynchronize(stream), status);

        const double value = static_cast<double>(host_sum) * kNormalization;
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

fwht_status_t fwht_keeloq_gpu_dl_pinned_coefficients(keeloq_exact_gpu_context_t* ctx,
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
    if (!keeloq_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    if (ctx != NULL) {
        status = fwht_cuda_select_device(ctx->gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        stream = ctx->stream_created ? ctx->stream : 0;
        status = keeloq_reserve_device_buffer(&ctx->d_round_keys,
                                               &ctx->d_round_keys_capacity,
                                               KEELOQ_EXACT_MAX_ROUNDS);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        status = keeloq_reserve_device_buffer(&ctx->d_scalar_sum,
                                               &ctx->d_scalar_sum_capacity,
                                               1u);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        d_round_keys = ctx->d_round_keys;
        d_scalar_sum = ctx->d_scalar_sum;
    } else {
        status = fwht_cuda_select_device(gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }

        KEELOQ_GPU_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        stream_created = true;

        KEELOQ_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                                          KEELOQ_EXACT_MAX_ROUNDS * sizeof(uint16_t)));
        KEELOQ_GPU_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scalar_sum),
                                          sizeof(long long)));
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        uint16_t host_round_keys[KEELOQ_EXACT_MAX_ROUNDS] = {0};
        long long host_sum = 0;
        double value;

        if (!keeloq_init_round_keys_from_le64(master_keys[key_index], rounds, host_round_keys)) {
            status = FWHT_ERROR_INVALID_ARGUMENT;
            goto cleanup;
        }

        KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(d_round_keys,
                                                      host_round_keys,
                                                      sizeof(master_keys[key_index]),
                                                      cudaMemcpyHostToDevice,
                                                      stream),
                                      status);

        if (input_difference == 0u) {
            value = 1.0;
        } else {
            const uint64_t pair_count = UINT64_C(1) << 31;
            const unsigned int grid_x = (ctx != NULL)
                ? keeloq_choose_grid_x(ctx, pair_count, 32u, 512u)
                : 2048u;

            KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemsetAsync(d_scalar_sum,
                                                          0,
                                                          sizeof(long long),
                                                          stream),
                                          status);

            keeloq_dl_pinned_sum_kernel<<<grid_x, kThreadsPerBlock, 0, stream>>>(d_round_keys,
                                                                                   rounds,
                                                                                   input_difference,
                                                                                   output_mask,
                                                                                   pair_count,
                                                                                   d_scalar_sum);
            KEELOQ_GPU_CUDA_CHECK_STATUS(cudaGetLastError(), status);

            KEELOQ_GPU_CUDA_CHECK_STATUS(cudaMemcpyAsync(&host_sum,
                                                          d_scalar_sum,
                                                          sizeof(host_sum),
                                                          cudaMemcpyDeviceToHost,
                                                          stream),
                                          status);
            KEELOQ_GPU_CUDA_CHECK_STATUS(cudaStreamSynchronize(stream), status);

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

#ifdef __cplusplus
}
#endif
