/* BEANIE exact codebook CUDA helpers. */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "fwht_cuda.h"
#include "beanie_exact.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct BeanieGpuRawCandidate {
    int64_t value;
    uint32_t mask;
    int valid;
};

struct BeanieGpuRmsCandidate {
    double sum_squared;
    uint32_t mask;
    int valid;
};

struct BeanieGpuStableCandidate {
    float score;
    float mean_abs;
    float stddev_abs;
    uint32_t mask;
    int valid;
};

struct BeanieGpuAuxCandidate {
    beanie_exact_aux_v2_entry_t entry;
    int valid;
};

struct beanie_exact_gpu_context {
    size_t spectrum_length;
    size_t max_chunk_size;
    size_t max_top_k;
    int gpu_device;
    unsigned int max_grid_x;
    unsigned int top_stage_blocks;

    cudaStream_t stream;
    uint32_t* d_round_keys;
    uint32_t* d_round_keys2;
    uint32_t* d_codebook;
    int64_t* d_spectra;
    double* d_rms_accum;
    uint8_t* d_correlation_sign_states;
    uint32_t* d_excluded_masks;
    BeanieGpuRawCandidate* d_raw_top_stage;
    BeanieGpuRawCandidate* d_raw_top_result;
    BeanieGpuRmsCandidate* d_rms_top_stage;
    BeanieGpuRmsCandidate* d_rms_top_result;

    float* d_stable_mean_abs;
    float* d_stable_m2_abs;
    BeanieGpuStableCandidate* d_stable_top_stage;
    BeanieGpuStableCandidate* d_stable_top_result;

    uint64_t* d_aux_zero_survivors;
    uint8_t* d_aux_min_walsh_v2;
    uint8_t* d_aux_count_at_min_v2;
    uint32_t* d_aux_excluded_masks;
    BeanieGpuAuxCandidate* d_aux_top_stage;
    BeanieGpuAuxCandidate* d_aux_top_result;
    size_t aux_v2_top_capacity;

    uint32_t cached_round_keys[BEANIE_EXACT_MAX_ROUND_KEYS];
    unsigned int cached_rounds;
    bool round_keys_ready;
    bool codebook_ready;
    bool codebook_inverse;
};

extern "C" void fwhtc_beanie_gpu_context_destroy(beanie_exact_gpu_context_t* ctx);

namespace {

constexpr unsigned int kBeanieCodebookThreads = 256u;
constexpr unsigned int kBeanieFwhtThreads = 256u;
constexpr unsigned int kBeanieLocalFwhtBits = 8u;
constexpr unsigned int kBeanieTopKMax = 128u;
constexpr unsigned int kBeanieAuxTopKMax = 256u;
constexpr unsigned int kBeanieTopStageBlockCap = 65535u;
constexpr uint64_t kBeanieDomainSize = UINT64_C(1) << BEANIE_EXACT_BLOCK_BITS;
constexpr double kBeanieNormalization = 1.0 / 4294967296.0;
constexpr float kBeanieStableScale = 65536.0f;
constexpr double kBeanieStableScaleInverse = 1.0 / 65536.0;
constexpr uint8_t kBeanieDiscoveryV2Unseen = UINT8_C(0xfe);

static_assert(sizeof(BeanieGpuAuxCandidate) == BEANIE_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES,
              "BEANIE auxiliary memory accounting must match the reduction candidate size");

#include "beanie_gpu_device.cuh"

static fwht_status_t beanie_gpu_error(cudaError_t error, const char* file, int line) {
    fprintf(stderr, "BEANIE GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
    return FWHT_ERROR_CUDA;
}

/* ---- device datapath primitives (mirrors beanie_exact.c's S-box, nibble
   ShiftRows-style shuffle, and GF(2^4) MDS MixColumns) ------------------- */


template <bool Inverse>
__global__ void beanie_gpu_codebook_kernel(const uint32_t* round_keys,
                                            unsigned int rounds,
                                            uint32_t* codebook,
                                            uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        codebook[static_cast<size_t>(index)] = Inverse
            ? beanie_gpu_decrypt_device(round_keys, rounds, point)
            : beanie_gpu_encrypt_device(round_keys, rounds, point);
        index += stride;
    }
}

template <bool Inverse>
__global__ void beanie_gpu_window_codebook_kernel(const uint32_t* round_keys,
                                                   unsigned int rounds,
                                                   int has_final_round,
                                                   uint32_t* codebook,
                                                   uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        codebook[static_cast<size_t>(index)] = Inverse
            ? beanie_gpu_decrypt_window_device(round_keys, rounds, has_final_round, point)
            : beanie_gpu_encrypt_window_device(round_keys, rounds, has_final_round, point);
        index += stride;
    }
}

__global__ void beanie_gpu_ushape_codebook_kernel(const uint32_t* encrypt_round_keys,
                                                   unsigned int encrypt_rounds,
                                                   const uint32_t* decrypt_round_keys,
                                                   unsigned int decrypt_rounds,
                                                   uint32_t* codebook,
                                                   uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t midpoint = beanie_gpu_encrypt_device(
            encrypt_round_keys, encrypt_rounds, static_cast<uint32_t>(index));
        codebook[static_cast<size_t>(index)] = beanie_gpu_decrypt_device(
            decrypt_round_keys, decrypt_rounds, midpoint);
        index += stride;
    }
}

static unsigned int beanie_gpu_grid_size(const beanie_exact_gpu_context_t* ctx,
                                          uint64_t work_items) {
    const uint64_t needed_blocks = (work_items + kBeanieFwhtThreads - 1u) /
        kBeanieFwhtThreads;
    uint64_t block_limit = ctx->max_grid_x;

    if (block_limit > kBeanieTopStageBlockCap) {
        block_limit = kBeanieTopStageBlockCap;
    }
    if (block_limit == 0u) {
        block_limit = 1u;
    }
    if (needed_blocks < block_limit) {
        block_limit = needed_blocks;
    }
    return static_cast<unsigned int>(block_limit == 0u ? 1u : block_limit);
}

static fwht_status_t beanie_gpu_ensure_codebook_buffer(beanie_exact_gpu_context_t* ctx) {
    cudaError_t error;

    if (ctx->d_codebook != NULL) {
        return FWHT_SUCCESS;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_codebook),
                       static_cast<size_t>(kBeanieDomainSize) * sizeof(*ctx->d_codebook));
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

/* Uploads round_keys to ctx->d_round_keys if they differ from what is
   currently resident; invalidates any cached codebook when they change,
   since a stale codebook would no longer match the active schedule. */
static fwht_status_t beanie_gpu_ensure_round_keys(beanie_exact_gpu_context_t* ctx,
                                                   const uint32_t* round_keys,
                                                   unsigned int rounds) {
    cudaError_t error;

    if (ctx->round_keys_ready && ctx->cached_rounds == rounds &&
        memcmp(ctx->cached_round_keys, round_keys, sizeof(ctx->cached_round_keys)) == 0) {
        return FWHT_SUCCESS;
    }

    error = cudaMemcpyAsync(ctx->d_round_keys,
                            round_keys,
                            sizeof(ctx->cached_round_keys),
                            cudaMemcpyHostToDevice,
                            ctx->stream);
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }

    memcpy(ctx->cached_round_keys, round_keys, sizeof(ctx->cached_round_keys));
    ctx->cached_rounds = rounds;
    ctx->round_keys_ready = true;
    ctx->codebook_ready = false;
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_ensure_codebook(beanie_exact_gpu_context_t* ctx,
                                                 const uint32_t* round_keys,
                                                 unsigned int rounds,
                                                 bool inverse) {
    const unsigned int grid_size = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
    fwht_status_t status;
    cudaError_t error;

    status = beanie_gpu_ensure_round_keys(ctx, round_keys, rounds);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (ctx->codebook_ready && ctx->codebook_inverse == inverse) {
        return FWHT_SUCCESS;
    }

    status = beanie_gpu_ensure_codebook_buffer(ctx);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    if (inverse) {
        beanie_gpu_codebook_kernel<true><<<grid_size, kBeanieCodebookThreads, 0u, ctx->stream>>>(
            ctx->d_round_keys, rounds, ctx->d_codebook, kBeanieDomainSize);
    } else {
        beanie_gpu_codebook_kernel<false><<<grid_size, kBeanieCodebookThreads, 0u, ctx->stream>>>(
            ctx->d_round_keys, rounds, ctx->d_codebook, kBeanieDomainSize);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }

    ctx->codebook_ready = true;
    ctx->codebook_inverse = inverse;
    return FWHT_SUCCESS;
}

/* Builds the U-shape permutation directly on-device.  For the inverse
   direction the two schedules exchange roles:
     U(x)      = D_back(E_fwd(x))
     U^-1(x)   = D_fwd(E_back(x)). */
static fwht_status_t beanie_gpu_build_ushape_codebook(
    beanie_exact_gpu_context_t* ctx,
    const beanie_exact_ushape_key_t* schedule,
    bool inverse) {
    const beanie_exact_key_t* encrypt_schedule = inverse ? &schedule->backward : &schedule->forward;
    const beanie_exact_key_t* decrypt_schedule = inverse ? &schedule->forward : &schedule->backward;
    const unsigned int grid_size = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
    fwht_status_t status;
    cudaError_t error;

    status = beanie_gpu_ensure_codebook_buffer(ctx);
    if (status != FWHT_SUCCESS) return status;
    error = cudaMemcpyAsync(ctx->d_round_keys,
                            encrypt_schedule->round_keys,
                            sizeof(encrypt_schedule->round_keys),
                            cudaMemcpyHostToDevice,
                            ctx->stream);
    if (error == cudaSuccess) {
        error = cudaMemcpyAsync(ctx->d_round_keys2,
                                decrypt_schedule->round_keys,
                                sizeof(decrypt_schedule->round_keys),
                                cudaMemcpyHostToDevice,
                                ctx->stream);
    }
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);

    beanie_gpu_ushape_codebook_kernel<<<grid_size, kBeanieCodebookThreads, 0u, ctx->stream>>>(
        ctx->d_round_keys,
        encrypt_schedule->rounds,
        ctx->d_round_keys2,
        decrypt_schedule->rounds,
        ctx->d_codebook,
        kBeanieDomainSize);
    error = cudaGetLastError();
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);

    /* Do not let the single-schedule cache reuse this composite codebook. */
    ctx->round_keys_ready = false;
    ctx->codebook_ready = false;
    return FWHT_SUCCESS;
}

__global__ void beanie_gpu_fill_linear_codebook_kernel(const uint32_t* codebook,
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

template <bool Inverse>
__global__ void beanie_gpu_fill_linear_streaming_kernel(const uint32_t* round_keys,
                                                         unsigned int rounds,
                                                         uint32_t fixed_mask,
                                                         int64_t* spectrum,
                                                         uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        const uint32_t mapped_value = Inverse
            ? beanie_gpu_decrypt_device(round_keys, rounds, point)
            : beanie_gpu_encrypt_device(round_keys, rounds, point);

        spectrum[static_cast<size_t>(index)] = (__popc(mapped_value & fixed_mask) & 1u) != 0u
            ? -INT64_C(1)
            : INT64_C(1);
        index += stride;
    }
}

__device__ __forceinline__ uint64_t beanie_gpu_expand_zero_bit(uint64_t compressed_value,
                                                                 unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

__global__ void beanie_gpu_fill_dl_histogram_codebook_kernel(const uint32_t* forward_codebook,
                                                              uint32_t input_difference,
                                                              int64_t* histogram,
                                                              uint64_t pair_count) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const unsigned int split_bit = __ffs(static_cast<int>(input_difference)) - 1;

    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t output_difference = forward_codebook[static_cast<size_t>(value)] ^
            forward_codebook[static_cast<size_t>(paired)];

        atomicAdd(reinterpret_cast<unsigned long long*>(histogram + output_difference), 2ULL);
        pair_index += stride;
    }
}

__global__ void beanie_gpu_fill_dl_histogram_streaming_kernel(const uint32_t* round_keys,
                                                               unsigned int rounds,
                                                               uint32_t input_difference,
                                                               int64_t* histogram,
                                                               uint64_t pair_count) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const unsigned int split_bit = __ffs(static_cast<int>(input_difference)) - 1;

    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = beanie_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(value));
        const uint32_t right = beanie_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(paired));
        const uint32_t output_difference = left ^ right;

        atomicAdd(reinterpret_cast<unsigned long long*>(histogram + output_difference), 2ULL);
        pair_index += stride;
    }
}

template <bool UseCodebook>
__global__ void beanie_gpu_window_dl_histogram_kernel(const uint32_t* round_keys,
                                                       unsigned int rounds,
                                                       int has_final_round,
                                                       const uint32_t* codebook,
                                                       uint32_t input_difference,
                                                       int64_t* histogram,
                                                       uint64_t pair_count) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            histogram[0] = static_cast<int64_t>(kBeanieDomainSize);
        }
        return;
    }

    const unsigned int split_bit = __ffs(static_cast<int>(input_difference)) - 1u;
    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(value)]
            : beanie_gpu_encrypt_window_device(round_keys,
                                                rounds,
                                                has_final_round,
                                                static_cast<uint32_t>(value));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(paired)]
            : beanie_gpu_encrypt_window_device(round_keys,
                                                rounds,
                                                has_final_round,
                                                static_cast<uint32_t>(paired));

        atomicAdd(reinterpret_cast<unsigned long long*>(histogram + (left ^ right)), 2ULL);
        pair_index += stride;
    }
}

__global__ void beanie_gpu_fwht_local_kernel(int64_t* values, uint64_t length) {
    __shared__ int64_t tile[1u << kBeanieLocalFwhtBits];
    const uint64_t tile_count = length >> kBeanieLocalFwhtBits;
    uint64_t tile_index = blockIdx.x;

    while (tile_index < tile_count) {
        const uint64_t base = tile_index << kBeanieLocalFwhtBits;
        const unsigned int lane = threadIdx.x;

        tile[lane] = values[static_cast<size_t>(base + lane)];
        __syncthreads();
        for (unsigned int half = 1u; half < (1u << kBeanieLocalFwhtBits); half <<= 1u) {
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

__global__ void beanie_gpu_fwht_global_stage_kernel(int64_t* values,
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

static fwht_status_t beanie_gpu_transform_i64(beanie_exact_gpu_context_t* ctx,
                                               int64_t* spectrum) {
    cudaError_t error;
    const unsigned int local_grid = beanie_gpu_grid_size(ctx,
                                                          kBeanieDomainSize >> kBeanieLocalFwhtBits);
    const unsigned int global_grid = beanie_gpu_grid_size(ctx, kBeanieDomainSize >> 1u);

    beanie_gpu_fwht_local_kernel<<<local_grid, kBeanieFwhtThreads, 0u, ctx->stream>>>(
        spectrum, kBeanieDomainSize);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    for (unsigned int bit = kBeanieLocalFwhtBits; bit < BEANIE_EXACT_BLOCK_BITS; ++bit) {
        beanie_gpu_fwht_global_stage_kernel<<<global_grid, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            spectrum, kBeanieDomainSize, UINT64_C(1) << bit);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
    }
    return FWHT_SUCCESS;
}

__global__ void beanie_gpu_accumulate_rms_kernel(double* sum_squared,
                                                  const int64_t* spectrum,
                                                  uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const double normalized = static_cast<double>(spectrum[static_cast<size_t>(index)]) *
            kBeanieNormalization;

        sum_squared[static_cast<size_t>(index)] += normalized * normalized;
        index += stride;
    }
}

__global__ void beanie_gpu_accumulate_stable_kernel(float* mean_abs,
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
        const float scaled_magnitude = static_cast<float>(magnitude) / kBeanieStableScale;

        const float previous_mean = mean_abs[static_cast<size_t>(index)];
        const float delta = scaled_magnitude - previous_mean;
        const float next_mean = previous_mean + delta / static_cast<float>(sample_count);

        mean_abs[static_cast<size_t>(index)] = next_mean;
        m2_abs[static_cast<size_t>(index)] += delta * (scaled_magnitude - next_mean);
        index += stride;
    }
}

__global__ void beanie_gpu_accumulate_correlation_signs_kernel(uint8_t* sign_states,
                                                                const int64_t* spectrum,
                                                                uint64_t length,
                                                                size_t sample_count) {
    uint64_t byte_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t byte_count = length / 4u;

    while (byte_index < byte_count) {
        uint8_t packed = sample_count == 1u ? 0u : sign_states[byte_index];

        for (unsigned int offset = 0u; offset < 4u; ++offset) {
            const int64_t value = spectrum[byte_index * 4u + offset];
            const uint8_t observed = value > 0
                ? BEANIE_EXACT_CORRELATION_SIGN_POSITIVE
                : value < 0 ? BEANIE_EXACT_CORRELATION_SIGN_NEGATIVE
                            : BEANIE_EXACT_CORRELATION_SIGN_MIXED;
            const unsigned int shift = offset * 2u;
            const uint8_t previous = static_cast<uint8_t>((packed >> shift) & 0x3u);
            const uint8_t combined = sample_count == 1u || previous == observed
                ? observed
                : BEANIE_EXACT_CORRELATION_SIGN_MIXED;

            packed = static_cast<uint8_t>((packed & ~(0x3u << shift)) | (combined << shift));
        }
        sign_states[byte_index] = packed;
        byte_index += stride;
    }
}

__global__ void beanie_gpu_update_auxiliary_kernel(uint64_t* zero_survivors,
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
            if (previous_floor == kBeanieDiscoveryV2Unseen || valuation < previous_floor) {
                min_walsh_v2[offset] = valuation;
                count_at_min_v2[offset] = 1u;
            } else if (valuation == previous_floor) {
                ++count_at_min_v2[offset];
            }
        }
        index += stride;
    }
}

static fwht_status_t beanie_gpu_ensure_rms_buffer(beanie_exact_gpu_context_t* ctx) {
    cudaError_t error;
    size_t rms_bytes;

    if (ctx->d_rms_accum != NULL) {
        return FWHT_SUCCESS;
    }
    if (ctx->max_chunk_size > SIZE_MAX / kBeanieDomainSize ||
        ctx->max_chunk_size * static_cast<size_t>(kBeanieDomainSize) >
            SIZE_MAX / sizeof(*ctx->d_rms_accum)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    rms_bytes = ctx->max_chunk_size * static_cast<size_t>(kBeanieDomainSize) *
        sizeof(*ctx->d_rms_accum);
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_rms_accum), rms_bytes);
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_ensure_stable_buffers(beanie_exact_gpu_context_t* ctx) {
    cudaError_t error;
    size_t stable_bytes;

    if (ctx->d_stable_mean_abs != NULL && ctx->d_stable_m2_abs != NULL) {
        return FWHT_SUCCESS;
    }
    if (ctx->max_chunk_size > SIZE_MAX / kBeanieDomainSize ||
        ctx->max_chunk_size * static_cast<size_t>(kBeanieDomainSize) >
            SIZE_MAX / sizeof(*ctx->d_stable_mean_abs)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    stable_bytes = ctx->max_chunk_size * static_cast<size_t>(kBeanieDomainSize) *
        sizeof(*ctx->d_stable_mean_abs);
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_mean_abs), stable_bytes);
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_m2_abs), stable_bytes);
    }
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_ensure_correlation_sign_states(beanie_exact_gpu_context_t* ctx) {
    const size_t sign_state_bytes = ctx->spectrum_length / 4u;
    cudaError_t error;

    if (ctx->d_correlation_sign_states != NULL) {
        return FWHT_SUCCESS;
    }
    if (ctx->spectrum_length == 0u || (ctx->spectrum_length & 3u) != 0u) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_correlation_sign_states), sign_state_bytes);
    return error == cudaSuccess ? FWHT_SUCCESS : beanie_gpu_error(error, __FILE__, __LINE__);
}

static fwht_status_t beanie_gpu_ensure_auxiliary_buffers(beanie_exact_gpu_context_t* ctx,
                                                          size_t v2_top_k) {
    const size_t zero_words = static_cast<size_t>(kBeanieDomainSize >> 6u);
    const size_t metadata_bytes = beanie_exact_gpu_auxiliary_metadata_bytes(ctx->max_chunk_size);
    const size_t reduction_bytes = beanie_exact_gpu_auxiliary_reduction_bytes(v2_top_k);
    const size_t zero_bytes = ctx->max_chunk_size * zero_words * sizeof(*ctx->d_aux_zero_survivors);
    const size_t per_mask_bytes = ctx->max_chunk_size * static_cast<size_t>(kBeanieDomainSize);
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
                           (size_t)ctx->top_stage_blocks * v2_top_k *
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
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    ctx->aux_v2_top_capacity = v2_top_k;
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_prepare_auxiliary(beanie_exact_gpu_context_t* ctx,
                                                   size_t selector_count,
                                                   size_t v2_top_k,
                                                   uint64_t* out_zero_survivors,
                                                   size_t zero_words_per_selector,
                                                   beanie_exact_aux_v2_entry_t* out_v2_entries,
                                                   size_t* out_v2_counts) {
    const size_t zero_words = static_cast<size_t>(kBeanieDomainSize >> 6u);
    const size_t zero_bytes = selector_count * zero_words * sizeof(*ctx->d_aux_zero_survivors);
    const size_t per_mask_bytes = selector_count * static_cast<size_t>(kBeanieDomainSize);
    fwht_status_t status;
    cudaError_t error;

    if (out_zero_survivors == NULL || out_v2_entries == NULL || out_v2_counts == NULL ||
        zero_words_per_selector != zero_words || selector_count == 0u ||
        selector_count > ctx->max_chunk_size || v2_top_k == 0u || v2_top_k > UINT_MAX) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = beanie_gpu_ensure_auxiliary_buffers(ctx, v2_top_k);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaMemsetAsync(ctx->d_aux_zero_survivors, 0xff, zero_bytes, ctx->stream);
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_aux_min_walsh_v2,
                                kBeanieDiscoveryV2Unseen,
                                per_mask_bytes,
                                ctx->stream);
    }
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_aux_count_at_min_v2, 0, per_mask_bytes, ctx->stream);
    }
    return error == cudaSuccess ? FWHT_SUCCESS : beanie_gpu_error(error, __FILE__, __LINE__);
}

static fwht_status_t beanie_gpu_update_auxiliary(beanie_exact_gpu_context_t* ctx,
                                                  size_t selector_index,
                                                  const int64_t* spectrum) {
    const size_t zero_words = static_cast<size_t>(kBeanieDomainSize >> 6u);
    const unsigned int grid_size = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
    cudaError_t error;

    beanie_gpu_update_auxiliary_kernel<<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
        ctx->d_aux_zero_survivors + selector_index * zero_words,
        ctx->d_aux_min_walsh_v2 + selector_index * static_cast<size_t>(kBeanieDomainSize),
        ctx->d_aux_count_at_min_v2 + selector_index * static_cast<size_t>(kBeanieDomainSize),
        spectrum,
        kBeanieDomainSize);
    error = cudaGetLastError();
    return error == cudaSuccess ? FWHT_SUCCESS : beanie_gpu_error(error, __FILE__, __LINE__);
}

__device__ __forceinline__ BeanieGpuRawCandidate beanie_gpu_invalid_raw_candidate(void) {
    BeanieGpuRawCandidate candidate;

    candidate.value = 0;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool beanie_gpu_raw_better(BeanieGpuRawCandidate left,
                                                       BeanieGpuRawCandidate right) {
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

__device__ __forceinline__ BeanieGpuRmsCandidate beanie_gpu_invalid_rms_candidate(void) {
    BeanieGpuRmsCandidate candidate;

    candidate.sum_squared = 0.0;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool beanie_gpu_rms_better(BeanieGpuRmsCandidate left,
                                                       BeanieGpuRmsCandidate right) {
    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    return left.sum_squared > right.sum_squared ||
        (left.sum_squared == right.sum_squared && left.mask < right.mask);
}

__device__ __forceinline__ bool beanie_gpu_is_excluded(uint32_t mask,
                                                        const uint32_t* excluded_masks,
                                                        unsigned int excluded_count) {
    for (unsigned int index = 0u; index < excluded_count; ++index) {
        if (excluded_masks[index] == mask) {
            return true;
        }
    }
    return false;
}

__global__ void beanie_gpu_raw_top_stage_kernel(const int64_t* spectrum,
                                                 uint64_t length,
                                                 const uint32_t* excluded_masks,
                                                 unsigned int excluded_count,
                                                 int skip_zero,
                                                 BeanieGpuRawCandidate* out_candidates) {
    __shared__ BeanieGpuRawCandidate candidates[kBeanieFwhtThreads];
    BeanieGpuRawCandidate best = beanie_gpu_invalid_raw_candidate();
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t mask = static_cast<uint32_t>(index);

        if ((!skip_zero || mask != 0u) &&
            !beanie_gpu_is_excluded(mask, excluded_masks, excluded_count)) {
            BeanieGpuRawCandidate candidate;

            candidate.value = spectrum[static_cast<size_t>(index)];
            candidate.mask = mask;
            candidate.valid = 1;
            if (beanie_gpu_raw_better(candidate, best)) {
                best = candidate;
            }
        }
        index += stride;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            beanie_gpu_raw_better(candidates[threadIdx.x + offset], candidates[threadIdx.x])) {
            candidates[threadIdx.x] = candidates[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_candidates[blockIdx.x] = candidates[0];
    }
}

__global__ void beanie_gpu_raw_top_finalize_kernel(const BeanieGpuRawCandidate* candidates,
                                                    unsigned int candidate_count,
                                                    BeanieGpuRawCandidate* out_candidate) {
    __shared__ BeanieGpuRawCandidate reduced[kBeanieFwhtThreads];
    BeanieGpuRawCandidate best = beanie_gpu_invalid_raw_candidate();

    for (unsigned int index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const BeanieGpuRawCandidate candidate = candidates[index];

        if (beanie_gpu_raw_better(candidate, best)) {
            best = candidate;
        }
    }
    reduced[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            beanie_gpu_raw_better(reduced[threadIdx.x + offset], reduced[threadIdx.x])) {
            reduced[threadIdx.x] = reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        *out_candidate = reduced[0];
    }
}

__global__ void beanie_gpu_rms_top_stage_kernel(const double* sum_squared,
                                                 uint64_t length,
                                                 const uint32_t* excluded_masks,
                                                 unsigned int excluded_count,
                                                 int skip_zero,
                                                 BeanieGpuRmsCandidate* out_candidates) {
    __shared__ BeanieGpuRmsCandidate candidates[kBeanieFwhtThreads];
    BeanieGpuRmsCandidate best = beanie_gpu_invalid_rms_candidate();
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t mask = static_cast<uint32_t>(index);

        if ((!skip_zero || mask != 0u) &&
            !beanie_gpu_is_excluded(mask, excluded_masks, excluded_count)) {
            BeanieGpuRmsCandidate candidate;

            candidate.sum_squared = sum_squared[static_cast<size_t>(index)];
            candidate.mask = mask;
            candidate.valid = 1;
            if (beanie_gpu_rms_better(candidate, best)) {
                best = candidate;
            }
        }
        index += stride;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            beanie_gpu_rms_better(candidates[threadIdx.x + offset], candidates[threadIdx.x])) {
            candidates[threadIdx.x] = candidates[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_candidates[blockIdx.x] = candidates[0];
    }
}

__global__ void beanie_gpu_rms_top_finalize_kernel(const BeanieGpuRmsCandidate* candidates,
                                                    unsigned int candidate_count,
                                                    BeanieGpuRmsCandidate* out_candidate) {
    __shared__ BeanieGpuRmsCandidate reduced[kBeanieFwhtThreads];
    BeanieGpuRmsCandidate best = beanie_gpu_invalid_rms_candidate();

    for (unsigned int index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const BeanieGpuRmsCandidate candidate = candidates[index];

        if (beanie_gpu_rms_better(candidate, best)) {
            best = candidate;
        }
    }
    reduced[threadIdx.x] = best;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset &&
            beanie_gpu_rms_better(reduced[threadIdx.x + offset], reduced[threadIdx.x])) {
            reduced[threadIdx.x] = reduced[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        *out_candidate = reduced[0];
    }
}

static fwht_status_t beanie_gpu_find_raw_topk(beanie_exact_gpu_context_t* ctx,
                                              const int64_t* spectrum,
                                              size_t top_k,
                                              bool skip_zero,
                                              beanie_exact_top_entry_t* out_entries) {
    for (size_t rank = 0u; rank < top_k; ++rank) {
        BeanieGpuRawCandidate candidate;
        cudaError_t error;

        beanie_gpu_raw_top_stage_kernel<<<ctx->top_stage_blocks,
                                           kBeanieFwhtThreads,
                                           0u,
                                           ctx->stream>>>(spectrum,
                                                          kBeanieDomainSize,
                                                          ctx->d_excluded_masks,
                                                          static_cast<unsigned int>(rank),
                                                          skip_zero ? 1 : 0,
                                                          ctx->d_raw_top_stage);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        beanie_gpu_raw_top_finalize_kernel<<<1u, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            ctx->d_raw_top_stage, ctx->top_stage_blocks, ctx->d_raw_top_result);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaMemcpyAsync(&candidate,
                                ctx->d_raw_top_result,
                                sizeof(candidate),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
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
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        out_entries[rank].mask = candidate.mask;
        out_entries[rank].value = static_cast<double>(candidate.value) * kBeanieNormalization;
        out_entries[rank].score = fabs(out_entries[rank].value);
        out_entries[rank].sign = BEANIE_EXACT_CORRELATION_SIGN_MIXED;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_find_rms_topk(beanie_exact_gpu_context_t* ctx,
                                              const double* sum_squared,
                                              size_t key_count,
                                              size_t top_k,
                                              bool skip_zero,
                                              beanie_exact_top_entry_t* out_entries) {
    for (size_t rank = 0u; rank < top_k; ++rank) {
        BeanieGpuRmsCandidate candidate;
        cudaError_t error;

        beanie_gpu_rms_top_stage_kernel<<<ctx->top_stage_blocks,
                                           kBeanieFwhtThreads,
                                           0u,
                                           ctx->stream>>>(sum_squared,
                                                          kBeanieDomainSize,
                                                          ctx->d_excluded_masks,
                                                          static_cast<unsigned int>(rank),
                                                          skip_zero ? 1 : 0,
                                                          ctx->d_rms_top_stage);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        beanie_gpu_rms_top_finalize_kernel<<<1u, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            ctx->d_rms_top_stage, ctx->top_stage_blocks, ctx->d_rms_top_result);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaMemcpyAsync(&candidate,
                                ctx->d_rms_top_result,
                                sizeof(candidate),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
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
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        out_entries[rank].mask = candidate.mask;
        out_entries[rank].value = sqrt(candidate.sum_squared / static_cast<double>(key_count));
        out_entries[rank].score = out_entries[rank].value;
        out_entries[rank].sign = BEANIE_EXACT_CORRELATION_SIGN_MIXED;
    }
    return FWHT_SUCCESS;
}

__device__ __forceinline__ BeanieGpuStableCandidate beanie_gpu_invalid_stable_candidate(void) {
    BeanieGpuStableCandidate candidate;

    candidate.score = 0.0f;
    candidate.mean_abs = 0.0f;
    candidate.stddev_abs = 0.0f;
    candidate.mask = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ BeanieGpuStableCandidate beanie_gpu_make_stable_candidate(
    float mean_abs,
    float m2_abs,
    size_t key_count,
    uint32_t mask) {
    BeanieGpuStableCandidate candidate;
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

__device__ __forceinline__ bool beanie_gpu_stable_better(BeanieGpuStableCandidate left,
                                                          BeanieGpuStableCandidate right) {
    if (!left.valid) {
        return false;
    }
    if (!right.valid) {
        return true;
    }
    return left.score > right.score || (left.score == right.score && left.mask < right.mask);
}

__device__ __forceinline__ void beanie_gpu_stable_insert(
    BeanieGpuStableCandidate candidate,
    BeanieGpuStableCandidate* entries,
    unsigned int top_k) {
    if (!beanie_gpu_stable_better(candidate, entries[top_k - 1u])) return;
    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!beanie_gpu_stable_better(entries[index], entries[index - 1])) break;
        const BeanieGpuStableCandidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ void beanie_gpu_stable_sort(
    BeanieGpuStableCandidate* candidates) {
    const unsigned int lane = threadIdx.x;
    for (unsigned int width = 2u; width <= kBeanieFwhtThreads; width <<= 1u) {
        for (unsigned int distance = width >> 1u; distance > 0u; distance >>= 1u) {
            const unsigned int partner = lane ^ distance;
            if (partner > lane) {
                const bool descending = (lane & width) == 0u;
                const bool partner_better =
                    beanie_gpu_stable_better(candidates[partner], candidates[lane]);
                const bool lane_better =
                    beanie_gpu_stable_better(candidates[lane], candidates[partner]);
                if ((descending && partner_better) || (!descending && lane_better)) {
                    const BeanieGpuStableCandidate saved = candidates[lane];
                    candidates[lane] = candidates[partner];
                    candidates[partner] = saved;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void beanie_gpu_stable_topk_stage_filtered_kernel(
    const float* mean_abs,
    const float* m2_abs,
    uint64_t length,
    size_t key_count,
    size_t top_k,
    int skip_zero,
    BeanieGpuStableCandidate* stage) {
    __shared__ BeanieGpuStableCandidate candidates[kBeanieFwhtThreads];
    __shared__ BeanieGpuStableCandidate fallback[kBeanieTopKMax];
    __shared__ BeanieGpuStableCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    BeanieGpuStableCandidate best = beanie_gpu_invalid_stable_candidate();
    if (count == 0u || count > kBeanieTopKMax) return;

    for (uint64_t index = first; index < length; index += stride) {
        const uint32_t mask = static_cast<uint32_t>(index);
        if (!skip_zero || mask != 0u) {
            const BeanieGpuStableCandidate candidate = beanie_gpu_make_stable_candidate(
                mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                key_count, mask);
            if (beanie_gpu_stable_better(candidate, best)) best = candidate;
        }
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    beanie_gpu_stable_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();

    for (uint64_t index = first; index < length; index += stride) {
        const uint32_t mask = static_cast<uint32_t>(index);
        if (!skip_zero || mask != 0u) {
            const BeanieGpuStableCandidate candidate = beanie_gpu_make_stable_candidate(
                mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                key_count, mask);
            if (!beanie_gpu_stable_better(threshold, candidate)) {
                const unsigned int position = atomicAdd(&candidate_count, 1u);
                if (position < kBeanieFwhtThreads) candidates[position] = candidate;
            }
        }
    }
    __syncthreads();
    if (candidate_count <= kBeanieFwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kBeanieFwhtThreads; index += blockDim.x)
            candidates[index] = beanie_gpu_invalid_stable_candidate();
        __syncthreads();
        beanie_gpu_stable_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = beanie_gpu_invalid_stable_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (uint64_t index = first; index < length; index += stride) {
            const uint32_t mask = static_cast<uint32_t>(index);
            if (!skip_zero || mask != 0u) {
                const BeanieGpuStableCandidate candidate = beanie_gpu_make_stable_candidate(
                    mean_abs[static_cast<size_t>(index)], m2_abs[static_cast<size_t>(index)],
                    key_count, mask);
                if (!beanie_gpu_stable_better(threshold, candidate)) {
                    while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                    beanie_gpu_stable_insert(candidate, fallback, count);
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

__global__ void beanie_gpu_stable_topk_merge_filtered_kernel(
    const BeanieGpuStableCandidate* stage,
    size_t candidate_total,
    size_t top_k,
    BeanieGpuStableCandidate* result) {
    __shared__ BeanieGpuStableCandidate candidates[kBeanieFwhtThreads];
    __shared__ BeanieGpuStableCandidate fallback[kBeanieTopKMax];
    __shared__ BeanieGpuStableCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    BeanieGpuStableCandidate best = beanie_gpu_invalid_stable_candidate();
    if (count == 0u || count > kBeanieTopKMax) return;
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x)
        if (beanie_gpu_stable_better(stage[index], best)) best = stage[index];
    candidates[threadIdx.x] = best;
    __syncthreads();
    beanie_gpu_stable_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
        const BeanieGpuStableCandidate candidate = stage[index];
        if (candidate.valid && !beanie_gpu_stable_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kBeanieFwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kBeanieFwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kBeanieFwhtThreads; index += blockDim.x)
            candidates[index] = beanie_gpu_invalid_stable_candidate();
        __syncthreads();
        beanie_gpu_stable_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = beanie_gpu_invalid_stable_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
            const BeanieGpuStableCandidate candidate = stage[index];
            if (candidate.valid && !beanie_gpu_stable_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                beanie_gpu_stable_insert(candidate, fallback, count);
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

__device__ __forceinline__ BeanieGpuAuxCandidate beanie_gpu_invalid_aux_candidate(void) {
    BeanieGpuAuxCandidate candidate;

    candidate.entry.fixed_mask = 0u;
    candidate.entry.free_mask = 0u;
    candidate.entry.min_walsh_v2 = 0u;
    candidate.entry.keys_above_min_v2 = 0u;
    candidate.valid = 0;
    return candidate;
}

__device__ __forceinline__ bool beanie_gpu_aux_better(BeanieGpuAuxCandidate left,
                                                       BeanieGpuAuxCandidate right) {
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

__device__ __forceinline__ void beanie_gpu_aux_insert(
    BeanieGpuAuxCandidate candidate,
    BeanieGpuAuxCandidate* entries,
    unsigned int top_k) {
    if (!beanie_gpu_aux_better(candidate, entries[top_k - 1u])) return;
    entries[top_k - 1u] = candidate;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!beanie_gpu_aux_better(entries[index], entries[index - 1])) break;
        const BeanieGpuAuxCandidate saved = entries[index - 1];
        entries[index - 1] = entries[index];
        entries[index] = saved;
    }
}

__device__ __forceinline__ void beanie_gpu_aux_sort(BeanieGpuAuxCandidate* candidates) {
    const unsigned int lane = threadIdx.x;
    for (unsigned int width = 2u; width <= kBeanieFwhtThreads; width <<= 1u) {
        for (unsigned int distance = width >> 1u; distance > 0u; distance >>= 1u) {
            const unsigned int partner = lane ^ distance;
            if (partner > lane) {
                const bool descending = (lane & width) == 0u;
                const bool partner_better =
                    beanie_gpu_aux_better(candidates[partner], candidates[lane]);
                const bool lane_better =
                    beanie_gpu_aux_better(candidates[lane], candidates[partner]);
                if ((descending && partner_better) || (!descending && lane_better)) {
                    const BeanieGpuAuxCandidate saved = candidates[lane];
                    candidates[lane] = candidates[partner];
                    candidates[partner] = saved;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ BeanieGpuAuxCandidate beanie_gpu_make_aux_candidate(
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    uint64_t index) {
    BeanieGpuAuxCandidate candidate = beanie_gpu_invalid_aux_candidate();
    const uint8_t floor = min_walsh_v2[static_cast<size_t>(index)];
    if (index != 0u && floor != kBeanieDiscoveryV2Unseen) {
        candidate.entry.fixed_mask = fixed_mask;
        candidate.entry.free_mask = static_cast<uint32_t>(index);
        candidate.entry.min_walsh_v2 = floor;
        candidate.entry.keys_above_min_v2 =
            static_cast<uint8_t>(key_count - count_at_min_v2[static_cast<size_t>(index)]);
        candidate.valid = 1;
    }
    return candidate;
}

__global__ void beanie_gpu_aux_topk_stage_filtered_kernel(
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    uint64_t length,
    size_t top_k,
    BeanieGpuAuxCandidate* stage) {
    __shared__ BeanieGpuAuxCandidate candidates[kBeanieFwhtThreads];
    __shared__ BeanieGpuAuxCandidate fallback[kBeanieAuxTopKMax];
    __shared__ BeanieGpuAuxCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    BeanieGpuAuxCandidate best = beanie_gpu_invalid_aux_candidate();
    if (count == 0u || count > kBeanieAuxTopKMax) return;
    for (uint64_t index = first; index < length; index += stride) {
        const BeanieGpuAuxCandidate candidate = beanie_gpu_make_aux_candidate(
            min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
        if (beanie_gpu_aux_better(candidate, best)) best = candidate;
    }
    candidates[threadIdx.x] = best;
    __syncthreads();
    beanie_gpu_aux_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (uint64_t index = first; index < length; index += stride) {
        const BeanieGpuAuxCandidate candidate = beanie_gpu_make_aux_candidate(
            min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
        if (candidate.valid && !beanie_gpu_aux_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kBeanieFwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kBeanieFwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kBeanieFwhtThreads; index += blockDim.x)
            candidates[index] = beanie_gpu_invalid_aux_candidate();
        __syncthreads();
        beanie_gpu_aux_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = beanie_gpu_invalid_aux_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (uint64_t index = first; index < length; index += stride) {
            const BeanieGpuAuxCandidate candidate = beanie_gpu_make_aux_candidate(
                min_walsh_v2, count_at_min_v2, key_count, fixed_mask, index);
            if (candidate.valid && !beanie_gpu_aux_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                beanie_gpu_aux_insert(candidate, fallback, count);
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

__global__ void beanie_gpu_aux_topk_merge_filtered_kernel(
    const BeanieGpuAuxCandidate* stage,
    size_t candidate_total,
    size_t top_k,
    BeanieGpuAuxCandidate* result) {
    __shared__ BeanieGpuAuxCandidate candidates[kBeanieFwhtThreads];
    __shared__ BeanieGpuAuxCandidate fallback[kBeanieAuxTopKMax];
    __shared__ BeanieGpuAuxCandidate threshold;
    __shared__ unsigned int candidate_count;
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    BeanieGpuAuxCandidate best = beanie_gpu_invalid_aux_candidate();
    if (count == 0u || count > kBeanieAuxTopKMax) return;
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x)
        if (beanie_gpu_aux_better(stage[index], best)) best = stage[index];
    candidates[threadIdx.x] = best;
    __syncthreads();
    beanie_gpu_aux_sort(candidates);
    if (threadIdx.x == 0u) { threshold = candidates[count - 1u]; candidate_count = 0u; }
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
        const BeanieGpuAuxCandidate candidate = stage[index];
        if (candidate.valid && !beanie_gpu_aux_better(threshold, candidate)) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kBeanieFwhtThreads) candidates[position] = candidate;
        }
    }
    __syncthreads();
    if (candidate_count <= kBeanieFwhtThreads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kBeanieFwhtThreads; index += blockDim.x)
            candidates[index] = beanie_gpu_invalid_aux_candidate();
        __syncthreads();
        beanie_gpu_aux_sort(candidates);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x)
            fallback[index] = beanie_gpu_invalid_aux_candidate();
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (size_t index = threadIdx.x; index < candidate_total; index += blockDim.x) {
            const BeanieGpuAuxCandidate candidate = stage[index];
            if (candidate.valid && !beanie_gpu_aux_better(threshold, candidate)) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {}
                beanie_gpu_aux_insert(candidate, fallback, count);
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

static fwht_status_t beanie_gpu_find_stable_topk(beanie_exact_gpu_context_t* ctx,
                                                  const float* mean_abs,
                                                  const float* m2_abs,
                                                  size_t key_count,
                                                  size_t top_k,
                                                  bool skip_zero,
                                                  beanie_exact_top_entry_t* out_entries) {
    BeanieGpuStableCandidate candidates[kBeanieTopKMax];
    cudaError_t error;
    beanie_gpu_stable_topk_stage_filtered_kernel<<<ctx->top_stage_blocks,
                                                    kBeanieFwhtThreads, 0u, ctx->stream>>>(
        mean_abs, m2_abs, kBeanieDomainSize, key_count, top_k,
        skip_zero ? 1 : 0, ctx->d_stable_top_stage);
    error = cudaGetLastError();
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    beanie_gpu_stable_topk_merge_filtered_kernel<<<1u, kBeanieFwhtThreads, 0u, ctx->stream>>>(
        ctx->d_stable_top_stage, ctx->top_stage_blocks * top_k, top_k,
        ctx->d_stable_top_result);
    error = cudaGetLastError();
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    error = cudaMemcpyAsync(candidates, ctx->d_stable_top_result,
                            top_k * sizeof(*candidates), cudaMemcpyDeviceToHost, ctx->stream);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    error = cudaStreamSynchronize(ctx->stream);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    for (size_t rank = 0u; rank < top_k; ++rank) {
        const BeanieGpuStableCandidate candidate = candidates[rank];
        if (!candidate.valid) return FWHT_ERROR_INVALID_ARGUMENT;
        out_entries[rank].mask = candidate.mask;
        out_entries[rank].value = static_cast<double>(candidate.score) * kBeanieStableScaleInverse;
        out_entries[rank].score = out_entries[rank].value;
        out_entries[rank].mean_abs = static_cast<double>(candidate.mean_abs) * kBeanieStableScaleInverse;
        out_entries[rank].stddev_abs = static_cast<double>(candidate.stddev_abs) * kBeanieStableScaleInverse;
        out_entries[rank].sign = BEANIE_EXACT_CORRELATION_SIGN_MIXED;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_decorate_top_entry_signs(beanie_exact_gpu_context_t* ctx,
                                                          beanie_exact_top_entry_t* entries,
                                                          size_t entry_count) {
    for (size_t entry_index = 0u; entry_index < entry_count; ++entry_index) {
        uint8_t packed;
        cudaError_t error = cudaMemcpyAsync(&packed,
                                            ctx->d_correlation_sign_states +
                                                static_cast<size_t>(entries[entry_index].mask) / 4u,
                                            sizeof(packed),
                                            cudaMemcpyDeviceToHost,
                                            ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        const uint8_t sign = static_cast<uint8_t>((packed >>
            ((entries[entry_index].mask % 4u) * 2u)) & 0x3u);
        entries[entry_index].sign = sign <= BEANIE_EXACT_CORRELATION_SIGN_MIXED
            ? sign
            : BEANIE_EXACT_CORRELATION_SIGN_MIXED;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_find_auxiliary_topk(
    beanie_exact_gpu_context_t* ctx,
    const uint8_t* min_walsh_v2,
    const uint8_t* count_at_min_v2,
    size_t key_count,
    uint32_t fixed_mask,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_entries,
    size_t* out_entry_count) {
    *out_entry_count = 0u;
    if (v2_top_k > kBeanieAuxTopKMax) return FWHT_ERROR_INVALID_SIZE;
    BeanieGpuAuxCandidate candidates[kBeanieAuxTopKMax];
    cudaError_t error;
    beanie_gpu_aux_topk_stage_filtered_kernel<<<ctx->top_stage_blocks,
                                                 kBeanieFwhtThreads, 0u, ctx->stream>>>(
        min_walsh_v2, count_at_min_v2, key_count, fixed_mask,
        kBeanieDomainSize, v2_top_k, ctx->d_aux_top_stage);
    error = cudaGetLastError();
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    beanie_gpu_aux_topk_merge_filtered_kernel<<<1u, kBeanieFwhtThreads, 0u, ctx->stream>>>(
        ctx->d_aux_top_stage, ctx->top_stage_blocks * v2_top_k,
        v2_top_k, ctx->d_aux_top_result);
    error = cudaGetLastError();
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    error = cudaMemcpyAsync(candidates, ctx->d_aux_top_result,
                            v2_top_k * sizeof(*candidates), cudaMemcpyDeviceToHost, ctx->stream);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    error = cudaStreamSynchronize(ctx->stream);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    for (size_t rank = 0u; rank < v2_top_k && candidates[rank].valid; ++rank) {
        out_entries[rank] = candidates[rank].entry;
        *out_entry_count = rank + 1u;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_finish_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    const uint32_t* selectors,
    size_t selector_count,
    size_t key_count,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    const size_t zero_words = static_cast<size_t>(kBeanieDomainSize >> 6u);

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        fwht_status_t status = beanie_gpu_find_auxiliary_topk(
            ctx,
            ctx->d_aux_min_walsh_v2 + selector_index * static_cast<size_t>(kBeanieDomainSize),
            ctx->d_aux_count_at_min_v2 + selector_index * static_cast<size_t>(kBeanieDomainSize),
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
        if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_gpu_fill_selector_spectrum(beanie_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        uint32_t selector,
                                                        int fixed_input_side,
                                                        int use_codebook,
                                                        bool differential_linear,
                                                        int64_t* spectrum) {
    const bool inverse_direction = !differential_linear && fixed_input_side != 0;
    const unsigned int fill_grid = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
    const unsigned int pair_grid = beanie_gpu_grid_size(ctx, kBeanieDomainSize >> 1u);
    cudaError_t error;

    if (differential_linear) {
        error = cudaMemsetAsync(spectrum,
                                0,
                                static_cast<size_t>(kBeanieDomainSize) * sizeof(*spectrum),
                                ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
        if (use_codebook) {
            beanie_gpu_fill_dl_histogram_codebook_kernel<<<pair_grid,
                                                            kBeanieFwhtThreads,
                                                            0u,
                                                            ctx->stream>>>(ctx->d_codebook,
                                                                           selector,
                                                                           spectrum,
                                                                           kBeanieDomainSize >> 1u);
        } else {
            beanie_gpu_fill_dl_histogram_streaming_kernel<<<pair_grid,
                                                             kBeanieFwhtThreads,
                                                             0u,
                                                             ctx->stream>>>(ctx->d_round_keys,
                                                                            rounds,
                                                                            selector,
                                                                            spectrum,
                                                                            kBeanieDomainSize >> 1u);
        }
    } else {
        if (use_codebook) {
            beanie_gpu_fill_linear_codebook_kernel<<<fill_grid,
                                                      kBeanieFwhtThreads,
                                                      0u,
                                                      ctx->stream>>>(ctx->d_codebook,
                                                                     selector,
                                                                     spectrum,
                                                                     kBeanieDomainSize);
        } else if (inverse_direction) {
            beanie_gpu_fill_linear_streaming_kernel<true><<<fill_grid,
                                                             kBeanieFwhtThreads,
                                                             0u,
                                                             ctx->stream>>>(ctx->d_round_keys,
                                                                            rounds,
                                                                            selector,
                                                                            spectrum,
                                                                            kBeanieDomainSize);
        } else {
            beanie_gpu_fill_linear_streaming_kernel<false><<<fill_grid,
                                                              kBeanieFwhtThreads,
                                                              0u,
                                                              ctx->stream>>>(ctx->d_round_keys,
                                                                             rounds,
                                                                             selector,
                                                                             spectrum,
                                                                             kBeanieDomainSize);
        }
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    return beanie_gpu_transform_i64(ctx, spectrum);
}

static fwht_status_t beanie_gpu_sweep_chunk(beanie_exact_gpu_context_t* ctx,
                                             unsigned int rounds,
                                             const uint8_t* master_keys,
                                             size_t key_count,
                                             int fixed_input_side,
                                             const uint32_t* selectors,
                                             size_t selector_count,
                                             int use_codebook,
                                             size_t top_k,
                                             bool differential_linear,
                                             beanie_exact_top_entry_t* out_top_entries,
                                             uint64_t* out_zero_survivors,
                                             size_t zero_words_per_selector,
                                             size_t v2_top_k,
                                             beanie_exact_aux_v2_entry_t* out_v2_entries,
                                             size_t* out_v2_counts) {
    const bool use_rms = key_count > 1u;
    const bool inverse_direction = !differential_linear && fixed_input_side != 0;
    const bool use_auxiliary = out_zero_survivors != NULL || out_v2_entries != NULL ||
        out_v2_counts != NULL;
    fwht_status_t status;

    if (ctx == NULL || master_keys == NULL || selectors == NULL || out_top_entries == NULL ||
        key_count == 0u || selector_count == 0u || selector_count > ctx->max_chunk_size ||
        top_k == 0u || top_k > ctx->max_top_k || top_k > kBeanieTopKMax ||
        (fixed_input_side != 0 && fixed_input_side != 1) ||
        !beanie_exact_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary && (out_zero_survivors == NULL || out_v2_entries == NULL ||
                          out_v2_counts == NULL || v2_top_k == 0u ||
                          selector_count > SIZE_MAX / v2_top_k)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_rms) {
        size_t rms_bytes;
        cudaError_t error;

        status = beanie_gpu_ensure_rms_buffer(ctx);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        rms_bytes = selector_count * static_cast<size_t>(kBeanieDomainSize) *
            sizeof(*ctx->d_rms_accum);
        error = cudaMemsetAsync(ctx->d_rms_accum, 0, rms_bytes, ctx->stream);
        if (error != cudaSuccess) {
            return beanie_gpu_error(error, __FILE__, __LINE__);
        }
    }
    if (use_auxiliary) {
        status = beanie_gpu_prepare_auxiliary(ctx,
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
        beanie_exact_key_t schedule;

        if (!beanie_exact_init_key(&schedule,
                                   master_keys + key_index * BEANIE_EXACT_KEY_BYTES,
                                   rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }

        if (use_codebook) {
            status = beanie_gpu_ensure_codebook(ctx, schedule.round_keys, rounds, inverse_direction);
        } else {
            status = beanie_gpu_ensure_round_keys(ctx, schedule.round_keys, rounds);
        }
        if (status != FWHT_SUCCESS) {
            return status;
        }

        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra + selector_index * static_cast<size_t>(kBeanieDomainSize);
            cudaError_t error;

            status = beanie_gpu_fill_selector_spectrum(ctx,
                                                        rounds,
                                                        selectors[selector_index],
                                                        fixed_input_side,
                                                        use_codebook,
                                                        differential_linear,
                                                        spectrum);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            if (use_auxiliary) {
                status = beanie_gpu_update_auxiliary(ctx, selector_index, spectrum);
                if (status != FWHT_SUCCESS) {
                    return status;
                }
            }
            if (use_rms) {
                beanie_gpu_accumulate_rms_kernel<<<beanie_gpu_grid_size(ctx, kBeanieDomainSize),
                                                    kBeanieFwhtThreads,
                                                    0u,
                                                    ctx->stream>>>(
                    ctx->d_rms_accum + selector_index * static_cast<size_t>(kBeanieDomainSize),
                    spectrum,
                    kBeanieDomainSize);
                error = cudaGetLastError();
                if (error != cudaSuccess) {
                    return beanie_gpu_error(error, __FILE__, __LINE__);
                }
            }
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        beanie_exact_top_entry_t* entries = out_top_entries + selector_index * top_k;

        status = use_rms
            ? beanie_gpu_find_rms_topk(ctx,
                                       ctx->d_rms_accum +
                                           selector_index * static_cast<size_t>(kBeanieDomainSize),
                                       key_count,
                                       top_k,
                                       differential_linear,
                                       entries)
            : beanie_gpu_find_raw_topk(ctx,
                                       ctx->d_spectra +
                                           selector_index * static_cast<size_t>(kBeanieDomainSize),
                                       top_k,
                                       differential_linear,
                                       entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_auxiliary) {
        status = beanie_gpu_finish_auxiliary(ctx,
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

static fwht_status_t beanie_gpu_discovery_chunk_stable(beanie_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint8_t* master_keys,
                                                        size_t key_count,
                                                        int fixed_input_side,
                                                        const uint32_t* selectors,
                                                        size_t selector_count,
                                                        int use_codebook,
                                                        size_t top_k,
                                                        bool differential_linear,
                                                        beanie_exact_top_entry_t* out_top_entries,
                                                        uint64_t* out_zero_survivors,
                                                        size_t zero_words_per_selector,
                                                        size_t v2_top_k,
                                                        beanie_exact_aux_v2_entry_t* out_v2_entries,
                                                        size_t* out_v2_counts) {
    const bool inverse_direction = !differential_linear && fixed_input_side != 0;
    const bool use_auxiliary = out_zero_survivors != NULL || out_v2_entries != NULL ||
        out_v2_counts != NULL;
    fwht_status_t status;
    cudaError_t error;

    if (ctx == NULL || master_keys == NULL || selectors == NULL || out_top_entries == NULL ||
        key_count < 2u || selector_count == 0u || selector_count > ctx->max_chunk_size ||
        top_k == 0u || top_k > ctx->max_top_k || top_k > kBeanieTopKMax ||
        (fixed_input_side != 0 && fixed_input_side != 1) ||
        !beanie_exact_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary && (out_zero_survivors == NULL || out_v2_entries == NULL ||
                          out_v2_counts == NULL || v2_top_k == 0u ||
                          selector_count > SIZE_MAX / v2_top_k)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = beanie_gpu_ensure_stable_buffers(ctx);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaMemsetAsync(ctx->d_stable_mean_abs,
                            0,
                            selector_count * static_cast<size_t>(kBeanieDomainSize) *
                                sizeof(*ctx->d_stable_mean_abs),
                            ctx->stream);
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_stable_m2_abs,
                                0,
                                selector_count * static_cast<size_t>(kBeanieDomainSize) *
                                    sizeof(*ctx->d_stable_m2_abs),
                                ctx->stream);
    }
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    if (use_auxiliary) {
        status = beanie_gpu_prepare_auxiliary(ctx,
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
        beanie_exact_key_t schedule;

        if (!beanie_exact_init_key(&schedule,
                                   master_keys + key_index * BEANIE_EXACT_KEY_BYTES,
                                   rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        if (use_codebook) {
            status = beanie_gpu_ensure_codebook(ctx, schedule.round_keys, rounds, inverse_direction);
        } else {
            status = beanie_gpu_ensure_round_keys(ctx, schedule.round_keys, rounds);
        }
        if (status != FWHT_SUCCESS) {
            return status;
        }

        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra + selector_index * static_cast<size_t>(kBeanieDomainSize);

            status = beanie_gpu_fill_selector_spectrum(ctx,
                                                        rounds,
                                                        selectors[selector_index],
                                                        fixed_input_side,
                                                        use_codebook,
                                                        differential_linear,
                                                        spectrum);
            if (status != FWHT_SUCCESS) {
                return status;
            }
            if (use_auxiliary) {
                status = beanie_gpu_update_auxiliary(ctx, selector_index, spectrum);
                if (status != FWHT_SUCCESS) {
                    return status;
                }
            }
            beanie_gpu_accumulate_stable_kernel<<<beanie_gpu_grid_size(ctx, kBeanieDomainSize),
                                                   kBeanieFwhtThreads,
                                                   0u,
                                                   ctx->stream>>>(
                ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
                ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
                spectrum,
                key_index + 1u,
                kBeanieDomainSize);
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                return beanie_gpu_error(error, __FILE__, __LINE__);
            }
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        beanie_exact_top_entry_t* entries = out_top_entries + selector_index * top_k;

        status = beanie_gpu_find_stable_topk(
            ctx,
            ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
            ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
            key_count,
            top_k,
            differential_linear,
            entries);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    if (use_auxiliary) {
        status = beanie_gpu_finish_auxiliary(ctx,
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

static fwht_status_t beanie_gpu_ushape_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    bool differential_linear,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    const bool inverse_direction = !differential_linear && fixed_input_side != 0;
    const bool use_auxiliary = out_zero_survivors != NULL || out_v2_entries != NULL ||
        out_v2_counts != NULL;
    fwht_status_t status;
    cudaError_t error;

    if (ctx == NULL || master_keys == NULL || tweak_T2s == NULL || selectors == NULL ||
        out_top_entries == NULL || key_count < 2u || selector_count == 0u ||
        selector_count > ctx->max_chunk_size || top_k == 0u || top_k > ctx->max_top_k ||
        top_k > kBeanieTopKMax || (fixed_input_side != 0 && fixed_input_side != 1) ||
        !beanie_exact_rounds_supported(total_rounds) ||
        rounds_r1 == 0u || rounds_r1 > total_rounds ||
        rounds_r2 == 0u || rounds_r2 > total_rounds) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (use_auxiliary && (out_zero_survivors == NULL || out_v2_entries == NULL ||
                          out_v2_counts == NULL || v2_top_k == 0u ||
                          selector_count > SIZE_MAX / v2_top_k)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = beanie_gpu_ensure_stable_buffers(ctx);
    if (status != FWHT_SUCCESS) return status;
    error = cudaMemsetAsync(ctx->d_stable_mean_abs, 0,
                            selector_count * static_cast<size_t>(kBeanieDomainSize) *
                                sizeof(*ctx->d_stable_mean_abs), ctx->stream);
    if (error == cudaSuccess) {
        error = cudaMemsetAsync(ctx->d_stable_m2_abs, 0,
                                selector_count * static_cast<size_t>(kBeanieDomainSize) *
                                    sizeof(*ctx->d_stable_m2_abs), ctx->stream);
    }
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    if (use_auxiliary) {
        status = beanie_gpu_prepare_auxiliary(ctx, selector_count, v2_top_k,
                                              out_zero_survivors, zero_words_per_selector,
                                              out_v2_entries, out_v2_counts);
        if (status != FWHT_SUCCESS) return status;
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        beanie_exact_ushape_key_t schedule;
        const uint8_t* master_key = master_keys + key_index * BEANIE_EXACT_KEY_BYTES;
        if (!beanie_exact_ushape_init_key_window(
                &schedule,
                master_key,
                master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                tweak_T2s + key_index * BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                total_rounds, rounds_r1,
                rounds_r2)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        status = beanie_gpu_build_ushape_codebook(ctx, &schedule, inverse_direction);
        if (status != FWHT_SUCCESS) return status;

        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra +
                selector_index * static_cast<size_t>(kBeanieDomainSize);
            status = beanie_gpu_fill_selector_spectrum(ctx, rounds_r1,
                                                        selectors[selector_index],
                                                        fixed_input_side, 1,
                                                        differential_linear, spectrum);
            if (status != FWHT_SUCCESS) return status;
            if (use_auxiliary) {
                status = beanie_gpu_update_auxiliary(ctx, selector_index, spectrum);
                if (status != FWHT_SUCCESS) return status;
            }
            beanie_gpu_accumulate_stable_kernel<<<beanie_gpu_grid_size(ctx, kBeanieDomainSize),
                                                   kBeanieFwhtThreads, 0u, ctx->stream>>>(
                ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
                ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
                spectrum, key_index + 1u, kBeanieDomainSize);
            error = cudaGetLastError();
            if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        status = beanie_gpu_find_stable_topk(
            ctx,
            ctx->d_stable_mean_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
            ctx->d_stable_m2_abs + selector_index * static_cast<size_t>(kBeanieDomainSize),
            key_count, top_k, differential_linear,
            out_top_entries + selector_index * top_k);
        if (status != FWHT_SUCCESS) return status;
    }
    if (use_auxiliary) {
        status = beanie_gpu_finish_auxiliary(ctx, selectors, selector_count, key_count,
                                             out_zero_survivors, zero_words_per_selector,
                                             v2_top_k, out_v2_entries, out_v2_counts);
    }
    return status;
}

static fwht_status_t beanie_gpu_ushape_linear_sweep_chunk_rms(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    const bool inverse_direction = fixed_input_side != 0;
    fwht_status_t status;
    cudaError_t error;

    if (ctx == NULL || master_keys == NULL || tweak_T2s == NULL || selectors == NULL ||
        out_top_entries == NULL || key_count == 0u || selector_count == 0u ||
        selector_count > ctx->max_chunk_size || top_k == 0u || top_k > ctx->max_top_k ||
        top_k > kBeanieTopKMax || (fixed_input_side != 0 && fixed_input_side != 1) ||
        !beanie_exact_rounds_supported(total_rounds) ||
        rounds_r1 == 0u || rounds_r1 > total_rounds ||
        rounds_r2 == 0u || rounds_r2 > total_rounds) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = beanie_gpu_ensure_rms_buffer(ctx);
    if (status != FWHT_SUCCESS) return status;
    error = cudaMemsetAsync(ctx->d_rms_accum, 0,
                            selector_count * static_cast<size_t>(kBeanieDomainSize) *
                                sizeof(*ctx->d_rms_accum),
                            ctx->stream);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        beanie_exact_ushape_key_t schedule;
        const uint8_t* master_key = master_keys + key_index * BEANIE_EXACT_KEY_BYTES;

        if (!beanie_exact_ushape_init_key_window(
                &schedule, master_key,
                master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                tweak_T2s + key_index * BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                total_rounds, rounds_r1, rounds_r2)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        status = beanie_gpu_build_ushape_codebook(ctx, &schedule, inverse_direction);
        if (status != FWHT_SUCCESS) return status;

        for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
            int64_t* spectrum = ctx->d_spectra +
                selector_index * static_cast<size_t>(kBeanieDomainSize);

            status = beanie_gpu_fill_selector_spectrum(ctx, rounds_r1,
                                                        selectors[selector_index],
                                                        fixed_input_side, 1, false, spectrum);
            if (status != FWHT_SUCCESS) return status;
            beanie_gpu_accumulate_rms_kernel<<<beanie_gpu_grid_size(ctx, kBeanieDomainSize),
                                               kBeanieFwhtThreads, 0u, ctx->stream>>>(
                ctx->d_rms_accum + selector_index * static_cast<size_t>(kBeanieDomainSize),
                spectrum, kBeanieDomainSize);
            error = cudaGetLastError();
            if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
        }
    }

    for (size_t selector_index = 0u; selector_index < selector_count; ++selector_index) {
        status = beanie_gpu_find_rms_topk(
            ctx, ctx->d_rms_accum + selector_index * static_cast<size_t>(kBeanieDomainSize),
            key_count, top_k, false, out_top_entries + selector_index * top_k);
        if (status != FWHT_SUCCESS) return status;
    }
    return FWHT_SUCCESS;
}

static unsigned int beanie_gpu_host_lowest_set_bit(uint32_t value) {
    unsigned int index = 0u;

    while ((value & 1u) == 0u) {
        value >>= 1u;
        ++index;
    }
    return index;
}

__global__ void beanie_gpu_pinned_dl_reduce_kernel(const uint32_t* round_keys,
                                                    unsigned int rounds,
                                                    uint32_t input_difference,
                                                    uint32_t output_mask,
                                                    unsigned int split_bit,
                                                    uint64_t pair_count,
                                                    long long* block_sums) {
    __shared__ long long tile[kBeanieFwhtThreads];
    long long local_sum = 0;
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t ct0 = beanie_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(value));
        const uint32_t ct1 = beanie_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(paired));
        const uint32_t deriv = ct0 ^ ct1;
        const unsigned int bit = __popc(deriv & output_mask) & 1u;

        local_sum += bit ? -2LL : 2LL;
        pair_index += stride;
    }

    tile[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            tile[threadIdx.x] += tile[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        block_sums[blockIdx.x] = tile[0];
    }
}

__device__ __forceinline__ uint32_t beanie_gpu_cube_plaintext(uint64_t cube_index,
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

__device__ __forceinline__ uint32_t beanie_gpu_ushape_apply_device(
    const uint32_t* forward_round_keys,
    unsigned int forward_rounds,
    const uint32_t* backward_round_keys,
    unsigned int backward_rounds,
    uint32_t plaintext) {
    return beanie_gpu_decrypt_device(
        backward_round_keys,
        backward_rounds,
        beanie_gpu_encrypt_device(forward_round_keys, forward_rounds, plaintext));
}

/* DL output histogram of U over one input difference, evaluating U while streaming instead of
   from a codebook. Same pair enumeration and counting as beanie_gpu_window_dl_histogram_kernel:
   every pair {x, x ^ d} is visited once from its member with the split bit clear, and adds 2. */
__global__ void beanie_gpu_ushape_dl_histogram_kernel(const uint32_t* forward_round_keys,
                                                       unsigned int forward_rounds,
                                                       const uint32_t* backward_round_keys,
                                                       unsigned int backward_rounds,
                                                       uint32_t input_difference,
                                                       int64_t* histogram,
                                                       uint64_t pair_count) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            histogram[0] = static_cast<int64_t>(kBeanieDomainSize);
        }
        return;
    }

    const unsigned int split_bit = __ffs(static_cast<int>(input_difference)) - 1u;
    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = beanie_gpu_ushape_apply_device(
            forward_round_keys, forward_rounds, backward_round_keys, backward_rounds,
            static_cast<uint32_t>(value));
        const uint32_t right = beanie_gpu_ushape_apply_device(
            forward_round_keys, forward_rounds, backward_round_keys, backward_rounds,
            static_cast<uint32_t>(paired));

        atomicAdd(reinterpret_cast<unsigned long long*>(histogram + (left ^ right)), 2ULL);
        pair_index += stride;
    }
}

__global__ void beanie_gpu_ushape_pinned_linear_reduce_kernel(
    const uint32_t* forward_round_keys,
    unsigned int rounds_r1,
    const uint32_t* backward_round_keys,
    unsigned int rounds_r2,
    uint32_t input_mask,
    uint32_t output_mask,
    long long* block_sums) {
    __shared__ long long tile[kBeanieFwhtThreads];
    long long local_sum = 0;
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (value < kBeanieDomainSize) {
        const uint32_t output = beanie_gpu_ushape_apply_device(
            forward_round_keys, rounds_r1, backward_round_keys, rounds_r2,
            static_cast<uint32_t>(value));
        const unsigned int bit = (__popc(static_cast<uint32_t>(value) & input_mask) ^
                                  __popc(output & output_mask)) & 1u;

        local_sum += bit ? -1LL : 1LL;
        value += stride;
    }

    tile[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) tile[threadIdx.x] += tile[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0u) block_sums[blockIdx.x] = tile[0];
}

__global__ void beanie_gpu_ushape_pinned_dl_reduce_kernel(
    const uint32_t* forward_round_keys,
    unsigned int rounds_r1,
    const uint32_t* backward_round_keys,
    unsigned int rounds_r2,
    uint32_t input_difference,
    uint32_t output_mask,
    unsigned int split_bit,
    uint64_t pair_count,
    long long* block_sums) {
    __shared__ long long tile[kBeanieFwhtThreads];
    long long local_sum = 0;
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (pair_index < pair_count) {
        const uint64_t value = beanie_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t paired = value ^ static_cast<uint64_t>(input_difference);
        const uint32_t ct0 = beanie_gpu_ushape_apply_device(
            forward_round_keys, rounds_r1, backward_round_keys, rounds_r2,
            static_cast<uint32_t>(value));
        const uint32_t ct1 = beanie_gpu_ushape_apply_device(
            forward_round_keys, rounds_r1, backward_round_keys, rounds_r2,
            static_cast<uint32_t>(paired));
        const unsigned int bit = __popc((ct0 ^ ct1) & output_mask) & 1u;

        local_sum += bit ? -2LL : 2LL;
        pair_index += stride;
    }

    tile[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            tile[threadIdx.x] += tile[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        block_sums[blockIdx.x] = tile[0];
    }
}

__global__ void beanie_gpu_ushape_cube_output_xor_kernel(
    const uint32_t* forward_round_keys,
    unsigned int forward_rounds,
    const uint32_t* backward_round_keys,
    unsigned int backward_rounds,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint64_t cube_size,
    uint32_t* block_output_xors) {
    __shared__ uint32_t partial_xors[kBeanieFwhtThreads];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t partial_output_xor = 0u;

    while (cube_index < cube_size) {
        partial_output_xor ^= beanie_gpu_ushape_apply_device(
            forward_round_keys, forward_rounds, backward_round_keys, backward_rounds,
            beanie_gpu_cube_plaintext(cube_index, cube_base, cube_mask));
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

__global__ void beanie_gpu_ushape_cube_output_histogram_kernel(
    const uint32_t* forward_round_keys,
    unsigned int forward_rounds,
    const uint32_t* backward_round_keys,
    unsigned int backward_rounds,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint64_t cube_size,
    double* histogram) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (cube_index < cube_size) {
        const uint32_t output = beanie_gpu_ushape_apply_device(
            forward_round_keys, forward_rounds, backward_round_keys, backward_rounds,
            beanie_gpu_cube_plaintext(cube_index, cube_base, cube_mask));

        atomicAdd(histogram + output, 1.0);
        cube_index += stride;
    }
}

__device__ __forceinline__ uint64_t beanie_gpu_component_one_count(double walsh,
                                                                      uint64_t cube_size) {
    return static_cast<uint64_t>((static_cast<int64_t>(cube_size) - static_cast<int64_t>(walsh)) / 2);
}

__global__ void beanie_gpu_ushape_update_count_v2_kernel(const double* walsh,
                                                          uint64_t cube_size,
                                                          uint8_t* min_count_v2,
                                                          uint8_t* key_count_at_min_v2) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t output_mask = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (output_mask < kBeanieDomainSize) {
        if (output_mask != 0u) {
            const uint64_t one_count = beanie_gpu_component_one_count(walsh[output_mask], cube_size);

            if (one_count != 0u) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(static_cast<long long>(one_count)) - 1);
                const uint8_t previous = min_count_v2[output_mask];

                if (previous == UINT8_C(0xfe) || valuation < previous) {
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

__global__ void beanie_gpu_ushape_update_zero_count_kernel(const double* walsh,
                                                            uint64_t cube_size,
                                                            uint64_t* zero_count_survivors,
                                                            uint64_t zero_word_count) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (word_index < zero_word_count) {
        const uint64_t first_mask = word_index * 64u;
        const uint64_t end_mask = first_mask + 64u < kBeanieDomainSize
            ? first_mask + 64u : kBeanieDomainSize;
        uint64_t survivors = zero_count_survivors[word_index];

        for (uint64_t output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            if (output_mask != 0u &&
                beanie_gpu_component_one_count(walsh[output_mask], cube_size) != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        zero_count_survivors[word_index] = survivors;
        word_index += stride;
    }
}

__global__ void beanie_gpu_ushape_output_xor_from_walsh_kernel(const double* walsh,
                                                                uint64_t cube_size,
                                                                uint32_t* out_output_xor) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t output_xor = 0u;

        for (unsigned int bit_index = 0u; bit_index < BEANIE_EXACT_BLOCK_BITS; ++bit_index) {
            if ((beanie_gpu_component_one_count(walsh[UINT32_C(1) << bit_index], cube_size) &
                 UINT64_C(1)) != 0u) {
                output_xor |= UINT32_C(1) << bit_index;
            }
        }
        *out_output_xor = output_xor;
    }
}

static unsigned int beanie_gpu_ushape_cube_grid_size(const cudaDeviceProp* properties,
                                                      uint64_t cube_size) {
    const uint64_t needed_blocks = (cube_size + kBeanieFwhtThreads - 1u) / kBeanieFwhtThreads;
    uint64_t grid_size = static_cast<uint64_t>(properties->maxGridSize[0]);

    if (grid_size > 4096u) {
        grid_size = 4096u;
    }
    if (needed_blocks < grid_size) {
        grid_size = needed_blocks;
    }
    return static_cast<unsigned int>(grid_size == 0u ? 1u : grid_size);
}

static int beanie_gpu_ushape_schedule_supported(const beanie_exact_ushape_key_t* schedule) {
    return schedule != NULL && beanie_exact_rounds_supported(schedule->forward.rounds) &&
        beanie_exact_rounds_supported(schedule->backward.rounds);
}

static fwht_status_t beanie_gpu_ushape_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device) {
    fwht_status_t status;
    uint32_t* d_forward_round_keys = NULL;
    uint32_t* d_backward_round_keys = NULL;
    uint32_t* d_block_output_xors = NULL;
    uint32_t* block_output_xors = NULL;
    cudaDeviceProp properties;
    cudaError_t error;
    const uint64_t cube_size = UINT64_C(1) << beanie_exact_hamming_weight(cube_mask);
    uint32_t output_xor = 0u;
    unsigned int grid_size;

    if (schedule == NULL || out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!beanie_gpu_ushape_schedule_supported(schedule) || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }
    grid_size = beanie_gpu_ushape_cube_grid_size(&properties, cube_size);

    error = cudaMalloc(reinterpret_cast<void**>(&d_forward_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_backward_round_keys),
                           BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_block_output_xors),
                           grid_size * sizeof(*d_block_output_xors));
    }
    if (error != cudaSuccess) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    error = cudaMemcpy(d_forward_round_keys, schedule->forward.round_keys,
                       (schedule->forward.rounds + 1u) * sizeof(*d_forward_round_keys),
                       cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_backward_round_keys, schedule->backward.round_keys,
                           (schedule->backward.rounds + 1u) * sizeof(*d_backward_round_keys),
                           cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    beanie_gpu_ushape_cube_output_xor_kernel<<<grid_size, kBeanieFwhtThreads>>>(
        d_forward_round_keys, schedule->forward.rounds,
        d_backward_round_keys, schedule->backward.rounds,
        cube_base, cube_mask, cube_size, d_block_output_xors);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    block_output_xors = static_cast<uint32_t*>(malloc(grid_size * sizeof(*block_output_xors)));
    if (block_output_xors == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    error = cudaMemcpy(block_output_xors, d_block_output_xors,
                       grid_size * sizeof(*block_output_xors), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    for (unsigned int block_index = 0u; block_index < grid_size; ++block_index) {
        output_xor ^= block_output_xors[block_index];
    }
    *out_output_xor = output_xor;
    status = FWHT_SUCCESS;

cleanup:
    free(block_output_xors);
    if (d_block_output_xors != NULL) cudaFree(d_block_output_xors);
    if (d_backward_round_keys != NULL) cudaFree(d_backward_round_keys);
    if (d_forward_round_keys != NULL) cudaFree(d_forward_round_keys);
    return status;
}

static fwht_status_t beanie_gpu_ushape_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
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
    uint32_t* d_forward_round_keys = NULL;
    uint32_t* d_backward_round_keys = NULL;
    double* d_walsh = NULL;
    uint8_t* d_min_count_v2 = NULL;
    uint8_t* d_key_count_at_min_v2 = NULL;
    uint64_t* d_zero_count_survivors = NULL;
    uint32_t* d_output_xors = NULL;
    cudaDeviceProp properties;
    cudaError_t error;
    const uint64_t cube_size = UINT64_C(1) << beanie_exact_hamming_weight(cube_mask);
    const uint64_t expected_zero_words = (kBeanieDomainSize + 63u) / 64u;
    const uint64_t initial_zero_survivor = ~UINT64_C(1);
    unsigned int grid_size;

    if (schedules == NULL || key_count == 0u || out_output_xors == NULL ||
        !beanie_gpu_ushape_schedule_supported(schedules) || (cube_base & cube_mask) != 0u ||
        (track_count_v2 && (out_min_count_v2 == NULL || out_key_count_at_min_v2 == NULL)) ||
        (track_zero_counts && (out_zero_count_survivors == NULL ||
                               zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 1u; key_index < key_count; ++key_index) {
        if (!beanie_gpu_ushape_schedule_supported(schedules + key_index)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) return status;
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);
    grid_size = beanie_gpu_ushape_cube_grid_size(&properties, cube_size);

    error = cudaMalloc(reinterpret_cast<void**>(&d_forward_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys));
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&d_backward_round_keys),
                                                  BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys));
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&d_walsh),
                                                  static_cast<size_t>(kBeanieDomainSize) * sizeof(*d_walsh));
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&d_output_xors),
                                                  key_count * sizeof(*d_output_xors));
    if (error == cudaSuccess && track_count_v2) error = cudaMalloc(reinterpret_cast<void**>(&d_min_count_v2),
                                                                     static_cast<size_t>(kBeanieDomainSize));
    if (error == cudaSuccess && track_count_v2) error = cudaMalloc(reinterpret_cast<void**>(&d_key_count_at_min_v2),
                                                                     static_cast<size_t>(kBeanieDomainSize));
    if (error == cudaSuccess && track_zero_counts) error = cudaMalloc(reinterpret_cast<void**>(&d_zero_count_survivors),
                                                                        static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors));
    if (error != cudaSuccess) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    if (track_count_v2) {
        error = cudaMemset(d_min_count_v2, UINT8_C(0xfe), static_cast<size_t>(kBeanieDomainSize));
        if (error == cudaSuccess) error = cudaMemset(d_key_count_at_min_v2, 0, static_cast<size_t>(kBeanieDomainSize));
    }
    if (error == cudaSuccess && track_zero_counts) {
        error = cudaMemset(d_zero_count_survivors, 0xff,
                           static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors));
        if (error == cudaSuccess) error = cudaMemcpy(d_zero_count_survivors, &initial_zero_survivor,
                                                      sizeof(initial_zero_survivor), cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        const beanie_exact_ushape_key_t* schedule = schedules + key_index;

        error = cudaMemset(d_walsh, 0, static_cast<size_t>(kBeanieDomainSize) * sizeof(*d_walsh));
        if (error == cudaSuccess) error = cudaMemcpy(d_forward_round_keys, schedule->forward.round_keys,
                                                      (schedule->forward.rounds + 1u) * sizeof(*d_forward_round_keys), cudaMemcpyHostToDevice);
        if (error == cudaSuccess) error = cudaMemcpy(d_backward_round_keys, schedule->backward.round_keys,
                                                      (schedule->backward.rounds + 1u) * sizeof(*d_backward_round_keys), cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        beanie_gpu_ushape_cube_output_histogram_kernel<<<grid_size, kBeanieFwhtThreads>>>(
            d_forward_round_keys, schedule->forward.rounds,
            d_backward_round_keys, schedule->backward.rounds,
            cube_base, cube_mask, cube_size, d_walsh);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        status = fwht_batch_f64_cuda_device_async(d_walsh, static_cast<size_t>(kBeanieDomainSize), 1u, 0);
        if (status != FWHT_SUCCESS) goto cleanup;
        if (track_count_v2) {
            beanie_gpu_ushape_update_count_v2_kernel<<<grid_size, kBeanieFwhtThreads>>>(
                d_walsh, cube_size, d_min_count_v2, d_key_count_at_min_v2);
        }
        if (track_zero_counts) {
            beanie_gpu_ushape_update_zero_count_kernel<<<grid_size, kBeanieFwhtThreads>>>(
                d_walsh, cube_size, d_zero_count_survivors, expected_zero_words);
        }
        beanie_gpu_ushape_output_xor_from_walsh_kernel<<<1u, 1u>>>(
            d_walsh, cube_size, d_output_xors + key_index);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    error = cudaMemcpy(out_output_xors, d_output_xors, key_count * sizeof(*out_output_xors), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && track_count_v2) error = cudaMemcpy(out_min_count_v2, d_min_count_v2,
        static_cast<size_t>(kBeanieDomainSize), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && track_count_v2) error = cudaMemcpy(out_key_count_at_min_v2, d_key_count_at_min_v2,
        static_cast<size_t>(kBeanieDomainSize), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && track_zero_counts) error = cudaMemcpy(out_zero_count_survivors, d_zero_count_survivors,
        static_cast<size_t>(expected_zero_words) * sizeof(*out_zero_count_survivors), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = FWHT_SUCCESS;

cleanup:
    if (d_output_xors != NULL) cudaFree(d_output_xors);
    if (d_zero_count_survivors != NULL) cudaFree(d_zero_count_survivors);
    if (d_key_count_at_min_v2 != NULL) cudaFree(d_key_count_at_min_v2);
    if (d_min_count_v2 != NULL) cudaFree(d_min_count_v2);
    if (d_walsh != NULL) cudaFree(d_walsh);
    if (d_backward_round_keys != NULL) cudaFree(d_backward_round_keys);
    if (d_forward_round_keys != NULL) cudaFree(d_forward_round_keys);
    return status;
}

} /* namespace */

extern "C" {

beanie_exact_gpu_context_t* fwhtc_beanie_gpu_context_create(size_t spectrum_length,
                                                            size_t max_chunk_size,
                                                            size_t max_top_k,
                                                            int gpu_device) {
    beanie_exact_gpu_context_t* ctx;
    cudaDeviceProp properties;
    size_t spectrum_bytes;
    cudaError_t error;
    fwht_status_t status;

    if (spectrum_length != static_cast<size_t>(kBeanieDomainSize) || max_chunk_size == 0u ||
        max_top_k == 0u || max_top_k > kBeanieTopKMax ||
        max_chunk_size > SIZE_MAX / spectrum_length ||
        max_chunk_size * spectrum_length > SIZE_MAX / sizeof(int64_t)) {
        return NULL;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "BEANIE GPU context: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
        return NULL;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        beanie_gpu_error(error, __FILE__, __LINE__);
        return NULL;
    }
    ctx = static_cast<beanie_exact_gpu_context_t*>(calloc(1u, sizeof(*ctx)));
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
    if (ctx->top_stage_blocks > kBeanieTopStageBlockCap)
        ctx->top_stage_blocks = kBeanieTopStageBlockCap;
    if (ctx->top_stage_blocks == 0u) {
        ctx->top_stage_blocks = 1u;
    }
    spectrum_bytes = max_chunk_size * spectrum_length * sizeof(*ctx->d_spectra);

    error = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
        beanie_gpu_error(error, __FILE__, __LINE__);
        fwhtc_beanie_gpu_context_destroy(ctx);
        return NULL;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*ctx->d_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_round_keys2),
                           BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*ctx->d_round_keys2));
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
                           ctx->top_stage_blocks * max_top_k *
                               sizeof(*ctx->d_stable_top_stage));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&ctx->d_stable_top_result),
                           max_top_k * sizeof(*ctx->d_stable_top_result));
    }
    if (error != cudaSuccess) {
        beanie_gpu_error(error, __FILE__, __LINE__);
        fwhtc_beanie_gpu_context_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void fwhtc_beanie_gpu_context_destroy(beanie_exact_gpu_context_t* ctx) {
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
    if (ctx->d_stable_m2_abs != NULL) {
        cudaFree(ctx->d_stable_m2_abs);
    }
    if (ctx->d_correlation_sign_states != NULL) {
        cudaFree(ctx->d_correlation_sign_states);
    }
    if (ctx->d_stable_mean_abs != NULL) {
        cudaFree(ctx->d_stable_mean_abs);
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
    if (ctx->d_round_keys != NULL) {
        cudaFree(ctx->d_round_keys);
    }
    if (ctx->d_round_keys2 != NULL) {
        cudaFree(ctx->d_round_keys2);
    }
    if (ctx->stream != NULL) {
        cudaStreamDestroy(ctx->stream);
    }
    free(ctx);
}

fwht_status_t fwhtc_beanie_gpu_dl_output_spectrum_from_input_difference(
    const beanie_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    beanie_exact_gpu_context_t* ctx = NULL;
    int64_t* raw_values = NULL;
    fwht_status_t status;
    cudaError_t error;
    const size_t staging_elements = static_cast<size_t>(UINT64_C(1) << 20u);
    unsigned int grid_size;

    if (schedule == NULL || spectrum == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!beanie_exact_rounds_supported(schedule->rounds) ||
        (schedule->has_final_round != 0 && schedule->has_final_round != 1) ||
        spectrum_length != static_cast<size_t>(kBeanieDomainSize) ||
        (use_codebook != 0 && use_codebook != 1)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    ctx = fwhtc_beanie_gpu_context_create(spectrum_length, 1u, 1u, gpu_device);
    if (ctx == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }
    status = beanie_gpu_ensure_round_keys(ctx, schedule->round_keys, schedule->rounds);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    grid_size = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
    if (use_codebook != 0) {
        status = beanie_gpu_ensure_codebook_buffer(ctx);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        beanie_gpu_window_codebook_kernel<false><<<grid_size, kBeanieCodebookThreads, 0u, ctx->stream>>>(
            ctx->d_round_keys,
            schedule->rounds,
            schedule->has_final_round,
            ctx->d_codebook,
            kBeanieDomainSize);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    error = cudaMemsetAsync(ctx->d_spectra,
                            0,
                            spectrum_length * sizeof(*ctx->d_spectra),
                            ctx->stream);
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    if (use_codebook != 0) {
        beanie_gpu_window_dl_histogram_kernel<true><<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            ctx->d_round_keys,
            schedule->rounds,
            schedule->has_final_round,
            ctx->d_codebook,
            input_difference,
            ctx->d_spectra,
            kBeanieDomainSize >> 1u);
    } else {
        beanie_gpu_window_dl_histogram_kernel<false><<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            ctx->d_round_keys,
            schedule->rounds,
            schedule->has_final_round,
            NULL,
            input_difference,
            ctx->d_spectra,
            kBeanieDomainSize >> 1u);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = beanie_gpu_transform_i64(ctx, ctx->d_spectra);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    raw_values = static_cast<int64_t*>(malloc(staging_elements * sizeof(*raw_values)));
    if (raw_values == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (size_t offset = 0u; offset < spectrum_length; ) {
        const size_t count = spectrum_length - offset < staging_elements
            ? spectrum_length - offset
            : staging_elements;

        error = cudaMemcpyAsync(raw_values,
                                ctx->d_spectra + offset,
                                count * sizeof(*raw_values),
                                cudaMemcpyDeviceToHost,
                                ctx->stream);
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        error = cudaStreamSynchronize(ctx->stream);
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        for (size_t index = 0u; index < count; ++index) {
            spectrum[offset + index] = static_cast<double>(raw_values[index]) * kBeanieNormalization;
        }
        offset += count;
    }
    status = FWHT_SUCCESS;

cleanup:
    free(raw_values);
    fwhtc_beanie_gpu_context_destroy(ctx);
    return status;
}

/* Exact multi-key DL top-k over one input difference. Exactly one of `schedules` (a direct
   round window) and `ushape_schedules` (U(x) = D_{K,T2}(E_{K,T1}(x))) is non-null. The two
   differ only in the histogram kernel that produces the pair outputs; every step after it --
   FWHT, sign tracking, RMS/stable accumulation, top-k -- is shared. */
static fwht_status_t beanie_gpu_dl_window_topk_impl(
    const beanie_exact_key_t* schedules,
    const beanie_exact_ushape_key_t* ushape_schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    beanie_exact_gpu_context_t* ctx = NULL;
    fwht_status_t status = FWHT_SUCCESS;
    const bool use_rms = discovery_mode == BEANIE_EXACT_DISCOVERY_RMS && key_count > 1u;
    const bool use_stable = discovery_mode == BEANIE_EXACT_DISCOVERY_STABLE;

    if (out_top_entries == NULL || (schedules == NULL && ushape_schedules == NULL)) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if ((schedules != NULL && ushape_schedules != NULL) ||
        key_count == 0u || top_k == 0u || top_k > kBeanieTopKMax ||
        (use_codebook != 0 && use_codebook != 1) ||
        (discovery_mode != BEANIE_EXACT_DISCOVERY_RMS && !use_stable) ||
        (use_stable && key_count < 2u)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (schedules != NULL) {
        if (!beanie_exact_rounds_supported(schedules[0].rounds) ||
            (schedules[0].has_final_round != 0 && schedules[0].has_final_round != 1)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        for (size_t key_index = 1u; key_index < key_count; ++key_index) {
            if (!beanie_exact_rounds_supported(schedules[key_index].rounds) ||
                schedules[key_index].rounds != schedules[0].rounds ||
                schedules[key_index].has_final_round != schedules[0].has_final_round) {
                return FWHT_ERROR_INVALID_ARGUMENT;
            }
        }
    } else {
        /* beanie_gpu_ushape_apply_device applies the special final round on both branches
           unconditionally, so only full suffix windows (has_final_round = 1 on both, as
           beanie_exact_ushape_init_key_window builds them) are representable. U is evaluated
           while streaming, never through a codebook: a 2^32-entry codebook on top of the
           spectrum and RMS buffers does not fit an 80 GB device. */
        if (use_codebook != 0) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            const beanie_exact_ushape_key_t* ushape = ushape_schedules + key_index;
            if (!beanie_exact_rounds_supported(ushape->forward.rounds) ||
                !beanie_exact_rounds_supported(ushape->backward.rounds) ||
                ushape->forward.has_final_round != 1 || ushape->backward.has_final_round != 1 ||
                ushape->forward.rounds != ushape_schedules[0].forward.rounds ||
                ushape->backward.rounds != ushape_schedules[0].backward.rounds) {
                return FWHT_ERROR_INVALID_ARGUMENT;
            }
        }
    }

    ctx = fwhtc_beanie_gpu_context_create(static_cast<size_t>(kBeanieDomainSize),
                                         1u,
                                         top_k,
                                         gpu_device);
    if (ctx == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }
    status = beanie_gpu_ensure_correlation_sign_states(ctx);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    if (use_rms) {
        status = beanie_gpu_ensure_rms_buffer(ctx);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        const cudaError_t error = cudaMemsetAsync(ctx->d_rms_accum,
                                                   0,
                                                   static_cast<size_t>(kBeanieDomainSize) *
                                                       sizeof(*ctx->d_rms_accum),
                                                   ctx->stream);
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    if (use_stable) {
        status = beanie_gpu_ensure_stable_buffers(ctx);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        cudaError_t error = cudaMemsetAsync(ctx->d_stable_mean_abs,
                                             0,
                                             static_cast<size_t>(kBeanieDomainSize) *
                                                 sizeof(*ctx->d_stable_mean_abs),
                                             ctx->stream);
        if (error == cudaSuccess) {
            error = cudaMemsetAsync(ctx->d_stable_m2_abs,
                                    0,
                                    static_cast<size_t>(kBeanieDomainSize) *
                                        sizeof(*ctx->d_stable_m2_abs),
                                    ctx->stream);
        }
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        /* Direct path only; the U-shape path reads ushape_schedules[key_index]. */
        const beanie_exact_key_t* schedule = schedules != NULL ? schedules + key_index : NULL;
        const unsigned int grid_size = beanie_gpu_grid_size(ctx, kBeanieDomainSize);
        cudaError_t error;

        if (ushape_schedules != NULL) {
            /* Forward keys in d_round_keys and backward keys in d_round_keys2, the layout
               beanie_gpu_build_ushape_codebook also uses. */
            error = cudaMemcpyAsync(ctx->d_round_keys,
                                    ushape_schedules[key_index].forward.round_keys,
                                    sizeof(ushape_schedules[key_index].forward.round_keys),
                                    cudaMemcpyHostToDevice,
                                    ctx->stream);
            if (error == cudaSuccess) {
                error = cudaMemcpyAsync(ctx->d_round_keys2,
                                        ushape_schedules[key_index].backward.round_keys,
                                        sizeof(ushape_schedules[key_index].backward.round_keys),
                                        cudaMemcpyHostToDevice,
                                        ctx->stream);
            }
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
            /* The single-schedule key cache no longer describes d_round_keys. */
            ctx->round_keys_ready = false;
            ctx->codebook_ready = false;
        } else {
            status = beanie_gpu_ensure_round_keys(ctx, schedule->round_keys, schedule->rounds);
            if (status != FWHT_SUCCESS) {
                goto cleanup;
            }
        }
        if (use_codebook != 0 && ushape_schedules == NULL) {
            status = beanie_gpu_ensure_codebook_buffer(ctx);
            if (status != FWHT_SUCCESS) {
                goto cleanup;
            }
            beanie_gpu_window_codebook_kernel<false><<<grid_size,
                                                        kBeanieCodebookThreads,
                                                        0u,
                                                        ctx->stream>>>(
                ctx->d_round_keys,
                schedule->rounds,
                schedule->has_final_round,
                ctx->d_codebook,
                kBeanieDomainSize);
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
        }
        error = cudaMemsetAsync(ctx->d_spectra,
                                0,
                                static_cast<size_t>(kBeanieDomainSize) * sizeof(*ctx->d_spectra),
                                ctx->stream);
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        if (ushape_schedules != NULL) {
            beanie_gpu_ushape_dl_histogram_kernel<<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
                ctx->d_round_keys,
                ushape_schedules[key_index].forward.rounds,
                ctx->d_round_keys2,
                ushape_schedules[key_index].backward.rounds,
                input_difference,
                ctx->d_spectra,
                kBeanieDomainSize >> 1u);
        } else if (use_codebook != 0) {
            beanie_gpu_window_dl_histogram_kernel<true><<<grid_size,
                                                           kBeanieFwhtThreads,
                                                           0u,
                                                           ctx->stream>>>(
                ctx->d_round_keys,
                schedule->rounds,
                schedule->has_final_round,
                ctx->d_codebook,
                input_difference,
                ctx->d_spectra,
                kBeanieDomainSize >> 1u);
        } else {
            beanie_gpu_window_dl_histogram_kernel<false><<<grid_size,
                                                            kBeanieFwhtThreads,
                                                            0u,
                                                            ctx->stream>>>(
                ctx->d_round_keys,
                schedule->rounds,
                schedule->has_final_round,
                NULL,
                input_difference,
                ctx->d_spectra,
                kBeanieDomainSize >> 1u);
        }
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        status = beanie_gpu_transform_i64(ctx, ctx->d_spectra);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        beanie_gpu_accumulate_correlation_signs_kernel<<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
            ctx->d_correlation_sign_states,
            ctx->d_spectra,
            kBeanieDomainSize,
            key_index + 1u);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        if (use_rms) {
            beanie_gpu_accumulate_rms_kernel<<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
                ctx->d_rms_accum, ctx->d_spectra, kBeanieDomainSize);
        } else if (use_stable) {
            beanie_gpu_accumulate_stable_kernel<<<grid_size, kBeanieFwhtThreads, 0u, ctx->stream>>>(
                ctx->d_stable_mean_abs,
                ctx->d_stable_m2_abs,
                ctx->d_spectra,
                key_index + 1u,
                kBeanieDomainSize);
        }
        if (use_rms || use_stable) {
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
        }
    }

    status = use_rms
        ? beanie_gpu_find_rms_topk(ctx, ctx->d_rms_accum, key_count, top_k, true, out_top_entries)
        : use_stable
            ? beanie_gpu_find_stable_topk(ctx,
                                          ctx->d_stable_mean_abs,
                                          ctx->d_stable_m2_abs,
                                          key_count,
                                          top_k,
                                          true,
                                          out_top_entries)
            : beanie_gpu_find_raw_topk(ctx, ctx->d_spectra, top_k, true, out_top_entries);
    if (status == FWHT_SUCCESS) {
        status = beanie_gpu_decorate_top_entry_signs(ctx, out_top_entries, top_k);
    }

cleanup:
    fwhtc_beanie_gpu_context_destroy(ctx);
    return status;
}

fwht_status_t fwhtc_beanie_gpu_dl_window_topk(
    const beanie_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    return beanie_gpu_dl_window_topk_impl(schedules, NULL, key_count, input_difference,
                                          use_codebook, discovery_mode, top_k,
                                          out_top_entries, gpu_device);
}

fwht_status_t fwhtc_beanie_gpu_ushape_dl_window_topk(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    return beanie_gpu_dl_window_topk_impl(NULL, schedules, key_count, input_difference,
                                          0, discovery_mode, top_k,
                                          out_top_entries, gpu_device);
}

fwht_status_t fwhtc_beanie_gpu_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_sweep_chunk(ctx,
                                  rounds,
                                  master_keys,
                                  key_count,
                                  fixed_input_side,
                                  fixed_masks,
                                  mask_count,
                                  use_codebook,
                                  top_k,
                                  false,
                                  out_top_entries,
                                  NULL,
                                  0u,
                                  0u,
                                  NULL,
                                  NULL);
}

fwht_status_t fwhtc_beanie_gpu_dl_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_sweep_chunk(ctx,
                                  rounds,
                                  master_keys,
                                  key_count,
                                  0,
                                  input_differences,
                                  difference_count,
                                  use_codebook,
                                  top_k,
                                  true,
                                  out_top_entries,
                                  NULL,
                                  0u,
                                  0u,
                                  NULL,
                                  NULL);
}

fwht_status_t fwhtc_beanie_gpu_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_discovery_chunk_stable(ctx,
                                             rounds,
                                             master_keys,
                                             key_count,
                                             fixed_input_side,
                                             fixed_masks,
                                             mask_count,
                                             use_codebook,
                                             top_k,
                                             false,
                                             out_top_entries,
                                             NULL,
                                             0u,
                                             0u,
                                             NULL,
                                             NULL);
}

fwht_status_t fwhtc_beanie_gpu_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_discovery_chunk_stable(ctx,
                                             rounds,
                                             master_keys,
                                             key_count,
                                             0,
                                             input_differences,
                                             difference_count,
                                             use_codebook,
                                             top_k,
                                             true,
                                             out_top_entries,
                                             NULL,
                                             0u,
                                             0u,
                                             NULL,
                                             NULL);
}

fwht_status_t fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_gpu_ushape_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        fixed_input_side, fixed_masks, mask_count, top_k, false, out_top_entries,
        out_zero_survivors, zero_words_per_selector, v2_top_k,
        out_v2_entries, out_v2_counts);
}

fwht_status_t fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_ushape_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        fixed_input_side, fixed_masks, mask_count, top_k, false, out_top_entries,
        NULL, 0u, 0u, NULL, NULL);
}

fwht_status_t fwhtc_beanie_gpu_ushape_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_ushape_linear_sweep_chunk_rms(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count, fixed_input_side,
        fixed_masks, mask_count, top_k, out_top_entries);
}

fwht_status_t fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_gpu_ushape_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        0, input_differences, difference_count, top_k, true, out_top_entries,
        out_zero_survivors, zero_words_per_selector, v2_top_k,
        out_v2_entries, out_v2_counts);
}

fwht_status_t fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
    return beanie_gpu_ushape_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        0, input_differences, difference_count, top_k, true, out_top_entries,
        NULL, 0u, 0u, NULL, NULL);
}

fwht_status_t fwhtc_beanie_gpu_ushape_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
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
    return beanie_gpu_ushape_cube_divisibility(
        schedules, key_count, cube_base, cube_mask, track_count_v2, track_zero_counts,
        out_min_count_v2, out_key_count_at_min_v2, out_zero_count_survivors,
        zero_count_survivor_words, out_output_xors, gpu_device);
}

fwht_status_t fwhtc_beanie_gpu_ushape_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device) {
    return beanie_gpu_ushape_cube_output_xor(
        schedule, cube_base, cube_mask, out_output_xor, gpu_device);
}

fwht_status_t fwhtc_beanie_gpu_auxiliary_chunk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    int use_codebook,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    if (differential_linear != 0 && differential_linear != 1) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    switch (primary_mode) {
        case 0:
            return beanie_gpu_sweep_chunk(ctx, rounds, master_keys, key_count, fixed_input_side,
                                          selectors, selector_count, use_codebook, top_k,
                                          differential_linear != 0, out_top_entries,
                                          out_zero_survivors, zero_words_per_selector, v2_top_k,
                                          out_v2_entries, out_v2_counts);
        case 1:
            return beanie_gpu_discovery_chunk_stable(ctx, rounds, master_keys, key_count,
                                                     fixed_input_side, selectors, selector_count,
                                                     use_codebook, top_k, differential_linear != 0,
                                                     out_top_entries, out_zero_survivors,
                                                     zero_words_per_selector, v2_top_k,
                                                     out_v2_entries, out_v2_counts);
        default:
            return FWHT_ERROR_INVALID_ARGUMENT;
    }
}

fwht_status_t fwhtc_beanie_gpu_dl_pinned_coefficients(beanie_exact_gpu_context_t* ctx,
                                                      unsigned int rounds,
                                                      const uint8_t* master_keys,
                                                      size_t key_count,
                                                      uint32_t input_difference,
                                                      uint32_t output_mask,
                                                      double* out_values,
                                                      double* out_rms,
                                                      int gpu_device) {
    fwht_status_t status;
    cudaDeviceProp properties;
    cudaError_t error;
    uint32_t* d_round_keys = NULL;
    long long* d_block_sums = NULL;
    long long* h_block_sums = NULL;
    unsigned int grid_size;
    double sum_squared = 0.0;
    size_t key_index;

    (void)ctx;

    if (master_keys == NULL || out_values == NULL || key_count == 0u ||
        !beanie_exact_rounds_supported(rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    if (input_difference == 0u) {
        for (key_index = 0u; key_index < key_count; ++key_index) {
            out_values[key_index] = 1.0;
        }
        if (out_rms != NULL) {
            *out_rms = 1.0;
        }
        return FWHT_SUCCESS;
    }

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return beanie_gpu_error(error, __FILE__, __LINE__);
    }

    {
        const uint64_t pair_count = kBeanieDomainSize >> 1u;
        const uint64_t needed_blocks = (pair_count + kBeanieFwhtThreads - 1u) / kBeanieFwhtThreads;
        uint64_t block_limit = static_cast<uint64_t>(properties.maxGridSize[0]);

        if (block_limit > kBeanieTopStageBlockCap) {
            block_limit = kBeanieTopStageBlockCap;
        }
        if (block_limit == 0u) {
            block_limit = 1u;
        }
        if (needed_blocks < block_limit) {
            block_limit = needed_blocks;
        }
        grid_size = static_cast<unsigned int>(block_limit == 0u ? 1u : block_limit);
    }

    error = cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_block_sums), grid_size * sizeof(*d_block_sums));
    }
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    h_block_sums = static_cast<long long*>(malloc(grid_size * sizeof(*h_block_sums)));
    if (h_block_sums == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }

    {
        const unsigned int split_bit = beanie_gpu_host_lowest_set_bit(input_difference);
        const uint64_t pair_count = kBeanieDomainSize >> 1u;

        for (key_index = 0u; key_index < key_count; ++key_index) {
            beanie_exact_key_t schedule;
            double value;
            long long accum = 0;
            unsigned int block_index;

            if (!beanie_exact_init_key(&schedule,
                                       master_keys + key_index * BEANIE_EXACT_KEY_BYTES,
                                       rounds)) {
                status = FWHT_ERROR_INVALID_ARGUMENT;
                goto cleanup;
            }
            error = cudaMemcpy(d_round_keys,
                               schedule.round_keys,
                               BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_round_keys),
                               cudaMemcpyHostToDevice);
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }

            beanie_gpu_pinned_dl_reduce_kernel<<<grid_size, kBeanieFwhtThreads>>>(
                d_round_keys, rounds, input_difference, output_mask, split_bit, pair_count, d_block_sums);
            error = cudaGetLastError();
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
            error = cudaMemcpy(h_block_sums, d_block_sums, grid_size * sizeof(*h_block_sums),
                               cudaMemcpyDeviceToHost);
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }

            for (block_index = 0u; block_index < grid_size; ++block_index) {
                accum += h_block_sums[block_index];
            }
            value = static_cast<double>(accum) / 4294967296.0;
            out_values[key_index] = value;
            sum_squared += value * value;
        }
    }

    if (out_rms != NULL) {
        *out_rms = sqrt(sum_squared / static_cast<double>(key_count));
    }
    status = FWHT_SUCCESS;

cleanup:
    free(h_block_sums);
    if (d_block_sums != NULL) {
        cudaFree(d_block_sums);
    }
    if (d_round_keys != NULL) {
        cudaFree(d_round_keys);
    }
    return status;
}

fwht_status_t fwhtc_beanie_gpu_ushape_linear_pinned_correlations(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device) {
    fwht_status_t status;
    cudaDeviceProp properties;
    cudaError_t error;
    uint32_t* d_forward_round_keys = NULL;
    uint32_t* d_backward_round_keys = NULL;
    long long* d_block_sums = NULL;
    long long* h_block_sums = NULL;
    unsigned int grid_size;
    double sum_squared = 0.0;
    size_t key_index;

    (void)ctx;
    if (key_tweak_samples == NULL || out_values == NULL || key_count == 0u ||
        !beanie_exact_rounds_supported(total_rounds) ||
        rounds_r1 == 0u || rounds_r1 > total_rounds ||
        rounds_r2 == 0u || rounds_r2 > total_rounds) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) return status;
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);

    {
        const uint64_t needed_blocks =
            (kBeanieDomainSize + kBeanieFwhtThreads - 1u) / kBeanieFwhtThreads;
        uint64_t block_limit = static_cast<uint64_t>(properties.maxGridSize[0]);

        if (block_limit > kBeanieTopStageBlockCap) block_limit = kBeanieTopStageBlockCap;
        if (block_limit == 0u) block_limit = 1u;
        if (needed_blocks < block_limit) block_limit = needed_blocks;
        grid_size = static_cast<unsigned int>(block_limit == 0u ? 1u : block_limit);
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_forward_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_backward_round_keys),
                           BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_block_sums),
                           grid_size * sizeof(*d_block_sums));
    }
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    h_block_sums = static_cast<long long*>(malloc(grid_size * sizeof(*h_block_sums)));
    if (h_block_sums == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }

    for (key_index = 0u; key_index < key_count; ++key_index) {
        const uint8_t* sample = key_tweak_samples + key_index *
            (BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES);
        beanie_exact_ushape_key_t schedule;
        long long accumulation = 0;
        unsigned int block_index;

        if (!beanie_exact_ushape_init_key_window(&schedule, sample, sample + 16u, sample + 32u, total_rounds,
                                           rounds_r1, rounds_r2)) {
            status = FWHT_ERROR_INVALID_ARGUMENT;
            goto cleanup;
        }
        error = cudaMemcpy(d_forward_round_keys, schedule.forward.round_keys,
                           BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys),
                           cudaMemcpyHostToDevice);
        if (error == cudaSuccess) {
            error = cudaMemcpy(d_backward_round_keys, schedule.backward.round_keys,
                               BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys),
                               cudaMemcpyHostToDevice);
        }
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        beanie_gpu_ushape_pinned_linear_reduce_kernel<<<grid_size, kBeanieFwhtThreads>>>(
            d_forward_round_keys, rounds_r1, d_backward_round_keys, rounds_r2,
            input_mask, output_mask, d_block_sums);
        error = cudaGetLastError();
        if (error == cudaSuccess) {
            error = cudaMemcpy(h_block_sums, d_block_sums,
                               grid_size * sizeof(*h_block_sums), cudaMemcpyDeviceToHost);
        }
        if (error != cudaSuccess) {
            status = beanie_gpu_error(error, __FILE__, __LINE__);
            goto cleanup;
        }
        for (block_index = 0u; block_index < grid_size; ++block_index) {
            accumulation += h_block_sums[block_index];
        }
        out_values[key_index] = static_cast<double>(accumulation) / 4294967296.0;
        sum_squared += out_values[key_index] * out_values[key_index];
    }
    if (out_rms != NULL) *out_rms = sqrt(sum_squared / static_cast<double>(key_count));
    status = FWHT_SUCCESS;

cleanup:
    free(h_block_sums);
    if (d_block_sums != NULL) cudaFree(d_block_sums);
    if (d_backward_round_keys != NULL) cudaFree(d_backward_round_keys);
    if (d_forward_round_keys != NULL) cudaFree(d_forward_round_keys);
    return status;
}

fwht_status_t fwhtc_beanie_gpu_ushape_dl_pinned_coefficients(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device) {
    fwht_status_t status;
    cudaDeviceProp properties;
    cudaError_t error;
    uint32_t* d_forward_round_keys = NULL;
    uint32_t* d_backward_round_keys = NULL;
    long long* d_block_sums = NULL;
    long long* h_block_sums = NULL;
    unsigned int grid_size;
    double sum_squared = 0.0;
    size_t key_index;

    (void)ctx;
    if (key_tweak_samples == NULL || out_values == NULL || key_count == 0u ||
        !beanie_exact_rounds_supported(total_rounds) ||
        rounds_r1 == 0u || rounds_r1 > total_rounds ||
        rounds_r2 == 0u || rounds_r2 > total_rounds) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (input_difference == 0u) {
        for (key_index = 0u; key_index < key_count; ++key_index) out_values[key_index] = 1.0;
        if (out_rms != NULL) *out_rms = 1.0;
        return FWHT_SUCCESS;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) return status;
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) return beanie_gpu_error(error, __FILE__, __LINE__);

    {
        const uint64_t pair_count = kBeanieDomainSize >> 1u;
        const uint64_t needed_blocks = (pair_count + kBeanieFwhtThreads - 1u) / kBeanieFwhtThreads;
        uint64_t block_limit = static_cast<uint64_t>(properties.maxGridSize[0]);

        if (block_limit > kBeanieTopStageBlockCap) block_limit = kBeanieTopStageBlockCap;
        if (block_limit == 0u) block_limit = 1u;
        if (needed_blocks < block_limit) block_limit = needed_blocks;
        grid_size = static_cast<unsigned int>(block_limit == 0u ? 1u : block_limit);
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_forward_round_keys),
                       BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_backward_round_keys),
                           BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_block_sums),
                           grid_size * sizeof(*d_block_sums));
    }
    if (error != cudaSuccess) {
        status = beanie_gpu_error(error, __FILE__, __LINE__);
        goto cleanup;
    }
    h_block_sums = static_cast<long long*>(malloc(grid_size * sizeof(*h_block_sums)));
    if (h_block_sums == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }

    {
        const unsigned int split_bit = beanie_gpu_host_lowest_set_bit(input_difference);
        const uint64_t pair_count = kBeanieDomainSize >> 1u;

        for (key_index = 0u; key_index < key_count; ++key_index) {
            const uint8_t* sample = key_tweak_samples +
                key_index * (BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES);
            beanie_exact_ushape_key_t schedule;
            long long accumulation = 0;
            unsigned int block_index;

            if (!beanie_exact_ushape_init_key_window(&schedule, sample, sample + 16u, sample + 32u, total_rounds,
                                               rounds_r1, rounds_r2)) {
                status = FWHT_ERROR_INVALID_ARGUMENT;
                goto cleanup;
            }
            error = cudaMemcpy(d_forward_round_keys, schedule.forward.round_keys,
                               BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_forward_round_keys),
                               cudaMemcpyHostToDevice);
            if (error == cudaSuccess) {
                error = cudaMemcpy(d_backward_round_keys, schedule.backward.round_keys,
                                   BEANIE_EXACT_MAX_ROUND_KEYS * sizeof(*d_backward_round_keys),
                                   cudaMemcpyHostToDevice);
            }
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
            beanie_gpu_ushape_pinned_dl_reduce_kernel<<<grid_size, kBeanieFwhtThreads>>>(
                d_forward_round_keys, rounds_r1, d_backward_round_keys, rounds_r2,
                input_difference, output_mask, split_bit, pair_count, d_block_sums);
            error = cudaGetLastError();
            if (error == cudaSuccess) {
                error = cudaMemcpy(h_block_sums, d_block_sums,
                                   grid_size * sizeof(*h_block_sums), cudaMemcpyDeviceToHost);
            }
            if (error != cudaSuccess) {
                status = beanie_gpu_error(error, __FILE__, __LINE__);
                goto cleanup;
            }
            for (block_index = 0u; block_index < grid_size; ++block_index) {
                accumulation += h_block_sums[block_index];
            }
            out_values[key_index] = static_cast<double>(accumulation) / 4294967296.0;
            sum_squared += out_values[key_index] * out_values[key_index];
        }
    }
    if (out_rms != NULL) *out_rms = sqrt(sum_squared / static_cast<double>(key_count));
    status = FWHT_SUCCESS;

cleanup:
    free(h_block_sums);
    if (d_block_sums != NULL) cudaFree(d_block_sums);
    if (d_backward_round_keys != NULL) cudaFree(d_backward_round_keys);
    if (d_forward_round_keys != NULL) cudaFree(d_forward_round_keys);
    return status;
}

fwht_status_t fwht_beanie_ushape_gpu_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device) {
    return beanie_gpu_ushape_cube_output_xor(schedule,
                                              cube_base,
                                              cube_mask,
                                              out_output_xor,
                                              gpu_device);
}

fwht_status_t fwht_beanie_ushape_gpu_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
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
    return beanie_gpu_ushape_cube_divisibility(schedules,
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

} /* extern "C" */
