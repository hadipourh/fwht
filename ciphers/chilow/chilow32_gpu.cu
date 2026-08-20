/*
 * ChiLow-32 exact-analysis CUDA helpers.
 *
 * Device kernels implement the same data-only decryption permutation as the
 * host adapter. Full spectra remain exact over the 2^32-point domain.
 */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "chilow32_exact.h"
#include "blackbox/src/chilow_cuda_common.h"

#include <cuda_runtime.h>

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <new>

namespace {

constexpr uint64_t kChilow32DomainSize = UINT64_C(1) << 32u;
constexpr unsigned int kThreadsPerBlock = 256u;
constexpr unsigned int kGridBlocks = 4096u;
constexpr unsigned int kTopKMax = 128u;
constexpr double kNormalization = 1.0 / 4294967296.0;

struct Chilow32GpuCandidate {
    uint32_t mask;
    double value;
    double score;
};

struct Chilow32GpuResources {
    cudaStream_t stream = nullptr;
    ChilowCudaParams* params = nullptr;
    uint32_t* inverse_15 = nullptr;
    uint32_t* inverse_17 = nullptr;
    uint32_t* codebook = nullptr;
    double* spectrum = nullptr;
    double* rms_accum = nullptr;
    float* stable_mean_abs = nullptr;
    float* stable_m2_abs = nullptr;
    uint8_t* sign_states = nullptr;
    Chilow32GpuCandidate* top_stage = nullptr;
    chilow32_exact_top_entry_t* top_entries = nullptr;
    uint8_t* min_count_v2 = nullptr;
    uint8_t* key_count_at_min_v2 = nullptr;
    uint64_t* zero_count_survivors = nullptr;
    uint32_t* output_xors = nullptr;
    unsigned long long* scalar_sum = nullptr;
    uint32_t* scalar_xor = nullptr;

    ~Chilow32GpuResources() {
        if (top_entries != nullptr) (void)cudaFree(top_entries);
        if (top_stage != nullptr) (void)cudaFree(top_stage);
        if (sign_states != nullptr) (void)cudaFree(sign_states);
        if (stable_m2_abs != nullptr) (void)cudaFree(stable_m2_abs);
        if (stable_mean_abs != nullptr) (void)cudaFree(stable_mean_abs);
        if (rms_accum != nullptr) (void)cudaFree(rms_accum);
        if (scalar_xor != nullptr) (void)cudaFree(scalar_xor);
        if (scalar_sum != nullptr) (void)cudaFree(scalar_sum);
        if (output_xors != nullptr) (void)cudaFree(output_xors);
        if (zero_count_survivors != nullptr) (void)cudaFree(zero_count_survivors);
        if (key_count_at_min_v2 != nullptr) (void)cudaFree(key_count_at_min_v2);
        if (min_count_v2 != nullptr) (void)cudaFree(min_count_v2);
        if (spectrum != nullptr) (void)cudaFree(spectrum);
        if (codebook != nullptr) (void)cudaFree(codebook);
        if (params != nullptr) (void)cudaFree(params);
        if (inverse_17 != nullptr) (void)cudaFree(inverse_17);
        if (inverse_15 != nullptr) (void)cudaFree(inverse_15);
        if (stream != nullptr) (void)cudaStreamDestroy(stream);
    }
};

static fwht_status_t chilow32_gpu_error(cudaError_t error, const char* file, int line) {
    fprintf(stderr, "ChiLow-32 GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
    return FWHT_ERROR_CUDA;
}

#define CHILOW32_GPU_CHECK(call)                                                       \
    do {                                                                                \
        const cudaError_t chilow32_gpu_error__ = (call);                               \
        if (chilow32_gpu_error__ != cudaSuccess) {                                     \
            return chilow32_gpu_error(chilow32_gpu_error__, __FILE__, __LINE__);       \
        }                                                                               \
    } while (0)

static bool chilow32_gpu_valid_schedule(const chilow32_exact_key_t* schedule) {
    return schedule != nullptr && chilow32_exact_rounds_supported(schedule->rounds);
}

static void chilow32_gpu_set_forward_params(ChilowCudaParams* host_params,
                                             const chilow32_exact_key_t* schedule) {
    host_params->plan.variant = 32;
    host_params->plan.mask = CHILOW_MASK_32;
    host_params->plan.initial_key_xor = schedule->initial_key_xor;
    for (unsigned int round = 0u; round < CHILOW32_EXACT_MAX_ROUNDS; ++round) {
        host_params->plan.round_injections[round] = schedule->round_injections[round];
    }
    memcpy(host_params->linear32, schedule->linear_matrix, sizeof(host_params->linear32));
}

static fwht_status_t chilow32_gpu_prepare_params(Chilow32GpuResources* resources,
                                                 const chilow32_exact_key_t* schedule,
                                                 const chilow32_exact_context_t* inverse_context,
                                                 int gpu_device) {
    ChilowCudaParams host_params{};

    if (!chilow32_gpu_valid_schedule(schedule)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (inverse_context != nullptr &&
        (inverse_context->chi_inverse_15 == nullptr || inverse_context->chi_inverse_17 == nullptr)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    {
        const fwht_status_t status = fwht_cuda_select_device(gpu_device);
        if (status != FWHT_SUCCESS) {
            return status;
        }
    }
    CHILOW32_GPU_CHECK(cudaStreamCreateWithFlags(&resources->stream, cudaStreamNonBlocking));

    chilow32_gpu_set_forward_params(&host_params, schedule);

    if (inverse_context != nullptr) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources->inverse_15),
                                      (UINT64_C(1) << 15u) * sizeof(*resources->inverse_15)));
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources->inverse_17),
                                      (UINT64_C(1) << 17u) * sizeof(*resources->inverse_17)));
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources->inverse_15,
                                            inverse_context->chi_inverse_15,
                                            (UINT64_C(1) << 15u) * sizeof(*resources->inverse_15),
                                            cudaMemcpyHostToDevice,
                                            resources->stream));
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources->inverse_17,
                                            inverse_context->chi_inverse_17,
                                            (UINT64_C(1) << 17u) * sizeof(*resources->inverse_17),
                                            cudaMemcpyHostToDevice,
                                            resources->stream));
        memcpy(host_params.inverse_linear32,
               inverse_context->inverse_linear_matrix,
               sizeof(host_params.inverse_linear32));
        host_params.inverse_tables.chi_inverse_15 = resources->inverse_15;
        host_params.inverse_tables.chi_inverse_17 = resources->inverse_17;
    }

    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources->params), sizeof(*resources->params)));
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources->params,
                                        &host_params,
                                        sizeof(host_params),
                                        cudaMemcpyHostToDevice,
                                        resources->stream));
    return FWHT_SUCCESS;
}

__device__ __forceinline__ uint32_t chilow32_chi15_device(uint32_t value) {
    const uint32_t rotate_right_one = ((value >> 1u) | (value << 14u)) & UINT32_C(0x7fff);
    const uint32_t rotate_right_two = ((value >> 2u) | (value << 13u)) & UINT32_C(0x7fff);

    return (value ^ ((~rotate_right_one) & rotate_right_two)) & UINT32_C(0x7fff);
}

__device__ __forceinline__ uint32_t chilow32_chi17_device(uint32_t value) {
    const uint32_t rotate_right_one = ((value >> 1u) | (value << 16u)) & UINT32_C(0x1ffff);
    const uint32_t rotate_right_two = ((value >> 2u) | (value << 15u)) & UINT32_C(0x1ffff);

    return (value ^ ((~rotate_right_one) & rotate_right_two)) & UINT32_C(0x1ffff);
}

__device__ __forceinline__ uint32_t chilow32_chichi_device(uint32_t input) {
    const uint32_t lower = chilow32_chi15_device(input & UINT32_C(0x7fff));
    const uint32_t upper = chilow32_chi17_device((input >> 15u) & UINT32_C(0x1ffff));
    uint32_t linear_mix = 0u;

    linear_mix |= (((input >> 16u) ^ (input >> 13u)) & 1u) << 13u;
    linear_mix |= (((input >> 15u) ^ (input >> 14u)) & 1u) << 14u;
    linear_mix |= (((input >> 13u) ^ (input >> 15u) ^ (input >> 16u)) & 1u) << 15u;
    linear_mix |= (((input >> 16u) ^ (input >> 14u)) & 1u) << 16u;
    return ((upper << 15u) | lower) ^ linear_mix;
}

__device__ __forceinline__ uint32_t chilow32_apply_linear_device(
    uint32_t input,
    const uint32_t linear_matrix[32]) {
    uint32_t output = 0u;

    #pragma unroll
    for (unsigned int bit = 0u; bit < 32u; ++bit) {
        output |= (__popc(linear_matrix[bit] & input) & 1u) << bit;
    }
    return output;
}

__device__ __forceinline__ uint32_t chilow32_decrypt_device(const ChilowCudaParams* params,
                                                              unsigned int rounds,
                                                              uint32_t ciphertext) {
    uint32_t state = ciphertext ^ static_cast<uint32_t>(params->plan.initial_key_xor);

    for (unsigned int round = 0u; round < rounds; ++round) {
        state = chilow32_apply_linear_device(chilow32_chichi_device(state), params->linear32);
        state ^= static_cast<uint32_t>(params->plan.round_injections[round]);
    }
    return state;
}

__device__ __forceinline__ uint32_t chilow32_encrypt_device(const ChilowCudaParams* params,
                                                              unsigned int rounds,
                                                              uint32_t plaintext) {
    const uint64_t state = chilow_cuda_inverse_window(params, plaintext, 0u, rounds);
    return static_cast<uint32_t>(state ^ params->plan.initial_key_xor);
}

__device__ __forceinline__ uint32_t chilow32_transform_device(const ChilowCudaParams* params,
                                                               unsigned int rounds,
                                                               uint32_t value,
                                                               int inverse) {
    return inverse != 0
        ? chilow32_encrypt_device(params, rounds, value)
        : chilow32_decrypt_device(params, rounds, value);
}

__device__ __forceinline__ uint32_t chilow32_expand_cube_index(uint64_t compressed,
                                                                uint32_t cube_mask) {
    uint32_t value = 0u;

    while (cube_mask != 0u) {
        const uint32_t free_bit = cube_mask & (~cube_mask + 1u);
        if ((compressed & 1u) != 0u) {
            value |= free_bit;
        }
        compressed >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return value;
}

__global__ void chilow32_build_codebook_kernel(const ChilowCudaParams* params,
                                                unsigned int rounds,
                                                int inverse,
                                                uint32_t* codebook) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        codebook[value] = chilow32_transform_device(params, rounds, static_cast<uint32_t>(value), inverse);
        value += stride;
    }
}

__global__ void chilow32_linear_truth_kernel(const ChilowCudaParams* params,
                                              unsigned int rounds,
                                              uint32_t fixed_mask,
                                              int inverse,
                                              const uint32_t* codebook,
                                              double* spectrum) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const uint32_t transformed = codebook != nullptr
            ? codebook[value]
            : chilow32_transform_device(params, rounds, static_cast<uint32_t>(value), inverse);
        spectrum[value] = (__popc(transformed & fixed_mask) & 1u) != 0u ? -1.0 : 1.0;
        value += stride;
    }
}

__global__ void chilow32_dl_histogram_kernel(const ChilowCudaParams* params,
                                              unsigned int rounds,
                                              uint32_t fixed_difference,
                                              int inverse,
                                              const uint32_t* codebook,
                                              double* histogram) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const uint32_t left = codebook != nullptr
            ? codebook[value]
            : chilow32_transform_device(params, rounds, static_cast<uint32_t>(value), inverse);
        const uint32_t right_index = static_cast<uint32_t>(value) ^ fixed_difference;
        const uint32_t right = codebook != nullptr
            ? codebook[right_index]
            : chilow32_transform_device(params, rounds, right_index, inverse);
        atomicAdd(&histogram[left ^ right], 1.0);
        value += stride;
    }
}

__global__ void chilow32_normalize_kernel(double* spectrum) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        spectrum[value] *= kNormalization;
        value += stride;
    }
}

/* ============================================================================
 * DDT (pre-FWHT derivative histogram) device-resident discovery.
 *
 * chilow32_dl_histogram_kernel above already builds the *full* DDT count
 * directly: every thread visits one point x of the whole domain (not one
 * pair), computes f(x) and f(x^delta), and does
 * atomicAdd(&histogram[f(x)^f(x^delta)], 1.0). Since f(x)^f(x^delta) ==
 * f(x^delta)^f(x), each unordered pair {x, x^delta} is visited from BOTH
 * directions as the domain is swept (once as x, once as x^delta),
 * contributing 1.0 twice to the same histogram cell -- so the accumulated
 * value is exactly the same *full* DDT count as the CPU-side
 * chilow32_exact_fill_dl_output_histogram_from_input_difference's "+= 2.0 per
 * pair" convention (ciphers/chilow/chilow32_exact.c). No halving correction
 * is needed here: v2(DDT) = __ffsll(count) - 1 directly, same as RC5-16's GPU
 * DDT path (ciphers/rc5/rc532_gpu.cu) -- unlike Simon32/Speck32's GPU sweeps,
 * which instead store each pair once (P = DDT/2) and so omit the "- 1".
 *
 * ChiLow-32's GPU helpers are single-shot per (key, selector) round trips
 * (Chilow32GpuResources is stack-local and destroyed every call via its
 * destructor), so -- like RC5 -- this state only needs to keep the (large)
 * zero_survivors/min_v2/key_count_at_min_v2 accumulator arrays and a scratch
 * histogram buffer resident across the whole --num-keys loop for one
 * selector chunk; the top-k reduction to CSV candidates still runs on the
 * host, unchanged.
 * ============================================================================ */

__global__ void chilow32_ddt_auxiliary_initialize_zero_kernel(uint64_t* zero_survivors,
                                                                uint64_t total_words) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < total_words) {
        zero_survivors[index] = UINT64_MAX;
        index += stride;
    }
}

__global__ void chilow32_ddt_auxiliary_initialize_v2_kernel(uint8_t* min_v2,
                                                              uint8_t* key_count_at_min_v2,
                                                              uint64_t total_elements) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < total_elements) {
        min_v2[index] = UINT8_C(0xfe); /* matches DISCOVERY_V2_UNSEEN in tools/discovery_zc_v2.h */
        key_count_at_min_v2[index] = 0u;
        index += stride;
    }
}

__global__ void chilow32_ddt_auxiliary_update_kernel(uint64_t* zero_survivors,
                                                       uint8_t* min_v2,
                                                       uint8_t* key_count_at_min_v2,
                                                       const double* histogram,
                                                       uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        if (index != 0u) {
            const long long count = static_cast<long long>(histogram[index]);

            if (count != 0LL) {
                if (zero_survivors != nullptr) {
                    atomicAnd(reinterpret_cast<unsigned long long*>(zero_survivors + index / 64u),
                              ~(UINT64_C(1) << (index & 63u)));
                }
                if (min_v2 != nullptr) {
                    const uint8_t valuation = static_cast<uint8_t>(__ffsll(count) - 1);
                    const uint8_t previous_floor = min_v2[index];

                    if (valuation < previous_floor) {
                        min_v2[index] = valuation;
                        key_count_at_min_v2[index] = 1u;
                    } else if (valuation == previous_floor) {
                        key_count_at_min_v2[index] = static_cast<uint8_t>(key_count_at_min_v2[index] + 1u);
                    }
                }
            }
        }
        index += stride;
    }
}

__global__ void chilow32_accumulate_rms_kernel(double* sum_squared, const double* spectrum) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const double normalized = spectrum[value] * kNormalization;
        sum_squared[value] += normalized * normalized;
        value += stride;
    }
}

__global__ void chilow32_linear_auxiliary_update_kernel(const double* spectrum,
                                                        double* sum_squared,
                                                        uint8_t* min_v2,
                                                        uint8_t* key_count_at_min_v2,
                                                        uint64_t local_offset) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const uint64_t accumulator_index = local_offset + value;

        if (sum_squared != nullptr) {
            const double normalized = spectrum[value] * kNormalization;
            sum_squared[accumulator_index] += normalized * normalized;
        }
        if (min_v2 != nullptr && value != 0u) {
            const long long numerator = __double2ll_rn(spectrum[value]);

            if (numerator != 0LL) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(numerator) - 1);
                const uint8_t previous = min_v2[accumulator_index];

                if (valuation < previous) {
                    min_v2[accumulator_index] = valuation;
                    key_count_at_min_v2[accumulator_index] = 1u;
                } else if (valuation == previous) {
                    key_count_at_min_v2[accumulator_index] =
                        static_cast<uint8_t>(key_count_at_min_v2[accumulator_index] + 1u);
                }
            }
        }
        value += stride;
    }
}

__global__ void chilow32_linear_zero_update_kernel(const double* spectrum,
                                                   uint64_t* zero_survivors,
                                                   uint64_t local_word_offset) {
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t word_count = kChilow32DomainSize / 64u;

    while (word_index < word_count) {
        uint64_t survivors = UINT64_MAX;
        const uint64_t first_value = word_index * 64u;

        for (unsigned int bit = 0u; bit < 64u; ++bit) {
            if (__double2ll_rn(spectrum[first_value + bit]) != 0LL) {
                survivors &= ~(UINT64_C(1) << bit);
            }
        }
        zero_survivors[local_word_offset + word_index] &= survivors;
        word_index += stride;
    }
}

__global__ void chilow32_linear_finalize_rms_kernel(double* out_rms,
                                                     const double* sum_squared,
                                                     uint64_t total_elements,
                                                     size_t key_count) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < total_elements) {
        out_rms[value] = sqrt(sum_squared[value] / static_cast<double>(key_count));
        value += stride;
    }
}

__global__ void chilow32_accumulate_stable_kernel(float* mean_abs,
                                                    float* m2_abs,
                                                    const double* spectrum,
                                                    size_t sample_count) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const float absolute_value = static_cast<float>(fabs(spectrum[value]) * kNormalization);
        const float delta = absolute_value - mean_abs[value];
        const float next_mean = mean_abs[value] + delta / static_cast<float>(sample_count);

        mean_abs[value] = next_mean;
        m2_abs[value] += delta * (absolute_value - next_mean);
        value += stride;
    }
}

__global__ void chilow32_accumulate_signs_kernel(uint8_t* sign_states,
                                                   const double* spectrum,
                                                   size_t sample_count) {
    uint64_t byte_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t byte_count = kChilow32DomainSize / 4u;

    while (byte_index < byte_count) {
        uint8_t packed = sample_count == 1u ? 0u : sign_states[byte_index];

        for (unsigned int offset = 0u; offset < 4u; ++offset) {
            const double value = spectrum[byte_index * 4u + offset];
            const uint8_t observed = value > 0.0
                ? CHILOW32_EXACT_CORRELATION_SIGN_POSITIVE
                : value < 0.0 ? CHILOW32_EXACT_CORRELATION_SIGN_NEGATIVE
                              : CHILOW32_EXACT_CORRELATION_SIGN_MIXED;
            const unsigned int shift = offset * 2u;
            const uint8_t previous = static_cast<uint8_t>((packed >> shift) & 0x3u);
            const uint8_t combined = sample_count == 1u || previous == observed
                ? observed
                : CHILOW32_EXACT_CORRELATION_SIGN_MIXED;

            packed = static_cast<uint8_t>((packed & ~(0x3u << shift)) | (combined << shift));
        }
        sign_states[byte_index] = packed;
        byte_index += stride;
    }
}

__global__ void chilow32_finalize_rms_kernel(double* scores,
                                               const double* sum_squared,
                                               size_t key_count) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        scores[value] = sqrt(sum_squared[value] / static_cast<double>(key_count));
        value += stride;
    }
}

__global__ void chilow32_finalize_stable_kernel(double* scores,
                                                  const float* mean_abs,
                                                  const float* m2_abs,
                                                  size_t key_count) {
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (value < kChilow32DomainSize) {
        const double mean = static_cast<double>(mean_abs[value]);
        const double variance = m2_abs[value] > 0.0f
            ? static_cast<double>(m2_abs[value]) / static_cast<double>(key_count - 1u)
            : 0.0;
        scores[value] = fmax(0.0, mean - sqrt(variance));
        value += stride;
    }
}

__device__ __forceinline__ bool chilow32_gpu_candidate_better(double left_score,
                                                                uint32_t left_mask,
                                                                double right_score,
                                                                uint32_t right_mask) {
    return left_score > right_score || (left_score == right_score && left_mask < right_mask);
}

__device__ __forceinline__ void chilow32_gpu_topk_insert(double score,
                                                           double value,
                                                           uint32_t mask,
                                                           double* scores,
                                                           double* values,
                                                           uint32_t* masks,
                                                           unsigned int top_k) {
    if (top_k == 0u || !chilow32_gpu_candidate_better(score, mask, scores[top_k - 1u], masks[top_k - 1u])) {
        return;
    }
    scores[top_k - 1u] = score;
    values[top_k - 1u] = value;
    masks[top_k - 1u] = mask;
    for (int index = static_cast<int>(top_k) - 1; index > 0; --index) {
        if (!chilow32_gpu_candidate_better(scores[index], masks[index],
                                           scores[index - 1], masks[index - 1])) {
            break;
        }
        const double saved_score = scores[index - 1];
        const double saved_value = values[index - 1];
        const uint32_t saved_mask = masks[index - 1];

        scores[index - 1] = scores[index];
        values[index - 1] = values[index];
        masks[index - 1] = masks[index];
        scores[index] = saved_score;
        values[index] = saved_value;
        masks[index] = saved_mask;
    }
}

__device__ __forceinline__ void chilow32_gpu_block_sort(double* scores,
                                                          double* values,
                                                          uint32_t* masks) {
    const unsigned int index = threadIdx.x;

    for (unsigned int size = 2u; size <= kThreadsPerBlock; size <<= 1u) {
        for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const unsigned int partner = index ^ stride;
            if (partner > index) {
                const bool descending = (index & size) == 0u;
                const bool partner_better = chilow32_gpu_candidate_better(
                    scores[partner], masks[partner], scores[index], masks[index]);
                const bool index_better = chilow32_gpu_candidate_better(
                    scores[index], masks[index], scores[partner], masks[partner]);
                if ((descending && partner_better) || (!descending && index_better)) {
                    const double saved_score = scores[index];
                    const double saved_value = values[index];
                    const uint32_t saved_mask = masks[index];

                    scores[index] = scores[partner];
                    values[index] = values[partner];
                    masks[index] = masks[partner];
                    scores[partner] = saved_score;
                    values[partner] = saved_value;
                    masks[partner] = saved_mask;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void chilow32_topk_stage_kernel(const double* values,
                                            size_t top_k,
                                            Chilow32GpuCandidate* stage,
                                            int direct_score) {
    __shared__ double candidate_scores[kThreadsPerBlock];
    __shared__ double candidate_values[kThreadsPerBlock];
    __shared__ uint32_t candidate_masks[kThreadsPerBlock];
    __shared__ unsigned int candidate_count;
    __shared__ double filter_threshold;
    __shared__ uint32_t filter_mask;
    __shared__ double fallback_scores[kTopKMax];
    __shared__ double fallback_values[kTopKMax];
    __shared__ uint32_t fallback_masks[kTopKMax];
    __shared__ int lock_flag;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const double sentinel = direct_score != 0 ? -DBL_MAX : -1.0;
    const uint64_t first_value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    double local_score = sentinel;
    double local_value = 0.0;
    uint32_t local_mask = UINT32_MAX;

    if (count == 0u || count > kTopKMax) return;
    for (uint64_t value_index = first_value; value_index < kChilow32DomainSize;
         value_index += stride) {
        const double value = values[value_index];
        const double score = direct_score != 0 ? value : fabs(value);
        const uint32_t mask = static_cast<uint32_t>(value_index);

        if (value_index != 0u &&
            chilow32_gpu_candidate_better(score, mask, local_score, local_mask)) {
            local_score = score;
            local_value = value;
            local_mask = mask;
        }
    }
    candidate_scores[threadIdx.x] = local_score;
    candidate_values[threadIdx.x] = local_value;
    candidate_masks[threadIdx.x] = local_mask;
    __syncthreads();
    chilow32_gpu_block_sort(candidate_scores, candidate_values, candidate_masks);

    if (threadIdx.x == 0u) {
        filter_threshold = candidate_scores[count - 1u];
        filter_mask = candidate_masks[count - 1u];
        candidate_count = 0u;
    }
    __syncthreads();
    for (uint64_t value_index = first_value; value_index < kChilow32DomainSize;
         value_index += stride) {
        const double value = values[value_index];
        const double score = direct_score != 0 ? value : fabs(value);
        if (value_index != 0u &&
            (chilow32_gpu_candidate_better(score, static_cast<uint32_t>(value_index),
                                            filter_threshold, filter_mask) ||
             (score == filter_threshold && static_cast<uint32_t>(value_index) == filter_mask))) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kThreadsPerBlock) {
                candidate_scores[position] = score;
                candidate_values[position] = value;
                candidate_masks[position] = static_cast<uint32_t>(value_index);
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
        chilow32_gpu_block_sort(candidate_scores, candidate_values, candidate_masks);
    } else {
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
            fallback_scores[index] = sentinel;
            fallback_values[index] = 0.0;
            fallback_masks[index] = UINT32_MAX;
        }
        if (threadIdx.x == 0u) lock_flag = 0;
        __syncthreads();
        for (uint64_t value_index = first_value; value_index < kChilow32DomainSize;
             value_index += stride) {
            const double value = values[value_index];
            const double score = direct_score != 0 ? value : fabs(value);
            if (value_index != 0u &&
                (chilow32_gpu_candidate_better(score, static_cast<uint32_t>(value_index),
                                                filter_threshold, filter_mask) ||
                 (score == filter_threshold && static_cast<uint32_t>(value_index) == filter_mask))) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {
                }
                chilow32_gpu_topk_insert(score,
                                          value,
                                          static_cast<uint32_t>(value_index),
                                          fallback_scores,
                                          fallback_values,
                                          fallback_masks,
                                          count);
                __threadfence_block();
                atomicExch(&lock_flag, 0);
            }
        }
        __syncthreads();
        for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
            candidate_scores[index] = fallback_scores[index];
            candidate_values[index] = fallback_values[index];
            candidate_masks[index] = fallback_masks[index];
        }
    }
    __syncthreads();
    const size_t output_base = static_cast<size_t>(blockIdx.x) * top_k;
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
        stage[output_base + index].mask = candidate_masks[index];
        stage[output_base + index].value = candidate_values[index];
        stage[output_base + index].score = candidate_scores[index];
    }
}

__global__ void chilow32_topk_merge_kernel(const Chilow32GpuCandidate* stage,
                                            size_t top_k,
                                            chilow32_exact_top_entry_t* out_entries) {
    __shared__ double top_scores[kTopKMax];
    __shared__ double top_values[kTopKMax];
    __shared__ uint32_t top_masks[kTopKMax];
    __shared__ int lock_flag;
    __shared__ double filter_threshold;
    __shared__ uint32_t filter_mask;
    const unsigned int count = static_cast<unsigned int>(top_k);
    const size_t candidate_count = static_cast<size_t>(kGridBlocks) * top_k;
    double local_score = -DBL_MAX;
    double local_value = 0.0;
    uint32_t local_mask = UINT32_MAX;

    if (count == 0u || count > kTopKMax) return;
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
        top_scores[index] = -DBL_MAX;
        top_values[index] = 0.0;
        top_masks[index] = UINT32_MAX;
    }
    if (threadIdx.x == 0u) lock_flag = 0;
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const Chilow32GpuCandidate candidate = stage[index];
        if (chilow32_gpu_candidate_better(candidate.score,
                                          candidate.mask,
                                          local_score,
                                          local_mask)) {
            local_score = candidate.score;
            local_value = candidate.value;
            local_mask = candidate.mask;
        }
    }
    while (atomicCAS(&lock_flag, 0, 1) != 0) {
    }
    chilow32_gpu_topk_insert(local_score,
                              local_value,
                              local_mask,
                              top_scores,
                              top_values,
                              top_masks,
                              count);
    __threadfence_block();
    atomicExch(&lock_flag, 0);
    __syncthreads();
    if (threadIdx.x == 0u) {
        filter_threshold = top_scores[count - 1u];
        filter_mask = top_masks[count - 1u];
        lock_flag = 0;
    }
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
        top_scores[index] = -DBL_MAX;
        top_values[index] = 0.0;
        top_masks[index] = UINT32_MAX;
    }
    __syncthreads();
    for (size_t index = threadIdx.x; index < candidate_count; index += blockDim.x) {
        const Chilow32GpuCandidate candidate = stage[index];
        if (chilow32_gpu_candidate_better(candidate.score,
                                          candidate.mask,
                                          filter_threshold,
                                          filter_mask) ||
            (candidate.score == filter_threshold && candidate.mask == filter_mask)) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            chilow32_gpu_topk_insert(candidate.score,
                                      candidate.value,
                                      candidate.mask,
                                      top_scores,
                                      top_values,
                                      top_masks,
                                      count);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();
    for (unsigned int index = threadIdx.x; index < count; index += blockDim.x) {
        out_entries[index].mask = top_masks[index];
        out_entries[index].value = top_values[index];
        out_entries[index].score = top_scores[index];
        out_entries[index].mean_abs = 0.0;
        out_entries[index].stddev_abs = 0.0;
        out_entries[index].sign = CHILOW32_EXACT_CORRELATION_SIGN_MIXED;
    }
}

__global__ void chilow32_decorate_stable_top_entries_kernel(
    chilow32_exact_top_entry_t* entries,
    const float* mean_abs,
    const float* m2_abs,
    size_t top_k,
    size_t key_count) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (entry_index < top_k) {
        chilow32_exact_top_entry_t* entry = entries + entry_index;
        const uint32_t mask = entry->mask;
        const double mean = static_cast<double>(mean_abs[mask]);
        const double variance = m2_abs[mask] > 0.0f
            ? static_cast<double>(m2_abs[mask]) / static_cast<double>(key_count - 1u)
            : 0.0;

        entry->mean_abs = mean;
        entry->stddev_abs = sqrt(variance);
    }
}

__global__ void chilow32_decorate_top_entry_signs_kernel(chilow32_exact_top_entry_t* entries,
                                                           const uint8_t* sign_states,
                                                           size_t top_k) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (entry_index < top_k) {
        const uint32_t mask = entries[entry_index].mask;
        const uint8_t packed = sign_states[static_cast<size_t>(mask) / 4u];
        const uint8_t sign = static_cast<uint8_t>((packed >> ((mask % 4u) * 2u)) & 0x3u);

        entries[entry_index].sign = sign <= CHILOW32_EXACT_CORRELATION_SIGN_MIXED
            ? sign
            : CHILOW32_EXACT_CORRELATION_SIGN_MIXED;
    }
}

__global__ void chilow32_linear_pinned_kernel(const ChilowCudaParams* params,
                                               unsigned int rounds,
                                               uint32_t input_mask,
                                               uint32_t output_mask,
                                               unsigned long long* total_sum) {
    __shared__ long long partial[kThreadsPerBlock];
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    long long local_sum = 0LL;

    while (value < kChilow32DomainSize) {
        const uint32_t ciphertext = static_cast<uint32_t>(value);
        const uint32_t plaintext = chilow32_decrypt_device(params, rounds, ciphertext);
        const unsigned int parity = (__popc(ciphertext & input_mask) ^ __popc(plaintext & output_mask)) & 1u;
        local_sum += parity == 0u ? 1LL : -1LL;
        value += stride;
    }
    partial[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = kThreadsPerBlock / 2u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        atomicAdd(total_sum, static_cast<unsigned long long>(partial[0]));
    }
}

__global__ void chilow32_dl_pinned_kernel(const ChilowCudaParams* params,
                                           unsigned int rounds,
                                           uint32_t input_difference,
                                           uint32_t output_mask,
                                           unsigned long long* total_sum) {
    __shared__ long long partial[kThreadsPerBlock];
    uint64_t value = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    long long local_sum = 0LL;

    while (value < kChilow32DomainSize) {
        const uint32_t left = chilow32_decrypt_device(params, rounds, static_cast<uint32_t>(value));
        const uint32_t right = chilow32_decrypt_device(params,
                                                        rounds,
                                                        static_cast<uint32_t>(value) ^ input_difference);
        local_sum += (__popc((left ^ right) & output_mask) & 1u) == 0u ? 1LL : -1LL;
        value += stride;
    }
    partial[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int offset = kThreadsPerBlock / 2u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        atomicAdd(total_sum, static_cast<unsigned long long>(partial[0]));
    }
}

__global__ void chilow32_cube_xor_kernel(const ChilowCudaParams* params,
                                         unsigned int rounds,
                                         uint32_t cube_base,
                                         uint32_t cube_mask,
                                         uint64_t cube_size,
                                         uint32_t* output_xor) {
    __shared__ uint32_t partial[kThreadsPerBlock];
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_xor = 0u;

    while (index < cube_size) {
        const uint32_t ciphertext = cube_base | chilow32_expand_cube_index(index, cube_mask);
        local_xor ^= chilow32_decrypt_device(params, rounds, ciphertext);
        index += stride;
    }
    partial[threadIdx.x] = local_xor;
    __syncthreads();
    for (unsigned int offset = kThreadsPerBlock / 2u; offset > 0u; offset >>= 1u) {
        if (threadIdx.x < offset) {
            partial[threadIdx.x] ^= partial[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        atomicXor(output_xor, partial[0]);
    }
}

__global__ void chilow32_cube_histogram_kernel(const ChilowCudaParams* params,
                                                unsigned int rounds,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint64_t cube_size,
                                                double* histogram) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    while (index < cube_size) {
        const uint32_t ciphertext = cube_base | chilow32_expand_cube_index(index, cube_mask);
        const uint32_t plaintext = chilow32_decrypt_device(params, rounds, ciphertext);

        atomicAdd(histogram + plaintext, 1.0);
        index += stride;
    }
}

__device__ __forceinline__ uint64_t chilow32_component_one_count(double walsh,
                                                                   uint64_t cube_size) {
    const int64_t signed_walsh = static_cast<int64_t>(walsh);

    return static_cast<uint64_t>((static_cast<int64_t>(cube_size) - signed_walsh) / 2);
}

__global__ void chilow32_cube_update_count_v2_kernel(const double* walsh,
                                                      uint64_t cube_size,
                                                      uint8_t* min_count_v2,
                                                      uint8_t* key_count_at_min_v2) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t output_mask = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (output_mask < kChilow32DomainSize) {
        if (output_mask != 0u) {
            const uint64_t one_count = chilow32_component_one_count(walsh[output_mask], cube_size);

            if (one_count != 0u) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(
                    static_cast<long long>(one_count)) - 1);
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

__global__ void chilow32_cube_update_zero_count_kernel(const double* walsh,
                                                        uint64_t cube_size,
                                                        uint64_t* zero_count_survivors,
                                                        uint64_t zero_word_count) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (word_index < zero_word_count) {
        const uint64_t first_mask = word_index * 64u;
        const uint64_t end_mask = first_mask + 64u < kChilow32DomainSize
            ? first_mask + 64u
            : kChilow32DomainSize;
        uint64_t survivors = zero_count_survivors[word_index];

        for (uint64_t output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            if (output_mask != 0u &&
                chilow32_component_one_count(walsh[output_mask], cube_size) != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        zero_count_survivors[word_index] = survivors;
        word_index += stride;
    }
}

__global__ void chilow32_cube_output_xor_from_walsh_kernel(const double* walsh,
                                                            uint64_t cube_size,
                                                            uint32_t* out_output_xor) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t output_xor = 0u;

        for (unsigned int bit_index = 0u; bit_index < CHILOW32_EXACT_BLOCK_BITS; ++bit_index) {
            const uint64_t one_count = chilow32_component_one_count(
                walsh[UINT32_C(1) << bit_index], cube_size);

            if ((one_count & UINT64_C(1)) != 0u) {
                output_xor |= UINT32_C(1) << bit_index;
            }
        }
        *out_output_xor = output_xor;
    }
}

static fwht_status_t chilow32_gpu_build_optional_codebook(Chilow32GpuResources* resources,
                                                           const chilow32_exact_key_t* schedule,
                                                           int inverse,
                                                           int use_codebook) {
    if (use_codebook == 0) {
        return FWHT_SUCCESS;
    }
    if (resources->codebook == nullptr) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources->codebook),
                                      kChilow32DomainSize * sizeof(*resources->codebook)));
    }
    chilow32_build_codebook_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources->stream>>>(
        resources->params, schedule->rounds, inverse, resources->codebook);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_upload_forward_params(Chilow32GpuResources* resources,
                                                         const chilow32_exact_key_t* schedule) {
    ChilowCudaParams host_params{};

    if (!chilow32_gpu_valid_schedule(schedule)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    chilow32_gpu_set_forward_params(&host_params, schedule);
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources->params,
                                        &host_params,
                                        sizeof(host_params),
                                        cudaMemcpyHostToDevice,
                                        resources->stream));
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_reduce_topk(Chilow32GpuResources* resources,
                                              const double* values,
                                              size_t top_k,
                                              int direct_score) {
    chilow32_topk_stage_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources->stream>>>(
        values, top_k, resources->top_stage, direct_score);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    chilow32_topk_merge_kernel<<<1u, kThreadsPerBlock, 0, resources->stream>>>(
        resources->top_stage, top_k, resources->top_entries);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_window_topk(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    chilow32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    chilow32_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    Chilow32GpuResources resources;
    const bool use_rms = discovery_mode == CHILOW32_EXACT_DISCOVERY_RMS && key_count > 1u;
    const bool use_stable = discovery_mode == CHILOW32_EXACT_DISCOVERY_STABLE;
    fwht_status_t status;

    if (schedules == nullptr || out_top_entries == nullptr) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || top_k == 0u || top_k > kTopKMax ||
        (use_codebook != 0 && use_codebook != 1) ||
        (discovery_mode != CHILOW32_EXACT_DISCOVERY_RMS && !use_stable) ||
        (use_stable && key_count < 2u) || !chilow32_gpu_valid_schedule(schedules)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 1u; key_index < key_count; ++key_index) {
        if (!chilow32_gpu_valid_schedule(schedules + key_index) ||
            schedules[key_index].rounds != schedules[0].rounds) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }
    status = chilow32_gpu_prepare_params(&resources, schedules, nullptr, gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.spectrum),
                                  kChilow32DomainSize * sizeof(*resources.spectrum)));
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.sign_states),
                                  (kChilow32DomainSize / 4u) * sizeof(*resources.sign_states)));
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.top_stage),
                                  static_cast<size_t>(kGridBlocks) * top_k *
                                      sizeof(*resources.top_stage)));
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.top_entries),
                                  top_k * sizeof(*resources.top_entries)));
    if (use_rms) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.rms_accum),
                                      kChilow32DomainSize * sizeof(*resources.rms_accum)));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.rms_accum,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.rms_accum),
                                            resources.stream));
    }
    if (use_stable) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.stable_mean_abs),
                                      kChilow32DomainSize * sizeof(*resources.stable_mean_abs)));
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.stable_m2_abs),
                                      kChilow32DomainSize * sizeof(*resources.stable_m2_abs)));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.stable_mean_abs,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.stable_mean_abs),
                                            resources.stream));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.stable_m2_abs,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.stable_m2_abs),
                                            resources.stream));
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        status = chilow32_gpu_upload_forward_params(&resources, schedules + key_index);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        status = chilow32_gpu_build_optional_codebook(&resources,
                                                       schedules + key_index,
                                                       0,
                                                       use_codebook);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.spectrum,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.spectrum),
                                            resources.stream));
        chilow32_dl_histogram_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params,
            schedules[key_index].rounds,
            input_difference,
            0,
            resources.codebook,
            resources.spectrum);
        CHILOW32_GPU_CHECK(cudaGetLastError());
        status = fwht_batch_f64_cuda_device_async(resources.spectrum,
                                                   static_cast<size_t>(kChilow32DomainSize),
                                                   1u,
                                                   resources.stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        chilow32_accumulate_signs_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.sign_states, resources.spectrum, key_index + 1u);
        if (use_rms) {
            chilow32_accumulate_rms_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
                resources.rms_accum, resources.spectrum);
        } else if (use_stable) {
            chilow32_accumulate_stable_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
                resources.stable_mean_abs,
                resources.stable_m2_abs,
                resources.spectrum,
                key_index + 1u);
        } else {
            chilow32_normalize_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
                resources.spectrum);
        }
        CHILOW32_GPU_CHECK(cudaGetLastError());
    }
    if (use_rms) {
        chilow32_finalize_rms_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.spectrum, resources.rms_accum, key_count);
        CHILOW32_GPU_CHECK(cudaGetLastError());
    } else if (use_stable) {
        chilow32_finalize_stable_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.spectrum, resources.stable_mean_abs, resources.stable_m2_abs, key_count);
        CHILOW32_GPU_CHECK(cudaGetLastError());
    }
    status = chilow32_gpu_reduce_topk(&resources,
                                      resources.spectrum,
                                      top_k,
                                      use_rms || use_stable ? 1 : 0);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (use_stable) {
        chilow32_decorate_stable_top_entries_kernel<<<1u, kThreadsPerBlock, 0, resources.stream>>>(
            resources.top_entries,
            resources.stable_mean_abs,
            resources.stable_m2_abs,
            top_k,
            key_count);
        CHILOW32_GPU_CHECK(cudaGetLastError());
    }
    chilow32_decorate_top_entry_signs_kernel<<<1u, kThreadsPerBlock, 0, resources.stream>>>(
        resources.top_entries, resources.sign_states, top_k);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_top_entries,
                                        resources.top_entries,
                                        top_k * sizeof(*out_top_entries),
                                        cudaMemcpyDeviceToHost,
                                        resources.stream));
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_spectrum(const chilow32_exact_context_t* inverse_context,
                                           const chilow32_exact_key_t* schedule,
                                           uint32_t fixed_value,
                                           int inverse,
                                           int differential,
                                           int use_codebook,
                                           double* spectrum,
                                           size_t spectrum_length,
                                           int gpu_device) {
    Chilow32GpuResources resources;
    fwht_status_t status;

    if (spectrum == nullptr) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (spectrum_length != static_cast<size_t>(kChilow32DomainSize)) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    status = chilow32_gpu_prepare_params(&resources,
                                         schedule,
                                         inverse != 0 ? inverse_context : nullptr,
                                         gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = chilow32_gpu_build_optional_codebook(&resources, schedule, inverse, use_codebook);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.spectrum),
                                  kChilow32DomainSize * sizeof(*resources.spectrum)));
    if (differential != 0) {
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.spectrum,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.spectrum),
                                            resources.stream));
        chilow32_dl_histogram_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params, schedule->rounds, fixed_value, inverse, resources.codebook, resources.spectrum);
    } else {
        chilow32_linear_truth_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params, schedule->rounds, fixed_value, inverse, resources.codebook, resources.spectrum);
    }
    CHILOW32_GPU_CHECK(cudaGetLastError());
    status = fwht_batch_f64_cuda_device_async(resources.spectrum,
                                               spectrum_length,
                                               1u,
                                               resources.stream);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    chilow32_normalize_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(resources.spectrum);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(spectrum,
                                        resources.spectrum,
                                        spectrum_length * sizeof(*spectrum),
                                        cudaMemcpyDeviceToHost,
                                        resources.stream));
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_pinned_value(const chilow32_exact_key_t* schedule,
                                                uint32_t first_value,
                                                uint32_t second_value,
                                                int differential,
                                                double* out_value,
                                                int gpu_device) {
    Chilow32GpuResources resources;
    unsigned long long host_sum = 0ULL;
    fwht_status_t status;

    if (out_value == nullptr) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_gpu_prepare_params(&resources, schedule, nullptr, gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.scalar_sum),
                                  sizeof(*resources.scalar_sum)));
    CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.scalar_sum, 0, sizeof(*resources.scalar_sum), resources.stream));
    if (differential != 0) {
        chilow32_dl_pinned_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params, schedule->rounds, first_value, second_value, resources.scalar_sum);
    } else {
        chilow32_linear_pinned_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params, schedule->rounds, first_value, second_value, resources.scalar_sum);
    }
    CHILOW32_GPU_CHECK(cudaGetLastError());
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(&host_sum,
                                        resources.scalar_sum,
                                        sizeof(host_sum),
                                        cudaMemcpyDeviceToHost,
                                        resources.stream));
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    *out_value = static_cast<double>(static_cast<long long>(host_sum)) * kNormalization;
    return FWHT_SUCCESS;
}

static fwht_status_t chilow32_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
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
    int gpu_device,
    chilow32_exact_progress_callback_t progress_callback,
    void* progress_user_data) {
    Chilow32GpuResources resources;
    const size_t expected_zero_words =
        (static_cast<size_t>(kChilow32DomainSize) + 63u) / 64u;
    const uint64_t cube_size = UINT64_C(1) << chilow32_exact_hamming_weight(cube_mask);
    const uint64_t initial_zero_survivor = ~UINT64_C(1);
    fwht_status_t status;

    if (schedules == nullptr || key_count == 0u || out_output_xors == nullptr ||
        (cube_base & cube_mask) != 0u ||
        (track_count_v2 != 0 &&
         (out_min_count_v2 == nullptr || out_key_count_at_min_v2 == nullptr)) ||
        (track_zero_counts != 0 &&
         (out_zero_count_survivors == nullptr || zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        if (!chilow32_gpu_valid_schedule(schedules + key_index)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = chilow32_gpu_prepare_params(&resources, schedules, nullptr, gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.spectrum),
                                  kChilow32DomainSize * sizeof(*resources.spectrum)));
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.output_xors),
                                  key_count * sizeof(*resources.output_xors)));
    if (track_count_v2 != 0) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.min_count_v2),
                                      kChilow32DomainSize * sizeof(*resources.min_count_v2)));
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.key_count_at_min_v2),
                                      kChilow32DomainSize * sizeof(*resources.key_count_at_min_v2)));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.min_count_v2,
                                            UINT8_C(0xfe),
                                            kChilow32DomainSize * sizeof(*resources.min_count_v2),
                                            resources.stream));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.key_count_at_min_v2,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.key_count_at_min_v2),
                                            resources.stream));
    }
    if (track_zero_counts != 0) {
        CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.zero_count_survivors),
                                      expected_zero_words * sizeof(*resources.zero_count_survivors)));
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.zero_count_survivors,
                                            0xff,
                                            expected_zero_words * sizeof(*resources.zero_count_survivors),
                                            resources.stream));
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources.zero_count_survivors,
                                            &initial_zero_survivor,
                                            sizeof(initial_zero_survivor),
                                            cudaMemcpyHostToDevice,
                                            resources.stream));
    }

    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        ChilowCudaParams host_params{};

        chilow32_gpu_set_forward_params(&host_params, schedules + key_index);
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(resources.params,
                                            &host_params,
                                            sizeof(host_params),
                                            cudaMemcpyHostToDevice,
                                            resources.stream));
        if (progress_callback != nullptr) {
            progress_callback(key_index, key_count, progress_user_data);
        }
        CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.spectrum,
                                            0,
                                            kChilow32DomainSize * sizeof(*resources.spectrum),
                                            resources.stream));
        chilow32_cube_histogram_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
            resources.params,
            schedules[key_index].rounds,
            cube_base,
            cube_mask,
            cube_size,
            resources.spectrum);
        CHILOW32_GPU_CHECK(cudaGetLastError());
        status = fwht_batch_f64_cuda_device_async(resources.spectrum,
                                                   static_cast<size_t>(kChilow32DomainSize),
                                                   1u,
                                                   resources.stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        if (track_count_v2 != 0) {
            chilow32_cube_update_count_v2_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
                resources.spectrum,
                cube_size,
                resources.min_count_v2,
                resources.key_count_at_min_v2);
        }
        if (track_zero_counts != 0) {
            chilow32_cube_update_zero_count_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
                resources.spectrum,
                cube_size,
                resources.zero_count_survivors,
                expected_zero_words);
        }
        chilow32_cube_output_xor_from_walsh_kernel<<<1u, 1u, 0, resources.stream>>>(
            resources.spectrum,
            cube_size,
            resources.output_xors + key_index);
        CHILOW32_GPU_CHECK(cudaGetLastError());
        CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    }

    CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_output_xors,
                                        resources.output_xors,
                                        key_count * sizeof(*out_output_xors),
                                        cudaMemcpyDeviceToHost,
                                        resources.stream));
    if (track_count_v2 != 0) {
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_min_count_v2,
                                            resources.min_count_v2,
                                            kChilow32DomainSize * sizeof(*resources.min_count_v2),
                                            cudaMemcpyDeviceToHost,
                                            resources.stream));
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_key_count_at_min_v2,
                                            resources.key_count_at_min_v2,
                                            kChilow32DomainSize * sizeof(*resources.key_count_at_min_v2),
                                            cudaMemcpyDeviceToHost,
                                            resources.stream));
    }
    if (track_zero_counts != 0) {
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_zero_count_survivors,
                                            resources.zero_count_survivors,
                                            expected_zero_words * sizeof(*resources.zero_count_survivors),
                                            cudaMemcpyDeviceToHost,
                                            resources.stream));
    }
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    return FWHT_SUCCESS;
}

} /* namespace */

struct chilow32_gpu_ddt_state {
    double* d_histogram;
    uint64_t* d_zero_survivors;
    uint8_t* d_min_v2;
    uint8_t* d_key_count_at_min_v2;
    size_t selector_count;
    size_t zero_word_count;
    bool track_zero;
    bool track_v2;
};

struct chilow32_gpu_linear_state {
    Chilow32GpuResources resources;
    double* d_sum_squared = nullptr;
    uint64_t* d_zero_survivors = nullptr;
    uint8_t* d_min_v2 = nullptr;
    uint8_t* d_key_count_at_min_v2 = nullptr;
    const chilow32_exact_context_t* inverse_context = nullptr;
    size_t selector_count = 0u;
    size_t zero_word_count = 0u;
    int gpu_device = 0;
    bool fixed_input_side = false;
    bool use_codebook = false;
    bool track_rms = false;
    bool track_zero = false;
    bool track_v2 = false;
};

extern "C" {

fwht_status_t chilow32_exact_gpu_cube_output_xor(const chilow32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device) {
    Chilow32GpuResources resources;
    uint32_t host_xor = 0u;
    const uint64_t cube_size = UINT64_C(1) << chilow32_exact_hamming_weight(cube_mask);
    fwht_status_t status;

    if (out_output_xor == nullptr) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if ((cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = chilow32_gpu_prepare_params(&resources, schedule, nullptr, gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources.scalar_xor),
                                  sizeof(*resources.scalar_xor)));
    CHILOW32_GPU_CHECK(cudaMemsetAsync(resources.scalar_xor, 0, sizeof(*resources.scalar_xor), resources.stream));
    chilow32_cube_xor_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
        resources.params, schedule->rounds, cube_base, cube_mask, cube_size, resources.scalar_xor);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    CHILOW32_GPU_CHECK(cudaMemcpyAsync(&host_xor,
                                        resources.scalar_xor,
                                        sizeof(host_xor),
                                        cudaMemcpyDeviceToHost,
                                        resources.stream));
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    *out_output_xor = host_xor;
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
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
    return chilow32_exact_gpu_cube_divisibility_with_progress(
        schedules,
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
        gpu_device,
        nullptr,
        nullptr);
}

fwht_status_t chilow32_exact_gpu_cube_divisibility_with_progress(
    const chilow32_exact_key_t* schedules,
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
    int gpu_device,
    chilow32_exact_progress_callback_t progress_callback,
    void* progress_user_data) {
    return chilow32_gpu_cube_divisibility(schedules,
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
                                          gpu_device,
                                          progress_callback,
                                          progress_user_data);
}

void chilow32_exact_gpu_linear_state_destroy(chilow32_gpu_linear_state_t* state) {
    if (state == nullptr) {
        return;
    }
    if (state->d_sum_squared != nullptr) (void)cudaFree(state->d_sum_squared);
    if (state->d_zero_survivors != nullptr) (void)cudaFree(state->d_zero_survivors);
    if (state->d_min_v2 != nullptr) (void)cudaFree(state->d_min_v2);
    if (state->d_key_count_at_min_v2 != nullptr) (void)cudaFree(state->d_key_count_at_min_v2);
    delete state;
}

chilow32_gpu_linear_state_t* chilow32_exact_gpu_linear_state_create(
    size_t selector_count,
    int fixed_input_side,
    int use_codebook,
    int track_rms,
    int track_zero,
    int track_v2,
    const chilow32_exact_context_t* inverse_context,
    int gpu_device) {
    chilow32_gpu_linear_state_t* state;
    cudaError_t error;
    const size_t domain_size = static_cast<size_t>(kChilow32DomainSize);
    const size_t zero_word_count = domain_size / 64u;

    if (selector_count == 0u || (fixed_input_side != 0 && inverse_context == nullptr) ||
        (track_rms == 0 && track_zero == 0 && track_v2 == 0)) {
        return nullptr;
    }
    if (fwht_cuda_select_device(gpu_device) != FWHT_SUCCESS) {
        return nullptr;
    }
    state = new (std::nothrow) chilow32_gpu_linear_state_t();
    if (state == nullptr) {
        return nullptr;
    }
    state->selector_count = selector_count;
    state->zero_word_count = zero_word_count;
    state->gpu_device = gpu_device;
    state->fixed_input_side = fixed_input_side != 0;
    state->use_codebook = use_codebook != 0;
    state->track_rms = track_rms != 0;
    state->track_zero = track_zero != 0;
    state->track_v2 = track_v2 != 0;
    state->inverse_context = inverse_context;

    if (state->track_rms) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_sum_squared),
                           selector_count * domain_size * sizeof(*state->d_sum_squared));
        if (error == cudaSuccess) {
            error = cudaMemset(state->d_sum_squared, 0,
                               selector_count * domain_size * sizeof(*state->d_sum_squared));
        }
        if (error != cudaSuccess) {
            chilow32_exact_gpu_linear_state_destroy(state);
            return nullptr;
        }
    }
    if (state->track_zero) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_zero_survivors),
                           selector_count * zero_word_count * sizeof(*state->d_zero_survivors));
        if (error == cudaSuccess) {
            error = cudaMemset(state->d_zero_survivors, 0xff,
                               selector_count * zero_word_count * sizeof(*state->d_zero_survivors));
        }
        if (error != cudaSuccess) {
            chilow32_exact_gpu_linear_state_destroy(state);
            return nullptr;
        }
    }
    if (state->track_v2) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_min_v2),
                           selector_count * domain_size * sizeof(*state->d_min_v2));
        if (error == cudaSuccess) {
            error = cudaMalloc(reinterpret_cast<void**>(&state->d_key_count_at_min_v2),
                               selector_count * domain_size *
                                   sizeof(*state->d_key_count_at_min_v2));
        }
        if (error == cudaSuccess) {
            error = cudaMemset(state->d_min_v2, UINT8_C(0xfe),
                               selector_count * domain_size * sizeof(*state->d_min_v2));
        }
        if (error == cudaSuccess) {
            error = cudaMemset(state->d_key_count_at_min_v2, 0,
                               selector_count * domain_size *
                                   sizeof(*state->d_key_count_at_min_v2));
        }
        if (error != cudaSuccess) {
            chilow32_exact_gpu_linear_state_destroy(state);
            return nullptr;
        }
    }
    return state;
}

fwht_status_t chilow32_exact_gpu_linear_state_update(chilow32_gpu_linear_state_t* state,
                                                      const chilow32_exact_key_t* schedule,
                                                      uint32_t selector,
                                                      size_t local_index,
                                                      int gpu_device) {
    fwht_status_t status;
    const uint64_t local_offset = static_cast<uint64_t>(local_index) * kChilow32DomainSize;

    if (state == nullptr || schedule == nullptr || local_index >= state->selector_count ||
        gpu_device != state->gpu_device || !chilow32_gpu_valid_schedule(schedule)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (state->resources.stream == nullptr) {
        status = chilow32_gpu_prepare_params(&state->resources,
                                             schedule,
                                             state->fixed_input_side ? state->inverse_context : nullptr,
                                             gpu_device);
    } else if (state->fixed_input_side) {
        ChilowCudaParams host_params{};

        chilow32_gpu_set_forward_params(&host_params, schedule);
        memcpy(host_params.inverse_linear32,
               state->inverse_context->inverse_linear_matrix,
               sizeof(host_params.inverse_linear32));
        host_params.inverse_tables.chi_inverse_15 = state->resources.inverse_15;
        host_params.inverse_tables.chi_inverse_17 = state->resources.inverse_17;
        const cudaError_t error = cudaMemcpyAsync(state->resources.params,
                              &host_params,
                              sizeof(host_params),
                              cudaMemcpyHostToDevice,
                              state->resources.stream);

        status = error == cudaSuccess ? FWHT_SUCCESS
                          : chilow32_gpu_error(error, __FILE__, __LINE__);
    } else {
        status = chilow32_gpu_upload_forward_params(&state->resources, schedule);
    }
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = chilow32_gpu_build_optional_codebook(&state->resources,
                                                   schedule,
                                                   state->fixed_input_side ? 1 : 0,
                                                   state->use_codebook ? 1 : 0);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (state->resources.spectrum == nullptr) {
        const cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&state->resources.spectrum),
                                             kChilow32DomainSize *
                                                 sizeof(*state->resources.spectrum));
        if (error != cudaSuccess) {
            return chilow32_gpu_error(error, __FILE__, __LINE__);
        }
    }
    chilow32_linear_truth_kernel<<<kGridBlocks, kThreadsPerBlock, 0, state->resources.stream>>>(
        state->resources.params, schedule->rounds, selector, state->fixed_input_side ? 1 : 0,
        state->resources.codebook, state->resources.spectrum);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    status = fwht_batch_f64_cuda_device_async(state->resources.spectrum,
                                               static_cast<size_t>(kChilow32DomainSize),
                                               1u,
                                               state->resources.stream);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    chilow32_linear_auxiliary_update_kernel<<<kGridBlocks, kThreadsPerBlock, 0, state->resources.stream>>>(
        state->resources.spectrum, state->d_sum_squared, state->d_min_v2,
        state->d_key_count_at_min_v2, local_offset);
    CHILOW32_GPU_CHECK(cudaGetLastError());
    if (state->track_zero) {
        chilow32_linear_zero_update_kernel<<<kGridBlocks, kThreadsPerBlock, 0, state->resources.stream>>>(
            state->resources.spectrum, state->d_zero_survivors,
            static_cast<uint64_t>(local_index) * state->zero_word_count);
        CHILOW32_GPU_CHECK(cudaGetLastError());
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_gpu_linear_state_finalize(
    chilow32_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    cudaError_t error;
    const size_t domain_size = static_cast<size_t>(kChilow32DomainSize);

    if (state == nullptr || key_count == 0u ||
        (state->track_rms && out_rms_spectra == nullptr) ||
        (state->track_zero && out_zero_survivors == nullptr) ||
        (state->track_v2 && (out_min_v2 == nullptr || out_key_count_at_min_v2 == nullptr))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (state->track_rms) {
        const uint64_t total_elements = static_cast<uint64_t>(state->selector_count) *
            kChilow32DomainSize;

        chilow32_linear_finalize_rms_kernel<<<kGridBlocks, kThreadsPerBlock, 0, state->resources.stream>>>(
            state->d_sum_squared, state->d_sum_squared, total_elements, key_count);
        error = cudaGetLastError();
        if (error != cudaSuccess) return chilow32_gpu_error(error, __FILE__, __LINE__);
        error = cudaMemcpyAsync(out_rms_spectra, state->d_sum_squared,
                                state->selector_count * domain_size * sizeof(*out_rms_spectra),
                                cudaMemcpyDeviceToHost, state->resources.stream);
        if (error != cudaSuccess) return chilow32_gpu_error(error, __FILE__, __LINE__);
    }
    if (state->track_zero) {
        error = cudaMemcpyAsync(out_zero_survivors, state->d_zero_survivors,
                                state->selector_count * state->zero_word_count *
                                    sizeof(*out_zero_survivors),
                                cudaMemcpyDeviceToHost, state->resources.stream);
        if (error != cudaSuccess) return chilow32_gpu_error(error, __FILE__, __LINE__);
    }
    if (state->track_v2) {
        error = cudaMemcpyAsync(out_min_v2, state->d_min_v2,
                                state->selector_count * domain_size * sizeof(*out_min_v2),
                                cudaMemcpyDeviceToHost, state->resources.stream);
        if (error != cudaSuccess) return chilow32_gpu_error(error, __FILE__, __LINE__);
        error = cudaMemcpyAsync(out_key_count_at_min_v2, state->d_key_count_at_min_v2,
                                state->selector_count * domain_size *
                                    sizeof(*out_key_count_at_min_v2),
                                cudaMemcpyDeviceToHost, state->resources.stream);
        if (error != cudaSuccess) return chilow32_gpu_error(error, __FILE__, __LINE__);
    }
    error = cudaStreamSynchronize(state->resources.stream);
    return error == cudaSuccess ? FWHT_SUCCESS : chilow32_gpu_error(error, __FILE__, __LINE__);
}

fwht_status_t chilow32_exact_gpu_linear_input_spectrum_from_output_mask(
    const chilow32_exact_key_t* schedule,
    uint32_t output_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    return chilow32_gpu_spectrum(nullptr,
                                 schedule,
                                 output_mask,
                                 0,
                                 0,
                                 use_codebook,
                                 spectrum,
                                 spectrum_length,
                                 gpu_device);
}

fwht_status_t chilow32_exact_gpu_linear_output_spectrum_from_input_mask(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    return chilow32_gpu_spectrum(inverse_context,
                                 schedule,
                                 input_mask,
                                 1,
                                 0,
                                 use_codebook,
                                 spectrum,
                                 spectrum_length,
                                 gpu_device);
}

fwht_status_t chilow32_exact_gpu_linear_pinned_correlation(const chilow32_exact_key_t* schedule,
                                                            uint32_t input_mask,
                                                            uint32_t output_mask,
                                                            double* out_correlation,
                                                            int gpu_device) {
    return chilow32_gpu_pinned_value(schedule,
                                     input_mask,
                                     output_mask,
                                     0,
                                     out_correlation,
                                     gpu_device);
}

fwht_status_t chilow32_exact_gpu_dl_output_spectrum_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    return chilow32_gpu_spectrum(nullptr,
                                 schedule,
                                 input_difference,
                                 0,
                                 1,
                                 use_codebook,
                                 spectrum,
                                 spectrum_length,
                                 gpu_device);
}

chilow32_gpu_ddt_state_t* chilow32_exact_gpu_ddt_state_create(size_t selector_count,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device) {
    chilow32_gpu_ddt_state_t* state;
    fwht_status_t status;
    cudaError_t error;
    const size_t zero_word_count = (static_cast<size_t>(kChilow32DomainSize) + 63u) / 64u;

    if (selector_count == 0u || (track_zero == 0 && track_v2 == 0)) {
        return nullptr;
    }
    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return nullptr;
    }
    state = static_cast<chilow32_gpu_ddt_state_t*>(calloc(1u, sizeof(*state)));
    if (state == nullptr) {
        return nullptr;
    }
    state->selector_count = selector_count;
    state->zero_word_count = zero_word_count;
    state->track_zero = track_zero != 0;
    state->track_v2 = track_v2 != 0;

    error = cudaMalloc(reinterpret_cast<void**>(&state->d_histogram),
                        static_cast<size_t>(kChilow32DomainSize) * sizeof(double));
    if (error != cudaSuccess) {
        chilow32_exact_gpu_ddt_state_destroy(state);
        return nullptr;
    }

    if (state->track_zero) {
        const size_t total_words = selector_count * zero_word_count;

        error = cudaMalloc(reinterpret_cast<void**>(&state->d_zero_survivors),
                           total_words * sizeof(uint64_t));
        if (error != cudaSuccess) {
            chilow32_exact_gpu_ddt_state_destroy(state);
            return nullptr;
        }
        chilow32_ddt_auxiliary_initialize_zero_kernel<<<kGridBlocks, kThreadsPerBlock>>>(
            state->d_zero_survivors, static_cast<uint64_t>(total_words));
        if (cudaGetLastError() != cudaSuccess) {
            chilow32_exact_gpu_ddt_state_destroy(state);
            return nullptr;
        }
    }
    if (state->track_v2) {
        const size_t total_elements = selector_count * static_cast<size_t>(kChilow32DomainSize);

        error = cudaMalloc(reinterpret_cast<void**>(&state->d_min_v2), total_elements * sizeof(uint8_t));
        if (error == cudaSuccess) {
            error = cudaMalloc(reinterpret_cast<void**>(&state->d_key_count_at_min_v2),
                               total_elements * sizeof(uint8_t));
        }
        if (error != cudaSuccess) {
            chilow32_exact_gpu_ddt_state_destroy(state);
            return nullptr;
        }
        chilow32_ddt_auxiliary_initialize_v2_kernel<<<kGridBlocks, kThreadsPerBlock>>>(
            state->d_min_v2, state->d_key_count_at_min_v2, static_cast<uint64_t>(total_elements));
        if (cudaGetLastError() != cudaSuccess) {
            chilow32_exact_gpu_ddt_state_destroy(state);
            return nullptr;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        chilow32_exact_gpu_ddt_state_destroy(state);
        return nullptr;
    }
    return state;
}

void chilow32_exact_gpu_ddt_state_destroy(chilow32_gpu_ddt_state_t* state) {
    if (state == nullptr) {
        return;
    }
    if (state->d_zero_survivors != nullptr) (void)cudaFree(state->d_zero_survivors);
    if (state->d_min_v2 != nullptr) (void)cudaFree(state->d_min_v2);
    if (state->d_key_count_at_min_v2 != nullptr) (void)cudaFree(state->d_key_count_at_min_v2);
    if (state->d_histogram != nullptr) (void)cudaFree(state->d_histogram);
    free(state);
}

fwht_status_t chilow32_exact_gpu_ddt_state_update(chilow32_gpu_ddt_state_t* state,
                                                   const chilow32_exact_key_t* schedule,
                                                   uint32_t input_difference,
                                                   size_t local_index,
                                                   int need_spectrum,
                                                   double* out_spectrum,
                                                   size_t spectrum_length,
                                                   int gpu_device) {
    Chilow32GpuResources resources;
    fwht_status_t status;
    const uint64_t n = static_cast<uint64_t>(kChilow32DomainSize);

    if (state == nullptr || local_index >= state->selector_count ||
        !chilow32_gpu_valid_schedule(schedule) ||
        (need_spectrum != 0 &&
         (out_spectrum == nullptr || spectrum_length != static_cast<size_t>(kChilow32DomainSize)))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = chilow32_gpu_prepare_params(&resources, schedule, nullptr, gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    /* Builds the same raw pre-FWHT histogram chilow32_gpu_spectrum(...,
     * differential=1) would, directly into state->d_histogram (the
     * persistent scratch buffer) instead of a freshly allocated one, so the
     * DDT accumulator kernel below can read the exact pre-FWHT counts. No
     * codebook here (the ddt path always live-encrypts): the CLI layer
     * rejects --codebook together with the ddt CSV outputs on the gpu
     * backend. When need_spectrum is set (some other output --
     * ranking/zc/v2/rms/stable -- also wants this key's spectrum), the
     * histogram is transformed and copied back in place after the DDT
     * update, avoiding a second, redundant encryption pass. */
    CHILOW32_GPU_CHECK(cudaMemsetAsync(state->d_histogram, 0, n * sizeof(double), resources.stream));
    chilow32_dl_histogram_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
        resources.params, schedule->rounds, input_difference, 0, nullptr, state->d_histogram);
    CHILOW32_GPU_CHECK(cudaGetLastError());

    chilow32_ddt_auxiliary_update_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(
        state->track_zero ? state->d_zero_survivors + local_index * state->zero_word_count : nullptr,
        state->track_v2 ? state->d_min_v2 + local_index * n : nullptr,
        state->track_v2 ? state->d_key_count_at_min_v2 + local_index * n : nullptr,
        state->d_histogram,
        n);
    CHILOW32_GPU_CHECK(cudaGetLastError());

    if (need_spectrum) {
        status = fwht_batch_f64_cuda_device_async(state->d_histogram, spectrum_length, 1u, resources.stream);
        if (status != FWHT_SUCCESS) {
            return status;
        }
        chilow32_normalize_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources.stream>>>(state->d_histogram);
        CHILOW32_GPU_CHECK(cudaGetLastError());
        CHILOW32_GPU_CHECK(cudaMemcpyAsync(out_spectrum,
                                            state->d_histogram,
                                            spectrum_length * sizeof(*out_spectrum),
                                            cudaMemcpyDeviceToHost,
                                            resources.stream));
    }
    CHILOW32_GPU_CHECK(cudaStreamSynchronize(resources.stream));
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_gpu_ddt_state_finalize(chilow32_gpu_ddt_state_t* state,
                                                    uint64_t* out_zero_survivors,
                                                    uint8_t* out_min_v2,
                                                    uint8_t* out_key_count_at_min_v2) {
    if (state == nullptr) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (state->track_zero && out_zero_survivors != nullptr) {
        CHILOW32_GPU_CHECK(cudaMemcpy(out_zero_survivors,
                                       state->d_zero_survivors,
                                       state->selector_count * state->zero_word_count * sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost));
    }
    if (state->track_v2 && out_min_v2 != nullptr && out_key_count_at_min_v2 != nullptr) {
        const size_t total_elements = state->selector_count * static_cast<size_t>(kChilow32DomainSize);

        CHILOW32_GPU_CHECK(cudaMemcpy(out_min_v2,
                                       state->d_min_v2,
                                       total_elements * sizeof(uint8_t),
                                       cudaMemcpyDeviceToHost));
        CHILOW32_GPU_CHECK(cudaMemcpy(out_key_count_at_min_v2,
                                       state->d_key_count_at_min_v2,
                                       total_elements * sizeof(uint8_t),
                                       cudaMemcpyDeviceToHost));
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_gpu_dl_window_topk(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    chilow32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    chilow32_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    return chilow32_gpu_window_topk(schedules,
                                    key_count,
                                    input_difference,
                                    use_codebook,
                                    discovery_mode,
                                    top_k,
                                    out_top_entries,
                                    gpu_device);
}

fwht_status_t chilow32_exact_gpu_dl_input_spectrum_from_output_difference(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    return chilow32_gpu_spectrum(inverse_context,
                                 schedule,
                                 output_difference,
                                 1,
                                 1,
                                 use_codebook,
                                 spectrum,
                                 spectrum_length,
                                 gpu_device);
}

fwht_status_t chilow32_exact_gpu_dl_pinned_coefficient(const chilow32_exact_key_t* schedule,
                                                        uint32_t input_difference,
                                                        uint32_t output_mask,
                                                        double* out_coefficient,
                                                        int gpu_device) {
    return chilow32_gpu_pinned_value(schedule,
                                     input_difference,
                                     output_mask,
                                     1,
                                     out_coefficient,
                                     gpu_device);
}

} /* extern "C" */