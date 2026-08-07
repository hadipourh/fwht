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

#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace {

constexpr uint64_t kChilow32DomainSize = UINT64_C(1) << 32u;
constexpr unsigned int kThreadsPerBlock = 256u;
constexpr unsigned int kGridBlocks = 4096u;
constexpr double kNormalization = 1.0 / 4294967296.0;

struct Chilow32GpuResources {
    cudaStream_t stream = nullptr;
    ChilowCudaParams* params = nullptr;
    uint32_t* inverse_15 = nullptr;
    uint32_t* inverse_17 = nullptr;
    uint32_t* codebook = nullptr;
    double* spectrum = nullptr;
    uint8_t* min_count_v2 = nullptr;
    uint8_t* key_count_at_min_v2 = nullptr;
    uint64_t* zero_count_survivors = nullptr;
    uint32_t* output_xors = nullptr;
    unsigned long long* scalar_sum = nullptr;
    uint32_t* scalar_xor = nullptr;

    ~Chilow32GpuResources() {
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
    CHILOW32_GPU_CHECK(cudaMalloc(reinterpret_cast<void**>(&resources->codebook),
                                  kChilow32DomainSize * sizeof(*resources->codebook)));
    chilow32_build_codebook_kernel<<<kGridBlocks, kThreadsPerBlock, 0, resources->stream>>>(
        resources->params, schedule->rounds, inverse, resources->codebook);
    CHILOW32_GPU_CHECK(cudaGetLastError());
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