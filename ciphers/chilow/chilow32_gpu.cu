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
#include "../../../ciphers/chilow/blackbox/src/chilow_cuda_common.h"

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
    unsigned long long* scalar_sum = nullptr;
    uint32_t* scalar_xor = nullptr;

    ~Chilow32GpuResources() {
        if (scalar_xor != nullptr) (void)cudaFree(scalar_xor);
        if (scalar_sum != nullptr) (void)cudaFree(scalar_sum);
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

    host_params.plan.variant = 32;
    host_params.plan.mask = CHILOW_MASK_32;
    host_params.plan.initial_key_xor = schedule->initial_key_xor;
    for (unsigned int round = 0u; round < CHILOW32_EXACT_MAX_ROUNDS; ++round) {
        host_params.plan.round_injections[round] = schedule->round_injections[round];
    }
    memcpy(host_params.linear32, schedule->linear_matrix, sizeof(host_params.linear32));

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

__device__ __forceinline__ uint32_t chilow32_decrypt_device(const ChilowCudaParams* params,
                                                              unsigned int rounds,
                                                              uint32_t ciphertext) {
    const uint64_t state = static_cast<uint64_t>(ciphertext) ^ params->plan.initial_key_xor;
    return static_cast<uint32_t>(chilow_cuda_forward_window(params, state, 0u, rounds));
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