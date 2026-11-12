#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "fwht_cuda.h"
#include "rc532_exact.h"

#include <cuda_runtime.h>

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace {

constexpr unsigned int kRc532Threads = 256u;
constexpr unsigned int kRc532CubeMaxBlocks = 4096u;
constexpr uint64_t kRc532DomainSize = UINT64_C(1) << RC532_EXACT_BLOCK_BITS;
constexpr unsigned int kRc532TopKMax = 64u;
constexpr double kRc532StableScale = 65536.0;

struct Rc532GpuCandidate {
    uint32_t mask;
    double value;
    double score;
};

static fwht_status_t rc532_gpu_report(cudaError_t error, const char* file, int line) {
    fprintf(stderr, "RC5-16 GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
    return FWHT_ERROR_CUDA;
}

#define RC532_GPU_CUDA_CHECK_GOTO(call, status)                                        \
    do {                                                                                 \
        const cudaError_t rc532_cuda_error__ = (call);                                  \
        if (rc532_cuda_error__ != cudaSuccess) {                                        \
            status = rc532_gpu_report(rc532_cuda_error__, __FILE__, __LINE__);          \
            goto cleanup;                                                                \
        }                                                                                \
    } while (0)

__device__ __forceinline__ uint16_t rc532_gpu_rotl16(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u ? value : static_cast<uint16_t>((value << amount) | (value >> (16u - amount)));
}

__device__ __forceinline__ uint32_t rc532_gpu_encrypt_block(const uint16_t* subkeys,
                                                              unsigned int offset,
                                                              unsigned int rounds,
                                                              unsigned int final_half_round,
                                                              uint32_t plaintext) {
    uint16_t a = static_cast<uint16_t>(plaintext);
    uint16_t b = static_cast<uint16_t>(plaintext >> RC532_EXACT_WORD_BITS);
    unsigned int round_index = offset;
    const unsigned int round_end = offset == 0u ? rounds + 1u : offset + rounds;

    if (round_index == 0u) {
        a = static_cast<uint16_t>(a + subkeys[0]);
        b = static_cast<uint16_t>(b + subkeys[1]);
        round_index = 1u;
    }
    for (; round_index < round_end; ++round_index) {
        a = static_cast<uint16_t>(rc532_gpu_rotl16(static_cast<uint16_t>(a ^ b), b) +
                                  subkeys[2u * round_index]);
        b = static_cast<uint16_t>(rc532_gpu_rotl16(static_cast<uint16_t>(b ^ a), a) +
                                  subkeys[2u * round_index + 1u]);
    }
    if (final_half_round != 0u) {
        a = static_cast<uint16_t>(rc532_gpu_rotl16(static_cast<uint16_t>(a ^ b), b) +
                                  subkeys[2u * round_index]);
    }
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << RC532_EXACT_WORD_BITS);
}

__device__ __forceinline__ uint32_t rc532_gpu_cube_input(uint64_t cube_index,
                                                           uint32_t cube_base,
                                                           uint32_t cube_mask) {
    uint32_t input = cube_base;
    while (cube_mask != 0u) {
        const uint32_t free_bit = cube_mask & (~cube_mask + 1u);
        if ((cube_index & UINT64_C(1)) != 0u) input |= free_bit;
        cube_index >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return input;
}

__global__ void rc532_gpu_linear_input_kernel(const uint16_t* subkeys,
                                                unsigned int offset,
                                                unsigned int rounds,
                                                unsigned int final_half_round,
                                                uint32_t output_mask,
                                                double* spectrum) {
    uint64_t input = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (input < kRc532DomainSize) {
        const uint32_t output = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                         static_cast<uint32_t>(input));
        spectrum[input] = __popc(output & output_mask) & 1u ? -1.0 : 1.0;
        input += stride;
    }
}

__global__ void rc532_gpu_linear_output_histogram_kernel(const uint16_t* subkeys,
                                                           unsigned int offset,
                                                           unsigned int rounds,
                                                           unsigned int final_half_round,
                                                           uint32_t input_mask,
                                                           double* histogram) {
    uint64_t input = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (input < kRc532DomainSize) {
        const uint32_t input32 = static_cast<uint32_t>(input);
        const uint32_t output = rc532_gpu_encrypt_block(subkeys, offset, rounds,
                                 final_half_round, input32);
        atomicAdd(histogram + output, __popc(input32 & input_mask) & 1u ? -1.0 : 1.0);
        input += stride;
    }
}

__global__ void rc532_gpu_dl_histogram_kernel(const uint16_t* subkeys,
                                               unsigned int offset,
                                               unsigned int rounds,
                                               unsigned int final_half_round,
                                               uint32_t input_difference,
                                               unsigned int split_bit,
                                               double* histogram) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t lower_mask = split_bit == 0u ? 0u : (UINT64_C(1) << split_bit) - 1u;
    while (pair_index < kRc532DomainSize / 2u) {
        const uint64_t input = (pair_index & lower_mask) | ((pair_index & ~lower_mask) << 1u);
        const uint32_t left = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                       static_cast<uint32_t>(input));
        const uint32_t right = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                        static_cast<uint32_t>(input ^ input_difference));
        atomicAdd(histogram + (left ^ right), 2.0);
        pair_index += stride;
    }
}

__global__ void rc532_gpu_dl_pair_count_kernel(const uint16_t* subkeys,
                                                unsigned int offset,
                                                unsigned int rounds,
                                                unsigned int final_half_round,
                                                uint32_t input_difference,
                                                unsigned int split_bit,
                                                uint32_t* pair_counts) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t lower_mask = split_bit == 0u ? 0u : (UINT64_C(1) << split_bit) - 1u;

    while (pair_index < kRc532DomainSize / 2u) {
        const uint64_t input = (pair_index & lower_mask) | ((pair_index & ~lower_mask) << 1u);
        const uint32_t left = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                       static_cast<uint32_t>(input));
        const uint32_t right = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                        static_cast<uint32_t>(input ^ input_difference));

        atomicAdd(pair_counts + static_cast<size_t>(left ^ right), 1u);
        pair_index += stride;
    }
}

__global__ void rc532_gpu_expand_pair_counts_kernel(const uint32_t* pair_counts,
                                                     double* histogram,
                                                     uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        histogram[static_cast<size_t>(index)] =
            2.0 * static_cast<double>(pair_counts[static_cast<size_t>(index)]);
        index += stride;
    }
}

__global__ void rc532_gpu_dl_pinned_kernel(const uint16_t* subkeys,
                                           unsigned int offset,
                                           unsigned int rounds,
                                           unsigned int final_half_round,
                                           uint32_t input_difference,
                                           uint32_t output_mask,
                                           unsigned int split_bit,
                                           long long* block_sums) {
    __shared__ long long partial_sums[kRc532Threads];
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t lower_mask = split_bit == 0u ? 0u : (UINT64_C(1) << split_bit) - 1u;
    long long sum = 0;

    while (pair_index < kRc532DomainSize / 2u) {
        const uint64_t input = (pair_index & lower_mask) | ((pair_index & ~lower_mask) << 1u);
        const uint32_t left = rc532_gpu_encrypt_block(subkeys, offset, rounds, final_half_round,
                                                       static_cast<uint32_t>(input));
        const uint32_t right = rc532_gpu_encrypt_block(
            subkeys, offset, rounds, final_half_round, static_cast<uint32_t>(input ^ input_difference));

        sum += (__popc((left ^ right) & output_mask) & 1u) != 0u ? -1LL : 1LL;
        pair_index += stride;
    }

    partial_sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int delta = blockDim.x / 2u; delta > 0u; delta >>= 1u) {
        if (threadIdx.x < delta) {
            partial_sums[threadIdx.x] += partial_sums[threadIdx.x + delta];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        block_sums[blockIdx.x] = partial_sums[0];
    }
}

__global__ void rc532_gpu_linear_pinned_kernel(const uint16_t* subkeys,
                                                unsigned int offset,
                                                unsigned int rounds,
                                                unsigned int final_half_round,
                                                uint32_t input_mask,
                                                uint32_t output_mask,
                                                long long* block_sums) {
    __shared__ long long partial_sums[kRc532Threads];
    uint64_t input = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    long long sum = 0;

    while (input < kRc532DomainSize) {
        const uint32_t input32 = static_cast<uint32_t>(input);
        const uint32_t output = rc532_gpu_encrypt_block(
            subkeys, offset, rounds, final_half_round, input32);
        const uint32_t parity = __popc(input32 & input_mask) ^ __popc(output & output_mask);

        sum += (parity & 1u) != 0u ? -1LL : 1LL;
        input += stride;
    }

    partial_sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int delta = blockDim.x / 2u; delta > 0u; delta >>= 1u) {
        if (threadIdx.x < delta) {
            partial_sums[threadIdx.x] += partial_sums[threadIdx.x + delta];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        block_sums[blockIdx.x] = partial_sums[0];
    }
}

__global__ void rc532_gpu_cube_output_xor_kernel(const uint16_t* subkeys,
                                                   unsigned int offset,
                                                   unsigned int rounds,
                                                   unsigned int final_half_round,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   uint64_t cube_size,
                                                   uint32_t* block_output_xors) {
    __shared__ uint32_t partial_xors[kRc532Threads];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t partial_output_xor = 0u;
    while (cube_index < cube_size) {
        partial_output_xor ^= rc532_gpu_encrypt_block(
            subkeys, offset, rounds, final_half_round,
            rc532_gpu_cube_input(cube_index, cube_base, cube_mask));
        cube_index += stride;
    }
    partial_xors[threadIdx.x] = partial_output_xor;
    __syncthreads();
    for (unsigned int delta = blockDim.x / 2u; delta > 0u; delta >>= 1u) {
        if (threadIdx.x < delta) partial_xors[threadIdx.x] ^= partial_xors[threadIdx.x + delta];
        __syncthreads();
    }
    if (threadIdx.x == 0u) block_output_xors[blockIdx.x] = partial_xors[0];
}

__global__ void rc532_gpu_cube_histogram_kernel(const uint16_t* subkeys,
                                                  unsigned int offset,
                                                  unsigned int rounds,
                                                  unsigned int final_half_round,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint64_t cube_size,
                                                  double* histogram) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (cube_index < cube_size) {
        const uint32_t output = rc532_gpu_encrypt_block(
            subkeys, offset, rounds, final_half_round,
            rc532_gpu_cube_input(cube_index, cube_base, cube_mask));
        atomicAdd(histogram + output, 1.0);
        cube_index += stride;
    }
}

__global__ void rc532_gpu_normalize_kernel(double* spectrum) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (index < kRc532DomainSize) {
        spectrum[index] *= 1.0 / 4294967296.0;
        index += stride;
    }
}

__global__ void rc532_gpu_integral_v2_initialize_kernel(uint8_t* min_v2,
                                                         uint8_t* key_count_at_min_v2,
                                                         uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        min_v2[index] = UINT8_MAX;
        key_count_at_min_v2[index] = 0u;
        index += stride;
    }
}

__global__ void rc532_gpu_integral_v2_update_kernel(const double* walsh,
                                                     uint64_t cube_size,
                                                     uint8_t* min_v2,
                                                     uint8_t* key_count_at_min_v2,
                                                     uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        if (index != 0u) {
            const long long walsh_integer = __double2ll_rn(walsh[index]);
            const long long one_count =
                (static_cast<long long>(cube_size) - walsh_integer) / 2LL;
            const uint8_t value_v2 = one_count == 0LL
                ? UINT8_MAX
                : static_cast<uint8_t>(__ffsll(one_count) - 1);
            const uint8_t previous_v2 = min_v2[index];

            if (value_v2 < previous_v2) {
                min_v2[index] = value_v2;
                key_count_at_min_v2[index] = 1u;
            } else if (value_v2 == previous_v2) {
                key_count_at_min_v2[index] =
                    static_cast<uint8_t>(key_count_at_min_v2[index] + 1u);
            }
        }
        index += stride;
    }
}

__global__ void rc532_gpu_linear_zero_initialize_kernel(uint64_t* zero_survivors,
                                                         uint64_t total_words) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < total_words) {
        zero_survivors[index] = UINT64_MAX;
        index += stride;
    }
}

__global__ void rc532_gpu_linear_v2_initialize_kernel(uint8_t* min_v2,
                                                       uint8_t* key_count_at_min_v2,
                                                       uint64_t total_elements) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < total_elements) {
        min_v2[index] = UINT8_C(0xfe);
        key_count_at_min_v2[index] = 0u;
        index += stride;
    }
}

__global__ void rc532_gpu_linear_accumulate_kernel(const double* spectrum,
                                                    double* sum_squared,
                                                    uint8_t* min_v2,
                                                    uint8_t* key_count_at_min_v2,
                                                    uint64_t local_offset,
                                                    uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        const double value = spectrum[index];
        const uint64_t accumulator_index = local_offset + index;

        if (sum_squared != NULL) {
            sum_squared[accumulator_index] += value * value;
        }
        if (min_v2 != NULL && index != 0u) {
            const long long numerator = __double2ll_rn(value * 4294967296.0);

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
        index += stride;
    }
}

__global__ void rc532_gpu_linear_update_zero_kernel(const double* spectrum,
                                                     uint64_t* zero_survivors,
                                                     uint64_t local_word_offset,
                                                     uint64_t word_count) {
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (word_index < word_count) {
        uint64_t survivors = UINT64_MAX;
        const uint64_t first_index = word_index * 64u;

        for (unsigned int bit = 0u; bit < 64u; ++bit) {
            const long long numerator = __double2ll_rn(
                spectrum[first_index + bit] * 4294967296.0);

            if (numerator != 0LL) {
                survivors &= ~(UINT64_C(1) << bit);
            }
        }
        zero_survivors[local_word_offset + word_index] &= survivors;
        word_index += stride;
    }
}

__global__ void rc532_gpu_linear_finish_rms_kernel(double* sum_squared,
                                                    uint64_t total_elements,
                                                    size_t key_count) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < total_elements) {
        sum_squared[index] = sqrt(sum_squared[index] / static_cast<double>(key_count));
        index += stride;
    }
}

static int rc532_gpu_schedule_valid(const rc532_exact_key_t* schedule) {
    return schedule != NULL && rc532_exact_round_window_half_supported(
        schedule->total_rounds, schedule->offset, schedule->rounds, schedule->final_half_round);
}

static unsigned int rc532_gpu_grid_size(uint64_t work_items,
                                        const cudaDeviceProp& properties,
                                        uint64_t maximum_blocks) {
    uint64_t blocks = (work_items + kRc532Threads - 1u) / kRc532Threads;
    if (blocks > maximum_blocks) blocks = maximum_blocks;
    if (blocks > static_cast<uint64_t>(properties.maxGridSize[0])) {
        blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    }
    return blocks == 0u ? 1u : static_cast<unsigned int>(blocks);
}

static fwht_status_t rc532_gpu_prepare(const rc532_exact_key_t* schedule,
                                       int gpu_device,
                                       uint16_t** out_subkeys,
                                       cudaDeviceProp* out_properties) {
    const size_t subkey_count = 2u * ((size_t)schedule->total_rounds + 1u);
    fwht_status_t status;
    cudaError_t error;
    if (!rc532_gpu_schedule_valid(schedule) || out_subkeys == NULL || out_properties == NULL) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    *out_subkeys = NULL;
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "RC5-32 GPU: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
        return status;
    }

    error = cudaGetDeviceProperties(out_properties, gpu_device);
    if (error != cudaSuccess) {
        return rc532_gpu_report(error, __FILE__, __LINE__);
    }

    error = cudaMalloc(reinterpret_cast<void**>(out_subkeys),
                       subkey_count * sizeof(**out_subkeys));
    if (error != cudaSuccess) {
        return rc532_gpu_report(error, __FILE__, __LINE__);
    }

    error = cudaMemcpy(*out_subkeys, schedule->subkeys,
                       subkey_count * sizeof(**out_subkeys), cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        cudaFree(*out_subkeys);
        *out_subkeys = NULL;
        return rc532_gpu_report(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

enum rc532_gpu_spectrum_kind {
    RC532_GPU_LINEAR_INPUT,
    RC532_GPU_LINEAR_OUTPUT,
    RC532_GPU_DL_OUTPUT
};

static fwht_status_t rc532_gpu_spectrum(const rc532_exact_key_t* schedule,
                                        uint32_t selector,
                                        double* spectrum,
                                        size_t spectrum_length,
                                        int gpu_device,
                                        rc532_gpu_spectrum_kind kind) {
    fwht_status_t status = FWHT_SUCCESS;
    uint16_t* d_subkeys = NULL;
    double* d_spectrum = NULL;
    cudaDeviceProp properties;
    unsigned int grid_size;
    if (spectrum == NULL || spectrum_length != static_cast<size_t>(kRc532DomainSize) ||
        !rc532_gpu_schedule_valid(schedule)) return FWHT_ERROR_INVALID_ARGUMENT;
    status = rc532_gpu_prepare(schedule, gpu_device, &d_subkeys, &properties);
    if (status != FWHT_SUCCESS) return status;
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, properties, 65535u);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_spectrum),
                                         spectrum_length * sizeof(*d_spectrum)), status);
    if (kind == RC532_GPU_LINEAR_INPUT) {
        rc532_gpu_linear_input_kernel<<<grid_size, kRc532Threads>>>(d_subkeys, schedule->offset,
                                                                      schedule->rounds, schedule->final_half_round,
                                                                      selector, d_spectrum);
    } else {
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_spectrum, 0, spectrum_length * sizeof(*d_spectrum)), status);
        if (kind == RC532_GPU_LINEAR_OUTPUT) {
            rc532_gpu_linear_output_histogram_kernel<<<grid_size, kRc532Threads>>>(
                d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
                selector, d_spectrum);
        } else if (selector == 0u) {
            const double domain_size = static_cast<double>(kRc532DomainSize);
            RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(d_spectrum, &domain_size, sizeof(domain_size),
                                                  cudaMemcpyHostToDevice), status);
        } else {
            rc532_gpu_dl_histogram_kernel<<<grid_size, kRc532Threads>>>(
                d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round, selector,
                static_cast<unsigned int>(__builtin_ctz(selector)), d_spectrum);
        }
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    status = fwht_batch_f64_cuda_device_async(d_spectrum, spectrum_length, 1u, 0);
    if (status != FWHT_SUCCESS) goto cleanup;
    rc532_gpu_normalize_kernel<<<grid_size, kRc532Threads>>>(d_spectrum);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(spectrum, d_spectrum, spectrum_length * sizeof(*spectrum),
                                         cudaMemcpyDeviceToHost), status);
cleanup:
    if (d_spectrum != NULL) cudaFree(d_spectrum);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

static fwht_status_t rc532_gpu_dl_pinned_coefficient(const rc532_exact_key_t* schedule,
                                                      uint32_t input_difference,
                                                      uint32_t output_mask,
                                                      double* out_coefficient,
                                                      int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    uint16_t* d_subkeys = NULL;
    long long* d_block_sums = NULL;
    long long* block_sums = NULL;
    cudaDeviceProp properties;
    unsigned int grid_size;
    long long accumulation = 0;

    if (out_coefficient == NULL || !rc532_gpu_schedule_valid(schedule)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (input_difference == 0u) {
        *out_coefficient = 1.0;
        return FWHT_SUCCESS;
    }

    status = rc532_gpu_prepare(schedule, gpu_device, &d_subkeys, &properties);
    if (status != FWHT_SUCCESS) return status;
    grid_size = rc532_gpu_grid_size(kRc532DomainSize / 2u, properties, 65535u);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_block_sums),
                                         grid_size * sizeof(*d_block_sums)), status);
    rc532_gpu_dl_pinned_kernel<<<grid_size, kRc532Threads>>>(
        d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
        input_difference, output_mask,
        static_cast<unsigned int>(__builtin_ctz(input_difference)), d_block_sums);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    block_sums = static_cast<long long*>(malloc(grid_size * sizeof(*block_sums)));
    if (block_sums == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(block_sums, d_block_sums,
                                         grid_size * sizeof(*block_sums),
                                         cudaMemcpyDeviceToHost), status);
    for (unsigned int block_index = 0u; block_index < grid_size; ++block_index) {
        accumulation += block_sums[block_index];
    }
    *out_coefficient = (double)accumulation / (double)(kRc532DomainSize / 2u);

cleanup:
    free(block_sums);
    if (d_block_sums != NULL) cudaFree(d_block_sums);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

static fwht_status_t rc532_gpu_linear_pinned_correlation(const rc532_exact_key_t* schedule,
                                                          uint32_t input_mask,
                                                          uint32_t output_mask,
                                                          double* out_correlation,
                                                          int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    uint16_t* d_subkeys = NULL;
    long long* d_block_sums = NULL;
    long long* block_sums = NULL;
    cudaDeviceProp properties;
    unsigned int grid_size;
    long long accumulation = 0;

    if (out_correlation == NULL || !rc532_gpu_schedule_valid(schedule)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = rc532_gpu_prepare(schedule, gpu_device, &d_subkeys, &properties);
    if (status != FWHT_SUCCESS) return status;
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, properties, 65535u);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_block_sums),
                                         grid_size * sizeof(*d_block_sums)), status);
    rc532_gpu_linear_pinned_kernel<<<grid_size, kRc532Threads>>>(
        d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
        input_mask, output_mask, d_block_sums);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    block_sums = static_cast<long long*>(malloc(grid_size * sizeof(*block_sums)));
    if (block_sums == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(block_sums, d_block_sums,
                                         grid_size * sizeof(*block_sums),
                                         cudaMemcpyDeviceToHost), status);
    for (unsigned int block_index = 0u; block_index < grid_size; ++block_index) {
        accumulation += block_sums[block_index];
    }
    *out_correlation = (double)accumulation / (double)kRc532DomainSize;

cleanup:
    free(block_sums);
    if (d_block_sums != NULL) cudaFree(d_block_sums);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

static fwht_status_t rc532_gpu_cube_output_xor(const rc532_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    uint16_t* d_subkeys = NULL;
    uint32_t* d_block_output_xors = NULL;
    uint32_t* block_output_xors = NULL;
    cudaDeviceProp properties;
    const uint64_t cube_size = UINT64_C(1) << rc532_exact_hamming_weight(cube_mask);
    unsigned int grid_size;
    uint32_t output_xor = 0u;
    if (out_output_xor == NULL || !rc532_gpu_schedule_valid(schedule) ||
        (cube_base & cube_mask) != 0u) return FWHT_ERROR_INVALID_ARGUMENT;
    status = rc532_gpu_prepare(schedule, gpu_device, &d_subkeys, &properties);
    if (status != FWHT_SUCCESS) return status;
    grid_size = rc532_gpu_grid_size(cube_size, properties, kRc532CubeMaxBlocks);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_block_output_xors),
                                         grid_size * sizeof(*d_block_output_xors)), status);
    rc532_gpu_cube_output_xor_kernel<<<grid_size, kRc532Threads>>>(
        d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
        cube_base, cube_mask, cube_size, d_block_output_xors);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    block_output_xors = static_cast<uint32_t*>(malloc(grid_size * sizeof(*block_output_xors)));
    if (block_output_xors == NULL) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(block_output_xors, d_block_output_xors,
                                         grid_size * sizeof(*block_output_xors), cudaMemcpyDeviceToHost), status);
    for (unsigned int block_index = 0u; block_index < grid_size; ++block_index) {
        output_xor ^= block_output_xors[block_index];
    }
    *out_output_xor = output_xor;
cleanup:
    free(block_output_xors);
    if (d_block_output_xors != NULL) cudaFree(d_block_output_xors);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

static fwht_status_t rc532_gpu_cube_output_walsh(const rc532_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  double* out_walsh,
                                                  size_t walsh_length,
                                                  int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    uint16_t* d_subkeys = NULL;
    double* d_walsh = NULL;
    cudaDeviceProp properties;
    const uint64_t cube_size = UINT64_C(1) << rc532_exact_hamming_weight(cube_mask);
    unsigned int grid_size;
    if (out_walsh == NULL || walsh_length != static_cast<size_t>(kRc532DomainSize) ||
        !rc532_gpu_schedule_valid(schedule) || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = rc532_gpu_prepare(schedule, gpu_device, &d_subkeys, &properties);
    if (status != FWHT_SUCCESS) return status;
    grid_size = rc532_gpu_grid_size(cube_size, properties, kRc532CubeMaxBlocks);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_walsh),
                                         walsh_length * sizeof(*d_walsh)), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_walsh, 0, walsh_length * sizeof(*d_walsh)), status);
    rc532_gpu_cube_histogram_kernel<<<grid_size, kRc532Threads>>>(
        d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
        cube_base, cube_mask, cube_size, d_walsh);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    status = fwht_batch_f64_cuda_device_async(d_walsh, walsh_length, 1u, 0);
    if (status != FWHT_SUCCESS) goto cleanup;
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(out_walsh, d_walsh, walsh_length * sizeof(*out_walsh),
                                         cudaMemcpyDeviceToHost), status);
cleanup:
    if (d_walsh != NULL) cudaFree(d_walsh);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

/* ============================================================================
 * DDT (pre-FWHT derivative histogram) device-resident discovery.
 *
 * DDT discovery stores each unordered plaintext pair once as P = DDT/2 in a
 * uint32_t buffer. For a nonzero input difference, DDT is always even, so
 * v2(DDT) = v2(2P) = ffs(P). A separate FP64 histogram is allocated and
 * populated from 2P only when the caller also requests a Walsh spectrum.
 *
 * Unlike Simon32/Speck32's batched multi-selector chunk architecture, RC5 has
 * no persistent GPU context: every existing GPU call here is a single-shot
 * (one key, one selector) round trip. The host loop in tools/rc532_sweep.c
 * already expects the *full* per-domain zero_survivors/min_v2/key_count_at_min_v2
 * arrays (its own reduction to top-k candidates runs on host, unlike
 * Simon32/Speck32 which reduce on device) -- so there is no need for new
 * device-side stage/merge top-k kernels here. The only thing worth keeping on
 * device across the whole key loop is these three (large) accumulator arrays
 * themselves, to avoid a host round trip on every one of --num-keys keys;
 * one bulk copy-back at the end of the chunk is enough. ============================================================================ */

__global__ void rc532_ddt_auxiliary_initialize_zero_kernel(uint64_t* zero_survivors,
                                                            uint64_t total_words) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    while (index < total_words) {
        zero_survivors[index] = UINT64_MAX;
        index += stride;
    }
}

__global__ void rc532_ddt_auxiliary_initialize_v2_kernel(uint8_t* min_v2,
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

__global__ void rc532_ddt_auxiliary_update_kernel(uint64_t* zero_survivors,
                                                    uint8_t* min_v2,
                                                    uint8_t* key_count_at_min_v2,
                                                    const uint32_t* pair_counts,
                                                    uint64_t n) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < n) {
        if (index != 0u) {
            const uint32_t pair_count = pair_counts[index];

            if (pair_count != 0u) {
                if (zero_survivors != NULL) {
                    atomicAnd(reinterpret_cast<unsigned long long*>(zero_survivors + index / 64u),
                              ~(UINT64_C(1) << (index & 63u)));
                }
                if (min_v2 != NULL) {
                    const uint8_t floor = static_cast<uint8_t>(__ffs(static_cast<int>(pair_count)));
                    const uint8_t previous_floor = min_v2[index];

                    if (floor < previous_floor) {
                        min_v2[index] = floor;
                        key_count_at_min_v2[index] = 1u;
                    } else if (floor == previous_floor) {
                        key_count_at_min_v2[index] = static_cast<uint8_t>(key_count_at_min_v2[index] + 1u);
                    }
                }
            }
        }
        index += stride;
    }
}

/* --- DL window-topk: device-resident multi-key RMS/STABLE aggregation and ---
 * --- top-k selection, avoiding any host transfer of a full 2^32 spectrum. --- */

__global__ void rc532_accumulate_squared_kernel(double* accum,
                                                 const double* spectrum,
                                                 uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const double value = spectrum[idx];
        accum[idx] += value * value;
        idx += stride;
    }
}

__global__ void rc532_finalize_rms_kernel(double* out_scores,
                                          const double* accum,
                                          uint64_t n,
                                          double inv_key_count,
                                          double output_scale) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        out_scores[idx] = sqrt(accum[idx] * inv_key_count) * output_scale;
        idx += stride;
    }
}

__global__ void rc532_accumulate_stable_kernel(float* mean_abs,
                                               float* m2_abs,
                                               const double* spectrum,
                                               uint64_t n,
                                               size_t sample_count) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const size_t value_index = static_cast<size_t>(idx);
        const float value = static_cast<float>(fabs(spectrum[value_index]) *
                                                (1.0 / 4294967296.0) * kRc532StableScale);
        const float previous_mean = mean_abs[value_index];
        const float delta = value - previous_mean;
        const float next_mean = previous_mean + delta / static_cast<float>(sample_count);

        mean_abs[value_index] = next_mean;
        m2_abs[value_index] += delta * (value - next_mean);
        idx += stride;
    }
}

__global__ void rc532_finalize_stable_kernel(double* out_scores,
                                             const float* mean_abs,
                                             const float* m2_abs,
                                             uint64_t n,
                                             size_t key_count) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (idx < n) {
        const size_t value_index = static_cast<size_t>(idx);
        const double mean_value = static_cast<double>(mean_abs[value_index]) / kRc532StableScale;
        const double stddev_value = sqrt(m2_abs[value_index] > 0.0f
            ? static_cast<double>(m2_abs[value_index]) / static_cast<double>(key_count - 1u)
            : 0.0) / kRc532StableScale;

        out_scores[value_index] = mean_value - stddev_value;
        idx += stride;
    }
}

__global__ void rc532_accumulate_correlation_signs_kernel(uint8_t* sign_states,
                                                           const double* spectrum,
                                                           uint64_t n,
                                                           size_t sample_count) {
    uint64_t byte_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t byte_count = n / 4u;

    while (byte_index < byte_count) {
        uint8_t packed = sample_count == 1u ? 0u : sign_states[byte_index];

        for (unsigned int offset = 0u; offset < 4u; ++offset) {
            const double value = spectrum[byte_index * 4u + offset];
            const uint8_t observed = value > 0.0
                ? RC532_EXACT_CORRELATION_SIGN_POSITIVE
                : value < 0.0 ? RC532_EXACT_CORRELATION_SIGN_NEGATIVE
                              : RC532_EXACT_CORRELATION_SIGN_MIXED;
            const unsigned int shift = offset * 2u;
            const uint8_t previous = static_cast<uint8_t>((packed >> shift) & 0x3u);
            const uint8_t combined = sample_count == 1u || previous == observed
                ? observed
                : RC532_EXACT_CORRELATION_SIGN_MIXED;

            packed = static_cast<uint8_t>((packed & ~(0x3u << shift)) | (combined << shift));
        }
        sign_states[byte_index] = packed;
        byte_index += stride;
    }
}

__global__ void rc532_decorate_stable_top_entries_kernel(rc532_exact_top_entry_t* entries,
                                                          const float* mean_abs,
                                                          const float* m2_abs,
                                                          size_t top_k,
                                                          size_t key_count) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (entry_index < top_k) {
        rc532_exact_top_entry_t* entry = entries + entry_index;
        const size_t value_index = static_cast<size_t>(entry->mask);
        const float mean = mean_abs[value_index];
        const float m2 = m2_abs[value_index];

        entry->mean_abs = static_cast<double>(mean) / kRc532StableScale;
        entry->stddev_abs = sqrt(m2 > 0.0f
            ? static_cast<double>(m2) / static_cast<double>(key_count - 1u) : 0.0) / kRc532StableScale;
    }
}

__global__ void rc532_decorate_top_entry_signs_kernel(rc532_exact_top_entry_t* entries,
                                                       const uint8_t* sign_states,
                                                       size_t top_k) {
    const size_t entry_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (entry_index < top_k) {
        const uint32_t mask = entries[entry_index].mask;
        const uint8_t packed = sign_states[static_cast<size_t>(mask) / 4u];
        const uint8_t sign = static_cast<uint8_t>((packed >> ((mask % 4u) * 2u)) & 0x3u);

        entries[entry_index].sign = sign <= RC532_EXACT_CORRELATION_SIGN_MIXED
            ? sign
            : RC532_EXACT_CORRELATION_SIGN_MIXED;
    }
}

__device__ __forceinline__ bool rc532_candidate_better(double lhs_score,
                                                        uint32_t lhs_mask,
                                                        double rhs_score,
                                                        uint32_t rhs_mask) {
    return lhs_score > rhs_score || (lhs_score == rhs_score && lhs_mask < rhs_mask);
}

__device__ __forceinline__ void rc532_topk_insert(double score,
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

__device__ __forceinline__ void rc532_block_sort_candidates(double* scores,
                                                             double* values,
                                                             uint32_t* masks) {
    const unsigned int index = threadIdx.x;
    for (unsigned int size = 2u; size <= kRc532Threads; size <<= 1u) {
        for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const unsigned int partner = index ^ stride;
            if (partner > index) {
                const bool descending = (index & size) == 0u;
                const bool partner_better = rc532_candidate_better(
                    scores[partner], masks[partner], scores[index], masks[index]);
                const bool index_better = rc532_candidate_better(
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

__global__ void rc532_topk_stage_filtered_kernel(const double* values_in,
                                                  uint64_t n,
                                                  size_t top_k,
                                                  Rc532GpuCandidate* stage,
                                                  bool exclude_zero_mask,
                                                  bool direct_score) {
    __shared__ double candidate_scores[kRc532Threads];
    __shared__ double candidate_values[kRc532Threads];
    __shared__ uint32_t candidate_masks[kRc532Threads];
    __shared__ unsigned int candidate_count;
    __shared__ double filter_threshold;
    __shared__ double fallback_scores[kRc532TopKMax];
    __shared__ double fallback_values[kRc532TopKMax];
    __shared__ uint32_t fallback_masks[kRc532TopKMax];
    __shared__ int lock_flag;

    const unsigned int k = static_cast<unsigned int>(top_k);
    if (k == 0u || k > kRc532TopKMax) {
        return;
    }

    const double sentinel = direct_score ? -DBL_MAX : -1.0;
    const uint64_t first_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t grid_stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    double local_score = sentinel;
    double local_value = 0.0;
    uint32_t local_mask = UINT32_MAX;
    for (uint64_t idx = first_idx; idx < n; idx += grid_stride) {
        const double value = values_in[static_cast<size_t>(idx)];
        const double score = direct_score ? value : fabs(value);
        const uint32_t mask = static_cast<uint32_t>(idx);
        if ((!exclude_zero_mask || idx != 0u) &&
            rc532_candidate_better(score, mask, local_score, local_mask)) {
            local_score = score;
            local_value = value;
            local_mask = mask;
        }
    }

    candidate_scores[threadIdx.x] = local_score;
    candidate_values[threadIdx.x] = local_value;
    candidate_masks[threadIdx.x] = local_mask;
    __syncthreads();
    rc532_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);

    if (threadIdx.x == 0u) {
        filter_threshold = candidate_scores[k - 1u];
        candidate_count = 0u;
    }
    __syncthreads();

    for (uint64_t idx = first_idx; idx < n; idx += grid_stride) {
        const double value = values_in[static_cast<size_t>(idx)];
        const double score = direct_score ? value : fabs(value);
        if ((!exclude_zero_mask || idx != 0u) && score >= filter_threshold) {
            const unsigned int position = atomicAdd(&candidate_count, 1u);
            if (position < kRc532Threads) {
                candidate_scores[position] = score;
                candidate_values[position] = value;
                candidate_masks[position] = static_cast<uint32_t>(idx);
            }
        }
    }
    __syncthreads();

    if (candidate_count <= kRc532Threads) {
        for (unsigned int index = candidate_count + threadIdx.x;
             index < kRc532Threads;
             index += blockDim.x) {
            candidate_scores[index] = sentinel;
            candidate_values[index] = 0.0;
            candidate_masks[index] = UINT32_MAX;
        }
        __syncthreads();
        rc532_block_sort_candidates(candidate_scores, candidate_values, candidate_masks);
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
            const double value = values_in[static_cast<size_t>(idx)];
            const double score = direct_score ? value : fabs(value);
            if ((!exclude_zero_mask || idx != 0u) && score >= filter_threshold) {
                while (atomicCAS(&lock_flag, 0, 1) != 0) {
                }
                rc532_topk_insert(score, value, static_cast<uint32_t>(idx),
                                  fallback_scores, fallback_values, fallback_masks, k);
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

    const size_t out_base = static_cast<size_t>(blockIdx.x) * top_k;
    for (unsigned int index = threadIdx.x; index < k; index += blockDim.x) {
        stage[out_base + index].mask = candidate_masks[index];
        stage[out_base + index].value = candidate_values[index];
        stage[out_base + index].score = candidate_scores[index];
    }
}

__global__ void rc532_topk_merge_filtered_kernel(const Rc532GpuCandidate* stage,
                                                  size_t stage_blocks,
                                                  size_t top_k,
                                                  rc532_exact_top_entry_t* out_top_entries,
                                                  bool direct_score) {
    __shared__ double top_scores[kRc532TopKMax];
    __shared__ double top_values[kRc532TopKMax];
    __shared__ uint32_t top_masks[kRc532TopKMax];
    __shared__ int lock_flag;
    __shared__ double filter_threshold;

    const unsigned int k = static_cast<unsigned int>(top_k);
    if (k == 0u || k > kRc532TopKMax) {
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

    const size_t candidate_count = stage_blocks * top_k;
    double local_score = direct_score ? -DBL_MAX : -1.0;
    double local_value = 0.0;
    uint32_t local_mask = 0u;
    for (size_t idx = threadIdx.x; idx < candidate_count; idx += blockDim.x) {
        const Rc532GpuCandidate candidate = stage[idx];
        if (candidate.score > local_score) {
            local_score = candidate.score;
            local_value = candidate.value;
            local_mask = candidate.mask;
        }
    }

    while (atomicCAS(&lock_flag, 0, 1) != 0) {
    }
    rc532_topk_insert(local_score, local_value, local_mask, top_scores, top_values, top_masks, k);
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
        const Rc532GpuCandidate candidate = stage[idx];
        if (candidate.score >= filter_threshold) {
            while (atomicCAS(&lock_flag, 0, 1) != 0) {
            }
            rc532_topk_insert(candidate.score, candidate.value, candidate.mask,
                              top_scores, top_values, top_masks, k);
            __threadfence_block();
            atomicExch(&lock_flag, 0);
        }
    }
    __syncthreads();

    for (unsigned int i = threadIdx.x; i < k; i += blockDim.x) {
        out_top_entries[i].mask = top_masks[i];
        out_top_entries[i].value = top_values[i];
        out_top_entries[i].score = top_scores[i];
        out_top_entries[i].mean_abs = 0.0;
        out_top_entries[i].stddev_abs = 0.0;
        out_top_entries[i].sign = RC532_EXACT_CORRELATION_SIGN_MIXED;
    }
}

}  // namespace

struct rc532_gpu_ddt_state {
    uint64_t* d_zero_survivors;
    uint8_t* d_min_v2;
    uint8_t* d_key_count_at_min_v2;
    uint16_t* d_subkeys;
    uint32_t* d_pair_counts;
    double* d_spectrum;
    size_t selector_count;
    size_t zero_word_count;
    size_t domain_size;
    int gpu_device;
    cudaDeviceProp properties;
    bool track_zero;
    bool track_v2;
};

struct rc532_gpu_integral_v2_state {
    double* d_walsh;
    uint8_t* d_min_v2;
    uint8_t* d_key_count_at_min_v2;
    uint16_t* d_subkeys;
    size_t domain_size;
    int gpu_device;
    cudaDeviceProp properties;
};

struct rc532_gpu_linear_state {
    double* d_spectrum;
    double* d_sum_squared;
    uint64_t* d_zero_survivors;
    uint8_t* d_min_v2;
    uint8_t* d_key_count_at_min_v2;
    uint16_t* d_subkeys;
    size_t selector_count;
    size_t zero_word_count;
    size_t domain_size;
    int gpu_device;
    cudaDeviceProp properties;
    bool fixed_input_side;
    bool track_rms;
    bool track_zero;
    bool track_v2;
};

extern "C" {

void fwhtc_rc532_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t* state);
void fwhtc_rc532_gpu_linear_state_destroy(rc532_gpu_linear_state_t* state);

fwht_status_t fwhtc_rc532_gpu_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule, uint32_t output_mask, double* spectrum,
    size_t spectrum_length, int gpu_device) {
    return rc532_gpu_spectrum(schedule, output_mask, spectrum, spectrum_length, gpu_device,
                              RC532_GPU_LINEAR_INPUT);
}

fwht_status_t fwhtc_rc532_gpu_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule, uint32_t input_mask, double* spectrum,
    size_t spectrum_length, int gpu_device) {
    return rc532_gpu_spectrum(schedule, input_mask, spectrum, spectrum_length, gpu_device,
                              RC532_GPU_LINEAR_OUTPUT);
}

fwht_status_t fwhtc_rc532_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule, uint32_t input_difference, double* spectrum,
    size_t spectrum_length, int gpu_device) {
    return rc532_gpu_spectrum(schedule, input_difference, spectrum, spectrum_length, gpu_device,
                              RC532_GPU_DL_OUTPUT);
}

rc532_gpu_ddt_state_t* fwhtc_rc532_gpu_ddt_state_create(size_t selector_count,
                                                        int track_zero,
                                                        int track_v2,
                                                        int gpu_device) {
    rc532_gpu_ddt_state_t* state;
    fwht_status_t status;
    cudaError_t error;
    cudaDeviceProp properties;
    const size_t domain_size = static_cast<size_t>(kRc532DomainSize);
    const size_t zero_word_count = (domain_size + 63u) / 64u;
    unsigned int init_blocks;

    if (selector_count == 0u || (track_zero == 0 && track_v2 == 0)) {
        return NULL;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return NULL;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return NULL;
    }

    state = static_cast<rc532_gpu_ddt_state_t*>(calloc(1u, sizeof(*state)));
    if (state == NULL) {
        return NULL;
    }
    state->selector_count = selector_count;
    state->zero_word_count = zero_word_count;
    state->domain_size = domain_size;
    state->gpu_device = gpu_device;
    state->properties = properties;
    state->track_zero = track_zero != 0;
    state->track_v2 = track_v2 != 0;

    error = cudaMalloc(reinterpret_cast<void**>(&state->d_subkeys),
                       RC532_EXACT_SUBKEY_COUNT * sizeof(*state->d_subkeys));
    if (error != cudaSuccess) {
        fwhtc_rc532_gpu_ddt_state_destroy(state);
        return NULL;
    }
    error = cudaMalloc(reinterpret_cast<void**>(&state->d_pair_counts),
                       domain_size * sizeof(*state->d_pair_counts));
    if (error != cudaSuccess) {
        fwhtc_rc532_gpu_ddt_state_destroy(state);
        return NULL;
    }

    if (state->track_zero) {
        const size_t total_words = selector_count * zero_word_count;

        error = cudaMalloc(reinterpret_cast<void**>(&state->d_zero_survivors),
                           total_words * sizeof(uint64_t));
        if (error != cudaSuccess) {
            fwhtc_rc532_gpu_ddt_state_destroy(state);
            return NULL;
        }
        init_blocks = rc532_gpu_grid_size(static_cast<uint64_t>(total_words), properties, 65535u);
        rc532_ddt_auxiliary_initialize_zero_kernel<<<init_blocks, kRc532Threads>>>(
            state->d_zero_survivors, static_cast<uint64_t>(total_words));
        if (cudaGetLastError() != cudaSuccess) {
            fwhtc_rc532_gpu_ddt_state_destroy(state);
            return NULL;
        }
    }
    if (state->track_v2) {
        const size_t total_elements = selector_count * domain_size;

        error = cudaMalloc(reinterpret_cast<void**>(&state->d_min_v2), total_elements * sizeof(uint8_t));
        if (error == cudaSuccess) {
            error = cudaMalloc(reinterpret_cast<void**>(&state->d_key_count_at_min_v2),
                               total_elements * sizeof(uint8_t));
        }
        if (error != cudaSuccess) {
            fwhtc_rc532_gpu_ddt_state_destroy(state);
            return NULL;
        }
        init_blocks = rc532_gpu_grid_size(static_cast<uint64_t>(total_elements), properties, 65535u);
        rc532_ddt_auxiliary_initialize_v2_kernel<<<init_blocks, kRc532Threads>>>(
            state->d_min_v2, state->d_key_count_at_min_v2, static_cast<uint64_t>(total_elements));
        if (cudaGetLastError() != cudaSuccess) {
            fwhtc_rc532_gpu_ddt_state_destroy(state);
            return NULL;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fwhtc_rc532_gpu_ddt_state_destroy(state);
        return NULL;
    }
    return state;
}

void fwhtc_rc532_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t* state) {
    if (state == NULL) {
        return;
    }
    if (state->d_zero_survivors != NULL) cudaFree(state->d_zero_survivors);
    if (state->d_min_v2 != NULL) cudaFree(state->d_min_v2);
    if (state->d_key_count_at_min_v2 != NULL) cudaFree(state->d_key_count_at_min_v2);
    if (state->d_subkeys != NULL) cudaFree(state->d_subkeys);
    if (state->d_pair_counts != NULL) cudaFree(state->d_pair_counts);
    if (state->d_spectrum != NULL) cudaFree(state->d_spectrum);
    free(state);
}

void fwhtc_rc532_gpu_integral_v2_state_destroy(rc532_gpu_integral_v2_state_t* state) {
    if (state == NULL) {
        return;
    }
    if (state->d_walsh != NULL) cudaFree(state->d_walsh);
    if (state->d_min_v2 != NULL) cudaFree(state->d_min_v2);
    if (state->d_key_count_at_min_v2 != NULL) cudaFree(state->d_key_count_at_min_v2);
    if (state->d_subkeys != NULL) cudaFree(state->d_subkeys);
    free(state);
}

rc532_gpu_integral_v2_state_t* fwhtc_rc532_gpu_integral_v2_state_create(int gpu_device) {
    rc532_gpu_integral_v2_state_t* state;
    fwht_status_t status;
    cudaDeviceProp properties;
    cudaError_t error;
    const size_t domain_size = static_cast<size_t>(kRc532DomainSize);
    unsigned int grid_size;

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS || cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return NULL;
    }
    state = static_cast<rc532_gpu_integral_v2_state_t*>(calloc(1u, sizeof(*state)));
    if (state == NULL) {
        return NULL;
    }
    state->domain_size = domain_size;
    state->gpu_device = gpu_device;
    state->properties = properties;

    error = cudaMalloc(reinterpret_cast<void**>(&state->d_subkeys),
                       RC532_EXACT_SUBKEY_COUNT * sizeof(*state->d_subkeys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_walsh),
                           domain_size * sizeof(*state->d_walsh));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_min_v2),
                           domain_size * sizeof(*state->d_min_v2));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_key_count_at_min_v2),
                           domain_size * sizeof(*state->d_key_count_at_min_v2));
    }
    if (error != cudaSuccess) {
        fwhtc_rc532_gpu_integral_v2_state_destroy(state);
        return NULL;
    }
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, properties, 65535u);
    rc532_gpu_integral_v2_initialize_kernel<<<grid_size, kRc532Threads>>>(
        state->d_min_v2, state->d_key_count_at_min_v2, kRc532DomainSize);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        fwhtc_rc532_gpu_integral_v2_state_destroy(state);
        return NULL;
    }
    return state;
}

fwht_status_t fwhtc_rc532_gpu_integral_v2_state_update(
    rc532_gpu_integral_v2_state_t* state,
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    const uint64_t cube_size = UINT64_C(1) << rc532_exact_hamming_weight(cube_mask);
    size_t subkey_count;
    unsigned int grid_size;

    if (state == NULL || !rc532_gpu_schedule_valid(schedule) || gpu_device != state->gpu_device ||
        (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    subkey_count = 2u * ((size_t)schedule->total_rounds + 1u);
    grid_size = rc532_gpu_grid_size(cube_size, state->properties, kRc532CubeMaxBlocks);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(state->d_subkeys, schedule->subkeys,
                                         subkey_count * sizeof(*state->d_subkeys),
                                         cudaMemcpyHostToDevice), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(state->d_walsh, 0,
                                         state->domain_size * sizeof(*state->d_walsh)), status);
    rc532_gpu_cube_histogram_kernel<<<grid_size, kRc532Threads>>>(
        state->d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
        cube_base, cube_mask, cube_size, state->d_walsh);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    status = fwht_batch_f64_cuda_device_async(state->d_walsh, state->domain_size, 1u, 0);
    if (status != FWHT_SUCCESS) goto cleanup;
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, state->properties, 65535u);
    rc532_gpu_integral_v2_update_kernel<<<grid_size, kRc532Threads>>>(
        state->d_walsh, cube_size, state->d_min_v2, state->d_key_count_at_min_v2,
        kRc532DomainSize);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

cleanup:
    return status;
}

fwht_status_t fwhtc_rc532_gpu_integral_v2_state_finalize(
    rc532_gpu_integral_v2_state_t* state,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    cudaError_t error;

    if (state == NULL || out_min_v2 == NULL || out_key_count_at_min_v2 == NULL) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    error = cudaMemcpy(out_min_v2, state->d_min_v2,
                       state->domain_size * sizeof(*out_min_v2), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        return rc532_gpu_report(error, __FILE__, __LINE__);
    }
    error = cudaMemcpy(out_key_count_at_min_v2, state->d_key_count_at_min_v2,
                       state->domain_size * sizeof(*out_key_count_at_min_v2),
                       cudaMemcpyDeviceToHost);
    return error == cudaSuccess ? FWHT_SUCCESS : rc532_gpu_report(error, __FILE__, __LINE__);
}

void fwhtc_rc532_gpu_linear_state_destroy(rc532_gpu_linear_state_t* state) {
    if (state == NULL) {
        return;
    }
    if (state->d_spectrum != NULL) cudaFree(state->d_spectrum);
    if (state->d_sum_squared != NULL) cudaFree(state->d_sum_squared);
    if (state->d_zero_survivors != NULL) cudaFree(state->d_zero_survivors);
    if (state->d_min_v2 != NULL) cudaFree(state->d_min_v2);
    if (state->d_key_count_at_min_v2 != NULL) cudaFree(state->d_key_count_at_min_v2);
    if (state->d_subkeys != NULL) cudaFree(state->d_subkeys);
    free(state);
}

rc532_gpu_linear_state_t* fwhtc_rc532_gpu_linear_state_create(size_t selector_count,
                                                               int fixed_input_side,
                                                               int track_rms,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device) {
    rc532_gpu_linear_state_t* state;
    fwht_status_t status;
    cudaDeviceProp properties;
    cudaError_t error;
    const size_t domain_size = static_cast<size_t>(kRc532DomainSize);
    const size_t zero_word_count = domain_size / 64u;
    unsigned int grid_size;

    if (selector_count == 0u || (track_rms == 0 && track_zero == 0 && track_v2 == 0)) {
        return NULL;
    }
    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS || cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return NULL;
    }
    state = static_cast<rc532_gpu_linear_state_t*>(calloc(1u, sizeof(*state)));
    if (state == NULL) {
        return NULL;
    }
    state->selector_count = selector_count;
    state->zero_word_count = zero_word_count;
    state->domain_size = domain_size;
    state->gpu_device = gpu_device;
    state->properties = properties;
    state->fixed_input_side = fixed_input_side != 0;
    state->track_rms = track_rms != 0;
    state->track_zero = track_zero != 0;
    state->track_v2 = track_v2 != 0;

    error = cudaMalloc(reinterpret_cast<void**>(&state->d_subkeys),
                       RC532_EXACT_SUBKEY_COUNT * sizeof(*state->d_subkeys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_spectrum),
                           domain_size * sizeof(*state->d_spectrum));
    }
    if (error == cudaSuccess && state->track_rms) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_sum_squared),
                           selector_count * domain_size * sizeof(*state->d_sum_squared));
        if (error == cudaSuccess) {
            error = cudaMemset(state->d_sum_squared, 0,
                               selector_count * domain_size * sizeof(*state->d_sum_squared));
        }
    }
    if (error == cudaSuccess && state->track_zero) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_zero_survivors),
                           selector_count * zero_word_count * sizeof(*state->d_zero_survivors));
        if (error == cudaSuccess) {
            grid_size = rc532_gpu_grid_size(selector_count * zero_word_count, properties, 65535u);
            rc532_gpu_linear_zero_initialize_kernel<<<grid_size, kRc532Threads>>>(
                state->d_zero_survivors, selector_count * zero_word_count);
            error = cudaGetLastError();
        }
    }
    if (error == cudaSuccess && state->track_v2) {
        error = cudaMalloc(reinterpret_cast<void**>(&state->d_min_v2),
                           selector_count * domain_size * sizeof(*state->d_min_v2));
        if (error == cudaSuccess) {
            error = cudaMalloc(reinterpret_cast<void**>(&state->d_key_count_at_min_v2),
                               selector_count * domain_size *
                                   sizeof(*state->d_key_count_at_min_v2));
        }
        if (error == cudaSuccess) {
            grid_size = rc532_gpu_grid_size(selector_count * domain_size, properties, 65535u);
            rc532_gpu_linear_v2_initialize_kernel<<<grid_size, kRc532Threads>>>(
                state->d_min_v2, state->d_key_count_at_min_v2, selector_count * domain_size);
            error = cudaGetLastError();
        }
    }
    if (error != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        fwhtc_rc532_gpu_linear_state_destroy(state);
        return NULL;
    }
    return state;
}

fwht_status_t fwhtc_rc532_gpu_linear_state_update(rc532_gpu_linear_state_t* state,
                                                  const rc532_exact_key_t* schedule,
                                                  uint32_t selector,
                                                  size_t local_index,
                                                  int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    size_t subkey_count;
    unsigned int grid_size;
    const uint64_t local_offset = static_cast<uint64_t>(local_index) *
        static_cast<uint64_t>(state == NULL ? 0u : state->domain_size);

    if (state == NULL || local_index >= state->selector_count || !rc532_gpu_schedule_valid(schedule) ||
        gpu_device != state->gpu_device) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    subkey_count = 2u * ((size_t)schedule->total_rounds + 1u);
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, state->properties, 65535u);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(state->d_subkeys, schedule->subkeys,
                                         subkey_count * sizeof(*state->d_subkeys),
                                         cudaMemcpyHostToDevice), status);
    if (state->fixed_input_side) {
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(state->d_spectrum, 0,
                                             state->domain_size * sizeof(*state->d_spectrum)), status);
        rc532_gpu_linear_output_histogram_kernel<<<grid_size, kRc532Threads>>>(
            state->d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
            selector, state->d_spectrum);
    } else {
        rc532_gpu_linear_input_kernel<<<grid_size, kRc532Threads>>>(
            state->d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
            selector, state->d_spectrum);
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    status = fwht_batch_f64_cuda_device_async(state->d_spectrum, state->domain_size, 1u, 0);
    if (status != FWHT_SUCCESS) goto cleanup;
    rc532_gpu_normalize_kernel<<<grid_size, kRc532Threads>>>(state->d_spectrum);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    rc532_gpu_linear_accumulate_kernel<<<grid_size, kRc532Threads>>>(
        state->d_spectrum, state->d_sum_squared, state->d_min_v2,
        state->d_key_count_at_min_v2, local_offset, kRc532DomainSize);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    if (state->track_zero) {
        grid_size = rc532_gpu_grid_size(state->zero_word_count, state->properties, 65535u);
        rc532_gpu_linear_update_zero_kernel<<<grid_size, kRc532Threads>>>(
            state->d_spectrum, state->d_zero_survivors,
            static_cast<uint64_t>(local_index) * state->zero_word_count, state->zero_word_count);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    }

cleanup:
    return status;
}

fwht_status_t fwhtc_rc532_gpu_linear_state_finalize(
    rc532_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    cudaError_t error;
    unsigned int grid_size;

    if (state == NULL || key_count == 0u ||
        (state->track_rms && out_rms_spectra == NULL) ||
        (state->track_zero && out_zero_survivors == NULL) ||
        (state->track_v2 && (out_min_v2 == NULL || out_key_count_at_min_v2 == NULL))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (state->track_rms) {
        const uint64_t total_elements = static_cast<uint64_t>(state->selector_count) *
            static_cast<uint64_t>(state->domain_size);

        grid_size = rc532_gpu_grid_size(total_elements, state->properties, 65535u);
        rc532_gpu_linear_finish_rms_kernel<<<grid_size, kRc532Threads>>>(
            state->d_sum_squared, total_elements, key_count);
        error = cudaGetLastError();
        if (error != cudaSuccess) return rc532_gpu_report(error, __FILE__, __LINE__);
        error = cudaMemcpy(out_rms_spectra, state->d_sum_squared,
                           state->selector_count * state->domain_size * sizeof(*out_rms_spectra),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) return rc532_gpu_report(error, __FILE__, __LINE__);
    }
    if (state->track_zero) {
        error = cudaMemcpy(out_zero_survivors, state->d_zero_survivors,
                           state->selector_count * state->zero_word_count *
                               sizeof(*out_zero_survivors),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) return rc532_gpu_report(error, __FILE__, __LINE__);
    }
    if (state->track_v2) {
        error = cudaMemcpy(out_min_v2, state->d_min_v2,
                           state->selector_count * state->domain_size * sizeof(*out_min_v2),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) return rc532_gpu_report(error, __FILE__, __LINE__);
        error = cudaMemcpy(out_key_count_at_min_v2, state->d_key_count_at_min_v2,
                           state->selector_count * state->domain_size *
                               sizeof(*out_key_count_at_min_v2), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) return rc532_gpu_report(error, __FILE__, __LINE__);
    }
    return FWHT_SUCCESS;
}

fwht_status_t fwhtc_rc532_gpu_ddt_state_update(rc532_gpu_ddt_state_t* state,
                                              const rc532_exact_key_t* schedule,
                                              uint32_t input_difference,
                                              size_t local_index,
                                              int need_spectrum,
                                              double* out_spectrum,
                                              size_t spectrum_length,
                                              int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    size_t subkey_count;
    unsigned int grid_size;
    unsigned int reduce_blocks;
    const uint64_t n = static_cast<uint64_t>(state == NULL ? 0u : state->domain_size);

    if (state == NULL || local_index >= state->selector_count || !rc532_gpu_schedule_valid(schedule) ||
        gpu_device != state->gpu_device ||
        (need_spectrum != 0 && (out_spectrum == NULL || spectrum_length != state->domain_size))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    subkey_count = 2u * ((size_t)schedule->total_rounds + 1u);

    /* The state owns the subkey allocation for the full chunk. Each update
     * only uploads the current expanded schedule before rebuilding 2^31 pair counts. */
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(state->d_subkeys,
                                         schedule->subkeys,
                                         subkey_count * sizeof(*state->d_subkeys),
                                         cudaMemcpyHostToDevice), status);
    grid_size = rc532_gpu_grid_size(kRc532DomainSize, state->properties, 65535u);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(state->d_pair_counts, 0,
                                         n * sizeof(*state->d_pair_counts)), status);
    if (input_difference == 0u) {
        const uint32_t pair_count = UINT32_C(1) << 31u;
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(state->d_pair_counts, &pair_count, sizeof(pair_count),
                                             cudaMemcpyHostToDevice), status);
    } else {
        rc532_gpu_dl_pair_count_kernel<<<grid_size, kRc532Threads>>>(
            state->d_subkeys, schedule->offset, schedule->rounds, schedule->final_half_round,
            input_difference,
            static_cast<unsigned int>(__builtin_ctz(input_difference)), state->d_pair_counts);
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

    reduce_blocks = rc532_gpu_grid_size(n, state->properties, 65535u);
    rc532_ddt_auxiliary_update_kernel<<<reduce_blocks, kRc532Threads>>>(
        state->track_zero ? state->d_zero_survivors + local_index * state->zero_word_count : NULL,
        state->track_v2 ? state->d_min_v2 + local_index * state->domain_size : NULL,
        state->track_v2 ? state->d_key_count_at_min_v2 + local_index * state->domain_size : NULL,
        state->d_pair_counts,
        n);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

    if (need_spectrum) {
        if (state->d_spectrum == NULL) {
            RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&state->d_spectrum),
                                                  n * sizeof(*state->d_spectrum)), status);
        }
        rc532_gpu_expand_pair_counts_kernel<<<grid_size, kRc532Threads>>>(
            state->d_pair_counts, state->d_spectrum, n);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
        status = fwht_batch_f64_cuda_device_async(state->d_spectrum, spectrum_length, 1u, 0);
        if (status != FWHT_SUCCESS) goto cleanup;
        rc532_gpu_normalize_kernel<<<grid_size, kRc532Threads>>>(state->d_spectrum);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(out_spectrum, state->d_spectrum,
                                             spectrum_length * sizeof(*out_spectrum),
                                             cudaMemcpyDeviceToHost), status);
    }

cleanup:
    return status;
}

fwht_status_t fwhtc_rc532_gpu_ddt_state_finalize(rc532_gpu_ddt_state_t* state,
                                                uint64_t* out_zero_survivors,
                                                uint8_t* out_min_v2,
                                                uint8_t* out_key_count_at_min_v2) {
    cudaError_t error;

    if (state == NULL) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (state->track_zero && out_zero_survivors != NULL) {
        error = cudaMemcpy(out_zero_survivors, state->d_zero_survivors,
                           state->selector_count * state->zero_word_count * sizeof(uint64_t),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            return rc532_gpu_report(error, __FILE__, __LINE__);
        }
    }
    if (state->track_v2 && out_min_v2 != NULL && out_key_count_at_min_v2 != NULL) {
        error = cudaMemcpy(out_min_v2, state->d_min_v2,
                           state->selector_count * state->domain_size * sizeof(uint8_t),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            return rc532_gpu_report(error, __FILE__, __LINE__);
        }
        error = cudaMemcpy(out_key_count_at_min_v2, state->d_key_count_at_min_v2,
                           state->selector_count * state->domain_size * sizeof(uint8_t),
                           cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            return rc532_gpu_report(error, __FILE__, __LINE__);
        }
    }
    return FWHT_SUCCESS;
}

fwht_status_t fwhtc_rc532_gpu_dl_pinned_coefficient(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_coefficient,
    int gpu_device) {
    return rc532_gpu_dl_pinned_coefficient(schedule, input_difference, output_mask,
                                           out_coefficient, gpu_device);
}

fwht_status_t fwhtc_rc532_gpu_linear_pinned_correlation(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_correlation,
    int gpu_device) {
    return rc532_gpu_linear_pinned_correlation(schedule, input_mask, output_mask,
                                                out_correlation, gpu_device);
}

fwht_status_t fwhtc_rc532_gpu_cube_output_xor(const rc532_exact_key_t* schedule,
                                              uint32_t cube_base, uint32_t cube_mask,
                                              uint32_t* out_output_xor, int gpu_device) {
    return rc532_gpu_cube_output_xor(schedule, cube_base, cube_mask, out_output_xor, gpu_device);
}

fwht_status_t fwhtc_rc532_gpu_cube_output_walsh(const rc532_exact_key_t* schedule,
                                                uint32_t cube_base, uint32_t cube_mask,
                                                double* out_walsh, size_t walsh_length,
                                                int gpu_device) {
    return rc532_gpu_cube_output_walsh(schedule, cube_base, cube_mask, out_walsh, walsh_length, gpu_device);
}

/* What a window-topk call transforms under each key: the DL difference histogram of an
 * input difference, the linear truth table of a fixed output mask (its spectrum is indexed
 * by input masks), or the signed output histogram of a fixed input mask (its spectrum is
 * indexed by output masks). */
enum rc532_gpu_window_kind {
    RC532_GPU_WINDOW_DL,
    RC532_GPU_WINDOW_LINEAR_INPUT,
    RC532_GPU_WINDOW_LINEAR_OUTPUT
};

static fwht_status_t rc532_gpu_window_topk(rc532_gpu_window_kind kind,
                                           const rc532_exact_key_t* schedules,
                                           size_t key_count,
                                           uint32_t input_difference,
                                           rc532_exact_discovery_mode_t discovery_mode,
                                           size_t top_k,
                                           rc532_exact_top_entry_t* out_top_entries,
                                           int gpu_device) {
    fwht_status_t status = FWHT_SUCCESS;
    cudaError_t error;
    cudaDeviceProp properties;
    const uint64_t n = kRc532DomainSize;
    const bool use_stable = discovery_mode == RC532_EXACT_DISCOVERY_STABLE;
    unsigned int grid_size;
    unsigned int split_bit;
    size_t subkey_count;
    size_t stage_entries;
    size_t key_index;

    uint16_t* d_subkeys = NULL;
    double* d_spectrum = NULL;
    double* d_rms_accum = NULL;
    float* d_stable_mean = NULL;
    float* d_stable_m2 = NULL;
    uint8_t* d_sign_states = NULL;
    Rc532GpuCandidate* d_top_stage = NULL;
    rc532_exact_top_entry_t* d_top_entries = NULL;

    if (schedules == NULL || out_top_entries == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (key_count == 0u || top_k == 0u || top_k > kRc532TopKMax ||
        (use_stable && key_count < 2u) ||
        !rc532_gpu_schedule_valid(&schedules[0])) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (key_index = 1u; key_index < key_count; ++key_index) {
        if (!rc532_gpu_schedule_valid(&schedules[key_index]) ||
            schedules[key_index].total_rounds != schedules[0].total_rounds ||
            schedules[key_index].offset != schedules[0].offset ||
            schedules[key_index].rounds != schedules[0].rounds ||
            schedules[key_index].final_half_round != schedules[0].final_half_round) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = fwht_gpu_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "RC5-16 GPU window-topk: unable to select CUDA device %d (%s).\n",
                gpu_device, fwht_error_string(status));
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return rc532_gpu_report(error, __FILE__, __LINE__);
    }

    subkey_count = 2u * (static_cast<size_t>(schedules[0].total_rounds) + 1u);
    grid_size = rc532_gpu_grid_size(n, properties, 65535u);
    stage_entries = static_cast<size_t>(grid_size) * top_k;
    split_bit = input_difference == 0u ? 0u
        : static_cast<unsigned int>(__builtin_ctz(input_difference));

    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_subkeys),
                                         subkey_count * sizeof(*d_subkeys)), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_spectrum),
                                         static_cast<size_t>(n) * sizeof(*d_spectrum)), status);
    if (use_stable) {
        RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_stable_mean),
                                             static_cast<size_t>(n) * sizeof(*d_stable_mean)), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_stable_m2),
                                             static_cast<size_t>(n) * sizeof(*d_stable_m2)), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_stable_mean, 0,
                                             static_cast<size_t>(n) * sizeof(*d_stable_mean)), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_stable_m2, 0,
                                             static_cast<size_t>(n) * sizeof(*d_stable_m2)), status);
    } else {
        RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_rms_accum),
                                             static_cast<size_t>(n) * sizeof(*d_rms_accum)), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_rms_accum, 0,
                                             static_cast<size_t>(n) * sizeof(*d_rms_accum)), status);
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_sign_states),
                                         (static_cast<size_t>(n) / 4u) * sizeof(*d_sign_states)), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_top_stage),
                                         stage_entries * sizeof(*d_top_stage)), status);
    RC532_GPU_CUDA_CHECK_GOTO(cudaMalloc(reinterpret_cast<void**>(&d_top_entries),
                                         top_k * sizeof(*d_top_entries)), status);

    for (key_index = 0u; key_index < key_count; ++key_index) {
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(d_subkeys, schedules[key_index].subkeys,
                                             subkey_count * sizeof(*d_subkeys),
                                             cudaMemcpyHostToDevice), status);
        RC532_GPU_CUDA_CHECK_GOTO(cudaMemset(d_spectrum, 0,
                                             static_cast<size_t>(n) * sizeof(*d_spectrum)), status);

        if (kind == RC532_GPU_WINDOW_LINEAR_INPUT) {
            /* input_difference holds the fixed output mask. */
            rc532_gpu_linear_input_kernel<<<grid_size, kRc532Threads>>>(
                d_subkeys, schedules[key_index].offset, schedules[key_index].rounds,
                schedules[key_index].final_half_round, input_difference, d_spectrum);
            RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
        } else if (kind == RC532_GPU_WINDOW_LINEAR_OUTPUT) {
            /* input_difference holds the fixed input mask. */
            rc532_gpu_linear_output_histogram_kernel<<<grid_size, kRc532Threads>>>(
                d_subkeys, schedules[key_index].offset, schedules[key_index].rounds,
                schedules[key_index].final_half_round, input_difference, d_spectrum);
            RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
        } else if (input_difference == 0u) {
            const double domain_size_value = static_cast<double>(n);
            RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(d_spectrum, &domain_size_value,
                                                 sizeof(domain_size_value),
                                                 cudaMemcpyHostToDevice), status);
        } else {
            rc532_gpu_dl_histogram_kernel<<<grid_size, kRc532Threads>>>(
                d_subkeys, schedules[key_index].offset, schedules[key_index].rounds,
                schedules[key_index].final_half_round, input_difference, split_bit, d_spectrum);
            RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
        }

        status = fwht_batch_f64_cuda_device_async(d_spectrum, static_cast<size_t>(n), 1u, 0);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }

        rc532_accumulate_correlation_signs_kernel<<<grid_size, kRc532Threads>>>(
            d_sign_states, d_spectrum, n, key_index + 1u);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

        if (use_stable) {
            rc532_accumulate_stable_kernel<<<grid_size, kRc532Threads>>>(
                d_stable_mean, d_stable_m2, d_spectrum, n, key_index + 1u);
        } else {
            rc532_accumulate_squared_kernel<<<grid_size, kRc532Threads>>>(d_rms_accum, d_spectrum, n);
        }
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    }

    /* d_spectrum's last per-key contents are no longer needed once the final
     * key's sign/RMS/STABLE accumulation above has run; reuse it in place for
     * the finalized ranking scores instead of allocating a separate 32 GiB
     * buffer (which previously duplicated d_spectrum and could exhaust
     * device memory before the STABLE accumulators were even allocated). */
    if (use_stable) {
        rc532_finalize_stable_kernel<<<grid_size, kRc532Threads>>>(
            d_spectrum, d_stable_mean, d_stable_m2, n, key_count);
    } else {
        rc532_finalize_rms_kernel<<<grid_size, kRc532Threads>>>(
            d_spectrum, d_rms_accum, n, 1.0 / static_cast<double>(key_count), 1.0 / 4294967296.0);
    }
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

    rc532_topk_stage_filtered_kernel<<<grid_size, kRc532Threads>>>(
        d_spectrum, n, top_k, d_top_stage, true, use_stable);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

    rc532_topk_merge_filtered_kernel<<<1u, kRc532Threads>>>(
        d_top_stage, grid_size, top_k, d_top_entries, use_stable);
    RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);

    if (use_stable) {
        const unsigned int decorate_blocks =
            static_cast<unsigned int>((top_k + kRc532Threads - 1u) / kRc532Threads);
        rc532_decorate_stable_top_entries_kernel<<<decorate_blocks, kRc532Threads>>>(
            d_top_entries, d_stable_mean, d_stable_m2, top_k, key_count);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    }

    {
        const unsigned int sign_blocks =
            static_cast<unsigned int>((top_k + kRc532Threads - 1u) / kRc532Threads);
        rc532_decorate_top_entry_signs_kernel<<<sign_blocks, kRc532Threads>>>(
            d_top_entries, d_sign_states, top_k);
        RC532_GPU_CUDA_CHECK_GOTO(cudaGetLastError(), status);
    }

    RC532_GPU_CUDA_CHECK_GOTO(cudaMemcpy(out_top_entries, d_top_entries,
                                         top_k * sizeof(*out_top_entries),
                                         cudaMemcpyDeviceToHost), status);

cleanup:
    if (d_top_entries != NULL) cudaFree(d_top_entries);
    if (d_top_stage != NULL) cudaFree(d_top_stage);
    if (d_sign_states != NULL) cudaFree(d_sign_states);
    if (d_stable_m2 != NULL) cudaFree(d_stable_m2);
    if (d_stable_mean != NULL) cudaFree(d_stable_mean);
    if (d_rms_accum != NULL) cudaFree(d_rms_accum);
    if (d_spectrum != NULL) cudaFree(d_spectrum);
    if (d_subkeys != NULL) cudaFree(d_subkeys);
    return status;
}

fwht_status_t fwhtc_rc532_gpu_dl_window_topk(const rc532_exact_key_t* schedules,
                                            size_t key_count,
                                            uint32_t input_difference,
                                            rc532_exact_discovery_mode_t discovery_mode,
                                            size_t top_k,
                                            rc532_exact_top_entry_t* out_top_entries,
                                            int gpu_device) {
    return rc532_gpu_window_topk(RC532_GPU_WINDOW_DL, schedules, key_count, input_difference,
                                 discovery_mode, top_k, out_top_entries, gpu_device);
}

/* The linear analogue of the DL window top-k: the masks on the free side of a window with
 * the largest RMS (or STABLE) correlation over the keys, for one fixed nonzero mask on the
 * other side. With fixed_input_side the input mask is fixed and the entries are output
 * masks; otherwise the output mask is fixed and the entries are input masks. */
fwht_status_t fwhtc_rc532_gpu_linear_window_topk(const rc532_exact_key_t* schedules,
                                                size_t key_count,
                                                uint32_t fixed_mask,
                                                int fixed_input_side,
                                                rc532_exact_discovery_mode_t discovery_mode,
                                                size_t top_k,
                                                rc532_exact_top_entry_t* out_top_entries,
                                                int gpu_device) {
    if (fixed_mask == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return rc532_gpu_window_topk(fixed_input_side ? RC532_GPU_WINDOW_LINEAR_OUTPUT
                                                  : RC532_GPU_WINDOW_LINEAR_INPUT,
                                 schedules, key_count, fixed_mask, discovery_mode, top_k,
                                 out_top_entries, gpu_device);
}

}  // extern "C"