/* Simon32 exact codebook CUDA helpers. */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "simon32_exact.h"

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace {

constexpr unsigned int kSimon32CodebookThreads = 256u;
constexpr unsigned int kSimon32CubeThreads = 256u;
constexpr unsigned int kSimon32CubeMaxBlocks = 4096u;
constexpr uint64_t kSimon32DomainSize = UINT64_C(1) << SIMON32_EXACT_BLOCK_BITS;
constexpr uint8_t kSimon32IntegralV2Unseen = UINT8_C(0xfe);
constexpr double kSimon32Normalization = 1.0 / 4294967296.0;

static fwht_status_t simon32_gpu_report(cudaError_t error, const char* file, int line) {
    fprintf(stderr, "Simon32 GPU error at %s:%d: %s\n", file, line, cudaGetErrorString(error));
    return FWHT_ERROR_CUDA;
}

__device__ __forceinline__ uint16_t simon32_gpu_rotl16_device(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u
        ? value
        : static_cast<uint16_t>((value << amount) | (value >> (16u - amount)));
}

__device__ __forceinline__ uint16_t simon32_gpu_f_device(uint16_t value) {
    return static_cast<uint16_t>(
        (simon32_gpu_rotl16_device(value, 1u) & simon32_gpu_rotl16_device(value, 8u)) ^
        simon32_gpu_rotl16_device(value, 2u));
}

__device__ __forceinline__ uint32_t simon32_gpu_encrypt_device(const uint16_t* round_keys,
                                                                 unsigned int rounds,
                                                                 uint32_t plaintext) {
    uint16_t y = static_cast<uint16_t>(plaintext & 0xFFFFu);
    uint16_t x = static_cast<uint16_t>(plaintext >> 16u);

    for (unsigned int round_index = 0u; round_index < rounds; ++round_index) {
        const uint16_t next_x = static_cast<uint16_t>(y ^ simon32_gpu_f_device(x) ^ round_keys[round_index]);
        y = x;
        x = next_x;
    }

    return static_cast<uint32_t>(y) | (static_cast<uint32_t>(x) << 16u);
}

__device__ __forceinline__ uint32_t simon32_gpu_decrypt_device(const uint16_t* round_keys,
                                                                 unsigned int rounds,
                                                                 uint32_t ciphertext) {
    uint16_t y = static_cast<uint16_t>(ciphertext & 0xFFFFu);
    uint16_t x = static_cast<uint16_t>(ciphertext >> 16u);

    for (unsigned int round_index = rounds; round_index > 0u; --round_index) {
        const uint16_t previous_y = static_cast<uint16_t>(x ^ simon32_gpu_f_device(y) ^ round_keys[round_index - 1u]);
        x = y;
        y = previous_y;
    }

    return static_cast<uint32_t>(y) | (static_cast<uint32_t>(x) << 16u);
}

__device__ __forceinline__ uint64_t simon32_gpu_expand_zero_bit(uint64_t compressed_value,
                                                                  unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

template <bool Inverse>
__global__ void simon32_gpu_codebook_kernel(const uint16_t* round_keys,
                                             unsigned int rounds,
                                             uint32_t* codebook,
                                             uint64_t length) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < length) {
        const uint32_t point = static_cast<uint32_t>(index);
        codebook[static_cast<size_t>(index)] = Inverse
            ? simon32_gpu_decrypt_device(round_keys, rounds, point)
            : simon32_gpu_encrypt_device(round_keys, rounds, point);
        index += stride;
    }
}

template <bool UseCodebook>
__global__ void simon32_gpu_dl_full_histogram_kernel(const uint16_t* round_keys,
                                                      unsigned int rounds,
                                                      const uint32_t* codebook,
                                                      uint32_t input_difference,
                                                      double* histogram) {
    uint64_t pair_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    if (input_difference == 0u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            histogram[0] = static_cast<double>(kSimon32DomainSize);
        }
        return;
    }

    const unsigned int split_bit = static_cast<unsigned int>(__ffs(static_cast<int>(input_difference)) - 1);
    while (pair_index < (kSimon32DomainSize >> 1u)) {
        const uint64_t left_index = simon32_gpu_expand_zero_bit(pair_index, split_bit);
        const uint64_t right_index = left_index ^ static_cast<uint64_t>(input_difference);
        const uint32_t left = UseCodebook
            ? codebook[static_cast<size_t>(left_index)]
            : simon32_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(left_index));
        const uint32_t right = UseCodebook
            ? codebook[static_cast<size_t>(right_index)]
            : simon32_gpu_encrypt_device(round_keys, rounds, static_cast<uint32_t>(right_index));

        atomicAdd(histogram + static_cast<size_t>(left ^ right), 2.0);
        pair_index += stride;
    }
}

__global__ void simon32_gpu_scale_kernel(double* spectrum) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    while (index < kSimon32DomainSize) {
        spectrum[static_cast<size_t>(index)] *= kSimon32Normalization;
        index += stride;
    }
}

__device__ __forceinline__ uint32_t simon32_gpu_cube_plaintext(uint64_t cube_index,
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

__global__ void simon32_gpu_cube_output_xor_kernel(const uint16_t* round_keys,
                                                    unsigned int rounds,
                                                    uint32_t cube_base,
                                                    uint32_t cube_mask,
                                                    uint64_t cube_size,
                                                    uint32_t* block_output_xors) {
    __shared__ uint32_t partial_xors[kSimon32CubeThreads];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t partial_output_xor = 0u;

    while (cube_index < cube_size) {
        partial_output_xor ^= simon32_gpu_encrypt_device(
            round_keys,
            rounds,
            simon32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));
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

__global__ void simon32_gpu_cube_output_histogram_kernel(const uint16_t* round_keys,
                                                          unsigned int rounds,
                                                          uint32_t cube_base,
                                                          uint32_t cube_mask,
                                                          uint64_t cube_size,
                                                          double* histogram) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t cube_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (cube_index < cube_size) {
        const uint32_t ciphertext = simon32_gpu_encrypt_device(
            round_keys,
            rounds,
            simon32_gpu_cube_plaintext(cube_index, cube_base, cube_mask));

        atomicAdd(histogram + ciphertext, 1.0);
        cube_index += stride;
    }
}

__device__ __forceinline__ uint64_t simon32_gpu_component_one_count(double walsh,
                                                                       uint64_t cube_size) {
    const int64_t signed_walsh = static_cast<int64_t>(walsh);

    return static_cast<uint64_t>((static_cast<int64_t>(cube_size) - signed_walsh) / 2);
}

__global__ void simon32_gpu_cube_update_count_v2_kernel(const double* walsh,
                                                         uint64_t cube_size,
                                                         uint8_t* min_count_v2,
                                                         uint8_t* key_count_at_min_v2) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t output_mask = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (output_mask < kSimon32DomainSize) {
        if (output_mask != 0u) {
            const uint64_t one_count = simon32_gpu_component_one_count(walsh[output_mask], cube_size);

            if (one_count != 0u) {
                const uint8_t valuation = static_cast<uint8_t>(__ffsll(
                    static_cast<long long>(one_count)) - 1);
                const uint8_t previous = min_count_v2[output_mask];

                if (previous == kSimon32IntegralV2Unseen || valuation < previous) {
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

__global__ void simon32_gpu_cube_update_zero_count_kernel(const double* walsh,
                                                           uint64_t cube_size,
                                                           uint64_t* zero_count_survivors,
                                                           uint64_t zero_word_count) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t word_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    while (word_index < zero_word_count) {
        const uint64_t first_mask = word_index * 64u;
        const uint64_t end_mask = first_mask + 64u < kSimon32DomainSize
            ? first_mask + 64u
            : kSimon32DomainSize;
        uint64_t survivors = zero_count_survivors[word_index];

        for (uint64_t output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            if (output_mask != 0u &&
                simon32_gpu_component_one_count(walsh[output_mask], cube_size) != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        zero_count_survivors[word_index] = survivors;
        word_index += stride;
    }
}

__global__ void simon32_gpu_cube_output_xor_from_walsh_kernel(const double* walsh,
                                                               uint64_t cube_size,
                                                               uint32_t* out_output_xor) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t output_xor = 0u;

        for (unsigned int bit_index = 0u; bit_index < SIMON32_EXACT_BLOCK_BITS; ++bit_index) {
            const uint64_t one_count = simon32_gpu_component_one_count(
                walsh[UINT32_C(1) << bit_index], cube_size);

            if ((one_count & UINT64_C(1)) != 0u) {
                output_xor |= UINT32_C(1) << bit_index;
            }
        }
        *out_output_xor = output_xor;
    }
}

static fwht_status_t simon32_gpu_build_codebook(const simon32_exact_key_t* schedule,
                                                 uint32_t* codebook,
                                                 size_t codebook_length,
                                                 int gpu_device,
                                                 bool inverse) {
    fwht_status_t status;
    uint16_t* d_round_keys = NULL;
    uint32_t* d_codebook = NULL;
    cudaDeviceProp properties;
    uint64_t needed_blocks;
    unsigned int grid_size;

    if (schedule == NULL || codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!simon32_exact_rounds_supported(schedule->rounds) ||
        codebook_length != static_cast<size_t>(kSimon32DomainSize)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return FWHT_ERROR_CUDA;
    }

    needed_blocks = (kSimon32DomainSize + kSimon32CodebookThreads - 1u) / kSimon32CodebookThreads;
    grid_size = needed_blocks > static_cast<uint64_t>(properties.maxGridSize[0])
        ? static_cast<unsigned int>(properties.maxGridSize[0])
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    if (cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                   schedule->rounds * sizeof(*d_round_keys)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_codebook),
                   codebook_length * sizeof(*d_codebook)) != cudaSuccess) {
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

    if (inverse) {
        simon32_gpu_codebook_kernel<true><<<grid_size, kSimon32CodebookThreads>>>(
            d_round_keys, schedule->rounds, d_codebook, kSimon32DomainSize);
    } else {
        simon32_gpu_codebook_kernel<false><<<grid_size, kSimon32CodebookThreads>>>(
            d_round_keys, schedule->rounds, d_codebook, kSimon32DomainSize);
    }
    if (cudaGetLastError() != cudaSuccess) {
        status = FWHT_ERROR_CUDA;
        goto cleanup;
    }
    if (cudaMemcpy(codebook,
                   d_codebook,
                   codebook_length * sizeof(*d_codebook),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        status = FWHT_ERROR_CUDA;
        goto cleanup;
    }

    status = FWHT_SUCCESS;

cleanup:
    if (d_codebook != NULL) {
        cudaFree(d_codebook);
    }
    if (d_round_keys != NULL) {
        cudaFree(d_round_keys);
    }
    return status;
}

static fwht_status_t simon32_gpu_dl_output_spectrum_from_input_difference(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    fwht_status_t status;
    cudaError_t error;
    cudaDeviceProp properties;
    cudaStream_t stream = NULL;
    uint16_t* d_round_keys = NULL;
    uint32_t* d_codebook = NULL;
    double* d_spectrum = NULL;
    const uint64_t needed_blocks =
        (kSimon32DomainSize + kSimon32CodebookThreads - 1u) / kSimon32CodebookThreads;
    unsigned int grid_size;

    if (schedule == NULL || spectrum == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!simon32_exact_rounds_supported(schedule->rounds) ||
        spectrum_length != static_cast<size_t>(kSimon32DomainSize) ||
        (use_codebook != 0 && use_codebook != 1)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    error = cudaGetDeviceProperties(&properties, gpu_device);
    if (error != cudaSuccess) {
        return simon32_gpu_report(error, __FILE__, __LINE__);
    }
    grid_size = needed_blocks > static_cast<uint64_t>(properties.maxGridSize[0])
        ? static_cast<unsigned int>(properties.maxGridSize[0])
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
        return simon32_gpu_report(error, __FILE__, __LINE__);
    }
    error = cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                       schedule->rounds * sizeof(*d_round_keys));
    if (error == cudaSuccess) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_spectrum),
                           spectrum_length * sizeof(*d_spectrum));
    }
    if (error != cudaSuccess) {
        status = error == cudaErrorMemoryAllocation
            ? FWHT_ERROR_OUT_OF_MEMORY
            : simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpyAsync(d_round_keys,
                            schedule->round_keys,
                            schedule->rounds * sizeof(*d_round_keys),
                            cudaMemcpyHostToDevice,
                            stream);
    if (error != cudaSuccess) {
        status = simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    if (use_codebook != 0) {
        error = cudaMalloc(reinterpret_cast<void**>(&d_codebook),
                           spectrum_length * sizeof(*d_codebook));
        if (error != cudaSuccess) {
            status = error == cudaErrorMemoryAllocation
                ? FWHT_ERROR_OUT_OF_MEMORY
                : simon32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
        simon32_gpu_codebook_kernel<false><<<grid_size, kSimon32CodebookThreads, 0, stream>>>(
            d_round_keys, schedule->rounds, d_codebook, kSimon32DomainSize);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            status = simon32_gpu_report(error, __FILE__, __LINE__);
            goto cleanup;
        }
    }
    error = cudaMemsetAsync(d_spectrum, 0, spectrum_length * sizeof(*d_spectrum), stream);
    if (error != cudaSuccess) {
        status = simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    if (use_codebook != 0) {
        simon32_gpu_dl_full_histogram_kernel<true><<<grid_size, kSimon32CodebookThreads, 0, stream>>>(
            d_round_keys, schedule->rounds, d_codebook, input_difference, d_spectrum);
    } else {
        simon32_gpu_dl_full_histogram_kernel<false><<<grid_size, kSimon32CodebookThreads, 0, stream>>>(
            d_round_keys, schedule->rounds, NULL, input_difference, d_spectrum);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    status = fwht_batch_f64_cuda_device_async(d_spectrum, spectrum_length, 1u, stream);
    if (status != FWHT_SUCCESS) {
        goto cleanup;
    }
    simon32_gpu_scale_kernel<<<grid_size, kSimon32CodebookThreads, 0, stream>>>(d_spectrum);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        status = simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaMemcpyAsync(spectrum,
                            d_spectrum,
                            spectrum_length * sizeof(*spectrum),
                            cudaMemcpyDeviceToHost,
                            stream);
    if (error != cudaSuccess) {
        status = simon32_gpu_report(error, __FILE__, __LINE__);
        goto cleanup;
    }
    error = cudaStreamSynchronize(stream);
    status = error == cudaSuccess ? FWHT_SUCCESS : simon32_gpu_report(error, __FILE__, __LINE__);

cleanup:
    if (d_spectrum != NULL) cudaFree(d_spectrum);
    if (d_codebook != NULL) cudaFree(d_codebook);
    if (d_round_keys != NULL) cudaFree(d_round_keys);
    if (stream != NULL) cudaStreamDestroy(stream);
    return status;
}

static fwht_status_t simon32_gpu_cube_output_xor(const simon32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device) {
    fwht_status_t status;
    uint16_t* d_round_keys = NULL;
    uint32_t* d_block_output_xors = NULL;
    uint32_t* block_output_xors = NULL;
    cudaDeviceProp properties;
    const uint64_t cube_size = UINT64_C(1) << simon32_exact_hamming_weight(cube_mask);
    const uint64_t needed_blocks = (cube_size + kSimon32CubeThreads - 1u) / kSimon32CubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    uint32_t output_xor = 0u;

    if (schedule == NULL || out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!simon32_exact_rounds_supported(schedule->rounds) || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return FWHT_ERROR_CUDA;
    }

    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kSimon32CubeMaxBlocks) {
        maximum_blocks = kSimon32CubeMaxBlocks;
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

    simon32_gpu_cube_output_xor_kernel<<<grid_size, kSimon32CubeThreads>>>(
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

static fwht_status_t simon32_gpu_cube_divisibility(
    const simon32_exact_key_t* schedules,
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
    const uint64_t cube_size = UINT64_C(1) << simon32_exact_hamming_weight(cube_mask);
    const uint64_t expected_zero_words = (kSimon32DomainSize + 63u) / 64u;
    const uint64_t needed_blocks = (cube_size + kSimon32CubeThreads - 1u) / kSimon32CubeThreads;
    uint64_t maximum_blocks;
    unsigned int grid_size;
    const uint64_t initial_zero_survivor = ~UINT64_C(1);

    if (schedules == NULL || key_count == 0u || out_output_xors == NULL ||
        !simon32_exact_rounds_supported(schedules[0].rounds) ||
        (cube_base & cube_mask) != 0u ||
        (track_count_v2 && (out_min_count_v2 == NULL || out_key_count_at_min_v2 == NULL)) ||
        (track_zero_counts &&
         (out_zero_count_survivors == NULL || zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    for (size_t key_index = 1u; key_index < key_count; ++key_index) {
        if (!simon32_exact_rounds_supported(schedules[key_index].rounds)) {
            return FWHT_ERROR_INVALID_ARGUMENT;
        }
    }

    status = fwht_cuda_select_device(gpu_device);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (cudaGetDeviceProperties(&properties, gpu_device) != cudaSuccess) {
        return FWHT_ERROR_CUDA;
    }
    maximum_blocks = static_cast<uint64_t>(properties.maxGridSize[0]);
    if (maximum_blocks > kSimon32CubeMaxBlocks) {
        maximum_blocks = kSimon32CubeMaxBlocks;
    }
    grid_size = needed_blocks > maximum_blocks
        ? static_cast<unsigned int>(maximum_blocks)
        : static_cast<unsigned int>(needed_blocks);
    if (grid_size == 0u) {
        grid_size = 1u;
    }

    if (cudaMalloc(reinterpret_cast<void**>(&d_round_keys),
                   SIMON32_EXACT_MAX_ROUNDS * sizeof(*d_round_keys)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_walsh),
                   static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_walsh)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_output_xors),
                   key_count * sizeof(*d_output_xors)) != cudaSuccess ||
        (track_count_v2 &&
         (cudaMalloc(reinterpret_cast<void**>(&d_min_count_v2),
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_min_count_v2)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_key_count_at_min_v2),
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_key_count_at_min_v2)) != cudaSuccess)) ||
        (track_zero_counts &&
         cudaMalloc(reinterpret_cast<void**>(&d_zero_count_survivors),
                    static_cast<size_t>(expected_zero_words) * sizeof(*d_zero_count_survivors)) != cudaSuccess)) {
        status = FWHT_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }
    if ((track_count_v2 &&
         (cudaMemset(d_min_count_v2,
                     kSimon32IntegralV2Unseen,
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_min_count_v2)) != cudaSuccess ||
          cudaMemset(d_key_count_at_min_v2,
                     0,
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_key_count_at_min_v2)) != cudaSuccess)) ||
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
        const simon32_exact_key_t* schedule = schedules + key_index;

        if (cudaMemset(d_walsh,
                       0,
                       static_cast<size_t>(kSimon32DomainSize) * sizeof(*d_walsh)) != cudaSuccess ||
            cudaMemcpy(d_round_keys,
                       schedule->round_keys,
                       schedule->rounds * sizeof(*d_round_keys),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            status = FWHT_ERROR_CUDA;
            goto cleanup;
        }
        simon32_gpu_cube_output_histogram_kernel<<<grid_size, kSimon32CubeThreads>>>(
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
                               static_cast<size_t>(kSimon32DomainSize),
                               1u,
                               0);
        if (status != FWHT_SUCCESS) {
            goto cleanup;
        }
        if (track_count_v2) {
            simon32_gpu_cube_update_count_v2_kernel<<<grid_size, kSimon32CubeThreads>>>(
                d_walsh,
                cube_size,
                d_min_count_v2,
                d_key_count_at_min_v2);
        }
        if (track_zero_counts) {
            simon32_gpu_cube_update_zero_count_kernel<<<grid_size, kSimon32CubeThreads>>>(
                d_walsh,
                cube_size,
                d_zero_count_survivors,
                expected_zero_words);
        }
        simon32_gpu_cube_output_xor_from_walsh_kernel<<<1u, 1u>>>(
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
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*out_min_count_v2),
                     cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(out_key_count_at_min_v2,
                     d_key_count_at_min_v2,
                     static_cast<size_t>(kSimon32DomainSize) * sizeof(*out_key_count_at_min_v2),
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

extern "C" {

fwht_status_t fwht_simon32_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return simon32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, false);
}

fwht_status_t fwht_simon32_gpu_dl_output_spectrum_from_input_difference(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    return simon32_gpu_dl_output_spectrum_from_input_difference(schedule,
                                                                 input_difference,
                                                                 use_codebook,
                                                                 spectrum,
                                                                 spectrum_length,
                                                                 gpu_device);
}

fwht_status_t fwht_simon32_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return simon32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, true);
}

fwht_status_t fwht_simon32_gpu_cube_output_xor(const simon32_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device) {
    return simon32_gpu_cube_output_xor(schedule,
                                       cube_base,
                                       cube_mask,
                                       out_output_xor,
                                       gpu_device);
}

fwht_status_t fwht_simon32_gpu_cube_divisibility(
    const simon32_exact_key_t* schedules,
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
    return simon32_gpu_cube_divisibility(schedules,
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