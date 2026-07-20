/* Simon32 exact codebook CUDA helpers. */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "simon32_exact.h"

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>

namespace {

constexpr unsigned int kSimon32CodebookThreads = 256u;
constexpr uint64_t kSimon32DomainSize = UINT64_C(1) << SIMON32_EXACT_BLOCK_BITS;

__device__ __forceinline__ uint16_t simon32_gpu_rotl16_device(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u
        ? value
        : static_cast<uint16_t>((value << amount) | (value >> (16u - amount)));
}

__device__ __forceinline__ uint16_t simon32_gpu_rotr16_device(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u
        ? value
        : static_cast<uint16_t>((value >> amount) | (value << (16u - amount)));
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

} /* namespace */

extern "C" {

fwht_status_t fwht_simon32_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return simon32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, false);
}

fwht_status_t fwht_simon32_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                       uint32_t* codebook,
                                                       size_t codebook_length,
                                                       int gpu_device) {
    return simon32_gpu_build_codebook(schedule, codebook, codebook_length, gpu_device, true);
}

} /* extern "C" */