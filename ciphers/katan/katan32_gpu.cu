/* KATAN32 exact codebook CUDA helpers. */

#ifndef USE_CUDA
#define USE_CUDA
#endif

#include "../../src/fwht_internal.h"
#include "katan32_exact.h"

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>

namespace {

constexpr unsigned int kKatan32CodebookThreads = 256u;
constexpr uint64_t kKatan32DomainSize = UINT64_C(1) << KATAN32_EXACT_BLOCK_BITS;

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

    if (inverse) {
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

} /* namespace */

extern "C" {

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

} /* extern "C" */