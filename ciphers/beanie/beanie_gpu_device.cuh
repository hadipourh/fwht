/* BEANIE device primitives, shared by libfwht's GPU tools and the cipher blackbox.
 *
 * Extracted verbatim from beanie_gpu.cu so a second CUDA tool cannot drift from the
 * implementation that `make test-beanie-gpu-ushape` already validates. Nothing here was
 * rewritten: the S-box tables, ShiftRows, MixColumns and the encrypt/decrypt window
 * routines are the same code beanie_gpu.cu compiled before this file existed.
 *
 * Include from a .cu only; every symbol is __device__.
 */
#ifndef BEANIE_GPU_DEVICE_CUH
#define BEANIE_GPU_DEVICE_CUH

#include <stdint.h>

#include "beanie_exact.h"

__device__ __constant__ uint8_t kBeanieGpuSBox[16] = {
    0, 4, 2, 11, 10, 12, 9, 8, 5, 15, 13, 3, 7, 1, 6, 14
};
__device__ __constant__ uint8_t kBeanieGpuSBoxInv[16] = {
    0, 13, 2, 11, 1, 8, 14, 12, 7, 6, 4, 3, 5, 10, 15, 9
};

__device__ __forceinline__ uint32_t beanie_gpu_sbox(uint32_t state) {
    uint32_t out = 0u;

#pragma unroll
    for (unsigned int i = 0u; i < 8u; ++i) {
        out |= (uint32_t)kBeanieGpuSBox[(state >> (4u * i)) & 0xFu] << (4u * i);
    }
    return out;
}

__device__ __forceinline__ uint32_t beanie_gpu_sbox_inv(uint32_t state) {
    uint32_t out = 0u;

#pragma unroll
    for (unsigned int i = 0u; i < 8u; ++i) {
        out |= (uint32_t)kBeanieGpuSBoxInv[(state >> (4u * i)) & 0xFu] << (4u * i);
    }
    return out;
}

__device__ __forceinline__ uint32_t beanie_gpu_shift_rows(uint32_t state) {
    uint32_t shifted = state & 0xf0f0f0f0u;

    shifted |= (state & 0x0f0f0000u) >> 16u;
    shifted |= (state & 0x00000f0fu) << 16u;
    return shifted;
}

__device__ __forceinline__ uint8_t beanie_gpu_gf16_xtime(uint8_t x) {
    return (uint8_t)(0xFu & ((unsigned int)(x << 1) ^ (((unsigned int)(x >> 3) & 1u) * 0x3u)));
}

__device__ __forceinline__ uint8_t beanie_gpu_gf16_mul(uint8_t x, uint8_t y) {
    return (uint8_t)((((unsigned int)y & 1u) * x)
        ^ ((((unsigned int)y >> 1) & 1u) * beanie_gpu_gf16_xtime(x))
        ^ ((((unsigned int)y >> 2) & 1u) * beanie_gpu_gf16_xtime(beanie_gpu_gf16_xtime(x)))
        ^ ((((unsigned int)y >> 3) & 1u) * beanie_gpu_gf16_xtime(beanie_gpu_gf16_xtime(beanie_gpu_gf16_xtime(x)))));
}

__device__ __forceinline__ uint16_t beanie_gpu_mix_one_column(uint16_t column) {
    const uint8_t c0 = (uint8_t)((column >> 12) & 0xFu);
    const uint8_t c1 = (uint8_t)((column >> 8) & 0xFu);
    const uint8_t c2 = (uint8_t)((column >> 4) & 0xFu);
    const uint8_t c3 = (uint8_t)(column & 0xFu);
    const uint8_t o0 = (uint8_t)(beanie_gpu_gf16_mul(c0, 0x2u) ^ beanie_gpu_gf16_mul(c1, 0x1u)
        ^ beanie_gpu_gf16_mul(c2, 0x1u) ^ beanie_gpu_gf16_mul(c3, 0x9u));
    const uint8_t o1 = (uint8_t)(beanie_gpu_gf16_mul(c0, 0x1u) ^ beanie_gpu_gf16_mul(c1, 0x4u)
        ^ beanie_gpu_gf16_mul(c2, 0xFu) ^ beanie_gpu_gf16_mul(c3, 0x1u));
    const uint8_t o2 = (uint8_t)(beanie_gpu_gf16_mul(c0, 0xDu) ^ beanie_gpu_gf16_mul(c1, 0x9u)
        ^ beanie_gpu_gf16_mul(c2, 0x4u) ^ beanie_gpu_gf16_mul(c3, 0x1u));
    const uint8_t o3 = (uint8_t)(beanie_gpu_gf16_mul(c0, 0x1u) ^ beanie_gpu_gf16_mul(c1, 0xDu)
        ^ beanie_gpu_gf16_mul(c2, 0x1u) ^ beanie_gpu_gf16_mul(c3, 0x2u));

    return (uint16_t)(((uint16_t)o0 << 12) | ((uint16_t)o1 << 8) | ((uint16_t)o2 << 4) | (uint16_t)o3);
}

__device__ __forceinline__ uint32_t beanie_gpu_mix_columns(uint32_t state) {
    const uint16_t hi = beanie_gpu_mix_one_column((uint16_t)(state >> 16));
    const uint16_t lo = beanie_gpu_mix_one_column((uint16_t)(state & 0xFFFFu));

    return ((uint32_t)hi << 16) | (uint32_t)lo;
}

__device__ __forceinline__ uint32_t beanie_gpu_encrypt_device(const uint32_t* round_keys,
                                                                unsigned int rounds,
                                                                uint32_t plaintext) {
    uint32_t state = plaintext;

    for (unsigned int round = 0u; round < rounds - 1u; ++round) {
        state ^= round_keys[round];
        state = beanie_gpu_sbox(state);
        state = beanie_gpu_shift_rows(state);
        state = beanie_gpu_mix_columns(state);
    }

    state ^= round_keys[rounds - 1u];
    state = beanie_gpu_sbox(state);
    state = beanie_gpu_shift_rows(state);
    state ^= round_keys[rounds];

    return state;
}

__device__ __forceinline__ uint32_t beanie_gpu_decrypt_device(const uint32_t* round_keys,
                                                                unsigned int rounds,
                                                                uint32_t ciphertext) {
    uint32_t state = ciphertext;

    state ^= round_keys[rounds];
    state = beanie_gpu_shift_rows(state);
    state = beanie_gpu_sbox_inv(state);
    state ^= round_keys[rounds - 1u];

    for (int round = (int)rounds - 2; round >= 0; --round) {
        state = beanie_gpu_mix_columns(state);
        state = beanie_gpu_shift_rows(state);
        state = beanie_gpu_sbox_inv(state);
        state ^= round_keys[round];
    }

    return state;
}

__device__ __forceinline__ uint32_t beanie_gpu_encrypt_window_device(
    const uint32_t* round_keys,
    unsigned int rounds,
    int has_final_round,
    uint32_t plaintext) {
    uint32_t state = plaintext;

    if (has_final_round != 0) {
        return beanie_gpu_encrypt_device(round_keys, rounds, plaintext);
    }
    for (unsigned int round = 0u; round < rounds; ++round) {
        state ^= round_keys[round];
        state = beanie_gpu_sbox(state);
        state = beanie_gpu_shift_rows(state);
        state = beanie_gpu_mix_columns(state);
    }
    return state;
}

__device__ __forceinline__ uint32_t beanie_gpu_decrypt_window_device(
    const uint32_t* round_keys,
    unsigned int rounds,
    int has_final_round,
    uint32_t ciphertext) {
    uint32_t state = ciphertext;

    if (has_final_round != 0) {
        return beanie_gpu_decrypt_device(round_keys, rounds, ciphertext);
    }
    for (int round = static_cast<int>(rounds) - 1; round >= 0; --round) {
        state = beanie_gpu_mix_columns(state);
        state = beanie_gpu_shift_rows(state);
        state = beanie_gpu_sbox_inv(state);
        state ^= round_keys[round];
    }
    return state;
}

#endif /* BEANIE_GPU_DEVICE_CUH */
