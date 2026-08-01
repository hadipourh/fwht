#include "../ciphers/speck/speck32_exact.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static uint32_t speck32_integral_expand_cube_index(uint64_t index, uint32_t cube_mask) {
    uint32_t point = 0u;

    while (cube_mask != 0u) {
        const uint32_t bit = cube_mask & (UINT32_C(0) - cube_mask);

        if ((index & UINT64_C(1)) != 0u) {
            point |= bit;
        }
        index >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return point;
}

static fwht_status_t speck32_integral_cube_output_xor(const speck32_exact_key_t* schedule,
                                                       uint32_t cube_base,
                                                       uint32_t cube_mask,
                                                       uint32_t* out_output_xor) {
    const uint64_t cube_size = UINT64_C(1) << speck32_exact_hamming_weight(cube_mask);
    uint32_t output_xor = 0u;
    long long index;

    if (schedule == NULL || out_output_xor == NULL || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    #ifdef _OPENMP
    #pragma omp parallel for reduction(^ : output_xor) schedule(static) if (cube_size >= (UINT64_C(1) << 14u))
    #endif
    for (index = 0; index < (long long)cube_size; ++index) {
        const uint32_t plaintext = cube_base ^ speck32_integral_expand_cube_index((uint64_t)index, cube_mask);

        output_xor ^= speck32_exact_encrypt_block(schedule, plaintext);
    }
    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_integral_cube_output_histogram(const speck32_exact_key_t* schedule,
                                                             uint32_t cube_base,
                                                             uint32_t cube_mask,
                                                             double* histogram,
                                                             size_t histogram_length) {
    const uint64_t cube_size = UINT64_C(1) << speck32_exact_hamming_weight(cube_mask);
    long long index;

    if (schedule == NULL || histogram == NULL || histogram_length != speck32_exact_domain_size() ||
        (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= (UINT64_C(1) << 14u))
    #endif
    for (index = 0; index < (long long)cube_size; ++index) {
        const uint32_t plaintext = cube_base ^ speck32_integral_expand_cube_index((uint64_t)index, cube_mask);

        histogram[speck32_exact_encrypt_block(schedule, plaintext)] = 1.0;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t speck32_integral_gpu_cube_divisibility(
    const speck32_exact_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    bool track_v2,
    bool track_zero,
    uint8_t* min_count_v2,
    uint8_t* key_count_at_min_v2,
    uint64_t* zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* output_xors,
    int gpu_device) {
    (void)schedules;
    (void)key_count;
    (void)cube_base;
    (void)cube_mask;
    (void)track_v2;
    (void)track_zero;
    (void)min_count_v2;
    (void)key_count_at_min_v2;
    (void)zero_count_survivors;
    (void)zero_count_survivor_words;
    (void)output_xors;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

static fwht_status_t speck32_integral_gpu_cube_output_xor(
    const speck32_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device) {
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)out_output_xor;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/speck/speck32_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "Speck32"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 22]"
#define SIMON32_INTEGRAL_FORCE_CPU_CUBE
#define SIMON32_EXACT_BLOCK_BITS SPECK32_EXACT_BLOCK_BITS
#define simon32_exact_key_t speck32_exact_key_t
#define simon32_exact_rounds_supported speck32_exact_rounds_supported
#define simon32_exact_hamming_weight speck32_exact_hamming_weight
#define simon32_exact_domain_size speck32_exact_domain_size
#define simon32_exact_required_spectrum_bytes speck32_exact_required_spectrum_bytes
#define simon32_exact_init_key_le64 speck32_exact_init_key_le64
#define simon32_exact_cube_output_xor speck32_integral_cube_output_xor
#define simon32_exact_cube_output_histogram speck32_integral_cube_output_histogram
#define simon32_exact_gpu_cube_divisibility speck32_integral_gpu_cube_divisibility
#define simon32_exact_gpu_cube_output_xor speck32_integral_gpu_cube_output_xor
#define main speck32_integral_main
#include "simon32_integral.c"
#undef main

int main(int argc, char** argv) {
    return speck32_integral_main(argc, argv);
}