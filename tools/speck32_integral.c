#include "../ciphers/speck/speck32_exact.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/speck/speck32_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "Speck32"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 22]"
#define SIMON32_EXACT_BLOCK_BITS SPECK32_EXACT_BLOCK_BITS
#define simon32_exact_key_t speck32_exact_key_t
#define simon32_exact_rounds_supported speck32_exact_rounds_supported
#define simon32_exact_hamming_weight speck32_exact_hamming_weight
#define simon32_exact_domain_size speck32_exact_domain_size
#define simon32_exact_required_spectrum_bytes speck32_exact_required_spectrum_bytes
#define simon32_exact_init_key_le64 speck32_exact_init_key_le64
#define simon32_exact_cube_output_xor speck32_exact_cube_output_xor
#define simon32_exact_cube_output_histogram speck32_exact_cube_output_histogram
#define simon32_exact_gpu_cube_divisibility speck32_exact_gpu_cube_divisibility
#define simon32_exact_gpu_cube_output_xor speck32_exact_gpu_cube_output_xor
#define main speck32_integral_main
#include "simon32_integral.c"
#undef main

int main(int argc, char** argv) {
    return speck32_integral_main(argc, argv);
}