#include "../ciphers/speck/speck32_exact.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define INTEGRAL_CIPHER_HEADER "../ciphers/speck/speck32_exact.h"
#define INTEGRAL_CIPHER_NAME "Speck32"
#define INTEGRAL_ROUNDS_RANGE "[1, 22]"
#define INTEGRAL_BLOCK_BITS SPECK32_EXACT_BLOCK_BITS
#define INTEGRAL_OP_KEY_T speck32_exact_key_t
#define INTEGRAL_OP_ROUNDS_SUPPORTED speck32_exact_rounds_supported
#define INTEGRAL_OP_HAMMING_WEIGHT speck32_exact_hamming_weight
#define INTEGRAL_OP_DOMAIN_SIZE speck32_exact_domain_size
#define INTEGRAL_OP_REQUIRED_SPECTRUM_BYTES speck32_exact_required_spectrum_bytes
#define INTEGRAL_OP_INIT_KEY_LE64 speck32_exact_init_key_le64
#define INTEGRAL_OP_CUBE_OUTPUT_XOR speck32_exact_cube_output_xor
#define INTEGRAL_OP_CUBE_OUTPUT_HISTOGRAM speck32_exact_cube_output_histogram
#define INTEGRAL_OP_GPU_CUBE_DIVISIBILITY speck32_exact_gpu_cube_divisibility
#define INTEGRAL_OP_GPU_CUBE_OUTPUT_XOR speck32_exact_gpu_cube_output_xor
#define main speck32_integral_main
#include "integral_cli_template.h"
#undef main

int main(int argc, char** argv) {
    return speck32_integral_main(argc, argv);
}