#include "../ciphers/keeloq/keeloq_exact.h"

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/keeloq/keeloq_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "KeeLoq"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 528]"
#define SIMON32_EXACT_BLOCK_BITS KEELOQ_EXACT_BLOCK_BITS
#define simon32_exact_key_t keeloq_exact_key_t
#define simon32_exact_rounds_supported keeloq_exact_rounds_supported
#define simon32_exact_hamming_weight keeloq_exact_hamming_weight
#define simon32_exact_domain_size keeloq_exact_domain_size
#define simon32_exact_required_spectrum_bytes keeloq_exact_required_spectrum_bytes
#define simon32_exact_init_key_le64 keeloq_exact_init_key_le64
#define simon32_exact_cube_output_xor keeloq_exact_cube_output_xor
#define simon32_exact_cube_output_histogram keeloq_exact_cube_output_histogram
#define simon32_exact_gpu_cube_divisibility keeloq_exact_gpu_cube_divisibility
#define simon32_exact_gpu_cube_output_xor keeloq_exact_gpu_cube_output_xor
#define main keeloq_integral_main
#include "simon32_integral.c"
#undef main

#ifndef KEELOQ_INTEGRAL_NO_ENTRYPOINT
int main(int argc, char** argv) {
    return keeloq_integral_main(argc, argv);
}
#endif