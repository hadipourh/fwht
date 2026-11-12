#include "../ciphers/keeloq/keeloq_exact.h"

#define INTEGRAL_CIPHER_HEADER "../ciphers/keeloq/keeloq_exact.h"
#define INTEGRAL_CIPHER_NAME "KeeLoq"
#define INTEGRAL_ROUNDS_RANGE "[1, 528]"
#define INTEGRAL_BLOCK_BITS KEELOQ_EXACT_BLOCK_BITS
#define INTEGRAL_OP_KEY_T keeloq_exact_key_t
#define INTEGRAL_OP_ROUNDS_SUPPORTED keeloq_exact_rounds_supported
#define INTEGRAL_OP_HAMMING_WEIGHT keeloq_exact_hamming_weight
#define INTEGRAL_OP_DOMAIN_SIZE keeloq_exact_domain_size
#define INTEGRAL_OP_REQUIRED_SPECTRUM_BYTES keeloq_exact_required_spectrum_bytes
#define INTEGRAL_OP_INIT_KEY_LE64 keeloq_exact_init_key_le64
#define INTEGRAL_OP_CUBE_OUTPUT_XOR keeloq_exact_cube_output_xor
#define INTEGRAL_OP_CUBE_OUTPUT_HISTOGRAM keeloq_exact_cube_output_histogram
#define INTEGRAL_OP_GPU_CUBE_DIVISIBILITY keeloq_exact_gpu_cube_divisibility
#define INTEGRAL_OP_GPU_CUBE_OUTPUT_XOR keeloq_exact_gpu_cube_output_xor
#define main keeloq_integral_main
#include "integral_cli_template.h"
#undef main

#ifndef KEELOQ_INTEGRAL_NO_ENTRYPOINT
int main(int argc, char** argv) {
    return keeloq_integral_main(argc, argv);
}
#endif