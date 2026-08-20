#include "rc532_exact.h"

#include <stdint.h>
#include <stdio.h>

static int expect_equal_u32(const char* label, uint32_t actual, uint32_t expected) {
    if (actual == expected) return 1;
    fprintf(stderr, "%s: expected 0x%08x, got 0x%08x\n", label, expected, actual);
    return 0;
}

int main(void) {
    /* Krovetz, "RC6 and RC5 Test Vectors For Multiple Block Sizes", sec. 4. */
    const uint8_t published_key[] = {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u};
    const uint32_t published_plaintext = UINT32_C(0x03020100);
    const uint32_t published_ciphertext = UINT32_C(0x2ed7a823);
    rc532_exact_key_t schedule;
    uint32_t prefix;
    uint32_t rejoined;
    uint32_t half_round_output;
    uint32_t unavailable_output_xor;

    if (!rc532_exact_init_key_bytes(&schedule, published_key, sizeof(published_key), 16u) ||
        !expect_equal_u32("RC5-16/16/8 encryption",
                          rc532_exact_encrypt_block(&schedule, published_plaintext),
                          published_ciphertext) ||
        !expect_equal_u32("RC5-16/16/8 decryption",
                          rc532_exact_decrypt_block(&schedule, published_ciphertext),
                          published_plaintext)) {
        return 1;
    }

    if (!rc532_exact_set_round_window(&schedule, 0u, 7u)) {
        fputs("unable to select the RC5 prefix window\n", stderr);
        return 1;
    }
    prefix = rc532_exact_encrypt_block(&schedule, published_plaintext);
    if (!rc532_exact_set_round_window(&schedule, 8u, 9u)) {
        fputs("unable to select the RC5 tail window\n", stderr);
        return 1;
    }
    rejoined = rc532_exact_encrypt_block(&schedule, prefix);
    if (!expect_equal_u32("complete-round window composition", rejoined, published_ciphertext) ||
        !expect_equal_u32("complete-round window inverse",
                          rc532_exact_decrypt_block(&schedule, rejoined),
                          prefix)) {
        return 1;
    }

    if (rc532_exact_round_window_supported(16u, 0u, 17u) ||
        rc532_exact_round_window_supported(16u, 17u, 1u) ||
        rc532_exact_round_window_half_supported(16u, 0u, 16u, 1u)) {
        fputs("accepted an invalid RC5 round window\n", stderr);
        return 1;
    }

    if (!rc532_exact_set_round_window_half(&schedule, 0u, 2u, 1u)) {
        fputs("unable to select the RC5 half-round window\n", stderr);
        return 1;
    }
    half_round_output = rc532_exact_encrypt_block(&schedule, published_plaintext);
    if (!expect_equal_u32("half-round window inverse",
                          rc532_exact_decrypt_block(&schedule, half_round_output),
                          published_plaintext)) {
        return 1;
    }

    if (!fwht_has_gpu() &&
        rc532_exact_gpu_cube_output_xor(&schedule,
                                         0u,
                                         0u,
                                         &unavailable_output_xor,
                                         0) != FWHT_ERROR_BACKEND_UNAVAILABLE) {
        fputs("CUDA-disabled RC5 GPU API did not report an unavailable backend\n", stderr);
        return 1;
    }

    puts("RC5-16 exact tests passed.");
    return 0;
}