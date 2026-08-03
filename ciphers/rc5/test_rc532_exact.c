#include "rc532_exact.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int expect_equal_u64(const char* label, uint64_t actual, uint64_t expected) {
    if (actual == expected) {
        return 1;
    }
    fprintf(stderr, "%s: expected 0x%016llx, got 0x%016llx\n",
            label,
            (unsigned long long)expected,
            (unsigned long long)actual);
    return 0;
}

static int expect_equal_u32(const char* label, uint32_t actual, uint32_t expected) {
    if (actual == expected) {
        return 1;
    }
    fprintf(stderr, "%s: expected 0x%08x, got 0x%08x\n", label, expected, actual);
    return 0;
}

static uint32_t word_slice_cube_output_xor_reference(const rc532_exact_key_t* schedule,
                                                      uint32_t cube_base,
                                                      uint32_t cube_mask,
                                                      uint32_t fixed_input,
                                                      unsigned int active_input_word,
                                                      unsigned int output_word) {
    uint32_t output_xor = 0u;
    uint32_t subset = cube_mask;

    for (;;) {
        output_xor ^= rc532_exact_encrypt_word_slice(schedule,
                                                      cube_base | subset,
                                                      fixed_input,
                                                      active_input_word,
                                                      output_word);
        if (subset == 0u) {
            return output_xor;
        }
        subset = (subset - 1u) & cube_mask;
    }
}

int main(void) {
    const uint8_t zero_key[RC532_EXACT_KEY_BYTES] = {0};
    const uint64_t plaintext = UINT64_C(0);
    const uint64_t ciphertext = UINT64_C(0x6d8f4b15eedba521);
    rc532_exact_key_t schedule;
    uint64_t prefix;
    uint64_t rejoined;
    uint32_t unavailable_output_xor;

    if (!rc532_exact_init_key(&schedule, zero_key, 12u) ||
        !expect_equal_u64("RC5-32/12/16 encryption",
                          rc532_exact_encrypt_block(&schedule, plaintext),
                          ciphertext) ||
        !expect_equal_u64("RC5-32/12/16 decryption",
                          rc532_exact_decrypt_block(&schedule, ciphertext),
                          plaintext)) {
        return 1;
    }

    if (!rc532_exact_set_round_window(&schedule, 0u, 3u)) {
        fputs("unable to select the RC5 prefix window\n", stderr);
        return 1;
    }
    prefix = rc532_exact_encrypt_block(&schedule, plaintext);
    if (!rc532_exact_set_round_window(&schedule, 4u, 9u)) {
        fputs("unable to select the RC5 tail window\n", stderr);
        return 1;
    }
    rejoined = rc532_exact_encrypt_block(&schedule, prefix);
    if (!expect_equal_u64("offset window composition", rejoined, ciphertext) ||
        !expect_equal_u64("offset window inverse",
                          rc532_exact_decrypt_block(&schedule, rejoined),
                          prefix)) {
        return 1;
    }

    if (rc532_exact_round_window_supported(12u, 0u, 13u) ||
        rc532_exact_round_window_supported(12u, 13u, 1u)) {
        fputs("accepted an invalid RC5 round window\n", stderr);
        return 1;
    }

    if (!rc532_exact_init_key(&schedule, zero_key, 4u)) {
        fputs("unable to initialize a word-slice schedule\n", stderr);
        return 1;
    }
    {
        const uint32_t active_input = UINT32_C(0x01234567);
        const uint32_t fixed_input = UINT32_C(0x89abcdef);
        const uint64_t slice_plaintext = (uint64_t)active_input |
            ((uint64_t)fixed_input << RC532_EXACT_WORD_BITS);
        const uint64_t slice_ciphertext = rc532_exact_encrypt_block(&schedule, slice_plaintext);
        const uint32_t cube_base = UINT32_C(0x00100000);
        const uint32_t cube_mask = UINT32_C(0x0000000f);
        uint32_t cube_output_xor;

        if (!expect_equal_u32("word-slice low output",
                              rc532_exact_encrypt_word_slice(&schedule,
                                                              active_input,
                                                              fixed_input,
                                                              0u,
                                                              0u),
                              (uint32_t)slice_ciphertext) ||
            !expect_equal_u32("word-slice high output",
                              rc532_exact_encrypt_word_slice(&schedule,
                                                              active_input,
                                                              fixed_input,
                                                              0u,
                                                              1u),
                              (uint32_t)(slice_ciphertext >> RC532_EXACT_WORD_BITS)) ||
            rc532_exact_word_slice_cube_output_xor(&schedule,
                                                    cube_base,
                                                    cube_mask,
                                                    fixed_input,
                                                    0u,
                                                    1u,
                                                    &cube_output_xor) != FWHT_SUCCESS ||
            !expect_equal_u32("word-slice cube output XOR",
                              cube_output_xor,
                              word_slice_cube_output_xor_reference(&schedule,
                                                                   cube_base,
                                                                   cube_mask,
                                                                   fixed_input,
                                                                   0u,
                                                                   1u))) {
            return 1;
        }
    }

    if (!fwht_has_gpu() &&
        rc532_exact_gpu_word_slice_cube_output_xor(&schedule,
                                                    0u,
                                                    0u,
                                                    0u,
                                                    0u,
                                                    0u,
                                                    &unavailable_output_xor,
                                                    0) != FWHT_ERROR_BACKEND_UNAVAILABLE) {
        fputs("CUDA-disabled RC5 GPU API did not report an unavailable backend\n", stderr);
        return 1;
    }

    puts("RC5-32 exact tests passed.");
    return 0;
}