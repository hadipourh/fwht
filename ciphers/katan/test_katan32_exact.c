#include "katan32_exact.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int check_equal_u32(const char* label, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
        fprintf(stderr, "%s mismatch: got 0x%08x, expected 0x%08x\n", label, actual, expected);
        return 0;
    }
    return 1;
}

static int check_true(const char* label, int condition) {
    if (!condition) {
        fprintf(stderr, "%s failed\n", label);
        return 0;
    }
    return 1;
}

static int parse_key_hex(const char* text, uint8_t key[KATAN32_EXACT_KEY_BYTES]) {
    size_t index;

    if (strlen(text) != 2u * KATAN32_EXACT_KEY_BYTES) {
        return 0;
    }
    for (index = 0u; index < KATAN32_EXACT_KEY_BYTES; ++index) {
        unsigned int byte_value;

        if (sscanf(text + 2u * index, "%2x", &byte_value) != 1) {
            return 0;
        }
        key[KATAN32_EXACT_KEY_BYTES - 1u - index] = (uint8_t)byte_value;
    }
    return 1;
}

static uint32_t cube_output_xor_reference(const katan32_exact_key_t* schedule,
                                          uint32_t cube_base,
                                          uint32_t cube_mask) {
    uint32_t output_xor = 0u;
    uint32_t subset = cube_mask;

    for (;;) {
        output_xor ^= katan32_exact_encrypt_block(schedule, cube_base | subset);
        if (subset == 0u) {
            break;
        }
        subset = (subset - 1u) & cube_mask;
    }
    return output_xor;
}

int main(void) {
    static const struct {
        unsigned int start_round;
        unsigned int rounds;
        uint32_t plaintext;
        const char* key_hex;
        uint32_t ciphertext;
    } kCases[] = {
        {0u, 1u, UINT32_C(0x00000000), "00000000000000000000", UINT32_C(0x00000000)},
        {0u, 32u, UINT32_C(0x89abcdef), "0123456789abcdef1357", UINT32_C(0x2841299c)},
        {17u, 29u, UINT32_C(0x12345678), "0f1e2d3c4b5a69782468", UINT32_C(0x265e53ca)},
        {101u, 50u, UINT32_C(0xcafebabe), "00000000000000000001", UINT32_C(0x0ea3e4f3)},
    };
    uint32_t selectors[528];
    size_t selector_count;
    size_t case_index;
    size_t index;

    for (case_index = 0u; case_index < sizeof(kCases) / sizeof(kCases[0]); ++case_index) {
        katan32_exact_key_t schedule;
        uint8_t key[KATAN32_EXACT_KEY_BYTES];

        if (!check_true("parse KATAN32 key", parse_key_hex(kCases[case_index].key_hex, key))) {
            return 1;
        }
        if (!check_true("init KATAN32 key",
                        katan32_exact_init_key(&schedule,
                                               key,
                                               kCases[case_index].start_round,
                                               kCases[case_index].rounds))) {
            return 1;
        }
        if (!check_equal_u32("KATAN32 encrypt",
                             katan32_exact_encrypt_block(&schedule, kCases[case_index].plaintext),
                             kCases[case_index].ciphertext)) {
            return 1;
        }
        if (!check_equal_u32("KATAN32 decrypt",
                             katan32_exact_decrypt_block(&schedule, kCases[case_index].ciphertext),
                             kCases[case_index].plaintext)) {
            return 1;
        }
    }

    {
        katan32_exact_key_t schedule;
        uint8_t key[KATAN32_EXACT_KEY_BYTES];
        const uint32_t cube_base = UINT32_C(0x00804000);
        const uint32_t cube_mask = UINT32_C(0x40010005);
        uint32_t output_xor;

        if (!parse_key_hex(kCases[1].key_hex, key) ||
            !katan32_exact_init_key(&schedule, key, kCases[1].start_round, kCases[1].rounds) ||
            katan32_exact_cube_output_xor(&schedule,
                                           cube_base,
                                           cube_mask,
                                           &output_xor) != FWHT_SUCCESS ||
            !check_equal_u32("cube output XOR",
                             output_xor,
                             cube_output_xor_reference(&schedule, cube_base, cube_mask))) {
            return 1;
        }
        if (fwht_has_gpu()) {
            uint32_t gpu_output_xor = 0u;

            if (katan32_exact_gpu_cube_output_xor(&schedule,
                                                   cube_base,
                                                   cube_mask,
                                                   &gpu_output_xor,
                                                   0) != FWHT_SUCCESS ||
                !check_equal_u32("GPU cube output XOR", gpu_output_xor, output_xor)) {
                return 1;
            }
        }
        if (katan32_exact_cube_output_xor(&schedule,
                                           cube_base,
                                           cube_base,
                                           &output_xor) != FWHT_ERROR_INVALID_ARGUMENT) {
            fputs("overlapping cube base was accepted\n", stderr);
            return 1;
        }
    }

    if (!check_true("reject empty round window", !katan32_exact_round_window_supported(0u, 0u)) ||
        !check_true("reject overflowing round window", !katan32_exact_round_window_supported(254u, 1u)) ||
        !check_true("accept final round", katan32_exact_round_window_supported(253u, 1u))) {
        return 1;
    }

    selector_count = katan32_exact_enumerate_hamming_weight_one_two(selectors, 528u);
    if (!check_true("selector count", selector_count == katan32_exact_hamming_weight_one_two_count()) ||
        !check_equal_u32("first selector", selectors[0], UINT32_C(0x00000001)) ||
        !check_equal_u32("last selector", selectors[selector_count - 1u], UINT32_C(0xc0000000))) {
        return 1;
    }
    for (index = 0u; index < selector_count; ++index) {
        size_t other_index;

        if (!check_true("selector weight", katan32_exact_has_hamming_weight_one_or_two(selectors[index]))) {
            return 1;
        }
        for (other_index = index + 1u; other_index < selector_count; ++other_index) {
            if (!check_true("selector uniqueness", selectors[index] != selectors[other_index])) {
                return 1;
            }
        }
    }

    if (!check_true("domain size", katan32_exact_domain_size() == (((size_t)1) << 32)) ||
        !check_true("codebook bytes",
                    katan32_exact_required_codebook_bytes() == ((((size_t)1) << 32) * sizeof(uint32_t))) ||
        !check_true("spectrum bytes",
                    katan32_exact_required_spectrum_bytes() == ((((size_t)1) << 32) * sizeof(double)))) {
        return 1;
    }

    puts("katan32_exact self-test passed");
    return 0;
}