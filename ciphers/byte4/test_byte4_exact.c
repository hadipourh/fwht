#include "byte4_exact.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int check_equal_u16(const char* label, uint16_t actual, uint16_t expected) {
    if (actual != expected) {
        fprintf(stderr, "%s mismatch: got 0x%04x, expected 0x%04x\n", label, actual, expected);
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

int main(void) {
    static const uint8_t kReferenceKey[BYTE4_EXACT_KEY_BYTES] = {
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08
    };
    const uint16_t reference_plaintext = UINT16_C(0x1234);
    byte4_exact_key_t key_from_bytes;
    byte4_exact_key_t key_from_u64;
    uint16_t ciphertext;
    uint16_t selectors[136];
    size_t selector_count;
    size_t index;

    if (!check_true("init key from bytes",
                    byte4_exact_init_key(&key_from_bytes, kReferenceKey, BYTE4_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("init key from le64",
                    byte4_exact_init_key_le64(&key_from_u64,
                                              UINT64_C(0x0807060504030201),
                                              BYTE4_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("key schedule equality",
                    memcmp(&key_from_bytes, &key_from_u64, sizeof(key_from_bytes)) == 0)) {
        return 1;
    }

    ciphertext = byte4_exact_encrypt_block(&key_from_bytes, reference_plaintext);
    if (!check_equal_u16("byte4 decrypt round-trip",
                         byte4_exact_decrypt_block(&key_from_bytes, ciphertext),
                         reference_plaintext)) {
        return 1;
    }

    selector_count = byte4_exact_enumerate_hamming_weight_one_two(selectors, 136u);
    if (!check_true("selector count", selector_count == byte4_exact_hamming_weight_one_two_count())) {
        return 1;
    }
    if (!check_equal_u16("first selector", selectors[0], UINT16_C(0x0001))) {
        return 1;
    }
    if (!check_equal_u16("last selector", selectors[selector_count - 1u], UINT16_C(0xc000))) {
        return 1;
    }
    for (index = 0u; index < selector_count; ++index) {
        size_t other_index;

        if (!check_true("selector weight", byte4_exact_has_hamming_weight_one_or_two(selectors[index]))) {
            return 1;
        }
        for (other_index = index + 1u; other_index < selector_count; ++other_index) {
            if (!check_true("selector uniqueness", selectors[index] != selectors[other_index])) {
                return 1;
            }
        }
    }

    if (!check_true("domain size", byte4_exact_domain_size() == 65536u)) {
        return 1;
    }
    if (!check_true("codebook bytes",
                    byte4_exact_required_codebook_bytes() == 65536u * sizeof(uint16_t))) {
        return 1;
    }
    if (!check_true("spectrum bytes",
                    byte4_exact_required_spectrum_bytes() == 65536u * sizeof(double))) {
        return 1;
    }

    puts("byte4_exact self-test passed");
    return 0;
}
