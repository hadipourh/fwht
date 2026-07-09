#include "beanie_exact.h"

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

int main(void) {
    /*
     * Test vectors produced by the upstream reference implementation
     * (beanie_cipher-main/reference_implementations/c/beanie.c):
     *
     *   TV1: K = T = 0, rounds = 5, plaintext = 0x00000000
     *        -> ciphertext = 0xda46f4d3
     *   TV2: K = 0x0123456789abcdeffedcba9876543210
     *        T = 0x11111111111111112222222222222222
     *        rounds = 6, plaintext = 0x12345678
     *        -> ciphertext = 0xca02d424
     */
    static const uint8_t kZeroKey[BEANIE_EXACT_KEY_BYTES] = {0};
    static const uint8_t kReferenceKey[BEANIE_EXACT_KEY_BYTES] = {
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
        0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22
    };
    const uint32_t tv1_plaintext = UINT32_C(0x00000000);
    const uint32_t tv1_ciphertext = UINT32_C(0xda46f4d3);
    const uint32_t tv2_plaintext = UINT32_C(0x12345678);
    const uint32_t tv2_ciphertext = UINT32_C(0xca02d424);
    beanie_exact_key_t key_tv1;
    beanie_exact_key_t key_from_bytes;
    beanie_exact_key_t key_from_kt;
    uint32_t selectors[528];
    size_t selector_count;
    size_t index;

    if (!check_true("init TV1 key", beanie_exact_init_key(&key_tv1, kZeroKey, 5u))) {
        return 1;
    }
    if (!check_equal_u32("BEANIE TV1 encrypt",
                         beanie_exact_encrypt_block(&key_tv1, tv1_plaintext),
                         tv1_ciphertext)) {
        return 1;
    }
    if (!check_equal_u32("BEANIE TV1 decrypt",
                         beanie_exact_decrypt_block(&key_tv1, tv1_ciphertext),
                         tv1_plaintext)) {
        return 1;
    }

    if (!check_true("init key from bytes",
                    beanie_exact_init_key(&key_from_bytes, kReferenceKey, 6u))) {
        return 1;
    }
    if (!check_true("init key from K/T halves",
                    beanie_exact_init_key_kt(&key_from_kt,
                                             kReferenceKey,
                                             kReferenceKey + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                                             6u))) {
        return 1;
    }
    if (!check_true("key schedule equality",
                    memcmp(&key_from_bytes, &key_from_kt, sizeof(key_from_bytes)) == 0)) {
        return 1;
    }

    if (!check_equal_u32("BEANIE TV2 encrypt",
                         beanie_exact_encrypt_block(&key_from_bytes, tv2_plaintext),
                         tv2_ciphertext)) {
        return 1;
    }
    if (!check_equal_u32("BEANIE TV2 decrypt",
                         beanie_exact_decrypt_block(&key_from_bytes, tv2_ciphertext),
                         tv2_plaintext)) {
        return 1;
    }

    /* Verify encrypt/decrypt are inverses for every supported round count. */
    {
        unsigned int rounds;
        beanie_exact_key_t sched;

        for (rounds = BEANIE_EXACT_MIN_ROUNDS; rounds <= BEANIE_EXACT_MAX_ROUNDS; ++rounds) {
            char label[64];
            uint32_t ct;
            uint32_t pt;

            if (!check_true("rounds_supported", beanie_exact_rounds_supported(rounds))) {
                return 1;
            }
            if (!beanie_exact_init_key(&sched, kReferenceKey, rounds)) {
                fprintf(stderr, "init_key failed for rounds=%u\n", rounds);
                return 1;
            }
            ct = beanie_exact_encrypt_block(&sched, tv2_plaintext);
            pt = beanie_exact_decrypt_block(&sched, ct);
            snprintf(label, sizeof(label), "encrypt/decrypt roundtrip rounds=%u", rounds);
            if (!check_equal_u32(label, pt, tv2_plaintext)) {
                return 1;
            }
        }
    }

    /* Rounds below the minimum or above the maximum must be rejected. */
    if (!check_true("rejects too few rounds", !beanie_exact_rounds_supported(BEANIE_EXACT_MIN_ROUNDS - 1u))) {
        return 1;
    }
    if (!check_true("rejects too many rounds", !beanie_exact_rounds_supported(BEANIE_EXACT_MAX_ROUNDS + 1u))) {
        return 1;
    }

    /* Verify that different round counts produce distinct ciphertexts. */
    {
        beanie_exact_key_t sched1;
        beanie_exact_key_t sched2;

        if (!beanie_exact_init_key(&sched1, kReferenceKey, 3u)) {
            return 1;
        }
        if (!beanie_exact_init_key(&sched2, kReferenceKey, 9u)) {
            return 1;
        }
        if (!check_true("distinct ciphertexts for different round counts",
                        beanie_exact_encrypt_block(&sched1, tv2_plaintext) !=
                        beanie_exact_encrypt_block(&sched2, tv2_plaintext))) {
            return 1;
        }
    }

    /* Hamming-weight selector enumeration. */
    selector_count = beanie_exact_enumerate_hamming_weight_one_two(selectors, 528u);
    if (!check_true("selector count", selector_count == beanie_exact_hamming_weight_one_two_count())) {
        return 1;
    }
    if (!check_equal_u32("first selector", selectors[0], UINT32_C(0x00000001))) {
        return 1;
    }
    if (!check_equal_u32("last selector", selectors[selector_count - 1u], UINT32_C(0xc0000000))) {
        return 1;
    }
    for (index = 0u; index < selector_count; ++index) {
        size_t other_index;

        if (!check_true("selector weight", beanie_exact_has_hamming_weight_one_or_two(selectors[index]))) {
            return 1;
        }
        for (other_index = index + 1u; other_index < selector_count; ++other_index) {
            if (!check_true("selector uniqueness", selectors[index] != selectors[other_index])) {
                return 1;
            }
        }
    }

    if (!check_true("domain size", beanie_exact_domain_size() == (((size_t)1) << 32))) {
        return 1;
    }
    if (!check_true("codebook bytes",
                    beanie_exact_required_codebook_bytes() == ((((size_t)1) << 32) * sizeof(uint32_t)))) {
        return 1;
    }
    if (!check_true("spectrum bytes",
                    beanie_exact_required_spectrum_bytes() == ((((size_t)1) << 32) * sizeof(double)))) {
        return 1;
    }

    puts("beanie_exact self-test passed");
    return 0;
}
