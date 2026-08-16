#include "simon32_exact.h"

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

static uint32_t cube_output_xor_reference(const simon32_exact_key_t* schedule,
                                          uint32_t cube_base,
                                          uint32_t cube_mask) {
    uint32_t output_xor = 0u;
    uint32_t subset = cube_mask;

    for (;;) {
        output_xor ^= simon32_exact_encrypt_block(schedule, cube_base | subset);
        if (subset == 0u) {
            break;
        }
        subset = (subset - 1u) & cube_mask;
    }
    return output_xor;
}

static uint32_t boomerang_return_error(const simon32_exact_key_t* schedule,
                                       uint32_t plaintext,
                                       uint32_t input_difference,
                                       uint32_t output_difference) {
    const uint32_t left = simon32_exact_encrypt_block(schedule, plaintext);
    const uint32_t right = simon32_exact_encrypt_block(schedule, plaintext ^ input_difference);

    return simon32_exact_decrypt_block(schedule, left ^ output_difference) ^
           simon32_exact_decrypt_block(schedule, right ^ output_difference) ^
           input_difference;
}

static int check_key_windows(const uint8_t master_key[SIMON32_EXACT_KEY_BYTES]) {
    const uint32_t plaintext = UINT32_C(0x4a6f7921);
    unsigned int start_round;

    for (start_round = 0u; start_round < SIMON32_EXACT_MAX_ROUNDS; ++start_round) {
        unsigned int rounds;

        for (rounds = 1u; rounds <= SIMON32_EXACT_MAX_ROUNDS - start_round; ++rounds) {
            simon32_exact_key_t prefix;
            simon32_exact_key_t total;
            simon32_exact_key_t window;
            uint32_t window_input = plaintext;
            uint32_t window_output;

            if (!simon32_exact_init_key(&total, master_key, start_round + rounds) ||
                !simon32_exact_init_key_window(&window, master_key, start_round, rounds)) {
                fprintf(stderr, "key-window initialization failed at start=%u rounds=%u\n",
                        start_round,
                        rounds);
                return 0;
            }
            if (memcmp(window.round_keys,
                       total.round_keys + start_round,
                       rounds * sizeof(window.round_keys[0])) != 0) {
                fprintf(stderr, "key-window slice mismatch at start=%u rounds=%u\n",
                        start_round,
                        rounds);
                return 0;
            }
            if (start_round > 0u) {
                if (!simon32_exact_init_key(&prefix, master_key, start_round)) {
                    return 0;
                }
                window_input = simon32_exact_encrypt_block(&prefix, plaintext);
            }
            window_output = simon32_exact_encrypt_block(&window, window_input);
            if (window_output != simon32_exact_encrypt_block(&total, plaintext) ||
                simon32_exact_decrypt_block(&window, window_output) != window_input) {
                fprintf(stderr, "key-window execution mismatch at start=%u rounds=%u\n",
                        start_round,
                        rounds);
                return 0;
            }
        }
    }
    return 1;
}

int main(void) {
    /*
     * Test vector from the original SIMON/SPECK paper (Beaulieu et al., 2013):
     *   SIMON 32/64
     *   Key:        1918 1110 0908 0100  (k3 k2 k1 k0 in 16-bit words, little-endian)
     *   Plaintext:  6565 6877           (x y, first word in upper 16 bits)
     *   Ciphertext: c69b e9bb
     *
     * Encoded as uint32_t with x in upper 16 bits, y in lower 16 bits:
     *   plaintext  = 0x65656877
     *   ciphertext = 0xc69be9bb
     */
    static const uint8_t kReferenceKey[SIMON32_EXACT_KEY_BYTES] = {
        0x00, 0x01, 0x08, 0x09, 0x10, 0x11, 0x18, 0x19
    };
    const uint32_t reference_plaintext = UINT32_C(0x65656877);
    const uint32_t reference_ciphertext = UINT32_C(0xc69be9bb);
    simon32_exact_key_t key_from_bytes;
    simon32_exact_key_t key_from_u64;
    uint32_t selectors[528];
    size_t selector_count;
    size_t index;

    if (!check_true("init key from bytes",
                    simon32_exact_init_key(&key_from_bytes, kReferenceKey, SIMON32_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("init key from le64",
                    simon32_exact_init_key_le64(&key_from_u64,
                                                UINT64_C(0x1918111009080100),
                                                SIMON32_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("key schedule equality",
                    memcmp(&key_from_bytes, &key_from_u64, sizeof(key_from_bytes)) == 0)) {
        return 1;
    }

    if (!check_equal_u32("Simon32 encrypt",
                         simon32_exact_encrypt_block(&key_from_bytes, reference_plaintext),
                         reference_ciphertext)) {
        return 1;
    }
    if (!check_equal_u32("Simon32 decrypt",
                         simon32_exact_decrypt_block(&key_from_bytes, reference_ciphertext),
                         reference_plaintext)) {
        return 1;
    }
    if (!check_true("absolute key windows", check_key_windows(kReferenceKey))) {
        return 1;
    }

    {
        const uint32_t cube_base = UINT32_C(0x00804000);
        const uint32_t cube_mask = UINT32_C(0x40010005);
        uint32_t output_xor;

        if (simon32_exact_cube_output_xor(&key_from_bytes,
                                          cube_base,
                                          cube_mask,
                                          &output_xor) != FWHT_SUCCESS ||
            !check_equal_u32("cube output XOR",
                             output_xor,
                             cube_output_xor_reference(&key_from_bytes, cube_base, cube_mask))) {
            return 1;
        }
        if (simon32_exact_cube_output_xor(&key_from_bytes,
                                          cube_base,
                                          cube_base,
                                          &output_xor) != FWHT_ERROR_INVALID_ARGUMENT) {
            fputs("overlapping cube base was accepted\n", stderr);
            return 1;
        }
    }

    /* Verify encrypt/decrypt are inverses for every supported round count. */
    {
        unsigned int rounds;
        simon32_exact_key_t sched;

        for (rounds = 1u; rounds <= SIMON32_EXACT_MAX_ROUNDS; ++rounds) {
            char label[64];
            uint32_t ct;
            uint32_t pt;

            if (!check_true("rounds_supported", simon32_exact_rounds_supported(rounds))) {
                return 1;
            }
            if (!simon32_exact_init_key(&sched, kReferenceKey, rounds)) {
                fprintf(stderr, "init_key failed for rounds=%u\n", rounds);
                return 1;
            }
            ct = simon32_exact_encrypt_block(&sched, reference_plaintext);
            pt = simon32_exact_decrypt_block(&sched, ct);
            snprintf(label, sizeof(label), "encrypt/decrypt roundtrip rounds=%u", rounds);
            if (!check_equal_u32(label, pt, reference_plaintext)) {
                return 1;
            }
        }
    }

    /* Verify that different round counts produce distinct ciphertexts. */
    {
        simon32_exact_key_t sched1;
        simon32_exact_key_t sched2;

        if (!simon32_exact_init_key(&sched1, kReferenceKey, 8u)) {
            return 1;
        }
        if (!simon32_exact_init_key(&sched2, kReferenceKey, 16u)) {
            return 1;
        }
        if (!check_true("distinct ciphertexts for different round counts",
                        simon32_exact_encrypt_block(&sched1, reference_plaintext) !=
                        simon32_exact_encrypt_block(&sched2, reference_plaintext))) {
            return 1;
        }
    }

        /* Each x and x xor alpha have the same boomerang return error. */
        {
            const uint32_t input_difference = UINT32_C(0x00010002);
            const uint32_t output_difference = UINT32_C(0x80000001);

            for (index = 0u; index < 128u; ++index) {
                const uint32_t plaintext = UINT32_C(0x9e3779b9) * (uint32_t)(index + 1u);
                const uint32_t error = boomerang_return_error(&key_from_u64,
                                                               plaintext,
                                                               input_difference,
                                                               output_difference);
                const uint32_t paired_error = boomerang_return_error(&key_from_u64,
                                                                      plaintext ^ input_difference,
                                                                      input_difference,
                                                                      output_difference);

                if (!check_equal_u32("boomerang pair return error", paired_error, error)) {
                    return 1;
                }
            }
        }

    /* Hamming-weight selector enumeration. */
    selector_count = simon32_exact_enumerate_hamming_weight_one_two(selectors, 528u);
    if (!check_true("selector count", selector_count == simon32_exact_hamming_weight_one_two_count())) {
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

        if (!check_true("selector weight", simon32_exact_has_hamming_weight_one_or_two(selectors[index]))) {
            return 1;
        }
        for (other_index = index + 1u; other_index < selector_count; ++other_index) {
            if (!check_true("selector uniqueness", selectors[index] != selectors[other_index])) {
                return 1;
            }
        }
    }

    if (!check_true("domain size", simon32_exact_domain_size() == (((size_t)1) << 32))) {
        return 1;
    }
    if (!check_true("codebook bytes",
                    simon32_exact_required_codebook_bytes() == ((((size_t)1) << 32) * sizeof(uint32_t)))) {
        return 1;
    }
    if (!check_true("spectrum bytes",
                    simon32_exact_required_spectrum_bytes() == ((((size_t)1) << 32) * sizeof(double)))) {
        return 1;
    }

    puts("simon32_exact self-test passed");
    return 0;
}
