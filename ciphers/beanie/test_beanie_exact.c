#include "beanie_exact.h"

#include <limits.h>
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

static int check_key_windows(const uint8_t master_key[BEANIE_EXACT_KEY_BYTES]) {
    const uint32_t plaintext = UINT32_C(0x4a6f7921);
    unsigned int total_rounds;

    for (total_rounds = BEANIE_EXACT_MIN_ROUNDS;
         total_rounds <= BEANIE_EXACT_MAX_ROUNDS;
         ++total_rounds) {
        unsigned int start_round;

        for (start_round = 0u; start_round < total_rounds; ++start_round) {
            unsigned int rounds;

            for (rounds = 1u; rounds <= total_rounds - start_round; ++rounds) {
                beanie_exact_key_t full;
                beanie_exact_key_t prefix;
                beanie_exact_key_t window;
                beanie_exact_key_t suffix;
                uint32_t state = plaintext;
                const unsigned int end_round = start_round + rounds;
                const int window_has_final_round = end_round == total_rounds;

                if (!beanie_exact_init_key(&full, master_key, total_rounds) ||
                    !beanie_exact_init_key_window(&window,
                                                  master_key,
                                                  total_rounds,
                                                  start_round,
                                                  rounds)) {
                    fprintf(stderr, "key-window initialization failed at total=%u start=%u rounds=%u\n",
                            total_rounds,
                            start_round,
                            rounds);
                    return 0;
                }
                if (window.has_final_round != window_has_final_round ||
                    memcmp(window.round_keys,
                           full.round_keys + start_round,
                           (rounds + (window_has_final_round ? 1u : 0u)) *
                               sizeof(window.round_keys[0])) != 0) {
                    fprintf(stderr, "key-window slice mismatch at total=%u start=%u rounds=%u\n",
                            total_rounds,
                            start_round,
                            rounds);
                    return 0;
                }
                if (start_round > 0u) {
                    if (!beanie_exact_init_key_window(&prefix,
                                                      master_key,
                                                      total_rounds,
                                                      0u,
                                                      start_round)) {
                        return 0;
                    }
                    state = beanie_exact_encrypt_block(&prefix, state);
                }
                state = beanie_exact_encrypt_block(&window, state);
                if (end_round < total_rounds) {
                    if (!beanie_exact_init_key_window(&suffix,
                                                      master_key,
                                                      total_rounds,
                                                      end_round,
                                                      total_rounds - end_round)) {
                        return 0;
                    }
                    state = beanie_exact_encrypt_block(&suffix, state);
                }
                if (state != beanie_exact_encrypt_block(&full, plaintext) ||
                    beanie_exact_decrypt_block(&window,
                                               beanie_exact_encrypt_block(&window, plaintext)) != plaintext) {
                    fprintf(stderr, "key-window execution mismatch at total=%u start=%u rounds=%u\n",
                            total_rounds,
                            start_round,
                            rounds);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_ushape_windows(const uint8_t master_key[BEANIE_EXACT_KEY_BYTES]) {
    static const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES] = {1};
    const uint8_t* tweak_T1 = master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES;
    static const uint32_t points[] = {0u, 1u, UINT32_MAX, UINT32_C(0x12345678)};
    unsigned int total, r1, r2;

    for (total = 1u; total <= BEANIE_EXACT_MAX_ROUNDS; ++total) {
        beanie_exact_key_t full_fwd, full_bwd;
        if (!beanie_exact_init_key_kt(&full_fwd, master_key, tweak_T1, total) ||
            !beanie_exact_init_key_kt(&full_bwd, master_key, tweak_T2, total)) return 0;
        for (r1 = 1u; r1 <= total; ++r1) {
            for (r2 = 1u; r2 <= total; ++r2) {
                beanie_exact_ushape_key_t window, inverse;
                size_t p;
                if (!beanie_exact_ushape_init_key_window(&window, master_key, tweak_T1, tweak_T2,
                                                         total, r1, r2) ||
                    window.forward.rounds != r1 || window.backward.rounds != r2 ||
                    !window.forward.has_final_round || !window.backward.has_final_round ||
                    memcmp(window.forward.round_keys, full_fwd.round_keys + total - r1,
                           (r1 + 1u) * sizeof(uint32_t)) != 0 ||
                    memcmp(window.backward.round_keys, full_bwd.round_keys + total - r2,
                           (r2 + 1u) * sizeof(uint32_t)) != 0) {
                    fprintf(stderr, "U-shape suffix keys mismatch: N=%u R1=%u R2=%u\n", total, r1, r2);
                    return 0;
                }
                if (total == BEANIE_EXACT_DEFAULT_TOTAL_ROUNDS) {
                    beanie_exact_ushape_key_t default_window;
                    if (!beanie_exact_ushape_init_key(&default_window, master_key, tweak_T1, tweak_T2,
                                                       r1, r2) ||
                        memcmp(&window, &default_window, sizeof(window)) != 0) return 0;
                }
                beanie_exact_ushape_invert(&window, &inverse);
                for (p = 0u; p < sizeof(points) / sizeof(points[0]); ++p) {
                    if (beanie_exact_ushape_apply(&inverse,
                            beanie_exact_ushape_apply(&window, points[p])) != points[p]) return 0;
                }
            }
        }
    }
    /* These used to pass an unsigned-underflow check and read outside the
       full key array. Reject them without modifying the destination. */
    {
        beanie_exact_key_t invalid;
        beanie_exact_ushape_key_t invalid_u, sentinel;
        memset(&invalid_u, 0xa5, sizeof(invalid_u));
        sentinel = invalid_u;
        if (beanie_exact_init_key_window(&invalid, master_key, 5u, 0u, 6u) ||
            beanie_exact_init_key_window(&invalid, master_key, 5u, 0u, UINT_MAX) ||
            beanie_exact_init_key_window(&invalid, master_key, 5u, UINT_MAX, 1u) ||
            beanie_exact_ushape_init_key(&invalid_u, master_key, tweak_T1, tweak_T2, 6u, 2u) ||
            beanie_exact_ushape_init_key(&invalid_u, master_key, tweak_T1, tweak_T2, 2u, 6u) ||
            beanie_exact_ushape_init_key_window(&invalid_u, master_key, tweak_T1, tweak_T2, 5u, 0u, 2u) ||
            beanie_exact_ushape_init_key_window(&invalid_u, master_key, tweak_T1, tweak_T2, 5u, 2u, UINT_MAX) ||
            beanie_exact_ushape_init_key_window(&invalid_u, master_key, tweak_T1, tweak_T2, 0u, 1u, 1u) ||
            beanie_exact_ushape_init_key_window(&invalid_u, master_key, tweak_T1, tweak_T2, 10u, 1u, 1u) ||
            beanie_exact_ushape_init_key_window(&invalid_u, master_key, tweak_T1, NULL, 5u, 2u, 3u) ||
            memcmp(&invalid_u, &sentinel, sizeof(invalid_u)) != 0) return 0;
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
    if (!check_true("absolute key windows", check_key_windows(kReferenceKey))) {
        return 1;
    }
    if (!check_true("U-shape full-schedule suffix windows", check_ushape_windows(kReferenceKey))) {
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

    /* U-shape attacker model: U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)). */
    {
        static const uint8_t kZeroTweak[BEANIE_EXACT_TWEAKEY_HALF_BYTES] = {0};
        const uint8_t* key_K = kReferenceKey;
        const uint8_t* tweak_T1 = kReferenceKey + BEANIE_EXACT_TWEAKEY_HALF_BYTES;
        beanie_exact_ushape_key_t ushape;

        /* Same tweak on both branches must cancel out: decrypting an
           encryption performed with an identical schedule is the identity. */
        if (!check_true("ushape init (T1 == T2)",
                        beanie_exact_ushape_init_key_window(&ushape, key_K, tweak_T1, tweak_T1, 6u, 6u, 6u))) {
            return 1;
        }
        if (!check_equal_u32("ushape identity when T1 == T2, R1 == R2",
                             beanie_exact_ushape_apply(&ushape, tv2_plaintext),
                             tv2_plaintext)) {
            return 1;
        }

        /* Distinct tweaks, equal round counts: the midpoint (the
           intermediate ciphertext C' the U-shape attacker never observes
           directly) must equal the plain TV2 encryption, and the final
           output must match manually composing the two single-key
           primitives. */
        if (!check_true("ushape init (T1 != T2, R1 == R2)",
                        beanie_exact_ushape_init_key_window(&ushape, key_K, tweak_T1, kZeroTweak, 6u, 6u, 6u))) {
            return 1;
        }
        if (!check_equal_u32("ushape midpoint matches single-key encrypt",
                             beanie_exact_ushape_midpoint(&ushape, tv2_plaintext),
                             tv2_ciphertext)) {
            return 1;
        }
        {
            beanie_exact_key_t sched_fwd;
            beanie_exact_key_t sched_bwd;
            uint32_t expected;

            if (!beanie_exact_init_key_kt(&sched_fwd, key_K, tweak_T1, 6u) ||
                !beanie_exact_init_key_kt(&sched_bwd, key_K, kZeroTweak, 6u)) {
                return 1;
            }
            expected = beanie_exact_decrypt_block(&sched_bwd,
                                                  beanie_exact_encrypt_block(&sched_fwd, tv2_plaintext));
            if (!check_equal_u32("ushape apply matches manual composition (R1 == R2)",
                                 beanie_exact_ushape_apply(&ushape, tv2_plaintext),
                                 expected)) {
                return 1;
            }
        }

        /* Distinct tweaks and distinct round counts (R1 != R2). */
        if (!check_true("ushape init (T1 != T2, R1 != R2)",
                        beanie_exact_ushape_init_key_window(&ushape, key_K, tweak_T1, kZeroTweak, 7u, 5u, 7u))) {
            return 1;
        }
        {
            beanie_exact_key_t sched_fwd;
            beanie_exact_key_t sched_bwd;
            uint32_t expected;

            if (!beanie_exact_init_key_window_kt(&sched_fwd, key_K, tweak_T1, 7u, 2u, 5u) ||
                !beanie_exact_init_key_kt(&sched_bwd, key_K, kZeroTweak, 7u)) {
                return 1;
            }
            expected = beanie_exact_decrypt_block(&sched_bwd,
                                                  beanie_exact_encrypt_block(&sched_fwd, tv2_plaintext));
            if (!check_equal_u32("ushape apply matches manual composition (R1 != R2)",
                                 beanie_exact_ushape_apply(&ushape, tv2_plaintext),
                                 expected)) {
                return 1;
            }
        }

        /* beanie_exact_ushape_invert() must produce the functional inverse:
           applying it to U(P) must recover P, both via a separate output
           struct and via in-place (aliased) inversion. */
        {
            beanie_exact_ushape_key_t inverted;
            beanie_exact_ushape_key_t aliased;
            const uint32_t mid_ct = beanie_exact_ushape_apply(&ushape, tv2_plaintext);

            beanie_exact_ushape_invert(&ushape, &inverted);
            if (!check_equal_u32("ushape invert (separate struct) recovers plaintext",
                                 beanie_exact_ushape_apply(&inverted, mid_ct),
                                 tv2_plaintext)) {
                return 1;
            }

            aliased = ushape;
            beanie_exact_ushape_invert(&aliased, &aliased);
            if (!check_equal_u32("ushape invert (in-place/aliased) recovers plaintext",
                                 beanie_exact_ushape_apply(&aliased, mid_ct),
                                 tv2_plaintext)) {
                return 1;
            }
        }

        /* Out-of-range round counts on either branch must be rejected. */
        if (!check_true("ushape rejects invalid R1",
                        !beanie_exact_ushape_init_key(&ushape, key_K, tweak_T1, kZeroTweak,
                                                      BEANIE_EXACT_MAX_ROUNDS + 1u, 6u))) {
            return 1;
        }
        if (!check_true("ushape rejects invalid R2",
                        !beanie_exact_ushape_init_key(&ushape, key_K, tweak_T1, kZeroTweak,
                                                      6u, BEANIE_EXACT_MIN_ROUNDS - 1u))) {
            return 1;
        }

        if (!check_true("ushape init for cube XOR",
                        beanie_exact_ushape_init_key_window(&ushape, key_K, tweak_T1, kZeroTweak, 7u, 5u, 7u))) {
            return 1;
        }
        {
            const uint32_t cube_base = UINT32_C(0x00000100);
            const uint32_t cube_mask = UINT32_C(0x0000000f);
            uint32_t reference_output_xor = 0u;
            uint32_t cpu_output_xor;
            unsigned int cube_index;

            for (cube_index = 0u; cube_index < 16u; ++cube_index) {
                reference_output_xor ^= beanie_exact_ushape_apply(&ushape, cube_base ^ cube_index);
            }
            if (!check_true("ushape cube XOR API",
                            beanie_exact_ushape_cube_output_xor(&ushape,
                                                                cube_base,
                                                                cube_mask,
                                                                &cpu_output_xor) == FWHT_SUCCESS) ||
                !check_equal_u32("ushape cube XOR matches reference",
                                 cpu_output_xor,
                                 reference_output_xor)) {
                return 1;
            }
            if (fwht_has_gpu()) {
                uint32_t gpu_output_xor;

                if (!check_true("ushape GPU cube XOR API",
                                beanie_exact_ushape_gpu_cube_output_xor(&ushape,
                                                                        cube_base,
                                                                        cube_mask,
                                                                        &gpu_output_xor,
                                                                        0) == FWHT_SUCCESS) ||
                    !check_equal_u32("ushape GPU cube XOR matches CPU",
                                     gpu_output_xor,
                                     cpu_output_xor)) {
                    return 1;
                }
            } else {
                uint32_t unavailable_output_xor;

                if (!check_true("ushape GPU cube XOR unavailable",
                                beanie_exact_ushape_gpu_cube_output_xor(&ushape,
                                                                        cube_base,
                                                                        cube_mask,
                                                                        &unavailable_output_xor,
                                                                        0) == FWHT_ERROR_BACKEND_UNAVAILABLE)) {
                    return 1;
                }
            }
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
