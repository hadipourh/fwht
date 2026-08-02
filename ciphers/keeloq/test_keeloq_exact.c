#include "keeloq_exact.h"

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

static uint32_t cube_output_xor_reference(const keeloq_exact_key_t* schedule,
                                          uint32_t cube_base,
                                          uint32_t cube_mask) {
    uint32_t output_xor = 0u;
    uint32_t subset = cube_mask;

    for (;;) {
        output_xor ^= keeloq_exact_encrypt_block(schedule, cube_base | subset);
        if (subset == 0u) {
            break;
        }
        subset = (subset - 1u) & cube_mask;
    }
    return output_xor;
}

int main(void) {
    /* Full 528-round vectors published with hadipourh/KeeLoq. */
    static const uint8_t kReferenceKey[KEELOQ_EXACT_KEY_BYTES] = {
        0x49, 0xd9, 0x9f, 0xb7, 0x01, 0x67, 0xec, 0x5c
    };
    const uint32_t reference_plaintext = UINT32_C(0xf741e2db);
    const uint32_t reference_ciphertext = UINT32_C(0xe44f4cdf);
    keeloq_exact_key_t key_from_bytes;
    keeloq_exact_key_t key_from_u64;
    uint32_t selectors[528];
    size_t selector_count;
    size_t index;

    if (!check_true("init key from bytes",
                    keeloq_exact_init_key(&key_from_bytes, kReferenceKey, KEELOQ_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("init key from le64",
                    keeloq_exact_init_key_le64(&key_from_u64,
                                                UINT64_C(0x5cec6701b79fd949),
                                                KEELOQ_EXACT_MAX_ROUNDS))) {
        return 1;
    }
    if (!check_true("key schedule equality",
                    memcmp(&key_from_bytes, &key_from_u64, sizeof(key_from_bytes)) == 0)) {
        return 1;
    }

    if (!check_equal_u32("KeeLoq encrypt",
                         keeloq_exact_encrypt_block(&key_from_bytes, reference_plaintext),
                         reference_ciphertext)) {
        return 1;
    }
    if (!check_equal_u32("KeeLoq decrypt",
                         keeloq_exact_decrypt_block(&key_from_bytes, reference_ciphertext),
                         reference_plaintext)) {
        return 1;
    }
    if (!check_equal_u32("KeeLoq second vector",
                         keeloq_exact_encrypt_block(&key_from_bytes, UINT32_C(0x0ca69b92)),
                         UINT32_C(0xa6ac0ea2))) {
        return 1;
    }

    {
        const uint32_t cube_base = UINT32_C(0x00804000);
        const uint32_t cube_mask = UINT32_C(0x40010005);
        uint32_t output_xor;

        if (keeloq_exact_cube_output_xor(&key_from_bytes,
                                          cube_base,
                                          cube_mask,
                                          &output_xor) != FWHT_SUCCESS ||
            !check_equal_u32("cube output XOR",
                             output_xor,
                             cube_output_xor_reference(&key_from_bytes, cube_base, cube_mask))) {
            return 1;
        }
        if (fwht_has_gpu()) {
            uint32_t gpu_output_xor = 0u;
            if (keeloq_exact_gpu_cube_output_xor(&key_from_bytes,
                                                  cube_base,
                                                  cube_mask,
                                                  &gpu_output_xor,
                                                  0) != FWHT_SUCCESS ||
                !check_equal_u32("GPU cube output XOR", gpu_output_xor, output_xor)) {
                return 1;
            }
        }
        if (keeloq_exact_cube_output_xor(&key_from_bytes,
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
        keeloq_exact_key_t sched;

        for (rounds = 1u; rounds <= KEELOQ_EXACT_MAX_ROUNDS; ++rounds) {
            char label[64];
            uint32_t ct;
            uint32_t pt;

            if (!check_true("rounds_supported", keeloq_exact_rounds_supported(rounds))) {
                return 1;
            }
            if (!keeloq_exact_init_key(&sched, kReferenceKey, rounds)) {
                fprintf(stderr, "init_key failed for rounds=%u\n", rounds);
                return 1;
            }
            ct = keeloq_exact_encrypt_block(&sched, reference_plaintext);
            pt = keeloq_exact_decrypt_block(&sched, ct);
            snprintf(label, sizeof(label), "encrypt/decrypt roundtrip rounds=%u", rounds);
            if (!check_equal_u32(label, pt, reference_plaintext)) {
                return 1;
            }
        }
    }

    /* Verify that different round counts produce distinct ciphertexts. */
    {
        keeloq_exact_key_t sched1;
        keeloq_exact_key_t sched2;

        if (!keeloq_exact_init_key(&sched1, kReferenceKey, 8u)) {
            return 1;
        }
        if (!keeloq_exact_init_key(&sched2, kReferenceKey, 16u)) {
            return 1;
        }
        if (!check_true("distinct ciphertexts for different round counts",
                        keeloq_exact_encrypt_block(&sched1, reference_plaintext) !=
                        keeloq_exact_encrypt_block(&sched2, reference_plaintext))) {
            return 1;
        }
    }

    /* Hamming-weight selector enumeration. */
    selector_count = keeloq_exact_enumerate_hamming_weight_one_two(selectors, 528u);
    if (!check_true("selector count", selector_count == keeloq_exact_hamming_weight_one_two_count())) {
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

        if (!check_true("selector weight", keeloq_exact_has_hamming_weight_one_or_two(selectors[index]))) {
            return 1;
        }
        for (other_index = index + 1u; other_index < selector_count; ++other_index) {
            if (!check_true("selector uniqueness", selectors[index] != selectors[other_index])) {
                return 1;
            }
        }
    }

    if (!check_true("domain size", keeloq_exact_domain_size() == (((size_t)1) << 32))) {
        return 1;
    }
    if (!check_true("codebook bytes",
                    keeloq_exact_required_codebook_bytes() == ((((size_t)1) << 32) * sizeof(uint32_t)))) {
        return 1;
    }
    if (!check_true("spectrum bytes",
                    keeloq_exact_required_spectrum_bytes() == ((((size_t)1) << 32) * sizeof(double)))) {
        return 1;
    }

    puts("keeloq_exact self-test passed");
    return 0;
}
