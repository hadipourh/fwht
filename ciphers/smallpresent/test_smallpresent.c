#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fwht.h"
#include "smallpresent.h"

typedef struct {
    unsigned int ns;
    unsigned int rounds;
    uint8_t key[SMALLPRESENT_KEY_BYTES];
    uint64_t plaintext;
    uint64_t ciphertext;
} smallpresent_test_vector_t;

static unsigned int smallpresent_test_parity(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_parity(value);
#else
    unsigned int result = 0u;

    while (value != 0u) {
        result ^= value & 1u;
        value >>= 1u;
    }
    return result;
#endif
}

static int smallpresent_test_exact_linear_coefficient(const uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    smallpresent_schedule_t schedule;
    double spectrum[UINT32_C(1) << 8u];
    const uint32_t fixed_output_mask = UINT32_C(0x01);
    const uint32_t free_input_mask = UINT32_C(0x53);
    int direct_sum = 0;
    size_t point;

    if (!smallpresent_init_schedule(&schedule, key, 2u, 3u)) {
        return 0;
    }
    for (point = 0u; point < sizeof(spectrum) / sizeof(spectrum[0]); ++point) {
        const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, point);

        spectrum[point] = smallpresent_test_parity(ciphertext & fixed_output_mask) ? -1.0 : 1.0;
        direct_sum += smallpresent_test_parity(((uint32_t)point & free_input_mask) ^
                                               (ciphertext & fixed_output_mask)) ? -1 : 1;
    }
    if (fwht_f64_backend(spectrum,
                         sizeof(spectrum) / sizeof(spectrum[0]),
                         FWHT_BACKEND_CPU) != FWHT_SUCCESS) {
        return 0;
    }
    return fabs(spectrum[free_input_mask] / 256.0 - (double)direct_sum / 256.0) < 1e-12;
}

static int smallpresent_test_exact_inverse_linear_coefficient(const uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    smallpresent_schedule_t schedule;
    double spectrum[UINT32_C(1) << 8u];
    const uint32_t fixed_input_mask = UINT32_C(0x80);
    const uint32_t free_output_mask = UINT32_C(0x2d);
    int direct_sum = 0;
    size_t point;

    if (!smallpresent_init_schedule(&schedule, key, 2u, 3u)) {
        return 0;
    }
    for (point = 0u; point < sizeof(spectrum) / sizeof(spectrum[0]); ++point) {
        const uint32_t plaintext = (uint32_t)smallpresent_decrypt_block(&schedule, point);

        spectrum[point] = smallpresent_test_parity(plaintext & fixed_input_mask) ? -1.0 : 1.0;
        direct_sum += smallpresent_test_parity((plaintext & fixed_input_mask) ^
                                               ((uint32_t)point & free_output_mask)) ? -1 : 1;
    }
    if (fwht_f64_backend(spectrum,
                         sizeof(spectrum) / sizeof(spectrum[0]),
                         FWHT_BACKEND_CPU) != FWHT_SUCCESS) {
        return 0;
    }
    return fabs(spectrum[free_output_mask] / 256.0 - (double)direct_sum / 256.0) < 1e-12;
}

static int smallpresent_test_exact_dl_coefficients(const uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    smallpresent_schedule_t schedule;
    double spectrum[UINT32_C(1) << 8u] = {0};
    const uint32_t input_difference = UINT32_C(0x13);
    const uint32_t output_mask = UINT32_C(0x56);
    const uint32_t output_difference = UINT32_C(0xa4);
    const uint32_t input_mask = UINT32_C(0x29);
    int forward_direct_sum = 0;
    int inverse_direct_sum = 0;
    size_t point;

    if (!smallpresent_init_schedule(&schedule, key, 2u, 3u)) {
        return 0;
    }
    for (point = 0u; point < sizeof(spectrum) / sizeof(spectrum[0]); ++point) {
        const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, point);
        const uint32_t paired_ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, point ^ input_difference);

        spectrum[ciphertext ^ paired_ciphertext] += 1.0;
        forward_direct_sum += smallpresent_test_parity((ciphertext ^ paired_ciphertext) & output_mask) ? -1 : 1;
    }
    if (fwht_f64_backend(spectrum,
                         sizeof(spectrum) / sizeof(spectrum[0]),
                         FWHT_BACKEND_CPU) != FWHT_SUCCESS ||
        spectrum[output_mask] != (double)forward_direct_sum) {
        return 0;
    }
    memset(spectrum, 0, sizeof(spectrum));
    for (point = 0u; point < sizeof(spectrum) / sizeof(spectrum[0]); ++point) {
        const uint32_t plaintext = (uint32_t)smallpresent_decrypt_block(&schedule, point);
        const uint32_t paired_plaintext = (uint32_t)smallpresent_decrypt_block(&schedule, point ^ output_difference);

        spectrum[plaintext ^ paired_plaintext] += 1.0;
        inverse_direct_sum += smallpresent_test_parity((plaintext ^ paired_plaintext) & input_mask) ? -1 : 1;
    }
    if (fwht_f64_backend(spectrum,
                         sizeof(spectrum) / sizeof(spectrum[0]),
                         FWHT_BACKEND_CPU) != FWHT_SUCCESS ||
        spectrum[input_mask] != (double)inverse_direct_sum) {
        return 0;
    }
    return 1;
}

static int smallpresent_test_boomerang_linear_coefficients(const uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    smallpresent_schedule_t schedule;
    double spectrum[UINT32_C(1) << 8u] = {0};
    const uint32_t input_difference = UINT32_C(0x13);
    const uint32_t output_difference = UINT32_C(0x56);
    const uint32_t return_error_mask = UINT32_C(0x29);
    int direct_sum = 0;
    size_t point;

    if (!smallpresent_init_schedule(&schedule, key, 2u, 3u)) {
        return 0;
    }
    for (point = 0u; point < sizeof(spectrum) / sizeof(spectrum[0]); ++point) {
        const uint32_t paired_point = (uint32_t)point ^ input_difference;
        const uint32_t return_error = (uint32_t)(
            smallpresent_decrypt_block(&schedule,
                                       smallpresent_encrypt_block(&schedule, point) ^ output_difference) ^
            smallpresent_decrypt_block(&schedule,
                                       smallpresent_encrypt_block(&schedule, paired_point) ^ output_difference) ^
            input_difference);

        if (return_error != (uint32_t)(
                smallpresent_decrypt_block(&schedule,
                                           smallpresent_encrypt_block(&schedule, paired_point) ^ output_difference) ^
                smallpresent_decrypt_block(&schedule,
                                           smallpresent_encrypt_block(&schedule, point) ^ output_difference) ^
                input_difference)) {
            return 0;
        }
        spectrum[return_error] += 1.0;
        direct_sum += smallpresent_test_parity(return_error & return_error_mask) ? -1 : 1;
    }
    if (fwht_f64_backend(spectrum,
                         sizeof(spectrum) / sizeof(spectrum[0]),
                         FWHT_BACKEND_CPU) != FWHT_SUCCESS) {
        return 0;
    }
    return spectrum[return_error_mask] == (double)direct_sum;
}

static int smallpresent_test_zero_linear_survivors(void) {
    static const uint8_t keys[][SMALLPRESENT_KEY_BYTES] = {
        {0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu, 0x01u, 0x23u},
        {0xfeu, 0xdcu, 0xbau, 0x98u, 0x76u, 0x54u, 0x32u, 0x10u, 0xfeu, 0xdcu}
    };
    double spectrum[UINT32_C(1) << 8u];
    uint64_t zero_survivors[8][4];
    size_t key_index;
    unsigned int selector_index;
    unsigned int word_index;

    for (selector_index = 0u; selector_index < 8u; ++selector_index) {
        for (word_index = 0u; word_index < 4u; ++word_index) {
            zero_survivors[selector_index][word_index] = UINT64_MAX;
        }
    }
    for (key_index = 0u; key_index < sizeof(keys) / sizeof(keys[0]); ++key_index) {
        smallpresent_schedule_t schedule;

        if (!smallpresent_init_schedule(&schedule, keys[key_index], 2u, 3u)) {
            return 0;
        }
        for (selector_index = 0u; selector_index < 8u; ++selector_index) {
            const uint32_t fixed_output_mask = UINT32_C(1) << selector_index;
            unsigned int plaintext;
            unsigned int free_input_mask;

            for (plaintext = 0u; plaintext < UINT32_C(1) << 8u; ++plaintext) {
                const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, plaintext);

                spectrum[plaintext] = smallpresent_test_parity(ciphertext & fixed_output_mask) ? -1.0 : 1.0;
            }
            if (fwht_f64_backend(spectrum,
                                 sizeof(spectrum) / sizeof(spectrum[0]),
                                 FWHT_BACKEND_CPU) != FWHT_SUCCESS) {
                return 0;
            }
            for (free_input_mask = 0u; free_input_mask < UINT32_C(1) << 8u; ++free_input_mask) {
                int direct_sum = 0;

                for (plaintext = 0u; plaintext < UINT32_C(1) << 8u; ++plaintext) {
                    const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, plaintext);

                    direct_sum += smallpresent_test_parity((plaintext & free_input_mask) ^
                                                           (ciphertext & fixed_output_mask)) ? -1 : 1;
                }
                if (spectrum[free_input_mask] != (double)direct_sum) {
                    return 0;
                }
                if (direct_sum != 0) {
                    zero_survivors[selector_index][free_input_mask >> 6u] &=
                        ~(UINT64_C(1) << (free_input_mask & 63u));
                }
            }
        }
    }
    for (selector_index = 0u; selector_index < 8u; ++selector_index) {
        const uint32_t fixed_output_mask = UINT32_C(1) << selector_index;
        unsigned int free_input_mask;

        for (free_input_mask = 1u; free_input_mask < UINT32_C(1) << 8u; ++free_input_mask) {
            int zero_for_all_keys = 1;

            for (key_index = 0u; key_index < sizeof(keys) / sizeof(keys[0]); ++key_index) {
                smallpresent_schedule_t schedule;
                int direct_sum = 0;
                unsigned int plaintext;

                if (!smallpresent_init_schedule(&schedule, keys[key_index], 2u, 3u)) {
                    return 0;
                }
                for (plaintext = 0u; plaintext < UINT32_C(1) << 8u; ++plaintext) {
                    const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, plaintext);

                    direct_sum += smallpresent_test_parity((plaintext & free_input_mask) ^
                                                           (ciphertext & fixed_output_mask)) ? -1 : 1;
                }
                if (direct_sum != 0) {
                    zero_for_all_keys = 0;
                    break;
                }
            }
            if (((zero_survivors[selector_index][free_input_mask >> 6u] >>
                  (free_input_mask & 63u)) & 1u) != (unsigned int)zero_for_all_keys) {
                return 0;
            }
        }
    }
    return 1;
}

static int smallpresent_test_small_domain_permutations(void) {
    static const uint8_t keys[][SMALLPRESENT_KEY_BYTES] = {
        {0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu, 0x01u, 0x23u},
        {0xfeu, 0xdcu, 0xbau, 0x98u, 0x76u, 0x54u, 0x32u, 0x10u, 0xfeu, 0xdcu}
    };
    size_t key_index;
    unsigned int rounds;

    for (key_index = 0u; key_index < sizeof(keys) / sizeof(keys[0]); ++key_index) {
        for (rounds = 1u; rounds <= 10u; ++rounds) {
            smallpresent_schedule_t schedule;
            uint8_t seen[UINT32_C(1) << 8u] = {0};
            unsigned int plaintext;

            if (!smallpresent_init_schedule(&schedule, keys[key_index], 2u, rounds)) {
                return 0;
            }
            for (plaintext = 0u; plaintext < UINT32_C(1) << 8u; ++plaintext) {
                const uint64_t ciphertext = smallpresent_encrypt_block(&schedule, plaintext);

                if (ciphertext >= sizeof(seen) || seen[ciphertext] != 0u ||
                    smallpresent_decrypt_block(&schedule, ciphertext) != plaintext) {
                    return 0;
                }
                seen[ciphertext] = 1u;
            }
        }
    }
    return 1;
}

int main(void) {
    static const smallpresent_test_vector_t vectors[] = {
        {2u, 10u, {0}, 0u, UINT32_C(0x0b)},
        {4u, 10u, {0}, 0u, UINT32_C(0xb3f4)},
        {8u, 10u, {0}, 0u, UINT32_C(0xa7aa2a57)},
        {16u, 10u, {0}, 0u, UINT64_C(0x89ebc42d4c284e01)},
        {16u, 31u, {0}, 0u, UINT64_C(0x5579c1387b228445)},
        {16u, 31u, {0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu},
         0u, UINT64_C(0xe72c46c0f5945049)},
        {16u, 31u, {0}, UINT64_C(0xffffffffffffffff), UINT64_C(0xa112ffc72f68417b)},
        {16u, 31u, {0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu, 0xffu},
         UINT64_C(0xffffffffffffffff), UINT64_C(0x3333dcd3213210d2)}
    };
    const uint8_t zero_key[SMALLPRESENT_KEY_BYTES] = {0};
    size_t index;

    if (smallpresent_block_mask(0u) != 0u ||
        smallpresent_block_mask(2u) != UINT32_C(0xff) ||
        smallpresent_block_mask(16u) != UINT64_MAX ||
        smallpresent_block_mask(17u) != 0u ||
        smallpresent_domain_size(2u) != (size_t)(UINT32_C(1) << 8u) ||
        smallpresent_domain_size(8u) != 0u) {
        fputs("SmallPRESENT bounds helper mismatch\n", stderr);
        return 1;
    }
    for (index = 0u; index < sizeof(vectors) / sizeof(vectors[0]); ++index) {
        smallpresent_schedule_t schedule;
        uint64_t ciphertext;

        if (!smallpresent_init_schedule(&schedule,
                                        vectors[index].key,
                                        vectors[index].ns,
                                        vectors[index].rounds)) {
            fputs("unable to initialize SmallPRESENT schedule\n", stderr);
            return 1;
        }
        ciphertext = smallpresent_encrypt_block(&schedule, vectors[index].plaintext);
        if (ciphertext != vectors[index].ciphertext ||
            smallpresent_decrypt_block(&schedule, ciphertext) != vectors[index].plaintext) {
            fprintf(stderr,
                    "SmallPRESENT-%u/%u vector mismatch: got 0x%016" PRIx64 ", expected 0x%016" PRIx64 "\n",
                    vectors[index].ns,
                    vectors[index].rounds,
                    ciphertext,
                    vectors[index].ciphertext);
            return 1;
        }
    }
    if (!smallpresent_test_exact_linear_coefficient(zero_key)) {
        fputs("SmallPRESENT exact linear coefficient mismatch\n", stderr);
        return 1;
    }
    if (!smallpresent_test_exact_inverse_linear_coefficient(zero_key)) {
        fputs("SmallPRESENT exact inverse linear coefficient mismatch\n", stderr);
        return 1;
    }
    if (!smallpresent_test_exact_dl_coefficients(zero_key)) {
        fputs("SmallPRESENT exact differential-linear coefficient mismatch\n", stderr);
        return 1;
    }
    if (!smallpresent_test_boomerang_linear_coefficients(zero_key)) {
        fputs("SmallPRESENT boomerang-linear coefficient mismatch\n", stderr);
        return 1;
    }
    if (!smallpresent_test_zero_linear_survivors()) {
        fputs("SmallPRESENT zero-linear survivor mismatch\n", stderr);
        return 1;
    }
    if (!smallpresent_test_small_domain_permutations()) {
        fputs("SmallPRESENT-2 permutation or decryption mismatch\n", stderr);
        return 1;
    }
    puts("SmallPRESENT specification and PRESENT-80 vectors passed");
    return 0;
}