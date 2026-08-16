#include "chilow32_exact.h"

#include "blackbox/src/chilow_core.h"

#include <stdint.h>
#include <stdio.h>

static int check_equal_u32(const char* label, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
        fprintf(stderr, "%s mismatch: got 0x%08x, expected 0x%08x\n", label, actual, expected);
        return 0;
    }
    return 1;
}

static uint32_t specialized_chi15(uint32_t value) {
    const uint32_t rotate_right_one = ((value >> 1u) | (value << 14u)) & UINT32_C(0x7fff);
    const uint32_t rotate_right_two = ((value >> 2u) | (value << 13u)) & UINT32_C(0x7fff);

    return (value ^ ((~rotate_right_one) & rotate_right_two)) & UINT32_C(0x7fff);
}

static uint32_t specialized_chi17(uint32_t value) {
    const uint32_t rotate_right_one = ((value >> 1u) | (value << 16u)) & UINT32_C(0x1ffff);
    const uint32_t rotate_right_two = ((value >> 2u) | (value << 15u)) & UINT32_C(0x1ffff);

    return (value ^ ((~rotate_right_one) & rotate_right_two)) & UINT32_C(0x1ffff);
}

static uint32_t specialized_chichi(uint32_t input) {
    const uint32_t lower = specialized_chi15(input & UINT32_C(0x7fff));
    const uint32_t upper = specialized_chi17((input >> 15u) & UINT32_C(0x1ffff));
    uint32_t linear_mix = 0u;

    linear_mix |= (((input >> 16u) ^ (input >> 13u)) & 1u) << 13u;
    linear_mix |= (((input >> 15u) ^ (input >> 14u)) & 1u) << 14u;
    linear_mix |= (((input >> 13u) ^ (input >> 15u) ^ (input >> 16u)) & 1u) << 15u;
    linear_mix |= (((input >> 16u) ^ (input >> 14u)) & 1u) << 16u;
    return ((upper << 15u) | lower) ^ linear_mix;
}

static uint32_t specialized_decrypt(const chilow32_exact_key_t* schedule,
                                    uint32_t ciphertext) {
    uint32_t state = ciphertext ^ schedule->initial_key_xor;
    unsigned int round;

    for (round = 0u; round < schedule->rounds; ++round) {
        state = chilow_apply_linear32(specialized_chichi(state), schedule->linear_matrix);
        state ^= schedule->round_injections[round];
    }
    return state;
}

static uint32_t cube_output_xor_reference(const chilow32_exact_key_t* schedule,
                                          uint32_t cube_base,
                                          uint32_t cube_mask) {
    uint32_t output_xor = 0u;
    uint32_t subset = cube_mask;

    for (;;) {
        output_xor ^= chilow32_exact_decrypt_block(schedule, cube_base | subset);
        if (subset == 0u) {
            return output_xor;
        }
        subset = (subset - 1u) & cube_mask;
    }
}

int main(void) {
    ChilowDataEnvironment environment;
    chilow32_exact_context_t context;
    uint64_t sample;

    if (!chilow_data_environment_init(&environment) || !chilow32_exact_context_init(&context)) {
        fputs("could not initialize ChiLow reference environment\n", stderr);
        return 1;
    }
    if (chilow32_exact_rounds_supported(0u) ||
        chilow32_exact_rounds_supported(CHILOW32_EXACT_MAX_ROUNDS + 1u)) {
        fputs("invalid round count accepted\n", stderr);
        chilow_data_environment_release(&environment);
        return 1;
    }
    {
        chilow32_exact_key_t schedule;
        uint32_t output_xor;
        const uint32_t cube_base = UINT32_C(0x00804000);
        const uint32_t cube_mask = UINT32_C(0x0001000f);

        if (!chilow32_exact_init_key(&schedule,
                                     UINT64_C(0xfedcba9876543210),
                                     UINT64_C(0x7766554433221100),
                                     UINT64_C(0x0011223344556677),
                                     5u) ||
            chilow32_exact_cube_output_xor(&schedule, cube_base, cube_mask, &output_xor) != FWHT_SUCCESS ||
            !check_equal_u32("ChiLow-32 cube output XOR",
                             output_xor,
                             cube_output_xor_reference(&schedule, cube_base, cube_mask))) {
            chilow32_exact_context_release(&context);
            chilow_data_environment_release(&environment);
            return 1;
        }
#ifdef USE_CUDA
        if (fwht_has_gpu()) {
            uint32_t gpu_output_xor;

            if (chilow32_exact_gpu_cube_output_xor(&schedule,
                                                    cube_base,
                                                    cube_mask,
                                                    &gpu_output_xor,
                                                    0) != FWHT_SUCCESS ||
                !check_equal_u32("ChiLow-32 GPU cube output XOR", gpu_output_xor, output_xor)) {
                chilow32_exact_context_release(&context);
                chilow_data_environment_release(&environment);
                return 1;
            }
        }
#endif
    }

    for (sample = 0u; sample < 64u; ++sample) {
        const uint64_t key_high = UINT64_C(0xfedcba9876543210) ^
            (sample * UINT64_C(0xd1b54a32d192ed03));
        const uint64_t key_low = UINT64_C(0x7766554433221100) ^
            (sample * UINT64_C(0x94d049bb133111eb));
        const uint64_t tweak = UINT64_C(0x0011223344556677) ^
            (sample * UINT64_C(0xbf58476d1ce4e5b9));
        const ChilowU128 key = chilow_make_key(key_high, key_low);
        ChilowDataPlan plan;
        unsigned int rounds;

        if (!chilow_data_plan_init(&environment, &plan, 32, key, tweak)) {
            fputs("could not initialize ChiLow reference plan\n", stderr);
            chilow_data_environment_release(&environment);
            return 1;
        }
        for (rounds = 1u; rounds <= CHILOW32_EXACT_MAX_ROUNDS; ++rounds) {
            chilow32_exact_key_t schedule;
            const uint32_t ciphertext = (uint32_t)(sample * UINT64_C(0x9e3779b9));
            const uint32_t expected = (uint32_t)chilow_data_forward(&environment,
                                                                      &plan,
                                                                      ciphertext,
                                                                      rounds);
            uint32_t generated_ciphertext = ciphertext;
            unsigned int input_index;

            if (!chilow32_exact_init_key(&schedule, key_high, key_low, tweak, rounds) ||
                !check_equal_u32("ChiLow-32 direct decryption path",
                                 chilow32_exact_decrypt_block(&schedule, ciphertext),
                                 expected) ||
                !check_equal_u32("ChiLow-32 inverse decryption path",
                                 chilow32_exact_encrypt_block(&context, &schedule, expected),
                                 ciphertext)) {
                chilow32_exact_context_release(&context);
                chilow_data_environment_release(&environment);
                return 1;
            }
            for (input_index = 0u; input_index < 64u; ++input_index) {
                generated_ciphertext = generated_ciphertext * UINT32_C(0x9e3779b9) +
                    UINT32_C(0x7f4a7c15);
                if (!check_equal_u32("ChiLow-32 specialized decryption path",
                                     specialized_decrypt(&schedule, generated_ciphertext),
                                     chilow32_exact_decrypt_block(&schedule, generated_ciphertext))) {
                    chilow32_exact_context_release(&context);
                    chilow_data_environment_release(&environment);
                    return 1;
                }
            }
            {
                chilow32_exact_key_t schedule;

                if (chilow32_exact_init_key_window(&schedule,
                                                   UINT64_C(0xfedcba9876543210),
                                                   UINT64_C(0x7766554433221100),
                                                   UINT64_C(0x0011223344556677),
                                                   CHILOW32_EXACT_MAX_ROUNDS,
                                                   1u) ||
                    chilow32_exact_init_key_window(&schedule,
                                                   UINT64_C(0xfedcba9876543210),
                                                   UINT64_C(0x7766554433221100),
                                                   UINT64_C(0x0011223344556677),
                                                   0u,
                                                   0u)) {
                    fputs("invalid ChiLow-32 round window accepted\n", stderr);
                    chilow32_exact_context_release(&context);
                    chilow_data_environment_release(&environment);
                    return 1;
                }
            }
        }
        for (unsigned int start_round = 0u;
             start_round < CHILOW32_EXACT_MAX_ROUNDS;
             ++start_round) {
            for (unsigned int window_rounds = 1u;
                 window_rounds <= CHILOW32_EXACT_MAX_ROUNDS - start_round;
                 ++window_rounds) {
                chilow32_exact_key_t window_schedule;
                const uint32_t input = (uint32_t)(sample * UINT64_C(0x9e3779b9) +
                                                  start_round * UINT64_C(0x7f4a7c15) +
                                                  window_rounds);
                const uint32_t expected = (uint32_t)chilow_data_forward_window(
                    &environment, &plan, input, start_round, window_rounds);

                if (!chilow32_exact_init_key_window(&window_schedule,
                                                    key_high,
                                                    key_low,
                                                    tweak,
                                                    start_round,
                                                    window_rounds) ||
                    !check_equal_u32("ChiLow-32 round window",
                                     chilow32_exact_decrypt_block(&window_schedule, input),
                                     expected) ||
                    !check_equal_u32("ChiLow-32 inverse round window",
                                     chilow32_exact_encrypt_block(&context,
                                                                 &window_schedule,
                                                                 expected),
                                     input)) {
                    chilow32_exact_context_release(&context);
                    chilow_data_environment_release(&environment);
                    return 1;
                }
            }
        }
    }

    chilow32_exact_context_release(&context);
    chilow_data_environment_release(&environment);
    puts("chilow32_exact self-test passed");
    return 0;
}