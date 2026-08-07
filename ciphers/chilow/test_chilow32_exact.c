#include "chilow32_exact.h"

#include "../../../ciphers/chilow/blackbox/src/chilow_core.h"

#include <stdint.h>
#include <stdio.h>

static int check_equal_u32(const char* label, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
        fprintf(stderr, "%s mismatch: got 0x%08x, expected 0x%08x\n", label, actual, expected);
        return 0;
    }
    return 1;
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
        }
    }

    chilow32_exact_context_release(&context);
    chilow_data_environment_release(&environment);
    puts("chilow32_exact self-test passed");
    return 0;
}