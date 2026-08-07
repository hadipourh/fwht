#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main chilow32_integral_program_main
#include "../tools/chilow32_integral.c"
#undef main

int main(void) {
    simon32_integral_options_t options;
    simon32_integral_options_t invalid_options;
    simon32_integral_options_t random_options;
    simon32_integral_options_t active_sweep_options;
    chilow32_exact_key_t schedule;
    chilow32_exact_key_t expected_schedule;
    uint64_t random_state;
    uint64_t expected_state;
    char* valid_argv[] = {
        "chilow32_integral", "--rounds", "4", "--num-keys", "2", "--seed", "0x1234",
        "--zero-tweak", "--cube-mask", "0x1"
    };
    char* invalid_argv[] = {
        "chilow32_integral", "--rounds", "4",
        "--key-high", "0x1", "--key-low", "0x2", "--tweak", "0x3", "--zero-tweak",
        "--cube-mask", "0x1"
    };
    char* random_argv[] = {
        "chilow32_integral", "--rounds", "4", "--num-keys", "2", "--seed", "0x1234",
        "--cube-mask", "0x1"
    };
    char* active_sweep_argv[] = {
        "chilow32_integral", "--rounds", "4", "--num-keys", "2", "--seed", "0x1234",
        "--zero-tweak", "--cube-mask-sweep-active", "3", "--cube-base", "0xa5a5a5a5"
    };
    char* conflicting_active_sweep_argv[] = {
        "chilow32_integral", "--rounds", "4", "--num-keys", "2", "--seed", "0x1234",
        "--cube-mask-sweep", "--cube-mask-sweep-active", "3"
    };
    char* invalid_active_sweep_argv[] = {
        "chilow32_integral", "--rounds", "4", "--num-keys", "2", "--seed", "0x1234",
        "--cube-mask-sweep-active", "0"
    };

    if (simon32_integral_parse_options(
            (int)(sizeof(valid_argv) / sizeof(valid_argv[0])), valid_argv, &options) != 0 ||
        !options.zero_tweak || options.key_is_set || !options.key_count_is_set ||
        options.key_count != 2u || options.seed != UINT64_C(0x1234) ||
        strcmp(SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE(&options), "random_keys_zero_tweak") != 0) {
        fputs("ChiLow zero-tweak options were not parsed correctly.\n", stderr);
        return 1;
    }
    if (simon32_integral_parse_options(
            (int)(sizeof(invalid_argv) / sizeof(invalid_argv[0])),
            invalid_argv,
            &invalid_options) == 0) {
        fputs("ChiLow zero-tweak accepted a fixed configuration.\n", stderr);
        return 1;
    }
    if (simon32_integral_parse_options(
            (int)(sizeof(random_argv) / sizeof(random_argv[0])), random_argv, &random_options) != 0 ||
        random_options.zero_tweak || random_options.cube_mask_sweep ||
        SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(&random_options)) {
        fputs("ChiLow random key-and-tweak options were not parsed correctly.\n", stderr);
        return 1;
    }
    if (simon32_integral_parse_options(
            (int)(sizeof(active_sweep_argv) / sizeof(active_sweep_argv[0])),
            active_sweep_argv,
            &active_sweep_options) != 0 ||
        !active_sweep_options.zero_tweak ||
        !SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(&active_sweep_options) ||
        SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_BITS(&active_sweep_options) != 3u ||
        active_sweep_options.cube_mask_is_set || active_sweep_options.cube_mask_sweep ||
        active_sweep_options.cube_base != UINT32_C(0xa5a5a5a5)) {
        fputs("ChiLow active-bit cube sweep options were not parsed correctly.\n", stderr);
        return 1;
    }
    if (simon32_integral_parse_options(
            (int)(sizeof(conflicting_active_sweep_argv) / sizeof(conflicting_active_sweep_argv[0])),
            conflicting_active_sweep_argv,
            &invalid_options) == 0 ||
        simon32_integral_parse_options(
            (int)(sizeof(invalid_active_sweep_argv) / sizeof(invalid_active_sweep_argv[0])),
            invalid_active_sweep_argv,
            &invalid_options) == 0) {
        fputs("ChiLow active-bit cube sweep accepted an invalid selection.\n", stderr);
        return 1;
    }
    random_state = UINT64_C(0x1234);
    expected_state = UINT64_C(0x1234);
    if (!SIMON32_INTEGRAL_INIT_SCHEDULE(&schedule, &options, &random_state) ||
        !chilow32_exact_init_key(
            &expected_schedule,
            simon32_integral_splitmix64_next(&expected_state),
            simon32_integral_splitmix64_next(&expected_state),
            UINT64_C(0),
            options.rounds) ||
        random_state != expected_state ||
        memcmp(&schedule, &expected_schedule, sizeof(schedule)) != 0) {
        fputs("ChiLow zero-tweak sampling did not preserve the key-only stream.\n", stderr);
        return 1;
    }
    random_state = UINT64_C(0x1234);
    expected_state = UINT64_C(0x1234);
    if (!SIMON32_INTEGRAL_INIT_SCHEDULE(&schedule, &random_options, &random_state) ||
        !chilow32_exact_init_key(
            &expected_schedule,
            simon32_integral_splitmix64_next(&expected_state),
            simon32_integral_splitmix64_next(&expected_state),
            simon32_integral_splitmix64_next(&expected_state),
            random_options.rounds) ||
        random_state != expected_state ||
        memcmp(&schedule, &expected_schedule, sizeof(schedule)) != 0) {
        fputs("ChiLow random sampling did not retain the key-and-tweak stream.\n", stderr);
        return 1;
    }
    {
        uint32_t active_mask_count = 0u;
        const unsigned int first_active_bits[] = { 0u, 1u, 2u };
        char* output_path;
        unsigned int first_active_bit;

        for (first_active_bit = 0u;
             first_active_bit + 2u < CHILOW32_EXACT_BLOCK_BITS;
             ++first_active_bit) {
            unsigned int second_active_bit;

            for (second_active_bit = first_active_bit + 1u;
                 second_active_bit + 1u < CHILOW32_EXACT_BLOCK_BITS;
                 ++second_active_bit) {
                unsigned int third_active_bit;

                for (third_active_bit = second_active_bit + 1u;
                     third_active_bit < CHILOW32_EXACT_BLOCK_BITS;
                     ++third_active_bit) {
                    const unsigned int active_bits[] = {
                        first_active_bit, second_active_bit, third_active_bit
                    };
                    const uint32_t cube_mask = simon32_integral_active_cube_sweep_cube_mask(
                        active_bits, 3u);

                    if (simon32_exact_hamming_weight(cube_mask) != 3u) {
                        fputs("ChiLow active-three sweep generated an invalid cube mask.\n", stderr);
                        return 1;
                    }
                    ++active_mask_count;
                }
            }
        }
        output_path = simon32_integral_active_cube_sweep_output_path(
            "integral.csv", first_active_bits, 3u);
        if (active_mask_count != 4960u ||
            simon32_integral_active_cube_sweep_count(1u) != 32u ||
            simon32_integral_active_cube_sweep_count(3u) != 4960u ||
            simon32_integral_active_cube_sweep_count(16u) != UINT64_C(601080390) ||
            simon32_integral_active_cube_sweep_count(32u) != 1u ||
            simon32_integral_active_cube_sweep_cube_mask(first_active_bits, 3u) != UINT32_C(0x7) ||
            (active_sweep_options.cube_base & ~UINT32_C(0x7)) != UINT32_C(0xa5a5a5a0) ||
            output_path == NULL || strcmp(output_path, "integral.csv.active-bits-00-01-02") != 0) {
            free(output_path);
            fputs("ChiLow active-bit sweep enumeration is incorrect.\n", stderr);
            return 1;
        }
        free(output_path);
    }
    {
        const char* temporary_directory = getenv("TMPDIR");
        char output_path[512];
        char header[512];
        char row[512];
        FILE* output;
        simon32_integral_v2_entry_t entry = { UINT32_C(1), 3u, 2u };

        if (temporary_directory == NULL ||
            snprintf(output_path,
                     sizeof(output_path),
                     "%s/chilow32-integral-zero-tweak-%ld.csv",
                     temporary_directory,
                     (long)getpid()) <= 0 ||
            !simon32_integral_write_v2_csv(
                output_path, &options, 1u, &entry, 1u)) {
            fputs("ChiLow zero-tweak CSV output could not be written.\n", stderr);
            return 1;
        }
        output = fopen(output_path, "r");
        if (output == NULL || fgets(header, sizeof(header), output) == NULL ||
            fgets(row, sizeof(row), output) == NULL ||
            strstr(row,
                   "random_keys_zero_tweak,,,0x0000000000000000,2,0x0000000000001234,") == NULL) {
            if (output != NULL) {
                fclose(output);
            }
            remove(output_path);
            fputs("ChiLow zero-tweak CSV metadata is incorrect.\n", stderr);
            return 1;
        }
        fclose(output);
        remove(output_path);
    }
    puts("ChiLow integral zero-tweak self-test passed.");
    return 0;
}