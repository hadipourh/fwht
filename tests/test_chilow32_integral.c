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