#include <stdio.h>
#include <string.h>

#define RC532_INTEGRAL_NO_ENTRYPOINT
#include "../tools/rc532_integral.c"

int main(void) {
    rc532_integral_options_t options;
    rc532_exact_key_t schedule;
    uint8_t first_key[RC532_EXACT_KEY_BYTES];
    uint8_t repeated_key[RC532_EXACT_KEY_BYTES];
    uint64_t first_state = UINT64_C(0x1234);
    uint64_t repeated_state = UINT64_C(0x1234);
    {
        char* valid_argv[] = {
            "rc532_integral", "--key", "000102030405060708090a0b0c0d0e0f",
            "--cube-mask-sweep", "--cube-base", "0"
        };
        char* conflicting_argv[] = {
            "rc532_integral", "--key", "000102030405060708090a0b0c0d0e0f",
            "--cube-mask", "0x1", "--cube-mask-sweep"
        };
        char* nonzero_base_argv[] = {
            "rc532_integral", "--key", "000102030405060708090a0b0c0d0e0f",
            "--cube-mask-sweep", "--cube-base", "0x1"
        };
        char* output_path;
        unsigned int inactive_bit;

        if (parse_options((int)(sizeof(valid_argv) / sizeof(valid_argv[0])),
                          valid_argv,
                          &options) != 0 ||
            !options.cube_mask_sweep || options.cube_mask_is_set || options.cube_base != 0u) {
            fputs("RC5 cube-mask sweep options were not parsed correctly\n", stderr);
            return 1;
        }
        if (parse_options((int)(sizeof(conflicting_argv) / sizeof(conflicting_argv[0])),
                          conflicting_argv,
                          &options) == 0 ||
            parse_options((int)(sizeof(nonzero_base_argv) / sizeof(nonzero_base_argv[0])),
                          nonzero_base_argv,
                          &options) == 0) {
            fputs("RC5 cube-mask sweep accepted an incompatible fixed cube configuration\n", stderr);
            return 1;
        }
        for (inactive_bit = 0u; inactive_bit < RC532_EXACT_WORD_BITS; ++inactive_bit) {
            const uint32_t cube_mask = rc532_integral_sweep_cube_mask(inactive_bit);

            if (rc532_exact_hamming_weight(cube_mask) != RC532_EXACT_WORD_BITS - 1u ||
                cube_mask != (UINT32_MAX ^ (UINT32_C(1) << inactive_bit))) {
                fputs("RC5 cube-mask sweep did not enumerate the 32 one-inactive-bit masks\n", stderr);
                return 1;
            }
        }
        output_path = rc532_integral_sweep_output_path("integral.txt", 31u);
        if (output_path == NULL || strcmp(output_path, "integral.txt.inactive-bit-31") != 0) {
            fputs("RC5 cube-mask sweep output path is not unique per inactive bit\n", stderr);
            free(output_path);
            return 1;
        }
        free(output_path);
    }
    {
        char* argv[] = {
            "rc532_integral", "--total-rounds", "12", "--offset", "4", "--rounds", "3",
            "--num-keys", "2", "--seed", "0x1234", "--cube-mask", "0xf",
            "--fixed-input", "0x89abcdef", "--active-input-word", "1", "--output-word", "0",
            "--backend", "cpu", "--report-output", "report.txt"
        };

        if (parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            options.total_rounds != 12u || options.offset != 4u || options.rounds != 3u ||
            !options.key_count_is_set || options.key_count != 2u ||
            options.seed != UINT64_C(0x1234) || options.cube_mask != UINT32_C(0xf) ||
            options.fixed_input != UINT32_C(0x89abcdef) || options.active_input_word != 1u ||
            options.output_word != 0u || options.backend != FWHT_BACKEND_CPU ||
            !rc532_exact_init_key(&schedule, options.key, options.total_rounds) ||
            !rc532_exact_set_round_window(&schedule, options.offset, options.rounds)) {
            fputs("RC5 integral option parsing mismatch\n", stderr);
            return 1;
        }
    }
    sample_key(&first_state, first_key);
    sample_key(&repeated_state, repeated_key);
    if (memcmp(first_key, repeated_key, sizeof(first_key)) != 0) {
        fputs("RC5 integral sampled keys are not deterministic\n", stderr);
        return 1;
    }
    {
        char* argv[] = {
            "rc532_integral", "--key", "000102030405060708090a0b0c0d0e0f",
            "--num-keys", "2", "--seed", "0x1234", "--cube-mask", "0x1"
        };

        if (parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) == 0) {
            fputs("RC5 integral accepted conflicting --key and --num-keys\n", stderr);
            return 1;
        }
    }
    puts("RC5-32 integral adapter self-test passed.");
    return 0;
}