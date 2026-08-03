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