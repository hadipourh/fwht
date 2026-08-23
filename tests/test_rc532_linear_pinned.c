#include <stdio.h>

#define main rc532_linear_program_main
#include "../tools/rc532_linear.c"
#undef main

int main(void) {
    rc532_linear_options_t options;
    char* valid_argv[] = {
        "rc532_linear", "--total-rounds", "4", "--offset", "0", "--rounds", "4",
        "--num-keys", "1000", "--seed", "0x20260823",
        "--input-mask", "0x00000001", "--output-mask", "0x00000001",
        "--backend", "cpu", "--csv-out", "pinned.csv"
    };
    char* missing_mask_argv[] = {
        "rc532_linear", "--num-keys", "2", "--input-mask", "0x00000001"
    };
    char* spectrum_argv[] = {
        "rc532_linear", "--key", "00000000000000000000000000000000",
        "--input-mask", "0x00000001"
    };

    if (parse_options((int)(sizeof(valid_argv) / sizeof(valid_argv[0])), valid_argv, &options) != 0 ||
        !options.key_count_is_set || options.key_count != 1000u ||
        options.seed != UINT64_C(0x20260823) ||
        !options.input_mask_is_set || options.input_mask != UINT32_C(0x00000001) ||
        !options.output_mask_is_set || options.output_mask != UINT32_C(0x00000001) ||
        options.csv_out_path == NULL) {
        fputs("RC5 pinned linear option parsing mismatch\n", stderr);
        return 1;
    }
    if (parse_options((int)(sizeof(missing_mask_argv) / sizeof(missing_mask_argv[0])),
                      missing_mask_argv, &options) == 0) {
        fputs("RC5 pinned linear accepted sampled keys without both masks\n", stderr);
        return 1;
    }
    if (parse_options((int)(sizeof(spectrum_argv) / sizeof(spectrum_argv[0])),
                      spectrum_argv, &options) != 0 ||
        !options.mode_is_set || options.mode != RC532_LINEAR_FIXED_INPUT_MASK) {
        fputs("RC5 full-spectrum linear mode regressed\n", stderr);
        return 1;
    }

    puts("RC5-16 pinned linear self-test passed.");
    return 0;
}