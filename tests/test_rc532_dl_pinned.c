#include <math.h>
#include <stdio.h>

#define main rc532_dl_program_main
#include "../tools/rc532_dl.c"
#undef main

int main(void) {
    rc532_dl_options_t options;
    rc532_exact_key_t schedule;
    double coefficient;
    char* valid_argv[] = {
        "rc532_dl", "--total-rounds", "12", "--offset", "0", "--rounds", "12",
        "--num-keys", "1000", "--seed", "0x20260729",
        "--input-difference", "0x00200040", "--output-mask", "0x1a61a4b9",
        "--backend", "openmp", "--csv-out", "pinned.csv",
        "--v2-csv-output", "pinned_v2.csv"
    };
    char* missing_mask_argv[] = {
        "rc532_dl", "--num-keys", "2", "--input-difference", "0x00200040"
    };
    const uint8_t key[RC532_EXACT_KEY_BYTES] = {0};

    if (parse_options((int)(sizeof(valid_argv) / sizeof(valid_argv[0])),
                      valid_argv, &options) != 0 ||
        !options.key_count_is_set || options.key_count != 1000u ||
        options.seed != UINT64_C(0x20260729) ||
        options.input_difference != UINT32_C(0x00200040) ||
        !options.output_mask_is_set || options.output_mask != UINT32_C(0x1a61a4b9) ||
        options.csv_out_path == NULL || options.v2_csv_output_path == NULL) {
        fputs("RC5 pinned differential-linear option parsing mismatch\n", stderr);
        return 1;
    }
    if (parse_options((int)(sizeof(missing_mask_argv) / sizeof(missing_mask_argv[0])),
                      missing_mask_argv, &options) == 0) {
        fputs("RC5 pinned differential-linear accepted sampled keys without an output mask\n", stderr);
        return 1;
    }
    {
        uint8_t minimum_v2 = RC532_DL_V2_UNSEEN;
        size_t key_count_at_minimum = 0u;

        update_pinned_v2(&minimum_v2, &key_count_at_minimum, INT64_C(24));
        update_pinned_v2(&minimum_v2, &key_count_at_minimum, INT64_C(12));
        update_pinned_v2(&minimum_v2, &key_count_at_minimum, INT64_C(20));
        update_pinned_v2(&minimum_v2, &key_count_at_minimum, 0);
        if (minimum_v2 != 2u || key_count_at_minimum != 2u) {
            fputs("RC5 pinned differential-linear v2 aggregation mismatch\n", stderr);
            return 1;
        }
    }
    if (!rc532_exact_init_key(&schedule, key, 12u) ||
        !rc532_exact_set_round_window(&schedule, 0u, 12u) ||
        rc532_exact_dl_pinned_coefficient(&schedule, 0u, UINT32_C(0x1a61a4b9),
                                           &coefficient) != FWHT_SUCCESS ||
        fabs(coefficient - 1.0) > 0.0) {
        fputs("RC5 pinned differential-linear zero-difference identity mismatch\n", stderr);
        return 1;
    }

    puts("RC5-16 pinned differential-linear self-test passed.");
    return 0;
}