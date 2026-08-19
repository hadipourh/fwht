#include <stdio.h>
#include <string.h>

#define RC532_SWEEP_NO_ENTRYPOINT
#include "../tools/rc532_sweep.c"

static int read_stream(FILE* stream, char* buffer, size_t buffer_size) {
    size_t count;

    if (fflush(stream) != 0 || fseek(stream, 0L, SEEK_SET) != 0) return 0;
    count = fread(buffer, 1u, buffer_size - 1u, stream);
    buffer[count] = '\0';
    return !ferror(stream);
}

static int expect_contains(const char* label, const char* text, const char* expected) {
    if (strstr(text, expected) != NULL) return 1;
    fprintf(stderr, "%s missing: %s\n", label, expected);
    return 0;
}

int main(void) {
    rc532_sweep_options_t options;
    speck32_sweep_top_entry_t entries[1];
    discovery_v2_entry_t v2_entry;
    const double lower_tail_values_one[3] = {0.0, 1073741824.0, 536870912.0};
    const double lower_tail_values_two[3] = {0.0, 536870912.0, 2147483648.0};
    float lower_tail[3];
    uint32_t selectors[528];
    char buffer[2048];
    FILE* output = tmpfile();

    if (output == NULL) return 1;
    {
        char* argv[] = {
            "rc532_linear_sweep", "--total-rounds", "12", "--offset", "4", "--rounds", "3",
            "--key", "000102030405060708090a0b0c0d0e0f", "--fixed-side", "output",
            "--selector-weight", "1", "--csv-output", "linear.csv", "--zc-csv-output", "zc.csv",
            "--v2-csv-output", "v2.csv", "--v2-top", "4"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_LINEAR,
                                      &options) != 0 ||
            options.total_rounds != 12u || options.offset != 4u || options.rounds != 3u ||
            options.fixed_input_side ||
            options.v2_top_k != 4u ||
            rc532_sweep_enumerate_selectors(options.selector_max_weight,
                                             selectors) != RC532_EXACT_BLOCK_BITS ||
            selectors[0] != UINT32_C(1) || selectors[31] != UINT32_C(0x80000000)) {
            fputs("RC5 linear sweep option parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "rc532_dl_sweep", "--num-keys", "4", "--seed", "0x1234", "--rounds", "4",
            "--csv-output", "dl.csv", "--discovery-mode", "lower-tail", "--tail-fraction", "0.50"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) != 0 ||
            options.discovery_mode != SPECK32_SWEEP_DISCOVERY_LOWER_TAIL ||
            fabs(options.tail_fraction - 0.50) > 1e-12) {
            fputs("RC5 lower-tail option parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "rc532_dl_sweep", "--num-keys", "2", "--seed", "0x1234", "--rounds", "4",
            "--csv-output", "dl.csv", "--discovery-mode", "stable"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) != 0 ||
            options.rounds != 4u || !options.key_count_is_set || options.key_count != 2u ||
            options.discovery_mode != SPECK32_SWEEP_DISCOVERY_STABLE ||
            rc532_sweep_enumerate_selectors(2u, selectors) != 528u) {
            fputs("RC5 differential-linear sweep option parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "rc532_linear_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--csv-output", "linear.csv"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_LINEAR,
                                      &options) == 0) {
            fputs("RC5 linear sweep accepted missing --fixed-side\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* --selectors-file replaces the weight-based enumeration; count and
         * values must come from the file (skipping the '#' comment and the
         * blank line), not from --selector-weight. */
        FILE* selectors_file = fopen("rc532_test_selectors.tmp", "w");
        uint32_t* file_selectors;
        size_t file_selector_count = 0u;
        char* argv[] = {
            "rc532_linear_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--fixed-side", "input", "--csv-output", "linear.csv",
            "--selectors-file", "rc532_test_selectors.tmp"
        };

        if (selectors_file == NULL) {
            fclose(output);
            return 1;
        }
        fputs("# comment\n\n0x00000001\n0x00000003\n5\n", selectors_file);
        fclose(selectors_file);

        file_selectors = speck32_sweep_read_selectors_file("rc532_test_selectors.tmp",
                                                            &file_selector_count);
        if (file_selectors == NULL || file_selector_count != 3u ||
            file_selectors[0] != UINT32_C(0x00000001) ||
            file_selectors[1] != UINT32_C(0x00000003) ||
            file_selectors[2] != UINT32_C(5)) {
            fputs("RC5 selectors-file read mismatch\n", stderr);
            free(file_selectors);
            remove("rc532_test_selectors.tmp");
            fclose(output);
            return 1;
        }
        free(file_selectors);

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_LINEAR,
                                      &options) != 0 ||
            options.selectors_file_path == NULL ||
            strcmp(options.selectors_file_path, "rc532_test_selectors.tmp") != 0) {
            fputs("RC5 --selectors-file parsing mismatch\n", stderr);
            remove("rc532_test_selectors.tmp");
            fclose(output);
            return 1;
        }
        {
            /* Mutually exclusive with --selector-weight. */
            char* conflicting_argv[] = {
                "rc532_linear_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
                "--fixed-side", "input", "--csv-output", "linear.csv",
                "--selectors-file", "rc532_test_selectors.tmp", "--selector-weight", "1"
            };

            if (rc532_sweep_parse_options((int)(sizeof(conflicting_argv) / sizeof(conflicting_argv[0])),
                                          conflicting_argv,
                                          RC532_SWEEP_LINEAR,
                                          &options) == 0) {
                fputs("RC5 sweep accepted both --selectors-file and --selector-weight\n", stderr);
                remove("rc532_test_selectors.tmp");
                fclose(output);
                return 1;
            }
        }
        remove("rc532_test_selectors.tmp");
    }
    {
        /* Valid pre-FWHT DDT discovery options (DL kind only). */
        char* argv[] = {
            "rc532_dl_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--ddt-v2-csv-output", "ddt_v2.csv", "--ddt-zero-csv-output", "ddt_zero.csv",
            "--ddt-top", "64", "--backend", "openmp"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) != 0 ||
            options.ddt_top_k != 64u || !options.ddt_top_is_set ||
            options.ddt_v2_csv_output_path == NULL ||
            strcmp(options.ddt_v2_csv_output_path, "ddt_v2.csv") != 0 ||
            options.ddt_zero_csv_output_path == NULL ||
            strcmp(options.ddt_zero_csv_output_path, "ddt_zero.csv") != 0) {
            fputs("RC5 ddt CLI parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* --ddt-* flags are DL-only: unrecognized (parse failure) for the
         * linear kind, matching how --fixed-side is gated the other way. */
        char* argv[] = {
            "rc532_linear_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--fixed-side", "input", "--ddt-v2-csv-output", "ddt_v2.csv"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_LINEAR,
                                      &options) == 0) {
            fputs("RC5 linear sweep accepted a DL-only --ddt-v2-csv-output flag\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* --ddt-top without a ddt CSV path has no effect and is an error. */
        char* argv[] = {
            "rc532_dl_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--csv-output", "dl.csv", "--ddt-top", "8"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) == 0) {
            fputs("RC5 sweep accepted --ddt-top without a ddt CSV path\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* ddt outputs are supported on every backend, including the default
         * auto backend -- cpu/openmp run the histogram-hook path directly,
         * and gpu runs the device-resident accumulator path. */
        char* argv[] = {
            "rc532_dl_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--ddt-v2-csv-output", "ddt_v2.csv"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) != 0) {
            fputs("RC5 sweep rejected --ddt-v2-csv-output with the auto backend\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* All requested CSV outputs, including the new ddt paths, must be
         * pairwise distinct. */
        char* argv[] = {
            "rc532_dl_sweep", "--key", "000102030405060708090a0b0c0d0e0f",
            "--csv-output", "dl.csv", "--ddt-v2-csv-output", "dl.csv", "--backend", "openmp"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) == 0) {
            fputs("RC5 sweep accepted a --csv-output path reused by --ddt-v2-csv-output\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        /* --ddt-v2-csv-output caps sampled keys at 255, matching the
         * existing --v2-csv-output uint8_t counter limit. */
        char* argv[] = {
            "rc532_dl_sweep", "--num-keys", "300", "--seed", "0x1",
            "--ddt-v2-csv-output", "ddt_v2.csv", "--backend", "openmp"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_DL,
                                      &options) == 0) {
            fputs("RC5 sweep accepted --ddt-v2-csv-output with more than 255 sampled keys\n", stderr);
            fclose(output);
            return 1;
        }
    }

    memset(&options, 0, sizeof(options));
    options.total_rounds = 12u;
    options.offset = 4u;
    options.rounds = 3u;
    options.key_is_set = true;
    options.fixed_input_side = true;
    entries[0].mask = UINT32_C(0x00000002);
    entries[0].value = 0.25;
    entries[0].score = 0.25;
    entries[0].mean_abs = 0.0;
    entries[0].stddev_abs = 0.0;
    memcpy(options.key,
           (const uint8_t[]){0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                             0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x0du, 0x0eu, 0x0fu},
           sizeof(options.key));
    rc532_sweep_write_header(output, RC532_SWEEP_LINEAR, false, false);
    rc532_sweep_write_rows(output,
                           &options,
                           RC532_SWEEP_LINEAR,
                           UINT32_C(0x00000001),
                           entries,
                           1u,
                           false,
                           false);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("linear header", buffer, "total_rounds,offset,rounds,key_mode,key_hex,num_keys,seed_hex,fixed_side") ||
        !expect_contains("linear row", buffer,
                 "12,4,3,single_key,0x000102030405060708090a0b0c0d0e0f,,,input,0x00000001,1,1,0x00000002,correlation,+2^(-2.0000),2^(-2.0000)")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    rc532_sweep_write_aux_header(output, RC532_SWEEP_DL, false, false, false);
    rc532_sweep_write_zc_entry(output,
                               &options,
                               RC532_SWEEP_DL,
                               UINT32_C(0x00000001),
                               UINT32_C(0x00000002));
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("zero-correlation row", buffer,
                         "0x00000001,1,0x00000002,ZC_all_tested_keys_exact_zero")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    v2_entry.fixed_mask = UINT32_C(0x00000001);
    v2_entry.free_mask = UINT32_C(0x00000002);
    v2_entry.min_walsh_v2 = 4u;
    v2_entry.keys_above_min_v2 = 1u;
    rc532_sweep_write_aux_header(output, RC532_SWEEP_LINEAR, false, false, true);
    rc532_sweep_write_v2_entry(output, &options, RC532_SWEEP_LINEAR, &v2_entry, 1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("v2 row", buffer,
                         "input,0x00000001,1,1,0x00000002,4,1,walsh_divisible_by_2_power_all_tested_keys")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    {
        discovery_v2_entry_t ddt_v2_entry;

        ddt_v2_entry.fixed_mask = UINT32_C(0x00000001);
        ddt_v2_entry.free_mask = UINT32_C(0x00000002);
        ddt_v2_entry.min_walsh_v2 = 6u;
        ddt_v2_entry.keys_above_min_v2 = 2u;
        rc532_sweep_write_ddt_aux_header(output, false, false, true);
        rc532_sweep_write_ddt_v2_entry(output, &options, &ddt_v2_entry, 1u);
    }
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("ddt-v2 header", buffer,
                 "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_ddt_v2,keys_above_min_ddt_v2,property") ||
        !expect_contains("ddt-v2 row", buffer,
                 "0x00000001,1,1,0x00000002,6,2,ddt_divisible_by_2_power_all_tested_keys")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    {
        discovery_v2_entry_t ddt_zero_entry;

        ddt_zero_entry.fixed_mask = UINT32_C(0x00000001);
        ddt_zero_entry.free_mask = UINT32_C(0x00000004);
        ddt_zero_entry.min_walsh_v2 = 0u;
        ddt_zero_entry.keys_above_min_v2 = 0u;
        rc532_sweep_write_ddt_aux_header(output, false, false, false);
        rc532_sweep_write_ddt_zero_entry(output, &options, &ddt_zero_entry, UINT64_C(7));
    }
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("ddt-zero header", buffer,
                 "fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,total_zero_ddt_cells,property") ||
        !expect_contains("ddt-zero row", buffer,
                 "0x00000001,1,0x00000004,7,DDT_all_tested_keys_exact_zero")) {
        fclose(output);
        return 1;
    }
    {
        /* rc532_sweep_transform_normalize() must apply exactly the same FWHT
         * entry point plus 1/2^32 scaling as rc532_exact.c's private
         * transform_normalize(), since the DDT hook path in main() splits
         * that all-in-one fill+transform call into a fill, a hook, and this
         * transform step. Exercised at a small length since a real RC5
         * histogram is always the full 2^32-entry domain. */
        double values[4] = {10.0, 2.0, 4.0, 0.0};
        double reference[4] = {10.0, 2.0, 4.0, 0.0};
        size_t index;

        if (rc532_sweep_transform_normalize(NULL, values, 4u) != FWHT_SUCCESS ||
            fwht_f64(reference, 4u) != FWHT_SUCCESS) {
            fputs("RC5 ddt transform_normalize FWHT call failed\n", stderr);
            fclose(output);
            return 1;
        }
        for (index = 0u; index < 4u; ++index) {
            const double expected = reference[index] / 4294967296.0;

            if (fabs(values[index] - expected) > 1e-15) {
                fputs("RC5 ddt transform_normalize scaling mismatch\n", stderr);
                fclose(output);
                return 1;
            }
        }
    }
    rc532_sweep_initialize_lower_tail(lower_tail, 2u, 3u);
    rc532_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_values_one, 3u);
    rc532_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_values_two, 3u);
    speck32_sweep_collect_lower_tail_top_entries(lower_tail, 2u, 3u, 1u, 1u, entries);
    if (entries[0].mask != UINT32_C(2) || fabs(entries[0].value - 0.3125) > 1e-6) {
        fputs("RC5 lower-tail aggregation mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    fclose(output);
    puts("RC5-16 sweep CSV self-test passed.");
    return 0;
}