#include <stdio.h>
#include <string.h>

#define CHILOW32_SWEEP_NO_ENTRYPOINT
#include "../tools/chilow32_sweep.c"

#define main chilow32_linear_program_main
#include "../tools/chilow32_linear.c"
#undef main

#define main chilow32_dl_program_main
#include "../tools/chilow32_dl.c"
#undef main

static int read_stream(FILE* stream, char* buffer, size_t buffer_size) {
    size_t count;

    if (fflush(stream) != 0 || fseek(stream, 0L, SEEK_SET) != 0) return 0;
    count = fread(buffer, 1u, buffer_size - 1u, stream);
    buffer[count] = '\0';
    return !ferror(stream);
}

static int expect_text(const char* label, const char* actual, const char* expected) {
    if (strcmp(actual, expected) != 0) {
        fprintf(stderr, "%s mismatch:\nactual: %s\nexpected: %s\n", label, actual, expected);
        return 0;
    }
    return 1;
}

int main(void) {
    chilow32_sweep_options_t options;
    speck32_sweep_top_entry_t entries[1] = {{UINT32_C(1), -0.25, 0.25, 0.25, 0.0}};
    const chilow32_cli_parameters_t parameters[2] = {
        {UINT64_C(1), UINT64_C(2), UINT64_C(3)},
        {UINT64_C(4), UINT64_C(5), UINT64_C(6)}
    };
    const double pinned_values[2] = {-0.25, 0.125};
    const double raw_values[4] = {
        0.0, 0.0, -64.0 / 4294967296.0, 16.0 / 4294967296.0
    };
    uint64_t zero_survivors[1];
    uint8_t min_walsh_v2[4];
    uint8_t key_count_at_min_v2[4];
    char buffer[1024];
    char linear_csv_path[1024];
    char dl_csv_path[1024];
    const char* temporary_directory = getenv("TMPDIR");
    FILE* output = tmpfile();

    if (output == NULL) return 1;
    if (temporary_directory == NULL ||
        snprintf(linear_csv_path,
                 sizeof(linear_csv_path),
                 "%s/chilow32-linear-pinned.csv",
                 temporary_directory) >= (int)sizeof(linear_csv_path) ||
        snprintf(dl_csv_path,
                 sizeof(dl_csv_path),
                 "%s/chilow32-dl-pinned.csv",
                 temporary_directory) >= (int)sizeof(dl_csv_path)) {
        fclose(output);
        return 1;
    }

    memset(&options, 0, sizeof(options));
    {
        char* argv[] = {
            "chilow32_linear_sweep", "--rounds", "6", "--num-keys", "6",
            "--seed", "0x1234", "--fixed-side", "output", "--selector-weight", "1",
            "--csv-output", "linear.csv", "--discovery-mode", "stable"
        };
        uint32_t selectors[CHILOW32_EXACT_BLOCK_BITS];

        if (chilow32_sweep_parse_options(
                (int)(sizeof(argv) / sizeof(argv[0])),
                argv,
                CHILOW32_SWEEP_LINEAR,
                &options) != 0 ||
            options.selector_max_weight != 1u || options.fixed_input_side ||
            chilow32_sweep_enumerate_selectors(options.selector_max_weight, selectors) !=
                CHILOW32_EXACT_BLOCK_BITS ||
            selectors[0] != UINT32_C(1) || selectors[31] != UINT32_C(0x80000000)) {
            fputs("selector parser mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }

    memset(&options, 0, sizeof(options));
    options.rounds = 7u;
    options.key_count_is_set = true;
    options.key_count = 2u;
    options.seed = UINT64_C(0x1234);
    options.fixed_input_side = true;
    options.top_k = 1u;
    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_STABLE;

    speck32_sweep_initialize_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2, 4u);
    chilow32_sweep_update_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2,
                                    raw_values, 4u);
    if ((zero_survivors[0] & (UINT64_C(1) << 1u)) == 0u ||
        (zero_survivors[0] & (UINT64_C(1) << 2u)) != 0u ||
        min_walsh_v2[1] != DISCOVERY_V2_UNSEEN || min_walsh_v2[2] != 6u ||
        min_walsh_v2[3] != 4u || key_count_at_min_v2[2] != 1u) {
        fputs("auxiliary tracking mismatch\n", stderr);
        fclose(output);
        return 1;
    }

    chilow32_sweep_write_header(output, CHILOW32_SWEEP_LINEAR, true);
    chilow32_sweep_write_rows(output,
                               &options,
                               CHILOW32_SWEEP_LINEAR,
                               UINT32_C(3),
                               entries,
                               1u,
                               false,
                               true);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("stable CSV", buffer,
                     "rounds,key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
                     "7,random_configurations,,,,2,0x0000000000001234,stable,2,input,0x00000003,2,1,0x00000001,mean_abs_minus_stddev,2^(-2.0000),2^(-2.0000),2^(-2.0000),0\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    chilow32_sweep_write_aux_header(output, CHILOW32_SWEEP_LINEAR, false, false);
    chilow32_sweep_write_zc_entry(output,
                                   &options,
                                   CHILOW32_SWEEP_LINEAR,
                                   UINT32_C(3),
                                   UINT32_C(2));
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("zero-correlation CSV", buffer,
                     "rounds,key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n"
                     "7,random_configurations,,,,2,0x0000000000001234,input,0x00000003,2,0x00000002,ZC_all_tested_keys_exact_zero\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    chilow32_sweep_write_aux_header(output, CHILOW32_SWEEP_LINEAR, false, true);
    chilow32_sweep_write_v2_entry(output,
                                   &options,
                                   CHILOW32_SWEEP_LINEAR,
                                   &(discovery_v2_entry_t){UINT32_C(3), UINT32_C(2), 4u, 1u},
                                   1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("2-adic CSV", buffer,
                     "rounds,key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                     "7,random_configurations,,,,2,0x0000000000001234,input,0x00000003,2,1,0x00000002,4,1,walsh_divisible_by_2_power_all_tested_keys\n")) {
        fclose(output);
        return 1;
    }

    {
        chilow32_linear_options_t linear_options;
        chilow32_dl_options_t dl_options;
        FILE* csv;

        memset(&linear_options, 0, sizeof(linear_options));
        linear_options.rounds = 7u;
        linear_options.input_mask = UINT32_C(1);
        linear_options.output_mask = UINT32_C(2);
        linear_options.seed = UINT64_C(0x1234);
        chilow32_linear_write_pinned_csv(linear_csv_path,
                                          &linear_options,
                                          parameters,
                                          pinned_values,
                                          2u);
        csv = fopen(linear_csv_path, "r");
        if (csv == NULL || !read_stream(csv, buffer, sizeof(buffer)) ||
            !expect_text("linear pinned CSV", buffer,
                         "# type=linear rounds=7 input_mask=0x00000001 output_mask=0x00000002 seed=0x0000000000001234 configurations=2\n"
                         "configuration_index,key_high_hex,key_low_hex,tweak_hex,value\n"
                         "0,0x0000000000000001,0x0000000000000002,0x0000000000000003,-0.25\n"
                         "1,0x0000000000000004,0x0000000000000005,0x0000000000000006,0.125\n")) {
            if (csv != NULL) fclose(csv);
            fclose(output);
            remove(linear_csv_path);
            return 1;
        }
        fclose(csv);
        remove(linear_csv_path);

        memset(&dl_options, 0, sizeof(dl_options));
        dl_options.rounds = 7u;
        dl_options.input_difference = UINT32_C(1);
        dl_options.output_mask = UINT32_C(2);
        dl_options.seed = UINT64_C(0x1234);
        chilow32_dl_write_pinned_csv(dl_csv_path,
                                      &dl_options,
                                      parameters,
                                      pinned_values,
                                      2u);
        csv = fopen(dl_csv_path, "r");
        if (csv == NULL || !read_stream(csv, buffer, sizeof(buffer)) ||
            !expect_text("differential-linear pinned CSV", buffer,
                         "# type=differential-linear rounds=7 input_difference=0x00000001 output_mask=0x00000002 seed=0x0000000000001234 configurations=2\n"
                         "configuration_index,key_high_hex,key_low_hex,tweak_hex,value\n"
                         "0,0x0000000000000001,0x0000000000000002,0x0000000000000003,-0.25\n"
                         "1,0x0000000000000004,0x0000000000000005,0x0000000000000006,0.125\n")) {
            if (csv != NULL) fclose(csv);
            fclose(output);
            remove(dl_csv_path);
            return 1;
        }
        fclose(csv);
        remove(dl_csv_path);
    }

    fclose(output);
    puts("chilow32 sweep CSV self-test passed");
    return 0;
}