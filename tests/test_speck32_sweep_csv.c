#include <stdio.h>
#include <string.h>

#define main speck32_linear_sweep_program_main
#include "../tools/speck32_linear_sweep.c"
#undef main

static int read_stream(FILE* stream, char* buffer, size_t buffer_size) {
    size_t count;

    if (fflush(stream) != 0 || fseek(stream, 0L, SEEK_SET) != 0) {
        return 0;
    }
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
    speck32_linear_sweep_options_t options;
    speck32_sweep_top_entry_t entries[1];
    discovery_v2_entry_t v2_entries[2];
    const double values[3] = {0.0, -0.25, 0.125};
    const double raw_values[4] = {0.0, 0.0, -64.0, 16.0};
    const double lower_tail_values_one[3] = {UINT32_C(65536), UINT32_C(131072), UINT32_C(655360)};
    const double lower_tail_values_two[3] = {UINT32_C(131072), UINT32_C(131072), UINT32_C(65536)};
    const double lower_tail_values_three[3] = {UINT32_C(196608), UINT32_C(131072), UINT32_C(655360)};
    const float stable_mean_abs[3] = {0.0f, 32768.0f, 16384.0f};
    const float stable_m2_abs[3] = {0.0f, 0.0f, 0.0f};
    float lower_tail[6];
    const uint32_t fixed_masks[1] = {UINT32_C(0x00000003)};
    uint64_t zero_survivors[1];
    uint8_t min_walsh_v2[4];
    uint8_t key_count_at_min_v2[4];
    size_t v2_entry_count = 0u;
    char* derived_output;
    char buffer[1024];
    FILE* output = tmpfile();

    if (output == NULL) {
        return 1;
    }

    memset(&options, 0, sizeof(options));
    options.rounds = 7u;
    options.key_count_is_set = true;
    options.key_count = 2u;
    options.seed = UINT64_C(0x1234);
    options.mode = SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK;
    options.top_k = 1u;
    options.v2_top_k = 2u;
    options.selector_max_weight = 2u;
    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_STABLE;

    {
        char* argv[] = {
            "speck32_linear_sweep", "--rounds", "6", "--num-keys", "6",
            "--seed", "0x1234", "--fixed-side", "output", "--selector-weight", "1",
            "--csv-output", "linear.csv", "--discovery-mode", "stable"
        };
        uint32_t selectors[SPECK32_EXACT_BLOCK_BITS];

        if (speck32_linear_sweep_parse_options(
                (int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            options.selector_max_weight != 1u ||
            speck32_linear_sweep_enumerate_selectors(options.selector_max_weight,
                                                      selectors,
                                                      SPECK32_EXACT_BLOCK_BITS) !=
                SPECK32_EXACT_BLOCK_BITS ||
            selectors[0] != UINT32_C(1) || selectors[31] != UINT32_C(0x80000000)) {
            fputs("HW1 selector parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "speck32_linear_sweep", "--rounds", "6", "--num-keys", "20",
            "--seed", "0x1234", "--fixed-side", "input", "--csv-output", "linear.csv",
            "--discovery-mode", "lower-tail", "--tail-fraction", "0.20"
        };

        if (speck32_linear_sweep_parse_options(
                (int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            options.discovery_mode != SPECK32_SWEEP_DISCOVERY_LOWER_TAIL ||
            fabs(options.tail_fraction - 0.20) > 1e-12) {
            fputs("lower-tail parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }

    memset(&options, 0, sizeof(options));
    options.rounds = 7u;
    options.key_count_is_set = true;
    options.key_count = 2u;
    options.seed = UINT64_C(0x1234);
    options.mode = SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK;
    options.top_k = 1u;
    options.v2_top_k = 2u;
    options.selector_max_weight = 2u;
    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_STABLE;

#ifndef USE_CUDA
    if (speck32_exact_gpu_linear_sweep_chunk_aux(
            NULL, 1u, NULL, 0u, 0, NULL, 0u, 0,
            SPECK32_EXACT_DISCOVERY_RMS, 0u, NULL, NULL, 0u, 0u, NULL) !=
        FWHT_ERROR_BACKEND_UNAVAILABLE) {
        fputs("no-CUDA GPU auxiliary wrapper did not report backend unavailability\n", stderr);
        fclose(output);
        return 1;
    }
    if (speck32_exact_gpu_dl_sweep_chunk_aux_ddt(
            NULL, 1u, NULL, 0u, NULL, 0u, 0, SPECK32_EXACT_DISCOVERY_RMS,
            0u, 0u, NULL, NULL, 0u, 0u, NULL, 0, 0, 0u, NULL, NULL, NULL,
            SPECK32_EXACT_GPU_DL_HISTOGRAM_AUTO) !=
        FWHT_ERROR_BACKEND_UNAVAILABLE) {
        fputs("no-CUDA GPU DDT auxiliary wrapper did not report backend unavailability\n", stderr);
        fclose(output);
        return 1;
    }
#endif

    derived_output = speck32_sweep_default_derived_csv_output("linear.csv", "_zc.csv");
    if (derived_output == NULL || !expect_text("derived output", derived_output, "linear_zc.csv")) {
        free(derived_output);
        fclose(output);
        return 1;
    }
    free(derived_output);

    speck32_sweep_initialize_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2, 4u);
    speck32_sweep_update_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2, raw_values, 4u);
    if ((zero_survivors[0] & (UINT64_C(1) << 1u)) == 0u ||
        (zero_survivors[0] & (UINT64_C(1) << 2u)) != 0u ||
        min_walsh_v2[1] != DISCOVERY_V2_UNSEEN || min_walsh_v2[2] != 6u ||
        min_walsh_v2[3] != 4u || key_count_at_min_v2[2] != 1u) {
        fputs("raw auxiliary tracking mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    discovery_v2_insert_top(v2_entries,
                            &v2_entry_count,
                            2u,
                            (discovery_v2_entry_t){UINT32_C(2), UINT32_C(3), 4u, 1u});
    discovery_v2_insert_top(v2_entries,
                            &v2_entry_count,
                            2u,
                            (discovery_v2_entry_t){UINT32_C(1), UINT32_C(8), 4u, 2u});
    if (v2_entry_count != 2u || v2_entries[0].fixed_mask != UINT32_C(1)) {
        fputs("2-adic ranking mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    speck32_sweep_initialize_lower_tail(lower_tail, 2u, 3u);
    speck32_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_values_one, 3u);
    speck32_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_values_two, 3u);
    speck32_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_values_three, 3u);
    speck32_sweep_collect_lower_tail_top_entries(lower_tail, 2u, 3u, 0u, 1u, entries);
    if (entries[0].mask != UINT32_C(2) ||
        fabs(entries[0].score - 5.5 / SPECK32_SWEEP_STABLE_SCALE) > 1e-12) {
        fputs("lower-tail aggregation mismatch\n", stderr);
        fclose(output);
        return 1;
    }

    speck32_linear_sweep_write_csv_header(output, &options);
    speck32_linear_sweep_write_rows(output, &options, fixed_masks, values, 1u, 3u,
                                    stable_mean_abs, stable_m2_abs, entries);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("stable CSV", buffer,
                     "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
                     "7,random_keys,,2,0x0000000000001234,stable,2,input,0x00000003,2,1,0x00000001,mean_abs_minus_stddev,+2^(-1.0000),2^(-1.0000),2^(-1.0000),0\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
    options.key_count = 3u;
    options.tail_fraction = 0.5;
    options.tail_key_count = 2u;
    speck32_linear_sweep_write_csv_header(output, &options);
    speck32_linear_sweep_write_rows(output, &options, fixed_masks, values, 1u, 3u,
                                    lower_tail, NULL, entries);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("lower-tail CSV", buffer,
                     "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,tail_fraction,tail_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
                     "7,random_keys,,3,0x0000000000001234,lower-tail,3,0.5,2,input,0x00000003,2,1,0x00000002,lower_tail_mean_abs,2^(-13.5406),2^(-13.5406)\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    options.key_count = 2u;
    options.tail_fraction = 0.0;
    options.tail_key_count = 0u;
    if (speck32_sweep_parse_discovery_mode("max-abs", &options.discovery_mode)) {
        fputs("max-abs discovery mode was accepted\n", stderr);
        fclose(output);
        return 1;
    }
    speck32_linear_sweep_write_aux_header(output, &options, false);
    speck32_linear_sweep_write_zc_entry(output, &options, UINT32_C(0x00000003), UINT32_C(0x00000002));
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("zero-correlation CSV", buffer,
                     "rounds,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n"
                     "7,random_keys,,2,0x0000000000001234,input,0x00000003,2,0x00000002,ZC_all_tested_keys_exact_zero\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    speck32_linear_sweep_write_aux_header(output, &options, true);
    speck32_linear_sweep_write_v2_entry(output,
                                        &options,
                                        &(discovery_v2_entry_t){UINT32_C(0x00000003), UINT32_C(0x00000002),
                                                                 4u, 1u},
                                        1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("2-adic CSV", buffer,
                     "rounds,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                     "7,random_keys,,2,0x0000000000001234,input,0x00000003,2,1,0x00000002,4,1,walsh_divisible_by_2_power_all_tested_keys\n")) {
        fclose(output);
        return 1;
    }

    fclose(output);
    puts("speck32 sweep CSV self-test passed");
    return 0;
}