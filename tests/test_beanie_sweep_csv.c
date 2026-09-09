#include <stdio.h>
#include <string.h>

#define main beanie_linear_sweep_program_main
#include "../tools/beanie_linear_sweep.c"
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
    beanie_linear_sweep_options_t options;
    beanie_sweep_top_entry_t entries[1];
    discovery_v2_entry_t v2_entries[2];
    const double values[3] = {0.0, -0.25, 0.125};
    const double raw_values[4] = {0.0, 0.0, -64.0, 16.0};
    const float stable_mean_abs[3] = {0.0f, 32768.0f, 16384.0f};
    const float stable_m2_abs[3] = {0.0f, 0.0f, 0.0f};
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
    options.total_rounds = 7u;
    options.rounds_r1 = 7u;
    options.rounds_r2 = 7u;
    options.key_count_is_set = true;
    options.key_count = 2u;
    options.seed = UINT64_C(0x1234);
    options.mode = BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK;
    options.top_k = 1u;
    options.v2_top_k = 2u;
    options.discovery_mode = BEANIE_SWEEP_DISCOVERY_STABLE;

    derived_output = beanie_sweep_default_derived_csv_output("linear.csv", "_zc.csv");
    if (derived_output == NULL || !expect_text("derived output", derived_output, "linear_zc.csv")) {
        free(derived_output);
        fclose(output);
        return 1;
    }
    free(derived_output);

    beanie_sweep_initialize_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2, 4u);
    beanie_sweep_update_auxiliary(zero_survivors, min_walsh_v2, key_count_at_min_v2, raw_values, 4u);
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

    beanie_linear_sweep_write_csv_header(output, &options);
    beanie_linear_sweep_write_rows(output, &options, fixed_masks, values, 1u, 3u,
                                   stable_mean_abs, stable_m2_abs, entries);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("stable CSV", buffer,
                     "rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n"
                     "7,random_keys,,,2,0x0000000000001234,stable,2,input,0x00000003,2,1,0x00000001,mean_abs_minus_stddev,+2^(-1.0000),2^(-1.0000),2^(-1.0000),0,7,7,,7,standalone\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.discovery_mode = BEANIE_SWEEP_DISCOVERY_RMS;
    if (beanie_sweep_parse_discovery_mode("max-abs", &options.discovery_mode)) {
        fputs("max-abs discovery mode was accepted\n", stderr);
        fclose(output);
        return 1;
    }
    beanie_linear_sweep_write_aux_header(output, &options, false);
    beanie_linear_sweep_write_zc_entry(output, &options, UINT32_C(0x00000003), UINT32_C(0x00000002));
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("zero-correlation CSV", buffer,
                     "rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n"
                     "7,random_keys,,,2,0x0000000000001234,input,0x00000003,2,0x00000002,ZC_all_tested_keys_exact_zero,7,7,,7,standalone\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    beanie_linear_sweep_write_aux_header(output, &options, true);
    beanie_linear_sweep_write_v2_entry(output,
                                       &options,
                                       &(discovery_v2_entry_t){UINT32_C(0x00000003), UINT32_C(0x00000002),
                                                                4u, 1u},
                                       1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_text("2-adic CSV", buffer,
                     "rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n"
                     "7,random_keys,,,2,0x0000000000001234,input,0x00000003,2,1,0x00000002,4,1,walsh_divisible_by_2_power_all_tested_keys,7,7,,7,standalone\n")) {
        fclose(output);
        return 1;
    }

    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    options.ushape_mode = true;
    options.total_rounds = 5u;
    options.rounds_r1 = 2u;
    options.rounds_r2 = 3u;
    beanie_linear_sweep_write_csv_header(output, &options);
    beanie_linear_sweep_write_rows(output, &options, fixed_masks, values, 1u, 3u,
                                   NULL, NULL, entries);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        strstr(buffer, "key_T2_hex,total_rounds,round_window\n") == NULL ||
        strstr(buffer, ",2,3,,5,bottom_suffix_v1\n") == NULL) {
        fputs("U-shape schedule provenance missing from CSV\n", stderr);
        fclose(output);
        return 1;
    }
    fclose(output);
    puts("beanie sweep CSV self-test passed");
    return 0;
}
