#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../tools/discovery_zc_v2.h"

#define main katan32_sweep_program_main
#include "../tools/katan32_sweep.c"
#undef main

static int check_equal(const char* label, const char* actual, const char* expected) {
    if (strcmp(actual, expected) != 0) {
        fprintf(stderr, "%s mismatch:\nactual:   %s\nexpected: %s\n", label, actual, expected);
        return 0;
    }
    return 1;
}

static int read_stream(FILE* stream, char* buffer, size_t buffer_size) {
    size_t read_count;

    if (fflush(stream) != 0 || fseek(stream, 0L, SEEK_SET) != 0) {
        return 0;
    }
    read_count = fread(buffer, 1u, buffer_size - 1u, stream);
    buffer[read_count] = '\0';
    return !ferror(stream);
}

int main(void) {
    katan32_sweep_options_t options;
    char* max_abs_args[] = {"test", "--discovery-mode", "max-abs"};
    char* lower_tail_args[] = {
        "test", "--rounds", "100", "--start-round", "0", "--num-keys", "3",
        "--csv-output", "test.csv", "--discovery-mode", "lower-tail", "--tail-fraction", "0.50"
    };
    katan32_sweep_entry_t entries[2];
    discovery_v2_entry_t v2_entries[2];
    uint32_t selectors[528];
    const float stable_mean_abs[3] = {0.0f, 6553.6f, 21299.2f};
    const float stable_m2_abs[3] = {0.0f, 0.0f, 805306368.0f};
    const double lower_tail_spectra[3][3] = {
        {0.0, 0.25, 0.125},
        {0.0, 0.125, 0.5},
        {0.0, 0.75, 0.75}
    };
    float lower_tail[6];
    uint8_t min_walsh_v2 = DISCOVERY_V2_UNSEEN;
    uint8_t key_count_at_min_v2 = 0u;
    size_t v2_entry_count = 0u;
    char buffer[1024];
    FILE* output = tmpfile();

    if (output == NULL) {
        fputs("unable to create temporary CSV stream\n", stderr);
        return 1;
    }
    if (katan32_sweep_parse(3, max_abs_args, KATAN32_SWEEP_LINEAR, &options) != -1) {
        fputs("max-abs discovery mode was accepted\n", stderr);
        fclose(output);
        return 1;
    }
    if (katan32_sweep_parse((int)(sizeof(lower_tail_args) / sizeof(lower_tail_args[0])),
                            lower_tail_args,
                            KATAN32_SWEEP_LINEAR,
                            &options) != 0 ||
        options.discovery_mode != SPECK32_SWEEP_DISCOVERY_LOWER_TAIL ||
        fabs(options.tail_fraction - 0.5) > 1e-12) {
        fputs("lower-tail discovery mode parsing mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    if (katan32_exact_gpu_auxiliary_metadata_bytes(1u) !=
            2u * katan32_exact_domain_size() +
                ((katan32_exact_domain_size() + 63u) / 64u) * sizeof(uint64_t) ||
        katan32_exact_gpu_auxiliary_reduction_bytes(7u) !=
            7u * ((size_t)KATAN32_EXACT_GPU_AUX_REDUCTION_BLOCKS + 1u) *
                KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES +
                7u * sizeof(uint32_t)) {
        fputs("GPU auxiliary memory accounting mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    discovery_v2_update(&min_walsh_v2, &key_count_at_min_v2, 0);
    discovery_v2_update(&min_walsh_v2, &key_count_at_min_v2, -64);
    discovery_v2_update(&min_walsh_v2, &key_count_at_min_v2, 0);
    discovery_v2_update(&min_walsh_v2, &key_count_at_min_v2, 32);
    discovery_v2_update(&min_walsh_v2, &key_count_at_min_v2, 16);
    if (min_walsh_v2 != 4u || key_count_at_min_v2 != 1u) {
        fputs("v2 floor update mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    discovery_v2_insert_top(v2_entries,
                            &v2_entry_count,
                            2u,
                            (discovery_v2_entry_t){UINT32_C(2), UINT32_C(3), 4u, 3u});
    discovery_v2_insert_top(v2_entries,
                            &v2_entry_count,
                            2u,
                            (discovery_v2_entry_t){UINT32_C(1), UINT32_C(8), 4u, 4u});
    discovery_v2_insert_top(v2_entries,
                            &v2_entry_count,
                            2u,
                            (discovery_v2_entry_t){UINT32_C(0), UINT32_C(1), 3u, 255u});
    if (v2_entry_count != 2u || v2_entries[0].fixed_mask != UINT32_C(1) ||
        v2_entries[1].fixed_mask != UINT32_C(2)) {
        fputs("v2 floor-support ranking mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    if (katan32_sweep_enumerate_selectors(1u, selectors) != 32u ||
        selectors[0] != UINT32_C(0x00000001) ||
        selectors[31] != UINT32_C(0x80000000) ||
        katan32_sweep_enumerate_selectors(2u, selectors) != 528u) {
        fputs("selector-weight enumeration mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    if (!katan32_sweep_find_stable_top(stable_mean_abs,
                                       stable_m2_abs,
                                       3u,
                                       4u,
                                       2u,
                                       false,
                                       entries) ||
        entries[0].mask != UINT32_C(0x00000001) || fabs(entries[0].value - 0.10) > 1e-6 ||
        fabs(entries[0].mean_abs - 0.10) > 1e-6 || fabs(entries[0].stddev_abs) > 1e-6 ||
        entries[1].mask != UINT32_C(0x00000002) || fabs(entries[1].value - 0.075) > 1e-6 ||
        fabs(entries[1].mean_abs - 0.325) > 1e-6 || fabs(entries[1].stddev_abs - 0.25) > 1e-6) {
        fprintf(stderr,
                "stable discovery ranking mismatch: "
                "0x%08" PRIx32 " %.17g, 0x%08" PRIx32 " %.17g\n",
                entries[0].mask,
                entries[0].value,
                entries[1].mask,
                entries[1].value);
        fclose(output);
        return 1;
    }
    katan32_sweep_initialize_lower_tail(lower_tail, 2u, 3u);
    for (size_t key_index = 0u; key_index < 3u; ++key_index) {
        katan32_sweep_accumulate_lower_tail(lower_tail, 2u, lower_tail_spectra[key_index], 3u);
    }
    if (!katan32_sweep_find_lower_tail_top(lower_tail, 2u, 3u, 2u, false, entries) ||
        entries[0].mask != UINT32_C(0x00000002) || fabs(entries[0].value - 0.3125) > 1e-6 ||
        entries[1].mask != UINT32_C(0x00000001) || fabs(entries[1].value - 0.1875) > 1e-6) {
        fputs("lower-tail discovery ranking mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    memset(&options, 0, sizeof(options));
    options.rounds = 100u;
    options.start_round = 0u;
    options.has_key_count = true;
    options.key_count = 2u;
    options.seed = UINT64_C(0x123456789abcdef0);
    options.fixed_input = true;
    entries[0].mask = UINT32_C(0x80000000);
    entries[0].value = 0.25;
    entries[0].score = 0.25;

    katan32_sweep_write_csv_header(output, KATAN32_SWEEP_LINEAR, false, false);
    katan32_sweep_write_entries(output,
                                 &options,
                                 KATAN32_SWEEP_LINEAR,
                                 UINT32_C(0x00000003),
                                 entries,
                                 1u,
                                 true,
                                 false,
                                 false);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !check_equal("linear CSV",
                     buffer,
                     "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
                     "100,0,random_keys,,2,0x123456789abcdef0,input,0x00000003,2,1,0x80000000,rms,2^(-2.0000),2^(-2.0000)\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.has_key_count = true;
    options.has_key = false;
    options.key_count = 5u;
    entries[0].mask = UINT32_C(0x00000010);
    entries[0].value = 0.125;
    entries[0].score = 0.125;
    entries[0].mean_abs = 0.25;
    entries[0].stddev_abs = 0.125;
    katan32_sweep_write_csv_header(output, KATAN32_SWEEP_LINEAR, true, false);
    katan32_sweep_write_entries(output,
                                 &options,
                                 KATAN32_SWEEP_LINEAR,
                                 UINT32_C(0x00000003),
                                 entries,
                                 1u,
                                 false,
                                 true,
                                 false);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !check_equal("discovery CSV",
                     buffer,
                     "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
                     "100,0,random_keys,,5,0x123456789abcdef0,stable,5,input,0x00000003,2,1,0x00000010,mean_abs_minus_stddev,+2^(-3.0000),2^(-3.0000),2^(-2.0000),2^(-3.0000)\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.key_count = 3u;
    options.seed = UINT64_C(0x0000000000001234);
    options.tail_fraction = 0.5;
    options.tail_key_count = 2u;
    entries[0].mask = UINT32_C(0x00000002);
    entries[0].value = 0.3125;
    entries[0].score = 0.3125;
    katan32_sweep_write_csv_header(output, KATAN32_SWEEP_LINEAR, false, true);
    katan32_sweep_write_entries(output,
                                 &options,
                                 KATAN32_SWEEP_LINEAR,
                                 UINT32_C(0x00000003),
                                 entries,
                                 1u,
                                 false,
                                 false,
                                 true);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !check_equal("lower-tail CSV",
                     buffer,
                     "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,tail_fraction,tail_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
                     "100,0,random_keys,,3,0x0000000000001234,lower-tail,3,0.5,2,input,0x00000003,2,1,0x00000002,lower_tail_mean_abs,2^(-1.6781),2^(-1.6781)\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    options.has_key_count = false;
    options.has_key = true;
    options.key[0] = 1u;
    entries[0].mask = UINT32_C(0x00000008);
    entries[0].value = -0.5;
    entries[0].score = 0.5;
    katan32_sweep_write_csv_header(output, KATAN32_SWEEP_DL, false, false);
    katan32_sweep_write_entries(output,
                                 &options,
                                 KATAN32_SWEEP_DL,
                                 UINT32_C(0x00000005),
                                 entries,
                                 1u,
                                 false,
                                 false,
                                 false);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !check_equal("differential-linear CSV",
                     buffer,
                     "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
                     "100,0,single_key,0x00000000000000000001,,,0x00000005,2,1,0x00000008,coefficient,-2^(-1.0000),2^(-1.0000)\n")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }

    if (katan32_sweep_recover_walsh_numerator(-0.5) != -INT64_C(2147483648)) {
        fputs("normalized Walsh numerator recovery mismatch\n", stderr);
        fclose(output);
        return 1;
    }
    options.has_key_count = true;
    options.has_key = false;
    options.key_count = 5u;
    options.seed = UINT64_C(0x123456789abcdef0);
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    v2_entries[0] = (discovery_v2_entry_t){UINT32_C(0x00000003), UINT32_C(0x00000020), 5u, 3u};
    katan32_sweep_write_aux_header(output, KATAN32_SWEEP_LINEAR, false, false, true);
    katan32_sweep_write_v2_entry(output,
                                  &options,
                                  KATAN32_SWEEP_LINEAR,
                                  v2_entries,
                                  1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !check_equal("v2 CSV",
                     buffer,
                     "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                     "100,0,random_keys,,5,0x123456789abcdef0,input,0x00000003,2,1,0x00000020,5,3,walsh_divisible_by_2_power_all_tested_keys\n")) {
        fclose(output);
        return 1;
    }

    fclose(output);
    puts("katan32 sweep CSV self-test passed");
    return 0;
}
