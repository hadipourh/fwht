#include <stdio.h>
#include <string.h>

#define main simon32_boomerang_linear_sweep_program_main
#include "../tools/simon32_boomerang_linear_sweep.c"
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

int main(void) {
    simon32_bl_sweep_options_t options;
    simon32_exact_top_entry_t entries[1];
    const uint32_t input_differences[1] = {UINT32_C(0x00000001)};
    const uint32_t output_differences[1] = {UINT32_C(0x00000002)};
    char buffer[1024];
    FILE* output = tmpfile();

    if (output == NULL) {
        return 1;
    }
    {
        char* argv[] = {
            "simon32_boomerang_linear_sweep", "--rounds", "11",
            "--key", "0x1918111009080100", "--input-difference", "0x1",
            "--output-difference", "0x2", "--csv-output", "bl.csv"
        };

        if (simon32_bl_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            !options.input_difference_is_set || !options.output_difference_is_set ||
            options.input_difference != UINT32_C(0x1) || options.output_difference != UINT32_C(0x2) ||
            simon32_bl_sweep_selector_count(options.input_selector_max_weight,
                                             options.input_difference_is_set) != 1u ||
            simon32_bl_sweep_selector_count(options.output_selector_max_weight,
                                             options.output_difference_is_set) != 1u) {
            fputs("pinned boomerang selector parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "simon32_boomerang_linear_sweep", "--rounds", "11",
            "--key", "0x1918111009080100", "--input-difference", "0x1",
            "--input-selector-weight", "1", "--csv-output", "bl.csv"
        };

        if (simon32_bl_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) == 0) {
            fputs("conflicting boomerang input selector options were accepted\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "simon32_boomerang_linear_sweep", "--rounds", "11",
            "--key", "0x1918111009080100", "--selector-weight", "1",
            "--discovery-mode", "stable", "--csv-output", "bl.csv"
        };

        if (simon32_bl_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) == 0) {
            fputs("single-key stable boomerang mode was accepted\n", stderr);
            fclose(output);
            return 1;
        }
    }

    memset(&options, 0, sizeof(options));
    options.rounds = 11u;
    options.key_is_set = true;
    options.key = UINT64_C(0x1918111009080100);
    options.top_k = 1u;
    options.discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    entries[0].mask = UINT32_C(0x00000004);
    entries[0].value = 0.25;
    entries[0].score = 0.25;
    entries[0].mean_abs = 0.0;
    entries[0].stddev_abs = 0.0;
    simon32_bl_sweep_write_header(output, &options);
    simon32_bl_sweep_write_gpu_rows(output, &options, input_differences,
                                    output_differences, entries, 1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        strcmp(buffer,
               "rounds,key_mode,key_hex,num_keys,seed_hex,input_difference_hex,input_difference_weight,output_difference_hex,output_difference_weight,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
               "11,single_key,0x1918111009080100,,,0x00000001,1,0x00000002,1,1,0x00000004,coefficient,+2^(-2.0000),2^(-2.0000)\n") != 0) {
        fputs("boomerang-linear CSV mismatch\n", stderr);
        fclose(output);
        return 1;
    }

    fclose(output);
    puts("simon32 boomerang-linear sweep self-test passed");
    return 0;
}