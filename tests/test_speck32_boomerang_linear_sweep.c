#include <stdio.h>
#include <string.h>

#define main speck32_boomerang_linear_sweep_program_main
#include "../tools/speck32_boomerang_linear_sweep.c"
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
    speck32_bl_sweep_options_t options;
    speck32_sweep_top_entry_t entries[1];
    char buffer[1024];
    FILE* output = tmpfile();

    if (output == NULL) {
        return 1;
    }
    {
        char* argv[] = {
            "speck32_boomerang_linear_sweep", "--rounds", "10", "--num-keys", "5",
            "--seed", "0x1234", "--input-difference", "0x28000010",
            "--output-difference", "0x81028108", "--discovery-mode", "stable",
            "--csv-output", "bl.csv"
        };

        if (speck32_bl_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            options.rounds != 10u || options.key_count != 5u ||
            options.input_difference != UINT32_C(0x28000010) ||
            options.output_difference != UINT32_C(0x81028108) ||
            options.discovery_mode != SPECK32_SWEEP_DISCOVERY_STABLE) {
            fputs("stable pinned boomerang parsing mismatch\n", stderr);
            fclose(output);
            return 1;
        }
    }
    {
        char* argv[] = {
            "speck32_boomerang_linear_sweep", "--rounds", "10", "--key", "0x1",
            "--input-difference", "0x28000010", "--output-difference", "0x81028108",
            "--discovery-mode", "stable", "--csv-output", "bl.csv"
        };

        if (speck32_bl_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) == 0) {
            fputs("single-key stable boomerang mode was accepted\n", stderr);
            fclose(output);
            return 1;
        }
    }

    memset(&options, 0, sizeof(options));
    options.rounds = 10u;
    options.key_is_set = true;
    options.key = UINT64_C(0x1918111009080100);
    options.input_difference = UINT32_C(0x28000010);
    options.output_difference = UINT32_C(0x81028108);
    options.top_k = 1u;
    entries[0].mask = UINT32_C(0x00000004);
    entries[0].value = 0.25;
    entries[0].score = 0.25;
    entries[0].mean_abs = 0.0;
    entries[0].stddev_abs = 0.0;
    speck32_bl_sweep_write_header(output, &options);
    speck32_bl_sweep_write_rows(output, &options, entries);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        strcmp(buffer,
               "rounds,key_mode,key_hex,num_keys,seed_hex,input_difference_hex,output_difference_hex,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n"
               "10,single_key,0x1918111009080100,,,0x28000010,0x81028108,1,0x00000004,coefficient,+2^(-2.0000),2^(-2.0000)\n") != 0) {
        fputs("boomerang-linear CSV mismatch\n", stderr);
        fclose(output);
        return 1;
    }

    fclose(output);
    puts("speck32 boomerang-linear sweep self-test passed");
    return 0;
}