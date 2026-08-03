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
    uint32_t selectors[528];
    char buffer[2048];
    FILE* output = tmpfile();

    if (output == NULL) return 1;
    {
        char* argv[] = {
            "rc532_linear_sweep", "--total-rounds", "12", "--offset", "4", "--rounds", "3",
            "--key", "000102030405060708090a0b0c0d0e0f", "--fixed-side", "output",
            "--active-input-word", "1", "--output-word", "0", "--fixed-input", "0x89abcdef",
            "--selector-weight", "1", "--csv-output", "linear.csv", "--zc-csv-output", "zc.csv",
            "--v2-csv-output", "v2.csv", "--v2-top", "4"
        };

        if (rc532_sweep_parse_options((int)(sizeof(argv) / sizeof(argv[0])),
                                      argv,
                                      RC532_SWEEP_LINEAR,
                                      &options) != 0 ||
            options.total_rounds != 12u || options.offset != 4u || options.rounds != 3u ||
            options.fixed_input_side || options.active_input_word != 1u ||
            options.output_word != 0u || options.fixed_input != UINT32_C(0x89abcdef) ||
            options.v2_top_k != 4u ||
            rc532_sweep_enumerate_selectors(options.selector_max_weight,
                                             selectors) != RC532_EXACT_WORD_BITS ||
            selectors[0] != UINT32_C(1) || selectors[31] != UINT32_C(0x80000000)) {
            fputs("RC5 linear sweep option parsing mismatch\n", stderr);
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

    memset(&options, 0, sizeof(options));
    options.total_rounds = 12u;
    options.offset = 4u;
    options.rounds = 3u;
    options.key_is_set = true;
    options.fixed_input_side = true;
    options.fixed_input = UINT32_C(0x89abcdef);
    options.active_input_word = 1u;
    options.output_word = 0u;
    entries[0].mask = UINT32_C(0x00000002);
    entries[0].value = 0.25;
    entries[0].score = 0.25;
    entries[0].mean_abs = 0.0;
    entries[0].stddev_abs = 0.0;
    memcpy(options.key,
           (const uint8_t[]){0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                             0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x0du, 0x0eu, 0x0fu},
           sizeof(options.key));
    rc532_sweep_write_header(output, RC532_SWEEP_LINEAR, false);
    rc532_sweep_write_rows(output,
                           &options,
                           RC532_SWEEP_LINEAR,
                           UINT32_C(0x00000001),
                           entries,
                           1u,
                           false,
                           false);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("linear header", buffer, "total_rounds,offset,rounds,key_mode,key_hex") ||
        !expect_contains("linear row", buffer,
                         "12,4,3,single_key,0x000102030405060708090a0b0c0d0e0f,,,1,0x89abcdef,0,input,0x00000001,1,1,0x00000002,correlation,+2^(-2.0000),2^(-2.0000)")) {
        fclose(output);
        return 1;
    }
    if (freopen(NULL, "w+", output) == NULL) {
        fclose(output);
        return 1;
    }
    rc532_sweep_write_aux_header(output, RC532_SWEEP_DL, false, false);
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
    rc532_sweep_write_aux_header(output, RC532_SWEEP_LINEAR, false, true);
    rc532_sweep_write_v2_entry(output, &options, RC532_SWEEP_LINEAR, &v2_entry, 1u);
    if (!read_stream(output, buffer, sizeof(buffer)) ||
        !expect_contains("v2 row", buffer,
                         "input,0x00000001,1,1,0x00000002,4,1,walsh_divisible_by_2_power_all_tested_keys")) {
        fclose(output);
        return 1;
    }
    fclose(output);
    puts("RC5-32 sweep CSV self-test passed.");
    return 0;
}