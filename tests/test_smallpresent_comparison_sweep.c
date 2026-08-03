#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define main smallpresent_comparison_sweep_program_main
#include "../tools/smallpresent_comparison_sweep.c"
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
    smallpresent_comparison_options_t options;
    const char* temporary_directory = getenv("TMPDIR");
    char output_path[PATH_MAX];
    char csv[4096];
    int output_fd;

    {
        char* argv[] = {
            "smallpresent_comparison_sweep", "--ns", "2", "--rounds", "3",
            "--num-keys", "2", "--seed", "0x1234", "--discovery-mode", "stable",
            "--csv-output", "comparison.csv"
        };

        if (smallpresent_comparison_parse((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) != 0 ||
            options.ns != 2u || options.rounds != 3u || options.key_count != 2u ||
            options.mode != SMALLPRESENT_COMPARISON_STABLE) {
            fputs("stable comparison parsing mismatch\n", stderr);
            return 1;
        }
    }
    {
        char* argv[] = {
            "smallpresent_comparison_sweep", "--ns", "2", "--rounds", "3",
            "--num-keys", "1", "--seed", "0x1234", "--discovery-mode", "stable",
            "--csv-output", "comparison.csv"
        };

        if (smallpresent_comparison_parse((int)(sizeof(argv) / sizeof(argv[0])), argv, &options) == 0) {
            fputs("single-key stable comparison was accepted\n", stderr);
            return 1;
        }
    }
    if (temporary_directory == NULL ||
        snprintf(output_path,
                 sizeof(output_path),
                 "%s/libfwht-smallpresent-comparison-XXXXXX",
                 temporary_directory) >= (int)sizeof(output_path)) {
        return 1;
    }
    output_fd = mkstemp(output_path);
    if (output_fd < 0 || close(output_fd) != 0) {
        return 1;
    }
    {
    {
        char* argv[] = {
            "smallpresent_comparison_sweep", "--ns", "1", "--rounds", "3",
            "--num-keys", "1", "--seed", "0x1234", "--top", "226",
            "--csv-output", "comparison.csv", "--dry-run"
        };

        if (smallpresent_comparison_sweep_program_main((int)(sizeof(argv) / sizeof(argv[0])), argv) == 0) {
            fputs("oversized comparison top count was accepted\n", stderr);
            return 1;
        }
    }
        char* argv[] = {
            "smallpresent_comparison_sweep", "--ns", "1", "--rounds", "3",
            "--num-keys", "2", "--seed", "0x1234", "--discovery-mode", "stable",
            "--top", "1", "--backend", "cpu", "--csv-output", output_path, "--force"
        };

        if (smallpresent_comparison_sweep_program_main((int)(sizeof(argv) / sizeof(argv[0])), argv) != 0) {
            remove(output_path);
            return 1;
        }
    }
    {
        FILE* output = fopen(output_path, "r");

        if (output == NULL || !read_stream(output, csv, sizeof(csv))) {
            if (output != NULL) fclose(output);
            remove(output_path);
            return 1;
        }
        fclose(output);
    }
    remove(output_path);
    if (strstr(csv, "attack,ns,block_bits") == NULL ||
        strstr(csv, "boomerang,1,4,3") == NULL ||
        strstr(csv, "differential_linear,1,4,3") == NULL ||
        strstr(csv, "boomerang_linear,1,4,3") == NULL ||
        strstr(csv, "mean_minus_stddev_probability") == NULL ||
        strstr(csv, "mean_minus_stddev_squared_correlation") == NULL) {
        fputs("comparison CSV mismatch\n", stderr);
        return 1;
    }
    puts("smallpresent comparison sweep self-test passed");
    return 0;
}