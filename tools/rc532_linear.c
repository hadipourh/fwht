#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ciphers/rc5/rc532_exact.h"

typedef enum {
    RC532_LINEAR_FIXED_INPUT_MASK,
    RC532_LINEAR_FIXED_OUTPUT_MASK
} rc532_linear_mode_t;

typedef struct {
    uint8_t key[RC532_EXACT_KEY_BYTES];
    unsigned int total_rounds;
    unsigned int offset;
    unsigned int rounds;
    uint32_t mask;
    size_t top_k;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    rc532_linear_mode_t mode;
    bool key_is_set;
    bool rounds_is_set;
    bool final_half_round;
    bool mode_is_set;
    bool use_codebook;
    bool force;
    bool dry_run;
} rc532_linear_options_t;

typedef struct {
    uint32_t mask;
    double correlation;
    double score;
} rc532_linear_top_entry_t;

static void print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --key <hex128> (--input-mask <hex32> | --output-mask <hex32>) [options]\n"
            "\n"
            "Exact RC5-16/r/16 linear analysis over the full 32-bit block domain.\n"
            "\n"
            "Options:\n"
            "  --key <hex128>        16 RC5 key bytes (32 hexadecimal digits, byte order as written).\n"
            "  --total-rounds <n>    Expanded RC5-16 round count (default: 12).\n"
            "  --offset <n>          First conventional round; zero includes whitening (default: 0).\n"
            "  --rounds <n>          Complete-round window length; default ends at total rounds.\n"
            "  --final-half-round    Apply the A update of the next conventional round.\n"
            "  --input-mask <hex32>  Fix an input mask and compute all output correlations.\n"
            "  --output-mask <hex32> Fix an output mask and compute all input correlations.\n"
            "  --backend <name>      auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>         OpenMP thread count (default: 0 = runtime default).\n"
            "  --gpu-device <n>      CUDA device index (default: 0).\n"
            "  --codebook            Materialize the full-block codebook (adds 16 GiB).\n"
            "  --top <n>             Print strongest n nonzero masks (default: 16).\n"
            "  --dry-run             Print the plan and required memory, then exit.\n"
            "  --force               Permit the full 2^32 spectrum allocation (32 GiB).\n"
            "  --help                Show this message.\n"
            "\n"
            "For offset > 0, input is the state immediately before conventional round offset;\n"
            "no whitening is applied. Every --rounds value denotes complete RC5 rounds.\n",
            program);
}

static int parse_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long value;
    if (text == NULL || out_value == NULL) return 0;
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || value > SIZE_MAX) return 0;
    *out_value = (size_t)value;
    return 1;
}

static int parse_u32(const char* text, uint32_t* out_value) {
    size_t value;
    if (!parse_size(text, &value) || value > UINT32_MAX) return 0;
    *out_value = (uint32_t)value;
    return 1;
}

static int parse_unsigned(const char* text, unsigned int* out_value) {
    size_t value;
    if (!parse_size(text, &value) || value > UINT32_MAX) return 0;
    *out_value = (unsigned int)value;
    return 1;
}

static int parse_nonnegative_int(const char* text, int* out_value) {
    size_t value;
    if (!parse_size(text, &value) || value > INT32_MAX) return 0;
    *out_value = (int)value;
    return 1;
}

static int hex_digit_value(char digit) {
    if (digit >= '0' && digit <= '9') return digit - '0';
    if (digit >= 'a' && digit <= 'f') return digit - 'a' + 10;
    if (digit >= 'A' && digit <= 'F') return digit - 'A' + 10;
    return -1;
}

static int parse_key(const char* text, uint8_t out_key[RC532_EXACT_KEY_BYTES]) {
    size_t index;
    if (text == NULL || out_key == NULL) return 0;
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) text += 2;
    if (strlen(text) != 2u * RC532_EXACT_KEY_BYTES) return 0;
    for (index = 0u; index < RC532_EXACT_KEY_BYTES; ++index) {
        const int high = hex_digit_value(text[2u * index]);
        const int low = hex_digit_value(text[2u * index + 1u]);
        if (high < 0 || low < 0) return 0;
        out_key[index] = (uint8_t)((high << 4u) | low);
    }
    return 1;
}

static int parse_backend(const char* text, fwht_backend_t* out_backend) {
    if (strcmp(text, "auto") == 0) *out_backend = FWHT_BACKEND_AUTO;
    else if (strcmp(text, "cpu") == 0) *out_backend = FWHT_BACKEND_CPU;
    else if (strcmp(text, "openmp") == 0) *out_backend = FWHT_BACKEND_OPENMP;
    else if (strcmp(text, "gpu") == 0) *out_backend = FWHT_BACKEND_GPU;
    else return 0;
    return 1;
}

static int parse_options(int argc, char** argv, rc532_linear_options_t* options) {
    int index;
    memset(options, 0, sizeof(*options));
    options->total_rounds = 12u;
    options->top_k = 16u;
    options->backend = FWHT_BACKEND_AUTO;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        }
        if (strcmp(argument, "--codebook") == 0) {
            options->use_codebook = true;
            continue;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (strcmp(argument, "--final-half-round") == 0) {
            options->final_half_round = true;
            continue;
        }
        if (++index >= argc) return -1;
        if (strcmp(argument, "--key") == 0) {
            if (!parse_key(argv[index], options->key)) return -1;
            options->key_is_set = true;
        } else if (strcmp(argument, "--total-rounds") == 0) {
            if (!parse_unsigned(argv[index], &options->total_rounds)) return -1;
        } else if (strcmp(argument, "--offset") == 0) {
            if (!parse_unsigned(argv[index], &options->offset)) return -1;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!parse_unsigned(argv[index], &options->rounds)) return -1;
            options->rounds_is_set = true;
        } else if (strcmp(argument, "--input-mask") == 0 || strcmp(argument, "--output-mask") == 0) {
            if (!parse_u32(argv[index], &options->mask) || options->mode_is_set) return -1;
            options->mode = strcmp(argument, "--input-mask") == 0
                ? RC532_LINEAR_FIXED_INPUT_MASK : RC532_LINEAR_FIXED_OUTPUT_MASK;
            options->mode_is_set = true;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!parse_backend(argv[index], &options->backend)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!parse_nonnegative_int(argv[index], &options->num_threads)) return -1;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            if (!parse_nonnegative_int(argv[index], &options->gpu_device)) return -1;
        } else if (strcmp(argument, "--top") == 0) {
            if (!parse_size(argv[index], &options->top_k) || options->top_k == 0u) return -1;
        } else {
            return -1;
        }
    }
    if (!options->key_is_set || !options->mode_is_set ||
        !rc532_exact_rounds_supported(options->total_rounds)) return -1;
    if (!options->rounds_is_set) {
        options->rounds = options->offset == 0u ? options->total_rounds
                                                 : options->total_rounds - options->offset + 1u;
    }
    if (!rc532_exact_round_window_half_supported(options->total_rounds,
                                                  options->offset,
                                                  options->rounds,
                                                  options->final_half_round ? 1u : 0u) ||
        (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) ||
        (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) ||
        (options->backend == FWHT_BACKEND_GPU && options->use_codebook)) return -1;
    return 0;
}

static void print_plan(const rc532_linear_options_t* options) {
    const size_t spectrum_bytes = rc532_exact_required_spectrum_bytes();
    const size_t codebook_bytes = options->use_codebook ? rc532_exact_required_codebook_bytes() : 0u;
    printf("RC5-16/r/16 exact 32-bit-block linear analysis\n");
    printf("  total rounds: %u\n", options->total_rounds);
    printf("  offset/window: %u/%u\n", options->offset, options->rounds);
    if (options->final_half_round) puts("  final half round: enabled");
    printf("  fixed %s mask: 0x%08" PRIx32 "\n",
           options->mode == RC532_LINEAR_FIXED_INPUT_MASK ? "input" : "output", options->mask);
    printf("  backend: %s\n", fwht_backend_name(options->backend));
    printf("  spectrum memory: %.2f GiB\n", (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  codebook memory: %.2f GiB\n", (double)codebook_bytes / (1024.0 * 1024.0 * 1024.0));
}

static void insert_top(rc532_linear_top_entry_t* entries, size_t entry_count,
                       uint32_t mask, double correlation) {
    size_t index;
    const double score = fabs(correlation);
    if (score <= entries[entry_count - 1u].score) return;
    entries[entry_count - 1u].mask = mask;
    entries[entry_count - 1u].correlation = correlation;
    entries[entry_count - 1u].score = score;
    for (index = entry_count - 1u; index > 0u && entries[index].score > entries[index - 1u].score; --index) {
        const rc532_linear_top_entry_t saved = entries[index - 1u];
        entries[index - 1u] = entries[index];
        entries[index] = saved;
    }
}

static void print_top_results(const double* spectrum, size_t spectrum_length, size_t top_k) {
    rc532_linear_top_entry_t* entries = malloc(top_k * sizeof(*entries));
    size_t index;
    if (entries == NULL) return;
    for (index = 0u; index < top_k; ++index) entries[index].score = -1.0;
    for (index = 1u; index < spectrum_length; ++index) insert_top(entries, top_k, (uint32_t)index, spectrum[index]);
    puts("Strongest nonzero block-mask correlations:");
    for (index = 0u; index < top_k && entries[index].score >= 0.0; ++index) {
        printf("  0x%08" PRIx32 "  correlation=%+.12g  |correlation|=%.12g\n",
               entries[index].mask, entries[index].correlation, entries[index].score);
    }
    free(entries);
}

int main(int argc, char** argv) {
    rc532_linear_options_t options;
    rc532_exact_key_t schedule;
    fwht_context_t* context = NULL;
    fwht_config_t config;
    double* spectrum = NULL;
    uint32_t* codebook = NULL;
    const size_t domain_size = rc532_exact_analysis_domain_size();
    fwht_status_t status;
    const int parse_result = parse_options(argc, argv, &options);
    if (parse_result != 0) return parse_result < 0 ? EXIT_FAILURE : EXIT_SUCCESS;
    print_plan(&options);
    if (options.dry_run) return EXIT_SUCCESS;
    if (!options.force) {
        fputs("Error: exact 2^32 analysis requires --force after the memory warning.\n", stderr);
        return EXIT_FAILURE;
    }
    if (!rc532_exact_init_key(&schedule, options.key, options.total_rounds) ||
        !rc532_exact_set_round_window_half(&schedule,
                                            options.offset,
                                            options.rounds,
                                            options.final_half_round ? 1u : 0u)) return EXIT_FAILURE;
    spectrum = malloc(rc532_exact_required_spectrum_bytes());
    if (spectrum == NULL) return EXIT_FAILURE;
    if (options.use_codebook) {
        codebook = malloc(rc532_exact_required_codebook_bytes());
        if (codebook == NULL) {
            free(spectrum);
            return EXIT_FAILURE;
        }
        status = rc532_exact_build_codebook(&schedule, codebook, domain_size);
        if (status != FWHT_SUCCESS) goto cleanup;
    }
    if (options.backend == FWHT_BACKEND_GPU) {
        status = options.mode == RC532_LINEAR_FIXED_INPUT_MASK
            ? rc532_exact_gpu_linear_output_spectrum_from_input_mask(&schedule, options.mask, spectrum,
                                                                       domain_size, options.gpu_device)
            : rc532_exact_gpu_linear_input_spectrum_from_output_mask(&schedule, options.mask, spectrum,
                                                                       domain_size, options.gpu_device);
    } else {
        config = fwht_default_config();
        config.backend = options.backend;
        config.num_threads = options.num_threads;
        context = fwht_create_context(&config);
        if (context == NULL) {
            status = FWHT_ERROR_OUT_OF_MEMORY;
            goto cleanup;
        }
        status = options.mode == RC532_LINEAR_FIXED_INPUT_MASK
            ? rc532_exact_linear_output_spectrum_from_input_mask(&schedule, options.mask, codebook, context,
                                                                  spectrum, domain_size)
            : rc532_exact_linear_input_spectrum_from_output_mask(&schedule, options.mask, codebook, context,
                                                                  spectrum, domain_size);
    }
    if (status == FWHT_SUCCESS) print_top_results(spectrum, domain_size, options.top_k);
    else fprintf(stderr, "Error: RC5-16 linear analysis failed: %s.\n", fwht_error_string(status));
cleanup:
    fwht_destroy_context(context);
    free(codebook);
    free(spectrum);
    return status == FWHT_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}