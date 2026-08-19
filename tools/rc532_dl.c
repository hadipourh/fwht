#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../ciphers/rc5/rc532_exact.h"

typedef struct {
    uint8_t key[RC532_EXACT_KEY_BYTES];
    uint64_t seed;
    unsigned int total_rounds;
    unsigned int offset;
    unsigned int rounds;
    uint32_t input_difference;
    uint32_t output_mask;
    size_t top_k;
    size_t key_count;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    const char* csv_out_path;
    const char* v2_csv_output_path;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool rounds_is_set;
    bool final_half_round;
    bool input_difference_is_set;
    bool output_mask_is_set;
    bool use_codebook;
    bool force;
    bool dry_run;
    bool verbose;
} rc532_dl_options_t;

typedef struct {
    uint32_t mask;
    double coefficient;
    double score;
} rc532_dl_top_entry_t;

#define RC532_DL_V2_UNSEEN UINT8_MAX

static void print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s (--key <hex128> | --num-keys <n> [--seed <u64>]) --input-difference <hex32> [--output-mask <hex32>] [options]\n"
            "\nExact RC5-16/r/16 differential-linear analysis over the full 32-bit block domain.\n"
            "\nOptions:\n"
            "  --key <hex128>            16 RC5 key bytes (32 hexadecimal digits, byte order as written).\n"
            "  --num-keys <n>            Evaluate n sampled 128-bit master keys in pinned-pair mode.\n"
            "  --seed <u64>              SplitMix64 seed for --num-keys; random when omitted.\n"
            "  --total-rounds <n>        Expanded RC5-16 round count (default: 12).\n"
            "  --offset <n>              First conventional round; zero includes whitening (default: 0).\n"
            "  --rounds <n>              Complete-round window length; default ends at total rounds.\n"
            "  --final-half-round        Apply the A update of the next conventional round.\n"
            "  --input-difference <hex32> Difference across the entire 32-bit plaintext block.\n"
            "  --output-mask <hex32>     With --input-difference, evaluate only that pair directly.\n"
            "  --backend <name>          auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>             OpenMP thread count (default: 0 = runtime default).\n"
            "  --gpu-device <n>          CUDA device index (default: 0).\n"
            "  --codebook                Materialize the full-block codebook (adds 16 GiB).\n"
            "  --top <n>                 Print strongest n nonzero output masks (default: 16).\n"
            "  --verbose                 Print each sampled-key coefficient in pinned-pair mode.\n"
            "  --csv-out <path>          Save pinned-pair coefficients for sampled keys.\n"
            "  --dry-run                 Print the plan and required memory, then exit.\n"
            "  --force                   Permit the full 2^32 spectrum allocation (32 GiB). Not needed for a pinned pair.\n"
            "  --help                    Show this message.\n",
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

static int parse_u64(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long value;

    if (text == NULL || out_value == NULL) return 0;
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return 0;
    *out_value = (uint64_t)value;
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

static int read_os_random_u64(uint64_t* out_value) {
    FILE* handle;
    size_t read_count;

    if (out_value == NULL) return 0;
    handle = fopen("/dev/urandom", "rb");
    if (handle == NULL) return 0;
    read_count = fread(out_value, 1u, sizeof(*out_value), handle);
    fclose(handle);
    return read_count == sizeof(*out_value);
}

static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void sample_key(uint64_t* state, uint8_t key[RC532_EXACT_KEY_BYTES]) {
    size_t word_index;

    for (word_index = 0u; word_index < RC532_EXACT_KEY_BYTES / sizeof(uint64_t);
         ++word_index) {
        const uint64_t word = splitmix64_next(state);
        size_t byte_index;

        for (byte_index = 0u; byte_index < sizeof(word); ++byte_index) {
            key[word_index * sizeof(word) + byte_index] =
                (uint8_t)(word >> (8u * byte_index));
        }
    }
}

static int parse_backend(const char* text, fwht_backend_t* out_backend) {
    if (strcmp(text, "auto") == 0) *out_backend = FWHT_BACKEND_AUTO;
    else if (strcmp(text, "cpu") == 0) *out_backend = FWHT_BACKEND_CPU;
    else if (strcmp(text, "openmp") == 0) *out_backend = FWHT_BACKEND_OPENMP;
    else if (strcmp(text, "gpu") == 0) *out_backend = FWHT_BACKEND_GPU;
    else return 0;
    return 1;
}

static int parse_options(int argc, char** argv, rc532_dl_options_t* options) {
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
        if (strcmp(argument, "--verbose") == 0) {
            options->verbose = true;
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
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!parse_size(argv[index], &options->key_count) || options->key_count == 0u) return -1;
            options->key_count_is_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!parse_u64(argv[index], &options->seed)) return -1;
            options->seed_is_set = true;
        } else if (strcmp(argument, "--total-rounds") == 0) {
            if (!parse_unsigned(argv[index], &options->total_rounds)) return -1;
        } else if (strcmp(argument, "--offset") == 0) {
            if (!parse_unsigned(argv[index], &options->offset)) return -1;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!parse_unsigned(argv[index], &options->rounds)) return -1;
            options->rounds_is_set = true;
        } else if (strcmp(argument, "--input-difference") == 0) {
            if (!parse_u32(argv[index], &options->input_difference)) return -1;
            options->input_difference_is_set = true;
        } else if (strcmp(argument, "--output-mask") == 0) {
            if (!parse_u32(argv[index], &options->output_mask)) return -1;
            options->output_mask_is_set = true;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!parse_backend(argv[index], &options->backend)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!parse_nonnegative_int(argv[index], &options->num_threads)) return -1;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            if (!parse_nonnegative_int(argv[index], &options->gpu_device)) return -1;
        } else if (strcmp(argument, "--top") == 0) {
            if (!parse_size(argv[index], &options->top_k) || options->top_k == 0u) return -1;
        } else if (strcmp(argument, "--csv-out") == 0) {
            options->csv_out_path = argv[index];
        } else if (strcmp(argument, "--v2-csv-output") == 0) {
            options->v2_csv_output_path = argv[index];
        } else {
            return -1;
        }
    }
    if (options->key_is_set == options->key_count_is_set || !options->input_difference_is_set ||
        !rc532_exact_rounds_supported(options->total_rounds)) return -1;
    if ((options->seed_is_set && !options->key_count_is_set) ||
        (options->key_count_is_set && !options->output_mask_is_set) ||
        ((options->csv_out_path != NULL || options->v2_csv_output_path != NULL || options->verbose) &&
         !options->output_mask_is_set) ||
        (options->output_mask_is_set && options->use_codebook)) return -1;
    if (options->key_count_is_set && !options->seed_is_set &&
        !read_os_random_u64(&options->seed)) return -1;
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

static void print_pinned_plan(const rc532_dl_options_t* options) {
    printf("RC5-16/r/16 exact differential-linear analysis (pinned pair)\n");
    printf("  total rounds: %u\n  offset/window: %u/%u\n", options->total_rounds,
           options->offset, options->rounds);
    if (options->final_half_round) puts("  final half round: enabled");
    printf("  input difference: 0x%08" PRIx32 "\n  output mask: 0x%08" PRIx32 "\n",
           options->input_difference, options->output_mask);
    printf("  backend: %s\n", fwht_backend_name(options->backend));
    if (options->num_threads > 0) {
        printf("  OpenMP threads: %d\n", options->num_threads);
    }
    if (options->key_is_set) {
        puts("  master keys: one supplied key");
    } else {
        printf("  master keys: %zu uniformly random keys\n  seed: 0x%016" PRIx64 "\n",
               options->key_count, options->seed);
    }
    if (options->v2_csv_output_path != NULL) {
        printf("  2-adic CSV: %s\n", options->v2_csv_output_path);
    }
    puts("  memory: O(num-keys) result storage; no spectrum buffer and no FWHT");
}

static void print_plan(const rc532_dl_options_t* options) {
    const size_t spectrum_bytes = rc532_exact_required_spectrum_bytes();
    const size_t codebook_bytes = options->use_codebook ? rc532_exact_required_codebook_bytes() : 0u;
    printf("RC5-16/r/16 exact 32-bit-block differential-linear analysis\n");
    printf("  total rounds: %u\n  offset/window: %u/%u\n", options->total_rounds,
           options->offset, options->rounds);
    if (options->final_half_round) puts("  final half round: enabled");
    printf("  input difference: 0x%08" PRIx32 "\n  backend: %s\n",
           options->input_difference, fwht_backend_name(options->backend));
    printf("  spectrum memory: %.2f GiB\n  codebook memory: %.2f GiB\n",
           (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)codebook_bytes / (1024.0 * 1024.0 * 1024.0));
}

static void format_key_hex(const uint8_t key[RC532_EXACT_KEY_BYTES],
                           char output[2u * RC532_EXACT_KEY_BYTES + 3u]) {
    size_t index;

    output[0] = '0';
    output[1] = 'x';
    for (index = 0u; index < RC532_EXACT_KEY_BYTES; ++index) {
        snprintf(output + 2u + 2u * index, 3u, "%02x", key[index]);
    }
}

static int write_pinned_csv(const rc532_dl_options_t* options,
                            const uint8_t* keys,
                            const double* values,
                            size_t count) {
    FILE* output;
    size_t key_index;

    output = fopen(options->csv_out_path, "w");
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open %s: %s\n", options->csv_out_path, strerror(errno));
        return 0;
    }
    fprintf(output,
            "# type=DL rounds=%u total_rounds=%u offset=%u input_difference=0x%08" PRIx32
            " output_mask=0x%08" PRIx32 " seed=0x%016" PRIx64 " keys=%zu\n",
            options->rounds, options->total_rounds, options->offset,
            options->input_difference, options->output_mask, options->seed, count);
    fputs("key_index,key_hex,value\n", output);
    for (key_index = 0u; key_index < count; ++key_index) {
        char key_hex[2u * RC532_EXACT_KEY_BYTES + 3u];

        format_key_hex(keys + key_index * RC532_EXACT_KEY_BYTES, key_hex);
        fprintf(output, "%zu,%s,%.17g\n", key_index, key_hex, values[key_index]);
    }
    fclose(output);
    return 1;
}

static uint8_t nonzero_i64_v2(int64_t value) {
    const uint64_t magnitude = value < 0
        ? (uint64_t)(-(value + 1)) + UINT64_C(1)
        : (uint64_t)value;

#if defined(__GNUC__) || defined(__clang__)
    return (uint8_t)__builtin_ctzll(magnitude);
#else
    uint8_t valuation = 0u;
    uint64_t remaining = magnitude;

    while ((remaining & UINT64_C(1)) == 0u) {
        ++valuation;
        remaining >>= 1u;
    }
    return valuation;
#endif
}

static void update_pinned_v2(uint8_t* minimum_v2,
                             size_t* key_count_at_minimum,
                             int64_t walsh_numerator) {
    uint8_t valuation;

    if (walsh_numerator == 0) return;
    valuation = nonzero_i64_v2(walsh_numerator);
    if (*minimum_v2 == RC532_DL_V2_UNSEEN || valuation < *minimum_v2) {
        *minimum_v2 = valuation;
        *key_count_at_minimum = 1u;
    } else if (valuation == *minimum_v2) {
        ++*key_count_at_minimum;
    }
}

static int write_pinned_v2_csv(const rc532_dl_options_t* options,
                               uint8_t minimum_v2,
                               size_t key_count_at_minimum,
                               size_t key_count) {
    FILE* output;
    char key_hex[2u * RC532_EXACT_KEY_BYTES + 3u] = "";
    char key_count_text[32] = "";
    char seed_hex[32] = "";

    output = fopen(options->v2_csv_output_path, "w");
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open %s: %s\n",
                options->v2_csv_output_path, strerror(errno));
        return 0;
    }
    fputs("total_rounds,offset,rounds,key_mode,key_hex,num_keys,seed_hex,"
          "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,"
          "min_walsh_v2,keys_above_min_v2,property\n", output);
    if (minimum_v2 != RC532_DL_V2_UNSEEN) {
        if (options->key_is_set) {
            format_key_hex(options->key, key_hex);
        } else {
            snprintf(key_count_text, sizeof(key_count_text), "%zu", key_count);
            snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
        }
        fprintf(output,
                "%u,%u,%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,1,0x%08" PRIx32 ",%u,%zu,"
                "walsh_divisible_by_2_power_all_tested_keys\n",
                options->total_rounds, options->offset, options->rounds,
                options->key_count_is_set ? "random_keys" : "single_key",
                key_hex, key_count_text, seed_hex, options->input_difference,
                rc532_exact_hamming_weight(options->input_difference), options->output_mask,
                minimum_v2, key_count - key_count_at_minimum);
    }
    fclose(output);
    return 1;
}

static int run_pinned_pair(const rc532_dl_options_t* options) {
    const size_t effective_key_count = options->key_count_is_set ? options->key_count : 1u;
    const bool use_gpu = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    uint8_t* keys;
    double* values;
    uint64_t random_state = options->seed;
    double sum_squared = 0.0;
    uint8_t minimum_v2 = RC532_DL_V2_UNSEEN;
    size_t key_count_at_minimum = 0u;
    size_t key_index;

    print_pinned_plan(options);
    if (options->dry_run) return EXIT_SUCCESS;
    if (effective_key_count > SIZE_MAX / RC532_EXACT_KEY_BYTES ||
        effective_key_count > SIZE_MAX / sizeof(*values)) {
        fputs("Error: sampled-key allocation size overflow.\n", stderr);
        return EXIT_FAILURE;
    }
    keys = (uint8_t*)malloc(effective_key_count * RC532_EXACT_KEY_BYTES);
    values = (double*)malloc(effective_key_count * sizeof(*values));
    if (keys == NULL || values == NULL) {
        fputs("Error: unable to allocate pinned-pair result buffers.\n", stderr);
        free(values);
        free(keys);
        return EXIT_FAILURE;
    }

#ifdef _OPENMP
    if (options->num_threads > 0) omp_set_num_threads(options->num_threads);
#endif
    for (key_index = 0u; key_index < effective_key_count; ++key_index) {
        rc532_exact_key_t schedule;
        uint8_t* key = keys + key_index * RC532_EXACT_KEY_BYTES;
        fwht_status_t status;

        if (options->key_is_set) {
            memcpy(key, options->key, RC532_EXACT_KEY_BYTES);
        } else {
            sample_key(&random_state, key);
        }
        if (!rc532_exact_init_key(&schedule, key, options->total_rounds) ||
            !rc532_exact_set_round_window_half(&schedule,
                                                options->offset,
                                                options->rounds,
                                                options->final_half_round ? 1u : 0u)) {
            fputs("Error: unable to initialize the RC5-16 key schedule.\n", stderr);
            free(values);
            free(keys);
            return EXIT_FAILURE;
        }
        status = use_gpu
            ? rc532_exact_gpu_dl_pinned_coefficient(&schedule, options->input_difference,
                                                     options->output_mask, values + key_index,
                                                     options->gpu_device)
            : rc532_exact_dl_pinned_coefficient(&schedule, options->input_difference,
                                                 options->output_mask, values + key_index);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: RC5-16 pinned differential-linear analysis failed: %s.\n",
                    fwht_error_string(status));
            free(values);
            free(keys);
            return EXIT_FAILURE;
        }
        sum_squared += values[key_index] * values[key_index];
        if (options->v2_csv_output_path != NULL) {
            const int64_t walsh_numerator =
                (int64_t)llround(values[key_index] * 4294967296.0);

            update_pinned_v2(&minimum_v2, &key_count_at_minimum, walsh_numerator);
        }
        if (options->verbose || effective_key_count == 1u) {
            char key_hex[2u * RC532_EXACT_KEY_BYTES + 3u];

            format_key_hex(key, key_hex);
            printf("  key[%zu]=%s coefficient=%+.17g abs=%.17g\n", key_index, key_hex,
                   values[key_index], fabs(values[key_index]));
        }
    }
    if (effective_key_count > 1u) {
        printf("  rms=%.17g (over %zu keys)\n",
               sqrt(sum_squared / (double)effective_key_count), effective_key_count);
    }
    if (options->csv_out_path != NULL &&
        !write_pinned_csv(options, keys, values, effective_key_count)) {
        free(values);
        free(keys);
        return EXIT_FAILURE;
    }
    if (options->v2_csv_output_path != NULL &&
        !write_pinned_v2_csv(options, minimum_v2, key_count_at_minimum,
                             effective_key_count)) {
        free(values);
        free(keys);
        return EXIT_FAILURE;
    }
    free(values);
    free(keys);
    return EXIT_SUCCESS;
}

static void insert_top(rc532_dl_top_entry_t* entries, size_t entry_count,
                       uint32_t mask, double coefficient) {
    size_t index;
    const double score = fabs(coefficient);
    if (score <= entries[entry_count - 1u].score) return;
    entries[entry_count - 1u].mask = mask;
    entries[entry_count - 1u].coefficient = coefficient;
    entries[entry_count - 1u].score = score;
    for (index = entry_count - 1u; index > 0u && entries[index].score > entries[index - 1u].score; --index) {
        const rc532_dl_top_entry_t saved = entries[index - 1u];
        entries[index - 1u] = entries[index];
        entries[index] = saved;
    }
}

static void print_top_results(const double* spectrum, size_t spectrum_length, size_t top_k) {
    rc532_dl_top_entry_t* entries = malloc(top_k * sizeof(*entries));
    size_t index;
    if (entries == NULL) return;
    for (index = 0u; index < top_k; ++index) entries[index].score = -1.0;
    for (index = 1u; index < spectrum_length; ++index) insert_top(entries, top_k, (uint32_t)index, spectrum[index]);
    puts("Strongest nonzero output-mask coefficients:");
    for (index = 0u; index < top_k && entries[index].score >= 0.0; ++index) {
        printf("  0x%08" PRIx32 "  coefficient=%+.12g  |coefficient|=%.12g\n",
               entries[index].mask, entries[index].coefficient, entries[index].score);
    }
    free(entries);
}

int main(int argc, char** argv) {
    rc532_dl_options_t options;
    rc532_exact_key_t schedule;
    fwht_context_t* context = NULL;
    fwht_config_t config;
    double* spectrum = NULL;
    uint32_t* codebook = NULL;
    const size_t domain_size = rc532_exact_analysis_domain_size();
    fwht_status_t status;
    const int parse_result = parse_options(argc, argv, &options);
    if (parse_result != 0) return parse_result < 0 ? EXIT_FAILURE : EXIT_SUCCESS;
    if (options.output_mask_is_set) return run_pinned_pair(&options);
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
        status = rc532_exact_gpu_dl_output_spectrum_from_input_difference(
            &schedule, options.input_difference, spectrum, domain_size, options.gpu_device);
    } else {
        config = fwht_default_config();
        config.backend = options.backend;
        config.num_threads = options.num_threads;
        context = fwht_create_context(&config);
        if (context == NULL) {
            status = FWHT_ERROR_OUT_OF_MEMORY;
            goto cleanup;
        }
        status = rc532_exact_dl_output_spectrum_from_input_difference(
            &schedule, options.input_difference, codebook, context, spectrum, domain_size);
    }
    if (status == FWHT_SUCCESS) print_top_results(spectrum, domain_size, options.top_k);
    else fprintf(stderr, "Error: RC5-16 differential-linear analysis failed: %s.\n", fwht_error_string(status));
cleanup:
    fwht_destroy_context(context);
    free(codebook);
    free(spectrum);
    return status == FWHT_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}