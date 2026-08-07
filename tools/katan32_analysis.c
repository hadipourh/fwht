#if defined(__linux__)
#if !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#endif

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../ciphers/katan/katan32_exact.h"

typedef enum {
    KATAN32_ANALYSIS_LINEAR,
    KATAN32_ANALYSIS_DL
} katan32_analysis_kind_t;

typedef struct {
    unsigned int start_round;
    unsigned int rounds;
    uint8_t key[KATAN32_EXACT_KEY_BYTES];
    uint64_t seed;
    uint32_t input_value;
    uint32_t output_value;
    size_t key_count;
    size_t top_k;
    int threads;
    int gpu_device;
    fwht_backend_t backend;
    bool has_key;
    bool has_key_count;
    bool has_seed;
    bool has_input;
    bool has_output;
    bool has_pinned_output_mask;
    bool use_codebook;
    bool allow_any;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool verbose;
    const char* csv_out;
} katan32_analysis_options_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
} katan32_analysis_top_entry_t;

static fwht_status_t katan32_analysis_build_codebook(const katan32_analysis_options_t* options,
                                                      const katan32_exact_key_t* schedule,
                                                      uint32_t* codebook,
                                                      size_t codebook_length,
                                                      bool forward);

static const char* katan32_analysis_kind_name(katan32_analysis_kind_t kind) {
    return kind == KATAN32_ANALYSIS_LINEAR ? "linear" : "differential-linear";
}

static int katan32_analysis_hex_digit(char value) {
    if (value >= '0' && value <= '9') {
        return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
        return value - 'a' + 10;
    }
    if (value >= 'A' && value <= 'F') {
        return value - 'A' + 10;
    }
    return -1;
}

static int katan32_analysis_parse_key(const char* text,
                                      uint8_t out_key[KATAN32_EXACT_KEY_BYTES]) {
    const char* digits = text;
    size_t length;
    size_t byte_index = 0u;
    unsigned int shift = 0u;

    if (text == NULL || out_key == NULL) {
        return 0;
    }
    if (digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X')) {
        digits += 2;
    }
    length = strlen(digits);
    if (length == 0u || length > 2u * KATAN32_EXACT_KEY_BYTES) {
        return 0;
    }

    memset(out_key, 0, KATAN32_EXACT_KEY_BYTES);
    while (length > 0u) {
        const int nibble = katan32_analysis_hex_digit(digits[--length]);

        if (nibble < 0 || byte_index >= KATAN32_EXACT_KEY_BYTES) {
            return 0;
        }
        out_key[byte_index] |= (uint8_t)((unsigned int)nibble << shift);
        shift += 4u;
        if (shift == 8u) {
            shift = 0u;
            ++byte_index;
        }
    }
    return 1;
}

static void katan32_analysis_format_key(const uint8_t key[KATAN32_EXACT_KEY_BYTES],
                                        char buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u]) {
    size_t index;

    buffer[0] = '0';
    buffer[1] = 'x';
    for (index = 0u; index < KATAN32_EXACT_KEY_BYTES; ++index) {
        snprintf(buffer + 2u + 2u * index, 3u, "%02x", key[KATAN32_EXACT_KEY_BYTES - 1u - index]);
    }
}

static int katan32_analysis_parse_u64(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long value;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *out_value = (uint64_t)value;
    return 1;
}

static int katan32_analysis_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!katan32_analysis_parse_u64(text, &value) || value > UINT32_MAX) {
        return 0;
    }
    *out_value = (uint32_t)value;
    return 1;
}

static int katan32_analysis_parse_size(const char* text, size_t* out_value) {
    uint64_t value;

    if (!katan32_analysis_parse_u64(text, &value) || value > SIZE_MAX) {
        return 0;
    }
    *out_value = (size_t)value;
    return 1;
}

static int katan32_analysis_parse_backend(const char* text, fwht_backend_t* out_backend) {
    if (strcmp(text, "auto") == 0) {
        *out_backend = FWHT_BACKEND_AUTO;
    } else if (strcmp(text, "cpu") == 0) {
        *out_backend = FWHT_BACKEND_CPU;
    } else if (strcmp(text, "openmp") == 0) {
        *out_backend = FWHT_BACKEND_OPENMP;
    } else if (strcmp(text, "gpu") == 0) {
        *out_backend = FWHT_BACKEND_GPU;
    } else {
        return 0;
    }
    return 1;
}

static uint64_t katan32_analysis_next_random_u64(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void katan32_analysis_random_key(uint64_t* state,
                                        uint8_t out_key[KATAN32_EXACT_KEY_BYTES]) {
    uint64_t low = katan32_analysis_next_random_u64(state);
    const uint64_t high = katan32_analysis_next_random_u64(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        out_key[index] = (uint8_t)(low & 0xffu);
        low >>= 8u;
    }
    out_key[8] = (uint8_t)(high & 0xffu);
    out_key[9] = (uint8_t)(high >> 8u);
}

static int katan32_analysis_prepare_seed(katan32_analysis_options_t* options) {
    FILE* random_source;

    if (!options->has_key_count || options->has_seed) {
        return 1;
    }
    random_source = fopen("/dev/urandom", "rb");
    if (random_source == NULL || fread(&options->seed, sizeof(options->seed), 1u, random_source) != 1u) {
        if (random_source != NULL) {
            fclose(random_source);
        }
        return 0;
    }
    fclose(random_source);
    options->has_seed = true;
    return 1;
}

static uint64_t katan32_analysis_physical_memory_bytes(void) {
#if defined(__APPLE__)
    uint64_t value = 0u;
    size_t length = sizeof(value);

    return sysctlbyname("hw.memsize", &value, &length, NULL, 0) == 0 ? value : 0u;
#elif defined(__linux__)
    const long page_size = sysconf(_SC_PAGESIZE);
    const long page_count = sysconf(_SC_PHYS_PAGES);

    return page_size > 0 && page_count > 0 ? (uint64_t)page_size * (uint64_t)page_count : 0u;
#else
    return 0u;
#endif
}

static double katan32_analysis_gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static int katan32_analysis_insert_top(katan32_analysis_top_entry_t* entries,
                                       size_t count,
                                       uint32_t mask,
                                       double value) {
    size_t index;
    const double score = fabs(value);

    if (count == 0u || score <= entries[count - 1u].score) {
        return 0;
    }
    entries[count - 1u].mask = mask;
    entries[count - 1u].value = value;
    entries[count - 1u].score = score;
    for (index = count - 1u; index > 0u && entries[index].score > entries[index - 1u].score; --index) {
        const katan32_analysis_top_entry_t temporary = entries[index - 1u];

        entries[index - 1u] = entries[index];
        entries[index] = temporary;
    }
    return 1;
}

static void katan32_analysis_print_top(const double* spectrum,
                                       size_t length,
                                       size_t top_k,
                                       bool rms,
                                       bool skip_zero) {
    katan32_analysis_top_entry_t* entries;
    size_t index;

    entries = (katan32_analysis_top_entry_t*)malloc(top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate top-result buffer.\n");
        return;
    }
    for (index = 0u; index < top_k; ++index) {
        entries[index].score = -1.0;
    }
    for (index = skip_zero ? 1u : 0u; index < length; ++index) {
        katan32_analysis_insert_top(entries, top_k, (uint32_t)index, spectrum[index]);
    }
    for (index = 0u; index < top_k && entries[index].score >= 0.0; ++index) {
        if (rms) {
            printf("  %2zu. mask=0x%08" PRIx32 " rms=%.17g\n", index + 1u, entries[index].mask, entries[index].score);
        } else if (skip_zero) {
            printf("  %2zu. mask=0x%08" PRIx32 " coefficient=%.17g abs=%.17g\n",
                   index + 1u, entries[index].mask, entries[index].value, entries[index].score);
        } else {
            printf("  %2zu. mask=0x%08" PRIx32 " correlation=%.17g abs=%.17g\n",
                   index + 1u, entries[index].mask, entries[index].value, entries[index].score);
        }
    }
    free(entries);
}

static double katan32_analysis_pinned_linear(const katan32_exact_key_t* schedule,
                                             uint32_t input_mask,
                                             uint32_t output_mask) {
    long long sum = 0;
    long long value;

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (value = 0; value < INT64_C(4294967296); ++value) {
        const uint32_t input = (uint32_t)value;
        const uint32_t output = katan32_exact_encrypt_block(schedule, input);
        const unsigned int bit = (katan32_exact_hamming_weight(input & input_mask) ^
                                  katan32_exact_hamming_weight(output & output_mask)) & 1u;

        sum += bit ? -1 : 1;
    }
    return (double)sum / 4294967296.0;
}

static uint64_t katan32_analysis_expand_zero_bit(uint64_t compressed, unsigned int zero_bit) {
    const uint64_t lower_mask = zero_bit == 0u ? 0u : ((UINT64_C(1) << zero_bit) - 1u);

    return (compressed & lower_mask) | ((compressed & ~lower_mask) << 1u);
}

static double katan32_analysis_pinned_dl(const katan32_exact_key_t* schedule,
                                         uint32_t input_difference,
                                         uint32_t output_mask) {
    long long sum = 0;
    long long pair_index;
    unsigned int split_bit;

    if (input_difference == 0u) {
        return 1.0;
    }
#if defined(__GNUC__) || defined(__clang__)
    split_bit = (unsigned int)__builtin_ctz(input_difference);
#else
    split_bit = 0u;
    while (((input_difference >> split_bit) & 1u) == 0u) {
        ++split_bit;
    }
#endif

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (pair_index = 0; pair_index < INT64_C(2147483648); ++pair_index) {
        const uint64_t left_input = katan32_analysis_expand_zero_bit((uint64_t)pair_index, split_bit);
        const uint32_t derivative = katan32_exact_encrypt_block(schedule, (uint32_t)left_input) ^
                                    katan32_exact_encrypt_block(schedule,
                                                                (uint32_t)(left_input ^ input_difference));

        sum += (katan32_exact_hamming_weight(derivative & output_mask) & 1u) ? -2 : 2;
    }
    return (double)sum / 4294967296.0;
}

static void katan32_analysis_usage(const char* program, katan32_analysis_kind_t kind) {
    const char* input_name = kind == KATAN32_ANALYSIS_LINEAR ? "input-mask" : "input-difference";
    const char* output_name = kind == KATAN32_ANALYSIS_LINEAR ? "output-mask" : "output-difference";

    fprintf(stderr,
            "Usage: %s --rounds N [--start-round S] (--key HEX80 | --num-keys N [--seed U64]) "
            "(--%s HEX32 | --%s HEX32 | --%s HEX32 --output-mask HEX32) [options]\n\n"
            "Options:\n"
            "  --rounds N              Round count; S + N must not exceed 254.\n"
            "  --start-round S         Absolute first KATAN round (default: 0).\n"
            "  --key HEX80             80-bit master key, up to 20 hexadecimal digits.\n"
            "  --num-keys N            Random 80-bit keys; reports RMS for N > 1.\n"
            "  --seed U64              Reproducible random-key seed.\n"
            "  --%s HEX32       Fixed side for a full spectrum.\n"
            "  --%s HEX32      %s\n"
            "  --backend NAME          auto, cpu, openmp, or gpu for full-spectrum and pinned queries.\n"
            "  --threads N             OpenMP worker count (0 uses the runtime default).\n"
            "  --gpu-device N          CUDA device index for --backend gpu (default: 0).\n"
            "  --top N                 Results to print (default: 16).\n"
            "  --codebook              Precompute the needed 16 GiB codebook.\n"
            "  --allow-any-%s    Bypass the HW1/HW2 selector policy.\n"
            "  --verbose               Print individual pinned-query values in RMS mode.\n"
            "  --csv-out PATH          Write pinned RMS values to CSV.\n"
            "  --dry-run               Print the plan and exit.\n"
            "  --force                 Permit a full 32 GiB spectrum allocation.\n"
            "  --unsafe-memory         Permit allocations above detected physical memory.\n",
            program,
            input_name,
            output_name,
            input_name,
            input_name,
            output_name,
            kind == KATAN32_ANALYSIS_LINEAR
                ? "With both masks, calculate one correlation using O(1) memory."
                : "For an input difference, --output-mask calculates one coefficient using O(1) memory.",
            kind == KATAN32_ANALYSIS_LINEAR ? "mask" : "difference");
}

static int katan32_analysis_parse(int argc,
                                  char** argv,
                                  katan32_analysis_kind_t kind,
                                  katan32_analysis_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 16u;
    options->backend = FWHT_BACKEND_AUTO;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];

        if (strcmp(argument, "--help") == 0) {
            katan32_analysis_usage(argv[0], kind);
            return 1;
        }
        if (++index >= argc && strcmp(argument, "--codebook") != 0 && strcmp(argument, "--allow-any-mask") != 0 &&
            strcmp(argument, "--allow-any-difference") != 0 && strcmp(argument, "--force") != 0 &&
            strcmp(argument, "--unsafe-memory") != 0 && strcmp(argument, "--dry-run") != 0 && strcmp(argument, "--verbose") != 0) {
            fprintf(stderr, "Error: %s needs a value.\n", argument);
            return -1;
        }
        if (strcmp(argument, "--rounds") == 0) {
            size_t rounds;
            if (!katan32_analysis_parse_size(argv[index], &rounds) || rounds > UINT_MAX) return -1;
            options->rounds = (unsigned int)rounds;
        } else if (strcmp(argument, "--start-round") == 0) {
            size_t start_round;
            if (!katan32_analysis_parse_size(argv[index], &start_round) || start_round > UINT_MAX) return -1;
            options->start_round = (unsigned int)start_round;
        } else if (strcmp(argument, "--key") == 0) {
            if (!katan32_analysis_parse_key(argv[index], options->key)) return -1;
            options->has_key = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!katan32_analysis_parse_size(argv[index], &options->key_count) || options->key_count == 0u) return -1;
            options->has_key_count = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!katan32_analysis_parse_u64(argv[index], &options->seed)) return -1;
            options->has_seed = true;
        } else if ((kind == KATAN32_ANALYSIS_LINEAR && strcmp(argument, "--input-mask") == 0) ||
                   (kind == KATAN32_ANALYSIS_DL && strcmp(argument, "--input-difference") == 0)) {
            if (!katan32_analysis_parse_u32(argv[index], &options->input_value)) return -1;
            options->has_input = true;
        } else if ((kind == KATAN32_ANALYSIS_LINEAR && strcmp(argument, "--output-mask") == 0) ||
                   (kind == KATAN32_ANALYSIS_DL && strcmp(argument, "--output-difference") == 0)) {
            if (!katan32_analysis_parse_u32(argv[index], &options->output_value)) return -1;
            options->has_output = true;
        } else if (kind == KATAN32_ANALYSIS_DL && strcmp(argument, "--output-mask") == 0) {
            if (!katan32_analysis_parse_u32(argv[index], &options->output_value)) return -1;
            options->has_pinned_output_mask = true;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!katan32_analysis_parse_backend(argv[index], &options->backend)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            size_t threads;
            if (!katan32_analysis_parse_size(argv[index], &threads) || threads > INT_MAX) return -1;
            options->threads = (int)threads;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            size_t gpu_device;
            if (!katan32_analysis_parse_size(argv[index], &gpu_device) || gpu_device > INT_MAX) return -1;
            options->gpu_device = (int)gpu_device;
        } else if (strcmp(argument, "--top") == 0) {
            if (!katan32_analysis_parse_size(argv[index], &options->top_k) || options->top_k == 0u) return -1;
        } else if (strcmp(argument, "--csv-out") == 0) {
            options->csv_out = argv[index];
        } else {
            --index;
            if (strcmp(argument, "--codebook") == 0) options->use_codebook = true;
            else if (strcmp(argument, "--allow-any-mask") == 0 || strcmp(argument, "--allow-any-difference") == 0) options->allow_any = true;
            else if (strcmp(argument, "--force") == 0) options->force = true;
            else if (strcmp(argument, "--unsafe-memory") == 0) options->unsafe_memory = true;
            else if (strcmp(argument, "--dry-run") == 0) options->dry_run = true;
            else if (strcmp(argument, "--verbose") == 0) options->verbose = true;
            else return -1;
        }
    }

    if (options->has_key == options->has_key_count ||
        (options->has_seed && !options->has_key_count) ||
        (!options->has_input && !options->has_output) ||
        !katan32_exact_round_window_supported(options->start_round, options->rounds)) {
        return -1;
    }
    if (kind == KATAN32_ANALYSIS_DL &&
        ((options->has_pinned_output_mask && (!options->has_input || options->has_output)) ||
         (options->has_input && options->has_output))) {
        return -1;
    }
    if (!options->allow_any &&
        !katan32_exact_has_hamming_weight_one_or_two(options->has_input ? options->input_value : options->output_value)) {
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        return -1;
    }
    return 0;
}

static int katan32_analysis_write_csv(const char* path,
                                      const katan32_analysis_options_t* options,
                                      katan32_analysis_kind_t kind,
                                      const uint8_t* keys,
                                      const double* values,
                                      size_t count) {
    FILE* file = fopen(path, "w");
    size_t index;

    if (file == NULL) {
        return 0;
    }
    if (kind == KATAN32_ANALYSIS_LINEAR) {
        fprintf(file,
                "# type=Linear rounds=%u start_round=%u input_mask=0x%08" PRIx32
                " output_mask=0x%08" PRIx32 " key_mode=%s seed=0x%016" PRIx64
                " keys=%zu backend=%s\n",
                options->rounds,
                options->start_round,
                options->input_value,
                options->output_value,
                options->has_key_count ? "random_keys" : "single_key",
                options->seed,
                count,
                fwht_backend_name(options->backend));
    } else {
        fprintf(file,
                "# type=DL rounds=%u start_round=%u input_difference=0x%08" PRIx32
                " output_mask=0x%08" PRIx32 " key_mode=%s seed=0x%016" PRIx64
                " keys=%zu backend=%s\n",
                options->rounds,
                options->start_round,
                options->input_value,
                options->output_value,
                options->has_key_count ? "random_keys" : "single_key",
                options->seed,
                count,
                fwht_backend_name(options->backend));
    }
    fputs("key_index,key_hex,value\n", file);
    for (index = 0u; index < count; ++index) {
        char key_text[2u * KATAN32_EXACT_KEY_BYTES + 3u] = {0};

        katan32_analysis_format_key(keys + index * KATAN32_EXACT_KEY_BYTES, key_text);
        fprintf(file, "%zu,%s,%.17g\n", index, key_text, values[index]);
    }
    fclose(file);
    return 1;
}

static int katan32_analysis_run_pinned(const katan32_analysis_options_t* options,
                                       katan32_analysis_kind_t kind) {
    const size_t key_count = options->has_key_count ? options->key_count : 1u;
    const bool use_gpu = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    uint8_t* keys = NULL;
    katan32_exact_key_t* schedules = NULL;
    double* values = NULL;
    uint64_t state = options->seed;
    double sum_squared = 0.0;
    size_t key_index;

    printf("KATAN32 exact %s pinned query\n", katan32_analysis_kind_name(kind));
    printf("  start round: %u\n  rounds: %u\n  backend: %s\n  memory: O(keys)\n",
           options->start_round,
           options->rounds,
           use_gpu ? "gpu" : fwht_backend_name(options->backend));
    if (options->dry_run) {
        return 0;
    }
    if (options->csv_out != NULL || key_count > 1u || use_gpu) {
        values = (double*)malloc(key_count * sizeof(*values));
        if (values == NULL) return 1;
    }
    if (options->csv_out != NULL || (use_gpu && (options->verbose || key_count == 1u))) {
        keys = (uint8_t*)malloc(key_count * KATAN32_EXACT_KEY_BYTES);
        if (keys == NULL) {
            free(values);
            return 1;
        }
    }

    if (use_gpu) {
        fwht_status_t status;

        schedules = (katan32_exact_key_t*)malloc(key_count * sizeof(*schedules));
        if (schedules == NULL) {
            free(keys);
            free(values);
            return 1;
        }
        for (key_index = 0u; key_index < key_count; ++key_index) {
            uint8_t key[KATAN32_EXACT_KEY_BYTES];

            if (options->has_key) memcpy(key, options->key, sizeof(key));
            else katan32_analysis_random_key(&state, key);
            if (!katan32_exact_init_key(&schedules[key_index], key, options->start_round, options->rounds)) {
                free(schedules);
                free(keys);
                free(values);
                return 1;
            }
            if (keys != NULL) {
                memcpy(keys + key_index * KATAN32_EXACT_KEY_BYTES,
                       key,
                       KATAN32_EXACT_KEY_BYTES);
            }
        }
        status = kind == KATAN32_ANALYSIS_LINEAR
            ? katan32_exact_gpu_pinned_linear_coefficients(schedules,
                                                            key_count,
                                                            options->input_value,
                                                            options->output_value,
                                                            values,
                                                            options->gpu_device)
            : katan32_exact_gpu_pinned_dl_coefficients(schedules,
                                                        key_count,
                                                        options->input_value,
                                                        options->output_value,
                                                        values,
                                                        options->gpu_device);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU pinned analysis failed: %s\n", fwht_error_string(status));
            free(schedules);
            free(keys);
            free(values);
            return 1;
        }
        for (key_index = 0u; key_index < key_count; ++key_index) {
            char key_text[2u * KATAN32_EXACT_KEY_BYTES + 3u] = {0};

            sum_squared += values[key_index] * values[key_index];
            if (options->verbose || key_count == 1u) {
                katan32_analysis_format_key(keys + key_index * KATAN32_EXACT_KEY_BYTES, key_text);
                printf("  key[%zu]=%s value=%.17g\n", key_index, key_text, values[key_index]);
            }
        }
    } else {

    for (key_index = 0u; key_index < key_count; ++key_index) {
        uint8_t key[KATAN32_EXACT_KEY_BYTES];
        katan32_exact_key_t schedule;
        double value;
        char key_text[2u * KATAN32_EXACT_KEY_BYTES + 3u] = {0};

        if (options->has_key) memcpy(key, options->key, sizeof(key));
        else katan32_analysis_random_key(&state, key);
        if (!katan32_exact_init_key(&schedule, key, options->start_round, options->rounds)) {
            free(keys);
            free(values);
            return 1;
        }
        value = kind == KATAN32_ANALYSIS_LINEAR
            ? katan32_analysis_pinned_linear(&schedule, options->input_value, options->output_value)
            : katan32_analysis_pinned_dl(&schedule, options->input_value, options->output_value);
        sum_squared += value * value;
        if (values != NULL) values[key_index] = value;
        if (keys != NULL) memcpy(keys + key_index * KATAN32_EXACT_KEY_BYTES, key, KATAN32_EXACT_KEY_BYTES);
        if (options->verbose || key_count == 1u) {
            katan32_analysis_format_key(key, key_text);
            printf("  key[%zu]=%s value=%.17g\n", key_index, key_text, value);
        }
    }
    }
    if (key_count > 1u) {
        printf("  rms=%.17g (over %zu keys)\n", sqrt(sum_squared / (double)key_count), key_count);
    }
    if (options->csv_out != NULL &&
        !katan32_analysis_write_csv(options->csv_out, options, kind, keys, values, key_count)) {
        fprintf(stderr, "Error: unable to write %s: %s\n", options->csv_out, strerror(errno));
        free(schedules);
        free(keys);
        free(values);
        return 1;
    }
    free(schedules);
    free(keys);
    free(values);
    return 0;
}

static int katan32_analysis_run_spectrum(const katan32_analysis_options_t* options,
                                         katan32_analysis_kind_t kind) {
    const size_t domain_size = katan32_exact_domain_size();
    const size_t spectrum_bytes = katan32_exact_required_spectrum_bytes();
    const size_t codebook_bytes = options->use_codebook ? katan32_exact_required_codebook_bytes() : 0u;
    const size_t key_count = options->has_key_count ? options->key_count : 1u;
    const bool rms = key_count > 1u;
    const uint64_t total_bytes = (uint64_t)spectrum_bytes + (rms ? (uint64_t)spectrum_bytes : 0u) + codebook_bytes;
    const uint64_t physical_memory = katan32_analysis_physical_memory_bytes();
    fwht_context_t* context;
    fwht_config_t config;
    double* spectrum;
    double* sum_squared = NULL;
    uint32_t* codebook = NULL;
    uint64_t state = options->seed;
    size_t key_index;

    printf("KATAN32 exact %s full-spectrum query\n", katan32_analysis_kind_name(kind));
    printf("  start round: %u\n  rounds: %u\n  FWHT backend: %s\n",
           options->start_round, options->rounds, fwht_backend_name(options->backend));
    printf("  spectrum: %.2f GiB\n  codebook: %.2f GiB\n  total: %.2f GiB\n",
           katan32_analysis_gib(spectrum_bytes),
           katan32_analysis_gib(codebook_bytes),
           katan32_analysis_gib(total_bytes));
    if (physical_memory != 0u) printf("  physical memory: %.2f GiB\n", katan32_analysis_gib(physical_memory));
    if (options->dry_run) return 0;
    if (!options->force) {
        fprintf(stderr, "Refusing full-spectrum analysis without --force.\n");
        return 2;
    }
    if (physical_memory != 0u && total_bytes > physical_memory && !options->unsafe_memory) {
        fprintf(stderr, "Refusing allocation above detected physical memory; use --unsafe-memory to override.\n");
        return 2;
    }
    spectrum = (double*)malloc(spectrum_bytes);
    if (spectrum == NULL) return 1;
    if (rms) {
        sum_squared = (double*)calloc(domain_size, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            free(spectrum);
            return 1;
        }
    }
    if (options->use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            free(sum_squared);
            free(spectrum);
            return 1;
        }
    }
    config = fwht_default_config();
    config.backend = options->backend;
    config.num_threads = options->threads;
    config.gpu_device = options->gpu_device;
    context = fwht_create_context(&config);
    if (context == NULL) {
        free(codebook);
        free(sum_squared);
        free(spectrum);
        return 1;
    }

    for (key_index = 0u; key_index < key_count; ++key_index) {
        uint8_t key[KATAN32_EXACT_KEY_BYTES];
        katan32_exact_key_t schedule;
        fwht_status_t status;

        if (options->has_key) memcpy(key, options->key, sizeof(key));
        else katan32_analysis_random_key(&state, key);
        if (!katan32_exact_init_key(&schedule, key, options->start_round, options->rounds)) {
            fwht_destroy_context(context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        if (options->use_codebook) {
            const bool forward = (kind == KATAN32_ANALYSIS_LINEAR && options->has_output) ||
                                 (kind == KATAN32_ANALYSIS_DL && options->has_input);

            status = katan32_analysis_build_codebook(options,
                                                      &schedule,
                                                      codebook,
                                                      domain_size,
                                                      forward);
            if (status != FWHT_SUCCESS) {
                fwht_destroy_context(context);
                free(codebook);
                free(sum_squared);
                free(spectrum);
                return 1;
            }
        }
        if (kind == KATAN32_ANALYSIS_LINEAR) {
            status = options->has_input
                ? katan32_exact_linear_output_spectrum_from_input_mask(&schedule, options->input_value, codebook,
                                                                        context, spectrum, domain_size)
                : katan32_exact_linear_input_spectrum_from_output_mask(&schedule, options->output_value, codebook,
                                                                        context, spectrum, domain_size);
        } else {
            status = options->has_input
                ? katan32_exact_dl_output_spectrum_from_input_difference(&schedule, options->input_value, codebook,
                                                                          context, spectrum, domain_size)
                : katan32_exact_dl_input_spectrum_from_output_difference(&schedule, options->output_value, codebook,
                                                                          context, spectrum, domain_size);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: exact analysis failed: %s\n", fwht_error_string(status));
            fwht_destroy_context(context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        if (rms) katan32_exact_accumulate_squared_values(sum_squared, spectrum, domain_size);
    }
    if (rms) katan32_exact_finish_rms(spectrum, sum_squared, domain_size, key_count);
    katan32_analysis_print_top(spectrum, domain_size, options->top_k, rms, kind == KATAN32_ANALYSIS_DL);
    fwht_destroy_context(context);
    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}

static fwht_status_t katan32_analysis_build_codebook(const katan32_analysis_options_t* options,
                                                      const katan32_exact_key_t* schedule,
                                                      uint32_t* codebook,
                                                      size_t codebook_length,
                                                      bool forward) {
    const bool use_gpu = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    if (use_gpu) {
        return forward
            ? katan32_exact_gpu_build_forward_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device)
            : katan32_exact_gpu_build_inverse_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device);
    }
    return forward
        ? katan32_exact_build_forward_codebook(schedule, codebook, codebook_length)
        : katan32_exact_build_inverse_codebook(schedule, codebook, codebook_length);
}

int main(int argc, char** argv) {
    const char* program_name = strrchr(argv[0], '/');
    const katan32_analysis_kind_t kind = strstr(program_name == NULL ? argv[0] : program_name + 1u, "_dl") != NULL
        ? KATAN32_ANALYSIS_DL
        : KATAN32_ANALYSIS_LINEAR;
    katan32_analysis_options_t options;
    const int parse_status = katan32_analysis_parse(argc, argv, kind, &options);

    if (parse_status > 0) return 0;
    if (parse_status < 0) {
        fprintf(stderr, "Invalid KATAN32 %s arguments.\n", katan32_analysis_kind_name(kind));
        katan32_analysis_usage(argv[0], kind);
        return 1;
    }
    if (!katan32_analysis_prepare_seed(&options)) {
        fprintf(stderr, "Error: unable to obtain random seed.\n");
        return 1;
    }
#ifdef _OPENMP
    if (options.threads > 0) omp_set_num_threads(options.threads);
#endif
    if ((kind == KATAN32_ANALYSIS_LINEAR && options.has_input && options.has_output) ||
        (kind == KATAN32_ANALYSIS_DL && options.has_input && options.has_pinned_output_mask)) {
        return katan32_analysis_run_pinned(&options, kind);
    }
    return katan32_analysis_run_spectrum(&options, kind);
}