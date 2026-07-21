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

#include "../ciphers/katan/katan32_exact.h"

typedef enum { KATAN32_SWEEP_LINEAR, KATAN32_SWEEP_DL } katan32_sweep_kind_t;

#define KATAN32_SWEEP_GPU_TOP_K_MAX 64u

typedef struct {
    unsigned int start_round;
    unsigned int rounds;
    uint8_t key[KATAN32_EXACT_KEY_BYTES];
    uint64_t seed;
    size_t key_count;
    size_t top_k;
    size_t chunk_size;
    int threads;
    fwht_backend_t backend;
    bool has_key;
    bool has_key_count;
    bool has_seed;
    bool fixed_input;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    const char* csv_output;
} katan32_sweep_options_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
} katan32_sweep_entry_t;

static int katan32_sweep_hex_digit(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    return -1;
}

static int katan32_sweep_parse_key(const char* text, uint8_t out_key[KATAN32_EXACT_KEY_BYTES]) {
    const char* digits = text;
    size_t length;
    size_t byte_index = 0u;
    unsigned int shift = 0u;

    if (digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X')) digits += 2;
    length = strlen(digits);
    if (length == 0u || length > 20u) return 0;
    memset(out_key, 0, KATAN32_EXACT_KEY_BYTES);
    while (length > 0u) {
        const int nibble = katan32_sweep_hex_digit(digits[--length]);
        if (nibble < 0 || byte_index >= KATAN32_EXACT_KEY_BYTES) return 0;
        out_key[byte_index] |= (uint8_t)((unsigned int)nibble << shift);
        if ((shift += 4u) == 8u) {
            shift = 0u;
            ++byte_index;
        }
    }
    return 1;
}

static int katan32_sweep_parse_u64(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long value;

    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return 0;
    *out_value = (uint64_t)value;
    return 1;
}

static int katan32_sweep_parse_size(const char* text, size_t* out_value) {
    uint64_t value;
    if (!katan32_sweep_parse_u64(text, &value) || value > SIZE_MAX) return 0;
    *out_value = (size_t)value;
    return 1;
}

static uint64_t katan32_sweep_next_random_u64(uint64_t* state) {
    uint64_t value;
    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void katan32_sweep_random_key(uint64_t* state, uint8_t key[KATAN32_EXACT_KEY_BYTES]) {
    uint64_t low = katan32_sweep_next_random_u64(state);
    const uint64_t high = katan32_sweep_next_random_u64(state);
    unsigned int index;
    for (index = 0u; index < 8u; ++index) {
        key[index] = (uint8_t)low;
        low >>= 8u;
    }
    key[8] = (uint8_t)high;
    key[9] = (uint8_t)(high >> 8u);
}

static uint64_t katan32_sweep_memory_bytes(void) {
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

static int katan32_sweep_insert(katan32_sweep_entry_t* entries,
                                size_t count,
                                uint32_t mask,
                                double value) {
    size_t index;
    const double score = fabs(value);
    if (score <= entries[count - 1u].score) return 0;
    entries[count - 1u].mask = mask;
    entries[count - 1u].value = value;
    entries[count - 1u].score = score;
    for (index = count - 1u; index > 0u && entries[index].score > entries[index - 1u].score; --index) {
        const katan32_sweep_entry_t temporary = entries[index - 1u];
        entries[index - 1u] = entries[index];
        entries[index] = temporary;
    }
    return 1;
}

static void katan32_sweep_write_top(FILE* output,
                                    const double* spectrum,
                                    size_t spectrum_length,
                                    uint32_t selector,
                                    size_t top_k,
                                    bool rms,
                                    bool skip_zero,
                                    const char* selector_name) {
    katan32_sweep_entry_t* entries = (katan32_sweep_entry_t*)malloc(top_k * sizeof(*entries));
    size_t index;
    if (entries == NULL) return;
    for (index = 0u; index < top_k; ++index) entries[index].score = -1.0;
    for (index = skip_zero ? 1u : 0u; index < spectrum_length; ++index) {
        katan32_sweep_insert(entries, top_k, (uint32_t)index, spectrum[index]);
    }
    for (index = 0u; index < top_k && entries[index].score >= 0.0; ++index) {
        fprintf(output, "%s,0x%08" PRIx32 ",%zu,0x%08" PRIx32 ",%s,%.17g,%.17g\n",
                selector_name,
                selector,
                index + 1u,
                entries[index].mask,
                rms ? "rms" : "value",
                rms ? entries[index].score : entries[index].value,
                entries[index].score);
    }
    free(entries);
}

static void katan32_sweep_write_gpu_top(FILE* output,
                                        const katan32_exact_top_entry_t* entries,
                                        uint32_t selector,
                                        size_t top_k,
                                        bool rms,
                                        const char* selector_name) {
    size_t index;

    for (index = 0u; index < top_k; ++index) {
        fprintf(output, "%s,0x%08" PRIx32 ",%zu,0x%08" PRIx32 ",%s,%.17g,%.17g\n",
                selector_name,
                selector,
                index + 1u,
                entries[index].mask,
                rms ? "rms" : "value",
                rms ? entries[index].score : entries[index].value,
                entries[index].score);
    }
}

static void katan32_sweep_usage(const char* program, katan32_sweep_kind_t kind) {
    fprintf(stderr,
            "Usage: %s --rounds N [--start-round S] (--key HEX80 | --num-keys N [--seed U64]) "
            "--csv-output PATH [options]\n\n"
            "Options: --fixed-side input|output (linear only), --top N, --chunk-size N, --threads N, --codebook, "
            "--backend auto|cpu|openmp|gpu, --dry-run, --force, --unsafe-memory.\n"
            "The %s sweep evaluates all 528 Hamming-weight-1/2 selectors in one process.\n",
            program, kind == KATAN32_SWEEP_LINEAR ? "linear" : "differential-linear");
}

static int katan32_sweep_parse(int argc,
                               char** argv,
                               katan32_sweep_kind_t kind,
                               katan32_sweep_options_t* options) {
    int index;
    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->chunk_size = 1u;
    options->fixed_input = true;
    options->backend = FWHT_BACKEND_AUTO;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) return 1;
        if (strcmp(argument, "--codebook") == 0) { options->use_codebook = true; continue; }
        if (strcmp(argument, "--force") == 0) { options->force = true; continue; }
        if (strcmp(argument, "--unsafe-memory") == 0) { options->unsafe_memory = true; continue; }
        if (strcmp(argument, "--dry-run") == 0) { options->dry_run = true; continue; }
        if (++index >= argc) return -1;
        if (strcmp(argument, "--rounds") == 0) {
            size_t rounds;
            if (!katan32_sweep_parse_size(argv[index], &rounds) || rounds > UINT_MAX) return -1;
            options->rounds = (unsigned int)rounds;
        } else if (strcmp(argument, "--start-round") == 0) {
            size_t start_round;
            if (!katan32_sweep_parse_size(argv[index], &start_round) || start_round > UINT_MAX) return -1;
            options->start_round = (unsigned int)start_round;
        } else if (strcmp(argument, "--key") == 0) {
            if (!katan32_sweep_parse_key(argv[index], options->key)) return -1;
            options->has_key = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->key_count) || options->key_count == 0u) return -1;
            options->has_key_count = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!katan32_sweep_parse_u64(argv[index], &options->seed)) return -1;
            options->has_seed = true;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output = argv[index];
        } else if (strcmp(argument, "--top") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->top_k) || options->top_k == 0u) return -1;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->chunk_size) || options->chunk_size == 0u) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            size_t threads;
            if (!katan32_sweep_parse_size(argv[index], &threads) || threads > INT_MAX) return -1;
            options->threads = (int)threads;
        } else if (strcmp(argument, "--fixed-side") == 0 && kind == KATAN32_SWEEP_LINEAR) {
            if (strcmp(argv[index], "input") == 0) options->fixed_input = true;
            else if (strcmp(argv[index], "output") == 0) options->fixed_input = false;
            else return -1;
        } else if (strcmp(argument, "--backend") == 0) {
            if (strcmp(argv[index], "auto") == 0) options->backend = FWHT_BACKEND_AUTO;
            else if (strcmp(argv[index], "cpu") == 0) options->backend = FWHT_BACKEND_CPU;
            else if (strcmp(argv[index], "openmp") == 0) options->backend = FWHT_BACKEND_OPENMP;
            else if (strcmp(argv[index], "gpu") == 0) options->backend = FWHT_BACKEND_GPU;
            else return -1;
        } else return -1;
    }
    if (options->has_key == options->has_key_count || (options->has_seed && !options->has_key_count) ||
        options->csv_output == NULL || !katan32_exact_round_window_supported(options->start_round, options->rounds)) return -1;
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) return -1;
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) return -1;
    return 0;
}

static fwht_status_t katan32_sweep_build_codebook(const katan32_sweep_options_t* options,
                                                   const katan32_exact_key_t* schedule,
                                                   uint32_t* codebook,
                                                   size_t codebook_length,
                                                   bool forward) {
    const bool use_gpu = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    if (use_gpu) {
        return forward
            ? katan32_exact_gpu_build_forward_codebook(schedule, codebook, codebook_length, 0)
            : katan32_exact_gpu_build_inverse_codebook(schedule, codebook, codebook_length, 0);
    }
    return forward
        ? katan32_exact_build_forward_codebook(schedule, codebook, codebook_length)
        : katan32_exact_build_inverse_codebook(schedule, codebook, codebook_length);
}

int main(int argc, char** argv) {
    const char* program_name = strrchr(argv[0], '/');
    const katan32_sweep_kind_t kind = strstr(program_name == NULL ? argv[0] : program_name + 1u, "_dl_") != NULL
        ? KATAN32_SWEEP_DL : KATAN32_SWEEP_LINEAR;
    katan32_sweep_options_t options;
    uint32_t selectors[528];
    const size_t selector_count = katan32_exact_enumerate_hamming_weight_one_two(selectors, 528u);
    const size_t spectrum_length = katan32_exact_domain_size();
    const size_t spectrum_bytes = katan32_exact_required_spectrum_bytes();
    size_t codebook_bytes;
    size_t spectrum_buffer_bytes;
    size_t accumulator_bytes;
    int parse_status = katan32_sweep_parse(argc, argv, kind, &options);
    size_t key_count;
    bool rms;
    uint64_t total_bytes;
    FILE* output;
    double* spectrum;
    double* sum_squared = NULL;
    uint32_t* codebook = NULL;
    fwht_context_t* context;
    fwht_config_t config;
    size_t selector_start;
    bool use_gpu_pipeline;

    if (parse_status != 0) {
        katan32_sweep_usage(argv[0], kind);
        return parse_status > 0 ? 0 : 1;
    }
    codebook_bytes = options.use_codebook ? katan32_exact_required_codebook_bytes() : 0u;
    key_count = options.has_key_count ? options.key_count : 1u;
    rms = key_count > 1u;
    use_gpu_pipeline = options.backend == FWHT_BACKEND_GPU ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    if (spectrum_bytes == 0u || options.chunk_size > SIZE_MAX / spectrum_bytes) {
        fprintf(stderr, "Invalid spectrum batch size.\n");
        return 1;
    }
    spectrum_buffer_bytes = options.chunk_size * spectrum_bytes;
    accumulator_bytes = rms ? spectrum_buffer_bytes : 0u;
    total_bytes = (uint64_t)spectrum_buffer_bytes + (uint64_t)accumulator_bytes + codebook_bytes;
    printf("KATAN32 %s sweep: %zu selectors, rounds=%u, start_round=%u, %.2f GiB per spectrum\n",
           kind == KATAN32_SWEEP_LINEAR ? "linear" : "differential-linear",
           selector_count, options.rounds, options.start_round, (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
    if (options.dry_run) return 0;
    if (!options.force) {
        fprintf(stderr, "Refusing sweep without --force.\n");
        return 2;
    }
    if (!use_gpu_pipeline && katan32_sweep_memory_bytes() != 0u &&
        total_bytes > katan32_sweep_memory_bytes() && !options.unsafe_memory) {
        fprintf(stderr, "Refusing sweep above detected physical memory.\n");
        return 2;
    }
    if (use_gpu_pipeline) {
        katan32_exact_gpu_context_t* gpu_context;
        katan32_exact_top_entry_t* gpu_top_entries;
        katan32_exact_key_t* schedules;
        uint64_t state = options.seed;

        if (options.top_k > KATAN32_SWEEP_GPU_TOP_K_MAX) {
            fprintf(stderr,
                    "GPU KATAN32 sweep supports --top values up to %u.\n",
                    KATAN32_SWEEP_GPU_TOP_K_MAX);
            return 1;
        }
        schedules = (katan32_exact_key_t*)malloc(key_count * sizeof(*schedules));
        gpu_top_entries = (katan32_exact_top_entry_t*)malloc(
            options.chunk_size * options.top_k * sizeof(*gpu_top_entries));
        if (schedules == NULL || gpu_top_entries == NULL) {
            free(gpu_top_entries);
            free(schedules);
            return 1;
        }
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            uint8_t key[KATAN32_EXACT_KEY_BYTES];

            if (options.has_key) {
                memcpy(key, options.key, sizeof(key));
            } else {
                katan32_sweep_random_key(&state, key);
            }
            if (!katan32_exact_init_key(&schedules[key_index], key, options.start_round, options.rounds)) {
                free(gpu_top_entries);
                free(schedules);
                return 1;
            }
        }
        gpu_context = katan32_exact_gpu_context_create(spectrum_length,
                                                        options.chunk_size,
                                                        options.top_k,
                                                        0);
        if (gpu_context == NULL) {
            fprintf(stderr,
                    "Unable to create the KATAN32 GPU sweep context; check CUDA availability and device memory.\n");
            free(gpu_top_entries);
            free(schedules);
            return 1;
        }
        output = fopen(options.csv_output, "w");
        if (output == NULL) {
            katan32_exact_gpu_context_destroy(gpu_context);
            free(gpu_top_entries);
            free(schedules);
            return 1;
        }
        fprintf(output, "fixed_selector_type,fixed_selector_hex,rank,free_mask_hex,metric,value,abs_value\n");
        if (!options.use_codebook) {
            fprintf(stderr, "GPU KATAN32 sweeps retain the required permutation codebook on device.\n");
        }
        for (selector_start = 0u; selector_start < selector_count; selector_start += options.chunk_size) {
            const size_t active_selector_count = selector_count - selector_start < options.chunk_size
                ? selector_count - selector_start
                : options.chunk_size;
            fwht_status_t status = kind == KATAN32_SWEEP_LINEAR
                ? katan32_exact_gpu_linear_sweep_chunk_topk(gpu_context,
                                                            schedules,
                                                            key_count,
                                                            options.fixed_input ? 1 : 0,
                                                            selectors + selector_start,
                                                            active_selector_count,
                                                            options.top_k,
                                                            gpu_top_entries)
                : katan32_exact_gpu_dl_sweep_chunk_topk(gpu_context,
                                                        schedules,
                                                        key_count,
                                                        selectors + selector_start,
                                                        active_selector_count,
                                                        options.top_k,
                                                        gpu_top_entries);

            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "KATAN32 GPU sweep failed: %s\n", fwht_error_string(status));
                fclose(output);
                katan32_exact_gpu_context_destroy(gpu_context);
                free(gpu_top_entries);
                free(schedules);
                return 1;
            }
            for (size_t local_index = 0u; local_index < active_selector_count; ++local_index) {
                const size_t selector_index = selector_start + local_index;

                katan32_sweep_write_gpu_top(output,
                                              gpu_top_entries + local_index * options.top_k,
                                              selectors[selector_index],
                                              options.top_k,
                                              rms,
                                              kind == KATAN32_SWEEP_LINEAR ? "mask" : "difference");
                fprintf(stderr, "[%zu/%zu] 0x%08" PRIx32 "\n",
                        selector_index + 1u,
                        selector_count,
                        selectors[selector_index]);
            }
        }
        fclose(output);
        katan32_exact_gpu_context_destroy(gpu_context);
        free(gpu_top_entries);
        free(schedules);
        return 0;
    }
    spectrum = (double*)malloc(spectrum_buffer_bytes);
    if (spectrum == NULL) return 1;
    if (rms) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) { free(spectrum); return 1; }
    }
    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) { free(sum_squared); free(spectrum); return 1; }
    }
    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.threads;
    context = fwht_create_context(&config);
    if (context == NULL) { free(codebook); free(sum_squared); free(spectrum); return 1; }
    output = fopen(options.csv_output, "w");
    if (output == NULL) { fwht_destroy_context(context); free(codebook); free(sum_squared); free(spectrum); return 1; }
    fprintf(output, "fixed_selector_type,fixed_selector_hex,rank,free_mask_hex,metric,value,abs_value\n");

    for (selector_start = 0u; selector_start < selector_count; selector_start += options.chunk_size) {
        size_t selector_end = selector_start + options.chunk_size;
        size_t selector_index;
        size_t active_selector_count;
        uint64_t state = options.seed;
        size_t key_index;
        const bool forward = (kind == KATAN32_SWEEP_LINEAR && !options.fixed_input) || kind == KATAN32_SWEEP_DL;
        if (selector_end > selector_count) selector_end = selector_count;
        active_selector_count = selector_end - selector_start;
        if (rms) memset(sum_squared, 0, active_selector_count * spectrum_bytes);
        for (key_index = 0u; key_index < key_count; ++key_index) {
            uint8_t key[KATAN32_EXACT_KEY_BYTES];
            katan32_exact_key_t schedule;
            fwht_status_t status;
            if (options.has_key) memcpy(key, options.key, sizeof(key)); else katan32_sweep_random_key(&state, key);
            if (!katan32_exact_init_key(&schedule, key, options.start_round, options.rounds)) { fclose(output); return 1; }
            if (options.use_codebook) {
                status = katan32_sweep_build_codebook(&options,
                                                       &schedule,
                                                       codebook,
                                                       spectrum_length,
                                                       forward);
                if (status != FWHT_SUCCESS) { fclose(output); return 1; }
            }
            for (selector_index = selector_start; selector_index < selector_end; ++selector_index) {
                const size_t local_index = selector_index - selector_start;
                const uint32_t selector = selectors[selector_index];
                double* selector_spectrum = spectrum + local_index * spectrum_length;
                status = kind == KATAN32_SWEEP_LINEAR
                    ? (options.fixed_input
                        ? katan32_exact_linear_output_spectrum_from_input_mask(&schedule, selector, codebook, context,
                                                                                selector_spectrum, spectrum_length)
                        : katan32_exact_linear_input_spectrum_from_output_mask(&schedule, selector, codebook, context,
                                                                                selector_spectrum, spectrum_length))
                    : katan32_exact_dl_output_spectrum_from_input_difference(&schedule, selector, codebook, context,
                                                                               selector_spectrum, spectrum_length);
                if (status != FWHT_SUCCESS) { fclose(output); return 1; }
                if (rms) {
                    katan32_exact_accumulate_squared_values(sum_squared + local_index * spectrum_length,
                                                            selector_spectrum,
                                                            spectrum_length);
                }
            }
        }
        for (selector_index = selector_start; selector_index < selector_end; ++selector_index) {
            const size_t local_index = selector_index - selector_start;
            const uint32_t selector = selectors[selector_index];
            double* selector_spectrum = spectrum + local_index * spectrum_length;
            if (rms) {
                katan32_exact_finish_rms(selector_spectrum,
                                          sum_squared + local_index * spectrum_length,
                                          spectrum_length,
                                          key_count);
            }
            katan32_sweep_write_top(output, selector_spectrum, spectrum_length, selector, options.top_k, rms,
                                    kind == KATAN32_SWEEP_DL, kind == KATAN32_SWEEP_LINEAR ? "mask" : "difference");
            fprintf(stderr, "[%zu/%zu] 0x%08" PRIx32 "\n", selector_index + 1u, selector_count, selector);
        }
    }
    fclose(output);
    fwht_destroy_context(context);
    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}