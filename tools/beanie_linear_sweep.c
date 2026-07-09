#include "beanie_sweep_common.h"

#include "../ciphers/beanie/beanie_exact.h"

#define BEANIE_LINEAR_SWEEP_AUTO_CHUNK_CAP 4u

typedef enum {
    BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK = 0,
    BEANIE_LINEAR_SWEEP_FIXED_OUTPUT_MASK = 1
} beanie_linear_sweep_mode_t;

typedef struct {
    unsigned int rounds;
    uint8_t key_K[16];
    uint8_t key_T[16];
    uint64_t seed;
    const char* csv_output_path;
    size_t top_k;
    size_t key_count;
    size_t requested_chunk_size;
    size_t chunk_size;
    fwht_backend_t backend;
    int num_threads;
    beanie_linear_sweep_mode_t mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool mode_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} beanie_linear_sweep_options_t;

static const char* beanie_linear_sweep_mode_name(beanie_linear_sweep_mode_t mode) {
    return (mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK)
        ? "fixed input masks -> all output masks"
        : "fixed output masks -> all input masks";
}

static const char* beanie_linear_sweep_fixed_side_name(beanie_linear_sweep_mode_t mode) {
    return (mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) ? "input" : "output";
}

static const char* beanie_linear_sweep_key_mode_name(const beanie_linear_sweep_options_t* options) {
    return options->key_count_is_set ? "random_keys" : "single_key";
}

static void beanie_linear_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key-K <hex128> --key-T <hex128> | --num-keys <n> [--seed <u64>]) "
            "--fixed-side <input|output> --csv-output <path> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>           Number of BEANIE rounds (3-9).\n"
            "  --key-K <hex128>       128-bit cipher key K in hexadecimal (32 hex chars).\n"
            "  --key-T <hex128>       128-bit tweak T in hexadecimal (32 hex chars).\n"
            "  --num-keys <n>         Use n uniformly random (K, T) pairs and report RMS over keys.\n"
            "  --seed <u64>           Seed for the random master-key generator in multi-key mode.\n"
            "  --fixed-side <side>    Sweep fixed masks on the input or output side.\n"
            "  --csv-output <path>    Output CSV file path.\n"
            "  --top <n>              Top results to store per fixed mask (default: 5).\n"
            "  --chunk-size <n>       Fixed masks to keep in memory at once. Default: auto.\n"
            "  --backend <name>       WHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>          OpenMP thread count for CPU/OpenMP backends (default: 0 = auto).\n"
            "  --codebook             Precompute one codebook per key and reuse it across the chunk.\n"
            "  --dry-run              Print the planned analysis and memory estimate, then exit.\n"
            "  --force                Execute after the memory warning.\n"
            "  --unsafe-memory        Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help                 Show this message.\n"
            "\n"
            "Notes:\n"
            "  This backend sweeps all Hamming-weight 1 and 2 masks in one process.\n"
            "  Each spectrum is 2^32 doubles (~32 GiB); use --chunk-size 1 unless memory permits more.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 5 --key-K 0x00...00 --key-T 0x00...00 --fixed-side output --csv-output linear.csv --dry-run\n"
            "  %s --rounds 5 --num-keys 4 --seed 0x1234 --fixed-side input --csv-output linear.csv --dry-run\n",
            program, program, program);
}

static void beanie_linear_sweep_print_plan(const beanie_linear_sweep_options_t* options,
                                            size_t selector_count,
                                            size_t spectrum_bytes,
                                            size_t accumulator_bytes,
                                            size_t codebook_bytes) {
    char k_buf[36], t_buf[36];
    const uint64_t physical_memory_bytes = beanie_sweep_detect_physical_memory_bytes();
    const uint64_t total_bytes = (uint64_t)options->chunk_size *
        ((uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes) +
        (uint64_t)codebook_bytes;

    printf("BEANIE exact linear sweep\n");
    printf("  mode: %s\n", beanie_linear_sweep_mode_name(options->mode));
    printf("  rounds: %u\n", options->rounds);
    printf("  transform backend: %s\n", fwht_backend_name(options->backend));
    if (options->num_threads > 0) printf("  OpenMP threads: %d\n", options->num_threads);
    if (fwht_has_gpu()) printf("  GPU device: 0 (fixed)\n");
    printf("  total fixed masks: %zu\n", selector_count);
    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, k_buf, sizeof(k_buf));
        beanie_sweep_format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
        printf("  key-K: %s\n", k_buf);
        printf("  key-T: %s\n", t_buf);
    } else {
        printf("  master keys: %zu uniformly random (K, T) pairs\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
            printf("  note: the same random key sample is reused for every fixed mask\n");
        }
    }
    if (options->requested_chunk_size == 0u) {
        printf("  chunk size: %zu (auto)\n", options->chunk_size);
    } else {
        printf("  chunk size: %zu\n", options->chunk_size);
    }
    printf("  chunk spectrum memory: %.2f GiB\n",
           beanie_sweep_bytes_to_gib((uint64_t)options->chunk_size * (uint64_t)spectrum_bytes));
    if (accumulator_bytes != 0u) {
        printf("  chunk sum-squared memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib(
                   (uint64_t)options->chunk_size * (uint64_t)accumulator_bytes));
    }
    if (options->use_codebook) {
        printf("  codebook memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib((uint64_t)codebook_bytes));
    } else {
        printf("  codebook memory: 0.00 GiB (streaming mode)\n");
    }
    printf("  minimum working memory: %.2f GiB\n", beanie_sweep_bytes_to_gib(total_bytes));
    if (physical_memory_bytes != 0u) {
        printf("  detected physical memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib(physical_memory_bytes));
        if (total_bytes > physical_memory_bytes) {
            printf("  feasibility: exceeds detected physical memory\n");
        }
    }
    printf("  top results per mask: %zu\n", options->top_k);
    printf("  csv output: %s\n", options->csv_output_path);
}

static fwht_status_t beanie_linear_sweep_fill_spectrum(
    const beanie_exact_key_t* schedule,
    const beanie_linear_sweep_options_t* options,
    uint32_t fixed_mask,
    const uint32_t* codebook,
    double* spectrum,
    size_t spectrum_length) {
    if (options->mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) {
        return beanie_exact_fill_linear_output_truth_table(schedule, fixed_mask, codebook,
                                                           spectrum, spectrum_length);
    }
    return beanie_exact_fill_linear_input_truth_table(schedule, fixed_mask, codebook,
                                                      spectrum, spectrum_length);
}

static void beanie_linear_sweep_write_csv_header(FILE* output) {
    fputs("rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,"
          "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,"
          "metric_name,metric_pow2,abs_metric_pow2\n",
          output);
}

static void beanie_linear_sweep_write_rows(FILE* output,
                                            const beanie_linear_sweep_options_t* options,
                                            const uint32_t* fixed_masks,
                                            const double* spectra,
                                            size_t chunk_size,
                                            size_t spectrum_length,
                                            beanie_sweep_top_entry_t* entries) {
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    const char* metric_name = use_rms ? "rms" : "correlation";
    const char* fixed_side = beanie_linear_sweep_fixed_side_name(options->mode);
    char key_K_hex_buffer[36];
    char key_T_hex_buffer[36];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_K_hex = "";
    const char* key_T_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, key_K_hex_buffer, sizeof(key_K_hex_buffer));
        beanie_sweep_format_u128_hex(options->key_T, key_T_hex_buffer, sizeof(key_T_hex_buffer));
        key_K_hex = key_K_hex_buffer;
        key_T_hex = key_T_hex_buffer;
    }
    if (options->key_count_is_set) {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }

    for (chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const uint32_t fixed_mask = fixed_masks[chunk_index];
        const double* spectrum = spectra + chunk_index * spectrum_length;
        size_t rank;

        beanie_sweep_collect_top_entries(spectrum, spectrum_length, options->top_k, entries);

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];

            if (entries[rank].score < 0.0) break;

            beanie_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                beanie_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer, sizeof(metric_buffer));
            }

            fprintf(output,
                    "%u,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                    options->rounds,
                    beanie_linear_sweep_key_mode_name(options),
                    key_K_hex,
                    key_T_hex,
                    num_keys_text,
                    seed_hex,
                    fixed_side,
                    fixed_mask,
                    beanie_exact_hamming_weight(fixed_mask),
                    rank + 1u,
                    entries[rank].mask,
                    metric_name,
                    metric_buffer,
                    abs_buffer);
        }
    }
}

static void beanie_linear_sweep_write_rows_from_top(FILE* output,
                                                     const beanie_linear_sweep_options_t* options,
                                                     const uint32_t* fixed_masks,
                                                     const beanie_exact_top_entry_t* top_entries,
                                                     size_t chunk_size) {
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    const char* metric_name = use_rms ? "rms" : "correlation";
    const char* fixed_side = beanie_linear_sweep_fixed_side_name(options->mode);
    char key_K_hex_buffer[36];
    char key_T_hex_buffer[36];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_K_hex = "";
    const char* key_T_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, key_K_hex_buffer, sizeof(key_K_hex_buffer));
        beanie_sweep_format_u128_hex(options->key_T, key_T_hex_buffer, sizeof(key_T_hex_buffer));
        key_K_hex = key_K_hex_buffer;
        key_T_hex = key_T_hex_buffer;
    }
    if (options->key_count_is_set) {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }

    for (chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const uint32_t fixed_mask = fixed_masks[chunk_index];
        const beanie_exact_top_entry_t* entries = top_entries + chunk_index * options->top_k;
        size_t rank;

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];

            if (entries[rank].score < 0.0) break;

            beanie_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                beanie_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer, sizeof(metric_buffer));
            }

            fprintf(output,
                    "%u,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                    options->rounds,
                    beanie_linear_sweep_key_mode_name(options),
                    key_K_hex,
                    key_T_hex,
                    num_keys_text,
                    seed_hex,
                    fixed_side,
                    fixed_mask,
                    beanie_exact_hamming_weight(fixed_mask),
                    rank + 1u,
                    entries[rank].mask,
                    metric_name,
                    metric_buffer,
                    abs_buffer);
        }
    }
}

static int beanie_linear_sweep_parse_options(int argc,
                                              char** argv,
                                              beanie_linear_sweep_options_t* options) {
    int index;
    bool key_K_is_set = false;
    bool key_T_is_set = false;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->backend = FWHT_BACKEND_AUTO;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) {
            beanie_linear_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !beanie_sweep_parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 5].\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--key-K") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u128_hex(argv[index], options->key_K)) {
                fprintf(stderr, "Error: --key-K expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_K_is_set = true;
            continue;
        }
        if (strcmp(arg, "--key-T") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u128_hex(argv[index], options->key_T)) {
                fprintf(stderr, "Error: --key-T expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_T_is_set = true;
            continue;
        }
        if (strcmp(arg, "--num-keys") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->key_count) ||
                options->key_count == 0u) {
                fprintf(stderr, "Error: --num-keys expects a positive integer.\n");
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(arg, "--seed") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u64_hex(argv[index], &options->seed)) {
                fprintf(stderr, "Error: --seed expects a 64-bit hexadecimal or decimal value.\n");
                return -1;
            }
            options->seed_is_set = true;
            continue;
        }
        if (strcmp(arg, "--fixed-side") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --fixed-side expects 'input' or 'output'.\n");
                return -1;
            }
            if (strcmp(argv[index], "input") == 0) {
                options->mode = BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK;
            } else if (strcmp(argv[index], "output") == 0) {
                options->mode = BEANIE_LINEAR_SWEEP_FIXED_OUTPUT_MASK;
            } else {
                fprintf(stderr, "Error: --fixed-side expects 'input' or 'output'.\n");
                return -1;
            }
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --csv-output expects a path.\n");
                return -1;
            }
            options->csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--top") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->top_k) ||
                options->top_k == 0u) {
                fprintf(stderr, "Error: --top expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--chunk-size") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->requested_chunk_size) ||
                options->requested_chunk_size == 0u) {
                fprintf(stderr, "Error: --chunk-size expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--backend") == 0) {
            if (++index >= argc || !beanie_sweep_parse_backend(argv[index], &options->backend)) {
                fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--threads") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_nonnegative_int(argv[index], &options->num_threads)) {
                fprintf(stderr, "Error: --threads expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--codebook") == 0)     { options->use_codebook = true; continue; }
        if (strcmp(arg, "--force") == 0)         { options->force = true; continue; }
        if (strcmp(arg, "--unsafe-memory") == 0) { options->unsafe_memory = true; continue; }
        if (strcmp(arg, "--dry-run") == 0)       { options->dry_run = true; continue; }

        fprintf(stderr, "Error: unknown option '%s'.\n", arg);
        return -1;
    }

    options->key_is_set = key_K_is_set && key_T_is_set;
    if (key_K_is_set != key_T_is_set) {
        fprintf(stderr, "Error: --key-K and --key-T must both be provided together.\n");
        return -1;
    }
    if (options->key_is_set == options->key_count_is_set) {
        fprintf(stderr, "Error: choose exactly one of (--key-K + --key-T) or --num-keys.\n");
        return -1;
    }
    if (options->seed_is_set && !options->key_count_is_set) {
        fprintf(stderr, "Error: --seed is only valid together with --num-keys.\n");
        return -1;
    }
    if (!options->mode_is_set) {
        fprintf(stderr, "Error: --fixed-side is required.\n");
        return -1;
    }
    if (options->csv_output_path == NULL) {
        fprintf(stderr, "Error: --csv-output is required.\n");
        return -1;
    }
    if (!beanie_exact_rounds_supported(options->rounds)) {
        fprintf(stderr, "Error: --rounds must be in [1, 5].\n");
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        fprintf(stderr, "Error: --backend openmp requested but the OpenMP backend is unavailable.\n");
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fprintf(stderr, "Error: --backend gpu requested but the GPU backend is unavailable.\n");
        return -1;
    }

    return 0;
}

int main(int argc, char** argv) {
    beanie_linear_sweep_options_t options;
    beanie_exact_key_t schedule;
    fwht_context_t* ctx = NULL;
    beanie_exact_gpu_context_t* gpu_ctx = NULL;
    fwht_config_t config;
    fwht_status_t status;
    uint32_t* fixed_masks = NULL;
    uint32_t* codebook = NULL;
    uint8_t* master_keys = NULL;
    double* spectra = NULL;
    double* sum_squared = NULL;
    beanie_exact_top_entry_t* gpu_top_entries = NULL;
    beanie_sweep_top_entry_t* entries = NULL;
    FILE* output = NULL;
    size_t selector_count;
    size_t spectrum_length;
    size_t spectrum_bytes;
    size_t accumulator_bytes;
    size_t selector_bytes;
    size_t codebook_bytes;
    size_t effective_key_count;
    size_t chunk_start;
    uint64_t physical_memory_bytes;
    uint64_t total_bytes;
    int parse_status;
    bool use_rms;
    bool use_gpu_pipeline;

    parse_status = beanie_linear_sweep_parse_options(argc, argv, &options);
    if (parse_status > 0) return 0;
    if (parse_status < 0) { beanie_linear_sweep_print_usage(argv[0]); return 1; }

    if (!beanie_sweep_prepare_random_seed(options.key_count_is_set,
                                          options.seed_is_set, &options.seed)) {
        return 1;
    }
    if (options.key_count_is_set) options.seed_is_set = true;

    selector_count    = beanie_exact_hamming_weight_one_two_count();
    spectrum_length   = beanie_exact_domain_size();
    spectrum_bytes    = beanie_exact_required_spectrum_bytes();
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    use_rms           = effective_key_count > 1u;
    accumulator_bytes = use_rms ? spectrum_bytes : 0u;
    selector_bytes    = spectrum_bytes + accumulator_bytes;
    codebook_bytes    = options.use_codebook ? beanie_exact_required_codebook_bytes() : 0u;
    options.chunk_size = (options.requested_chunk_size != 0u)
        ? options.requested_chunk_size
        : beanie_sweep_choose_auto_chunk_size(selector_count, selector_bytes, codebook_bytes,
                                               BEANIE_LINEAR_SWEEP_AUTO_CHUNK_CAP);
    if (options.requested_chunk_size == 0u &&
        (options.backend == FWHT_BACKEND_GPU ||
         (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu())) &&
        options.chunk_size > 1u) {
        options.chunk_size = 1u;
    }
    if (options.chunk_size > selector_count) options.chunk_size = selector_count;

    total_bytes = (uint64_t)options.chunk_size * (uint64_t)selector_bytes
                + (uint64_t)codebook_bytes;
    physical_memory_bytes = beanie_sweep_detect_physical_memory_bytes();
    use_gpu_pipeline = (options.backend == FWHT_BACKEND_GPU) ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    beanie_linear_sweep_print_plan(&options, selector_count, spectrum_bytes,
                                   accumulator_bytes, codebook_bytes);
    if (options.dry_run) return 0;
    if (!options.force) {
        fprintf(stderr,
                "Refusing to run without --force because the exact BEANIE linear sweep "
                "needs large buffers (~32 GiB per spectrum).\n");
        return 2;
    }
    if (!use_gpu_pipeline &&
        physical_memory_bytes != 0u &&
        total_bytes > physical_memory_bytes &&
        !options.unsafe_memory) {
        fprintf(stderr,
                "Refusing to run because the requested memory (%.2f GiB) exceeds "
                "detected physical memory (%.2f GiB).\n"
                "Use --dry-run to inspect the plan, or add --unsafe-memory to oversubscribe RAM.\n",
                beanie_sweep_bytes_to_gib(total_bytes),
                beanie_sweep_bytes_to_gib(physical_memory_bytes));
        return 2;
    }

    fixed_masks = (uint32_t*)malloc(selector_count * sizeof(*fixed_masks));
    if (fixed_masks == NULL) {
        fprintf(stderr, "Error: unable to allocate the fixed-mask list (%s).\n", strerror(errno));
        return 1;
    }
    if (beanie_exact_enumerate_hamming_weight_one_two(fixed_masks, selector_count)
            != selector_count) {
        fprintf(stderr, "Error: unable to enumerate the fixed masks.\n");
        free(fixed_masks);
        return 1;
    }

    /* Always build master_keys buffer (stride BEANIE_EXACT_KEY_BYTES = 32) */
    master_keys = (uint8_t*)malloc(effective_key_count * BEANIE_EXACT_KEY_BYTES);
    if (master_keys == NULL) {
        fprintf(stderr, "Error: unable to allocate the master-key list (%s).\n", strerror(errno));
        free(fixed_masks);
        return 1;
    }
    if (options.key_count_is_set) {
        size_t key_index;
        uint64_t random_state = options.seed;
        for (key_index = 0u; key_index < effective_key_count; ++key_index) {
            beanie_sweep_generate_random_key(&random_state,
                                             master_keys + key_index * BEANIE_EXACT_KEY_BYTES);
        }
    } else {
        memcpy(master_keys,      options.key_K, 16u);
        memcpy(master_keys + 16, options.key_T, 16u);
    }

    if (use_gpu_pipeline) {
        output = fopen(options.csv_output_path, "w");
        if (output == NULL) {
            fprintf(stderr, "Error: unable to open %s for writing (%s).\n",
                    options.csv_output_path, strerror(errno));
            free(master_keys);
            free(fixed_masks);
            return 1;
        }
        beanie_linear_sweep_write_csv_header(output);

        gpu_top_entries = (beanie_exact_top_entry_t*)malloc(
            options.chunk_size * options.top_k * sizeof(*gpu_top_entries));
        if (gpu_top_entries == NULL) {
            fprintf(stderr, "Error: unable to allocate the GPU top-k buffer (%s).\n",
                    strerror(errno));
            fclose(output);
            free(master_keys);
            free(fixed_masks);
            return 1;
        }

        gpu_ctx = beanie_exact_gpu_context_create(spectrum_length, options.chunk_size,
                                                   options.top_k, 0);
        if (gpu_ctx == NULL) {
            fprintf(stderr,
                    "Error: unable to create the BEANIE GPU context."
                    " Check CUDA availability and device memory.\n");
            free(gpu_top_entries);
            fclose(output);
            free(master_keys);
            free(fixed_masks);
            return 1;
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;

            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            status = beanie_exact_gpu_linear_sweep_chunk_topk(
                gpu_ctx,
                options.rounds,
                master_keys,
                effective_key_count,
                (options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                fixed_masks + chunk_start,
                current_chunk,
                options.use_codebook ? 1 : 0,
                options.top_k,
                gpu_top_entries);

            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: GPU linear sweep failed: %s.\n",
                        fwht_error_string(status));
                beanie_exact_gpu_context_destroy(gpu_ctx);
                free(gpu_top_entries);
                fclose(output);
                free(master_keys);
                free(fixed_masks);
                return 1;
            }

            beanie_linear_sweep_write_rows_from_top(output, &options,
                                                     fixed_masks + chunk_start,
                                                     gpu_top_entries, current_chunk);
        }

        beanie_exact_gpu_context_destroy(gpu_ctx);
        free(gpu_top_entries);
        fclose(output);
        free(master_keys);
        free(fixed_masks);
        printf("wrote %s\n", options.csv_output_path);
        return 0;
    }

    /* CPU path */
    spectra = (double*)malloc(options.chunk_size * spectrum_bytes);
    if (spectra == NULL) {
        fprintf(stderr,
                "Error: unable to allocate the chunk spectrum buffer (%.2f GiB, %s).\n",
                beanie_sweep_bytes_to_gib((uint64_t)options.chunk_size * (uint64_t)spectrum_bytes),
                strerror(errno));
        free(master_keys);
        free(fixed_masks);
        return 1;
    }

    if (use_rms) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the chunk RMS buffer (%.2f GiB, %s).\n",
                    beanie_sweep_bytes_to_gib(
                        (uint64_t)options.chunk_size * (uint64_t)accumulator_bytes),
                    strerror(errno));
            free(spectra);
            free(master_keys);
            free(fixed_masks);
            return 1;
        }
    }

    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the codebook buffer (%.2f GiB, %s).\n",
                    beanie_sweep_bytes_to_gib((uint64_t)codebook_bytes),
                    strerror(errno));
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(fixed_masks);
            return 1;
        }
    }

    entries = (beanie_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the top-k buffer (%s).\n", strerror(errno));
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(fixed_masks);
        return 1;
    }

    output = fopen(options.csv_output_path, "w");
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open %s for writing (%s).\n",
                options.csv_output_path, strerror(errno));
        free(entries);
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(fixed_masks);
        return 1;
    }
    beanie_linear_sweep_write_csv_header(output);

    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.num_threads;
    ctx = fwht_create_context(&config);
    if (ctx == NULL) {
        fprintf(stderr, "Error: unable to create the FWHT context.\n");
        fclose(output);
        free(entries);
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(fixed_masks);
        return 1;
    }

    if (effective_key_count == 1u) {
        if (!beanie_exact_init_key(&schedule, master_keys, options.rounds)) {
            fprintf(stderr, "Error: unable to initialize the BEANIE key schedule.\n");
            fwht_destroy_context(ctx);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(fixed_masks);
            return 1;
        }

        if (options.use_codebook) {
            if (options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) {
                status = beanie_exact_build_inverse_codebook(&schedule, codebook, spectrum_length);
            } else {
                status = beanie_exact_build_forward_codebook(&schedule, codebook, spectrum_length);
            }
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n",
                        fwht_error_string(status));
                fwht_destroy_context(ctx);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(master_keys);
                free(fixed_masks);
                return 1;
            }
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;
            size_t chunk_index;

            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                status = beanie_linear_sweep_fill_spectrum(&schedule, &options,
                                                           fixed_masks[chunk_start + chunk_index],
                                                           codebook,
                                                           spectra + chunk_index * spectrum_length,
                                                           spectrum_length);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear analysis failed: %s.\n",
                            fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(fixed_masks);
                    return 1;
                }
            }

            status = beanie_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: linear FWHT transform failed: %s.\n",
                        fwht_error_string(status));
                fwht_destroy_context(ctx);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(master_keys);
                free(fixed_masks);
                return 1;
            }

            beanie_linear_sweep_write_rows(output, &options, fixed_masks + chunk_start,
                                           spectra, current_chunk, spectrum_length, entries);
        }
    } else {
        size_t key_index;

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;

            memset(sum_squared, 0, current_chunk * spectrum_bytes);
            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                const uint8_t* mk = master_keys + key_index * BEANIE_EXACT_KEY_BYTES;
                size_t chunk_index;

                if (!beanie_exact_init_key(&schedule, mk, options.rounds)) {
                    fprintf(stderr, "Error: unable to initialize the BEANIE key schedule.\n");
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(fixed_masks);
                    return 1;
                }

                if (options.use_codebook) {
                    if (options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) {
                        status = beanie_exact_build_inverse_codebook(&schedule, codebook,
                                                                      spectrum_length);
                    } else {
                        status = beanie_exact_build_forward_codebook(&schedule, codebook,
                                                                      spectrum_length);
                    }
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: codebook construction failed: %s.\n",
                                fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(master_keys);
                        free(fixed_masks);
                        return 1;
                    }
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    status = beanie_linear_sweep_fill_spectrum(
                        &schedule, &options,
                        fixed_masks[chunk_start + chunk_index],
                        codebook,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: linear analysis failed: %s.\n",
                                fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(master_keys);
                        free(fixed_masks);
                        return 1;
                    }
                }

                status = beanie_sweep_transform_chunk_f64(ctx, spectra, spectrum_length,
                                                           current_chunk);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear FWHT transform failed: %s.\n",
                            fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(fixed_masks);
                    return 1;
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    double* spectrum = spectra + chunk_index * spectrum_length;
                    double* squared  = sum_squared + chunk_index * spectrum_length;
                    beanie_exact_accumulate_squared_values(squared, spectrum, spectrum_length);
                }
            }

            {
                size_t chunk_index;
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_exact_finish_rms(spectra + chunk_index * spectrum_length,
                                             sum_squared + chunk_index * spectrum_length,
                                             spectrum_length, effective_key_count);
                }
            }

            beanie_linear_sweep_write_rows(output, &options, fixed_masks + chunk_start,
                                           spectra, current_chunk, spectrum_length, entries);
        }
    }

    fwht_destroy_context(ctx);
    fclose(output);
    free(entries);
    free(codebook);
    free(sum_squared);
    free(spectra);
    free(master_keys);
    free(fixed_masks);
    printf("wrote %s\n", options.csv_output_path);
    return 0;
}
