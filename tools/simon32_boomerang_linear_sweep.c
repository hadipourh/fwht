#include "speck32_sweep_common.h"

#include "../ciphers/simon/simon32_exact.h"

#define SIMON32_BL_SWEEP_AUTO_CHUNK_CAP 4u

typedef struct {
    unsigned int rounds;
    uint64_t key;
    uint64_t seed;
    uint32_t input_difference;
    uint32_t output_difference;
    const char* csv_output_path;
    size_t top_k;
    size_t key_count;
    unsigned int input_selector_max_weight;
    unsigned int output_selector_max_weight;
    size_t requested_chunk_size;
    size_t chunk_size;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    speck32_sweep_discovery_mode_t discovery_mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool input_difference_is_set;
    bool output_difference_is_set;
    bool input_selector_weight_is_set;
    bool output_selector_weight_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} simon32_bl_sweep_options_t;

static const char* simon32_bl_sweep_key_mode_name(const simon32_bl_sweep_options_t* options) {
    return options->key_count_is_set ? "random_keys" : "single_key";
}

static void simon32_bl_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key <hex64> | --num-keys <n> [--seed <u64>]) --csv-output <path> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>                  Number of Simon32 rounds (1-32).\n"
            "  --key <hex64>                 One 64-bit master key in hexadecimal.\n"
            "  --num-keys <n>                Use n random master keys for RMS/stable ranking.\n"
            "  --seed <u64>                  Seed for random master keys.\n"
            "  --input-selector-weight <w>   Sweep input differences of weight 1 or 1-2 (default: 1-2).\n"
            "  --output-selector-weight <w>  Sweep ciphertext shifts of weight 1 or 1-2 (default: 1-2).\n"
            "  --selector-weight <w>         Set both selector weights to 1 or 1-2.\n"
            "  --input-difference <hex32>    Use one explicit nonzero input difference instead of a sweep.\n"
            "  --output-difference <hex32>   Use one explicit nonzero ciphertext shift instead of a sweep.\n"
            "  --csv-output <path>           Write the ranking CSV.\n"
            "  --top <n>                     Top nonzero return-error masks per (input, output) pair (default: 5).\n"
            "  --chunk-size <n>              Fixed (input, output) pairs in memory at once. Default: auto.\n"
            "  --backend <name>              WHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>                 OpenMP thread count for CPU/OpenMP backends (default: 0 = auto).\n"
            "  --gpu-device <n>              CUDA device index for --backend gpu (default: 0).\n"
            "  --discovery-mode <m>          Key aggregation: rms or stable (default: rms).\n"
            "  --codebook                    Precompute a forward codebook per key and chunk. Adds about 16 GiB.\n"
            "  --dry-run                     Print the planned analysis and memory estimate, then exit.\n"
            "  --force                       Execute after the memory warning.\n"
            "  --unsafe-memory               Allow CPU execution beyond detected RAM.\n"
            "  --help                        Show this message.\n"
            "\n"
            "For each fixed (alpha, beta), this command histograms the boomerang return error\n"
            "and FWHTs it to rank all nonzero BLCT masks gamma. The gamma=0 coefficient is\n"
            "always 1 and is excluded. Explicit differences cannot be combined with a weight\n"
            "selector for the same side.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 8 --key 0x1918111009080100 --input-difference 0x1 --output-difference 0x2 --csv-output bl.csv --dry-run\n"
            "  %s --rounds 8 --num-keys 20 --seed 0x1234 --selector-weight 1 --discovery-mode stable --csv-output bl.csv --dry-run\n",
            program,
            program,
            program);
}

static int simon32_bl_sweep_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!speck32_sweep_parse_u64_hex(text, &value) || value > UINT32_MAX) return 0;
    *out_value = (uint32_t)value;
    return 1;
}

static int simon32_bl_sweep_parse_weight(const char* text, unsigned int* out_weight) {
    if (strcmp(text, "1") == 0) {
        *out_weight = 1u;
        return 1;
    }
    if (strcmp(text, "1-2") == 0) {
        *out_weight = 2u;
        return 1;
    }
    return 0;
}

static int simon32_bl_sweep_parse_options(int argc,
                                           char** argv,
                                           simon32_bl_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->input_selector_max_weight = 2u;
    options->output_selector_max_weight = 2u;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;

    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];

        if (strcmp(argument, "--help") == 0) {
            simon32_bl_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(argument, "--rounds") == 0) {
            if (++index >= argc || !speck32_sweep_parse_rounds(argv[index], &options->rounds)) goto invalid_rounds;
        } else if (strcmp(argument, "--key") == 0) {
            if (++index >= argc || !speck32_sweep_parse_u64_hex(argv[index], &options->key)) goto invalid_key;
            options->key_is_set = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (++index >= argc || !speck32_sweep_parse_unsigned_size(argv[index], &options->key_count) || options->key_count == 0u) goto invalid_key_count;
            options->key_count_is_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (++index >= argc || !speck32_sweep_parse_u64_hex(argv[index], &options->seed)) goto invalid_seed;
            options->seed_is_set = true;
        } else if (strcmp(argument, "--input-selector-weight") == 0) {
            if (++index >= argc || !simon32_bl_sweep_parse_weight(argv[index], &options->input_selector_max_weight)) goto invalid_weight;
            options->input_selector_weight_is_set = true;
        } else if (strcmp(argument, "--output-selector-weight") == 0) {
            if (++index >= argc || !simon32_bl_sweep_parse_weight(argv[index], &options->output_selector_max_weight)) goto invalid_weight;
            options->output_selector_weight_is_set = true;
        } else if (strcmp(argument, "--selector-weight") == 0) {
            unsigned int weight;
            if (++index >= argc || !simon32_bl_sweep_parse_weight(argv[index], &weight)) goto invalid_weight;
            options->input_selector_max_weight = weight;
            options->output_selector_max_weight = weight;
            options->input_selector_weight_is_set = true;
            options->output_selector_weight_is_set = true;
        } else if (strcmp(argument, "--input-difference") == 0) {
            if (++index >= argc || !simon32_bl_sweep_parse_u32(argv[index], &options->input_difference)) goto invalid_difference;
            options->input_difference_is_set = true;
        } else if (strcmp(argument, "--output-difference") == 0) {
            if (++index >= argc || !simon32_bl_sweep_parse_u32(argv[index], &options->output_difference)) goto invalid_difference;
            options->output_difference_is_set = true;
        } else if (strcmp(argument, "--csv-output") == 0) {
            if (++index >= argc) goto invalid_path;
            options->csv_output_path = argv[index];
        } else if (strcmp(argument, "--top") == 0) {
            if (++index >= argc || !speck32_sweep_parse_unsigned_size(argv[index], &options->top_k) || options->top_k == 0u || options->top_k > 128u) goto invalid_top;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (++index >= argc || !speck32_sweep_parse_unsigned_size(argv[index], &options->requested_chunk_size) || options->requested_chunk_size == 0u) goto invalid_chunk;
        } else if (strcmp(argument, "--backend") == 0) {
            if (++index >= argc || !speck32_sweep_parse_backend(argv[index], &options->backend)) goto invalid_backend;
        } else if (strcmp(argument, "--threads") == 0) {
            if (++index >= argc || !speck32_sweep_parse_nonnegative_int(argv[index], &options->num_threads)) goto invalid_threads;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            if (++index >= argc || !speck32_sweep_parse_nonnegative_int(argv[index], &options->gpu_device)) goto invalid_gpu_device;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (++index >= argc || !speck32_sweep_parse_discovery_mode(argv[index], &options->discovery_mode)) goto invalid_discovery;
        } else if (strcmp(argument, "--codebook") == 0) {
            options->use_codebook = true;
        } else if (strcmp(argument, "--force") == 0) {
            options->force = true;
        } else if (strcmp(argument, "--unsafe-memory") == 0) {
            options->unsafe_memory = true;
        } else if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
        } else {
            fprintf(stderr, "Error: unknown option '%s'.\n", argument);
            return -1;
        }
        continue;

invalid_rounds: fprintf(stderr, "Error: --rounds expects an integer in [1, 32].\n"); return -1;
invalid_key: fprintf(stderr, "Error: --key expects a 64-bit hexadecimal value.\n"); return -1;
invalid_key_count: fprintf(stderr, "Error: --num-keys expects a positive integer.\n"); return -1;
invalid_seed: fprintf(stderr, "Error: --seed expects a 64-bit hexadecimal or decimal value.\n"); return -1;
invalid_weight: fprintf(stderr, "Error: selector weight expects 1 or 1-2.\n"); return -1;
invalid_difference: fprintf(stderr, "Error: difference expects a 32-bit hexadecimal value.\n"); return -1;
invalid_path: fprintf(stderr, "Error: --csv-output expects a path.\n"); return -1;
invalid_top: fprintf(stderr, "Error: --top expects an integer in [1, 128].\n"); return -1;
invalid_chunk: fprintf(stderr, "Error: --chunk-size expects a positive integer.\n"); return -1;
invalid_backend: fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n"); return -1;
invalid_threads: fprintf(stderr, "Error: --threads expects a non-negative integer.\n"); return -1;
invalid_gpu_device: fprintf(stderr, "Error: --gpu-device expects a non-negative integer.\n"); return -1;
invalid_discovery: fprintf(stderr, "Error: --discovery-mode expects rms or stable.\n"); return -1;
    }

    if (options->key_is_set == options->key_count_is_set) {
        fputs("Error: choose exactly one of --key or --num-keys.\n", stderr);
        return -1;
    }
    if (options->seed_is_set && !options->key_count_is_set) {
        fputs("Error: --seed is only valid with --num-keys.\n", stderr);
        return -1;
    }
    if (options->csv_output_path == NULL) {
        fputs("Error: --csv-output is required.\n", stderr);
        return -1;
    }
    if (!simon32_exact_rounds_supported(options->rounds)) {
        fputs("Error: --rounds must be in [1, 32].\n", stderr);
        return -1;
    }
    if (options->input_difference_is_set && options->input_selector_weight_is_set) {
        fputs("Error: --input-difference cannot be combined with an input selector weight.\n", stderr);
        return -1;
    }
    if (options->output_difference_is_set && options->output_selector_weight_is_set) {
        fputs("Error: --output-difference cannot be combined with an output selector weight.\n", stderr);
        return -1;
    }
    if ((options->input_difference_is_set && options->input_difference == 0u) || (options->output_difference_is_set && options->output_difference == 0u)) {
        fputs("Error: boomerang-linear input and output differences must be nonzero.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        fputs("Error: --backend openmp requested but OpenMP is unavailable.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fputs("Error: --backend gpu requested but the GPU backend is unavailable.\n", stderr);
        return -1;
    }
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE && (!options->key_count_is_set || options->key_count < 2u)) {
        fputs("Error: --discovery-mode stable requires --num-keys of at least 2.\n", stderr);
        return -1;
    }
    return 0;
}

static size_t simon32_bl_sweep_selector_count(unsigned int max_weight, bool is_pinned) {
    return is_pinned ? 1u : (max_weight == 1u ? SIMON32_EXACT_BLOCK_BITS : simon32_exact_hamming_weight_one_two_count());
}

static size_t simon32_bl_sweep_enumerate_selectors(unsigned int max_weight, bool is_pinned,
                                                    uint32_t pinned_value, uint32_t* values, size_t capacity) {
    size_t index = 0u;
    if (is_pinned) {
        if (capacity != 0u) values[0] = pinned_value;
        return 1u;
    }
    if (max_weight == 1u) {
        for (unsigned int bit = 0u; bit < SIMON32_EXACT_BLOCK_BITS; ++bit) {
            if (index < capacity) values[index] = UINT32_C(1) << bit;
            ++index;
        }
        return index;
    }
    return simon32_exact_enumerate_hamming_weight_one_two(values, capacity);
}

static void simon32_bl_sweep_write_header(FILE* output, const simon32_bl_sweep_options_t* options) {
    fputs(options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE
              ? "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,input_difference_hex,input_difference_weight,output_difference_hex,output_difference_weight,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
              : "rounds,key_mode,key_hex,num_keys,seed_hex,input_difference_hex,input_difference_weight,output_difference_hex,output_difference_weight,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
          output);
}

static void simon32_bl_sweep_write_rows(FILE* output, const simon32_bl_sweep_options_t* options,
                                         const uint32_t* input_differences, const uint32_t* output_differences,
                                         const double* spectra, size_t chunk_size, size_t spectrum_length,
                                         const float* stable_mean_abs, const float* stable_m2_abs,
                                         speck32_sweep_top_entry_t* entries) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS && options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const char* metric_name = use_stable ? "mean_abs_minus_stddev" : use_rms ? "rms" : "coefficient";
    char key_hex[32] = "";
    char key_count[32] = "";
    char seed_hex[32] = "";

    if (options->key_is_set) snprintf(key_hex, sizeof(key_hex), "0x%016" PRIx64, options->key);
    else {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
    }
    for (size_t chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const double* spectrum = spectra + chunk_index * spectrum_length;
        if (use_stable) {
            speck32_sweep_collect_stable_top_entries(stable_mean_abs + chunk_index * spectrum_length,
                                                     stable_m2_abs + chunk_index * spectrum_length, spectrum_length,
                                                     1u, options->key_count, options->top_k, entries);
        } else {
            speck32_sweep_collect_top_entries(spectrum, spectrum_length, 1u, options->top_k, entries);
        }
        for (size_t rank = 0u; rank < options->top_k && entries[rank].score >= 0.0; ++rank) {
            char metric[64];
            char absolute[64];
            char mean_absolute[64] = "";
            char stddev_absolute[64] = "";
            speck32_sweep_format_abs_power_of_two(entries[rank].value, absolute, sizeof(absolute));
            if (use_rms) {
                strncpy(metric, absolute, sizeof(metric));
                metric[sizeof(metric) - 1u] = '\0';
            } else speck32_sweep_format_signed_power_of_two(entries[rank].value, metric, sizeof(metric));
            if (use_stable) {
                speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs, mean_absolute, sizeof(mean_absolute));
                speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs, stddev_absolute, sizeof(stddev_absolute));
                fprintf(output, "%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, simon32_bl_sweep_key_mode_name(options), key_hex, key_count, seed_hex,
                        speck32_sweep_discovery_mode_name(options->discovery_mode), options->key_count,
                        input_differences[chunk_index], simon32_exact_hamming_weight(input_differences[chunk_index]),
                        output_differences[chunk_index], simon32_exact_hamming_weight(output_differences[chunk_index]),
                        rank + 1u, entries[rank].mask, metric_name, metric, absolute, mean_absolute, stddev_absolute);
            } else {
                fprintf(output, "%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_bl_sweep_key_mode_name(options), key_hex, key_count, seed_hex,
                        input_differences[chunk_index], simon32_exact_hamming_weight(input_differences[chunk_index]),
                        output_differences[chunk_index], simon32_exact_hamming_weight(output_differences[chunk_index]),
                        rank + 1u, entries[rank].mask, metric_name, metric, absolute);
            }
        }
    }
}

static void simon32_bl_sweep_write_gpu_rows(FILE* output,
                                             const simon32_bl_sweep_options_t* options,
                                             const uint32_t* input_differences,
                                             const uint32_t* output_differences,
                                             const simon32_exact_top_entry_t* entries,
                                             size_t chunk_size) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const char* metric_name = use_stable ? "mean_abs_minus_stddev" : use_rms ? "rms" : "coefficient";
    char key_hex[32] = "";
    char key_count[32] = "";
    char seed_hex[32] = "";

    if (options->key_is_set) snprintf(key_hex, sizeof(key_hex), "0x%016" PRIx64, options->key);
    else {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
    }
    for (size_t chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const simon32_exact_top_entry_t* pair_entries = entries + chunk_index * options->top_k;
        for (size_t rank = 0u; rank < options->top_k && pair_entries[rank].score >= 0.0; ++rank) {
            char metric[64];
            char absolute[64];
            char mean_absolute[64] = "";
            char stddev_absolute[64] = "";
            speck32_sweep_format_abs_power_of_two(pair_entries[rank].value, absolute, sizeof(absolute));
            if (use_rms) {
                strncpy(metric, absolute, sizeof(metric));
                metric[sizeof(metric) - 1u] = '\0';
            } else speck32_sweep_format_signed_power_of_two(pair_entries[rank].value, metric, sizeof(metric));
            if (use_stable) {
                speck32_sweep_format_abs_power_of_two(pair_entries[rank].mean_abs, mean_absolute, sizeof(mean_absolute));
                speck32_sweep_format_abs_power_of_two(pair_entries[rank].stddev_abs, stddev_absolute, sizeof(stddev_absolute));
                fprintf(output, "%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, simon32_bl_sweep_key_mode_name(options), key_hex, key_count, seed_hex,
                        speck32_sweep_discovery_mode_name(options->discovery_mode), options->key_count,
                        input_differences[chunk_index], simon32_exact_hamming_weight(input_differences[chunk_index]),
                        output_differences[chunk_index], simon32_exact_hamming_weight(output_differences[chunk_index]),
                        rank + 1u, pair_entries[rank].mask, metric_name, metric, absolute,
                        mean_absolute, stddev_absolute);
            } else {
                fprintf(output, "%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_bl_sweep_key_mode_name(options), key_hex, key_count, seed_hex,
                        input_differences[chunk_index], simon32_exact_hamming_weight(input_differences[chunk_index]),
                        output_differences[chunk_index], simon32_exact_hamming_weight(output_differences[chunk_index]),
                        rank + 1u, pair_entries[rank].mask, metric_name, metric, absolute);
            }
        }
    }
}

static int simon32_bl_sweep_run_gpu(const simon32_bl_sweep_options_t* options,
                                    const uint32_t* input_differences,
                                    const uint32_t* output_differences,
                                    size_t pair_count,
                                    size_t spectrum_length,
                                    size_t key_count,
                                    const uint64_t* master_keys,
                                    FILE* output) {
    simon32_exact_gpu_context_t* context = NULL;
    simon32_exact_top_entry_t* entries = NULL;
    int result = 1;

    context = simon32_exact_gpu_context_create(spectrum_length,
                                                options->chunk_size,
                                                options->top_k,
                                                options->gpu_device);
    entries = (simon32_exact_top_entry_t*)malloc(options->chunk_size * options->top_k * sizeof(*entries));
    if (context == NULL || entries == NULL) {
        fputs("Error: unable to allocate the SIMON GPU boomerang-linear control state.\n", stderr);
        goto cleanup;
    }
    for (size_t chunk_start = 0u; chunk_start < pair_count; chunk_start += options->chunk_size) {
        const size_t current_chunk = pair_count - chunk_start < options->chunk_size
            ? pair_count - chunk_start : options->chunk_size;
        const fwht_status_t status = simon32_exact_gpu_boomerang_linear_sweep_chunk_topk(
            context, options->rounds, master_keys, key_count,
            input_differences + chunk_start, output_differences + chunk_start, current_chunk,
            options->use_codebook, (simon32_exact_discovery_mode_t)options->discovery_mode,
            options->top_k, entries);

        fprintf(stderr, "[boomerang pair %zu-%zu/%zu]\n",
                chunk_start + 1u, chunk_start + current_chunk, pair_count);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU boomerang-linear sweep failed: %s.\n", fwht_error_string(status));
            goto cleanup;
        }
        simon32_bl_sweep_write_gpu_rows(output, options, input_differences + chunk_start,
                                        output_differences + chunk_start, entries, current_chunk);
    }
    result = 0;
cleanup:
    simon32_exact_gpu_context_destroy(context);
    free(entries);
    return result;
}

int main(int argc, char** argv) {
    simon32_bl_sweep_options_t options;
    uint32_t *input_selectors = NULL, *output_selectors = NULL, *input_differences = NULL, *output_differences = NULL, *codebook = NULL;
    uint64_t* master_keys = NULL;
    double *spectra = NULL, *sum_squared = NULL;
    float *stable_mean_abs = NULL, *stable_m2_abs = NULL;
    speck32_sweep_top_entry_t* entries = NULL;
    fwht_context_t* context = NULL;
    FILE* output = NULL;
    fwht_config_t config;
    size_t input_count, output_count, pair_count, spectrum_length, spectrum_bytes, accumulator_bytes, codebook_bytes, effective_key_count;
    uint64_t total_bytes, physical_memory_bytes, pair_histogram_bytes;
    bool use_rms, use_stable, use_gpu_pipeline;
    int parse_status;
    int result = 1;

    parse_status = simon32_bl_sweep_parse_options(argc, argv, &options);
    if (parse_status > 0) return 0;
    if (parse_status < 0) { simon32_bl_sweep_print_usage(argv[0]); return 1; }
    if (!speck32_sweep_prepare_random_seed(options.key_count_is_set, options.seed_is_set, &options.seed)) return 1;
    if (options.key_count_is_set) options.seed_is_set = true;
    input_count = simon32_bl_sweep_selector_count(options.input_selector_max_weight, options.input_difference_is_set);
    output_count = simon32_bl_sweep_selector_count(options.output_selector_max_weight, options.output_difference_is_set);
    if (input_count > SIZE_MAX / output_count) { fputs("Error: selector-pair count overflowed.\n", stderr); return 1; }
    pair_count = input_count * output_count;
    spectrum_length = simon32_exact_domain_size();
    spectrum_bytes = simon32_exact_required_spectrum_bytes();
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    use_stable = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    use_rms = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS && effective_key_count > 1u;
    accumulator_bytes = (use_rms || use_stable) ? spectrum_bytes : 0u;
    codebook_bytes = options.use_codebook ? simon32_exact_required_codebook_bytes() : 0u;
    options.chunk_size = options.requested_chunk_size != 0u ? options.requested_chunk_size :
        speck32_sweep_choose_auto_chunk_size(pair_count, spectrum_bytes + accumulator_bytes, codebook_bytes, SIMON32_BL_SWEEP_AUTO_CHUNK_CAP);
    use_gpu_pipeline = options.backend == FWHT_BACKEND_GPU || (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    if (use_gpu_pipeline && options.requested_chunk_size == 0u) options.chunk_size = 1u;
    if (options.chunk_size > pair_count) options.chunk_size = pair_count;
    if (use_gpu_pipeline && options.use_codebook && options.chunk_size == 1u) {
        fputs("Note: disabling --codebook for a GPU chunk of one pair; it cannot be reused.\n", stderr);
        options.use_codebook = false;
        codebook_bytes = 0u;
    }
    pair_histogram_bytes = use_gpu_pipeline
        ? (uint64_t)options.chunk_size * (uint64_t)spectrum_length * sizeof(uint32_t)
        : 0u;
    total_bytes = (uint64_t)options.chunk_size * ((uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes) +
        pair_histogram_bytes + (uint64_t)codebook_bytes;
    physical_memory_bytes = speck32_sweep_detect_physical_memory_bytes();

    printf("Simon32 exact boomerang-linear sweep\n");
    printf("  input differences: %zu\n  output differences: %zu\n  fixed (input, output) pairs: %zu\n", input_count, output_count, pair_count);
    printf("  rounds: %u\n  transform backend: %s\n  chunk size: %zu%s\n", options.rounds, fwht_backend_name(options.backend), options.chunk_size, options.requested_chunk_size == 0u ? " (auto)" : "");
    printf("  chunk spectrum memory: %.2f GiB\n", speck32_sweep_bytes_to_gib((uint64_t)options.chunk_size * spectrum_bytes));
    if (accumulator_bytes != 0u) printf("  chunk aggregation memory: %.2f GiB\n", speck32_sweep_bytes_to_gib((uint64_t)options.chunk_size * accumulator_bytes));
    if (pair_histogram_bytes != 0u) printf("  GPU pair-histogram memory: %.2f GiB\n", speck32_sweep_bytes_to_gib(pair_histogram_bytes));
    printf("  codebook memory: %.2f GiB\n  minimum working memory: %.2f GiB\n", speck32_sweep_bytes_to_gib(codebook_bytes), speck32_sweep_bytes_to_gib(total_bytes));
    if (options.key_is_set) printf("  key: 0x%016" PRIx64 "\n", options.key);
    else printf("  master keys: %zu uniformly random keys\n  seed: 0x%016" PRIx64 "\n  aggregation: %s\n", options.key_count, options.seed, use_stable ? "stable mean(abs(coefficient)) minus sample stddev" : "RMS");
    if (physical_memory_bytes != 0u) printf("  detected physical memory: %.2f GiB\n", speck32_sweep_bytes_to_gib(physical_memory_bytes));
    if (options.dry_run) return 0;
    if (!options.force) { fputs("Refusing to run without --force because the exact boomerang-linear sweep needs huge buffers.\n", stderr); return 2; }
    if (!use_gpu_pipeline && physical_memory_bytes != 0u && total_bytes > physical_memory_bytes && !options.unsafe_memory) { fputs("Refusing to run because requested memory exceeds detected RAM; add --unsafe-memory to override.\n", stderr); return 2; }

    input_selectors = malloc(input_count * sizeof(*input_selectors));
    output_selectors = malloc(output_count * sizeof(*output_selectors));
    input_differences = malloc(pair_count * sizeof(*input_differences));
    output_differences = malloc(pair_count * sizeof(*output_differences));
    if (!use_gpu_pipeline) {
        spectra = malloc(options.chunk_size * spectrum_bytes);
        if (use_rms) sum_squared = calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (use_stable) { stable_mean_abs = calloc(options.chunk_size * spectrum_length, sizeof(*stable_mean_abs)); stable_m2_abs = calloc(options.chunk_size * spectrum_length, sizeof(*stable_m2_abs)); }
        if (options.use_codebook) codebook = malloc(codebook_bytes);
        entries = malloc(options.top_k * sizeof(*entries));
    }
    if (options.key_count_is_set) master_keys = malloc(effective_key_count * sizeof(*master_keys));
    if (input_selectors == NULL || output_selectors == NULL || input_differences == NULL || output_differences == NULL || (!use_gpu_pipeline && (spectra == NULL || entries == NULL || (use_rms && sum_squared == NULL) || (use_stable && (stable_mean_abs == NULL || stable_m2_abs == NULL)) || (options.use_codebook && codebook == NULL))) || (options.key_count_is_set && master_keys == NULL)) { fputs("Error: unable to allocate boomerang-linear sweep state.\n", stderr); goto cleanup; }
    if (simon32_bl_sweep_enumerate_selectors(options.input_selector_max_weight, options.input_difference_is_set, options.input_difference, input_selectors, input_count) != input_count || simon32_bl_sweep_enumerate_selectors(options.output_selector_max_weight, options.output_difference_is_set, options.output_difference, output_selectors, output_count) != output_count) { fputs("Error: unable to enumerate boomerang differences.\n", stderr); goto cleanup; }
    for (size_t input_index = 0u, pair_index = 0u; input_index < input_count; ++input_index) for (size_t output_index = 0u; output_index < output_count; ++output_index, ++pair_index) { input_differences[pair_index] = input_selectors[input_index]; output_differences[pair_index] = output_selectors[output_index]; }
    if (options.key_count_is_set) { uint64_t random_state = options.seed; for (size_t key_index = 0u; key_index < effective_key_count; ++key_index) master_keys[key_index] = speck32_sweep_splitmix64_next(&random_state); }
    output = fopen(options.csv_output_path, "w");
    if (output == NULL) { fprintf(stderr, "Error: unable to open ranking output (%s).\n", strerror(errno)); goto cleanup; }
    simon32_bl_sweep_write_header(output, &options);
    if (use_gpu_pipeline) {
        const uint64_t single_key = options.key;
        const uint64_t* keys = options.key_is_set ? &single_key : master_keys;
        result = simon32_bl_sweep_run_gpu(&options, input_differences, output_differences,
                                          pair_count, spectrum_length, effective_key_count, keys, output);
        if (result == 0 && fclose(output) != 0) {
            output = NULL;
            fprintf(stderr, "Error: unable to finalize ranking output (%s).\n", strerror(errno));
            result = 1;
        } else if (result == 0) {
            output = NULL;
            printf("wrote %s\n", options.csv_output_path);
        }
        goto cleanup;
    }
    config = fwht_default_config(); config.backend = options.backend;
    config.num_threads = options.num_threads; config.gpu_device = options.gpu_device;
    context = fwht_create_context(&config);
    if (context == NULL) { fputs("Error: unable to create the FWHT context.\n", stderr); goto cleanup; }
    for (size_t chunk_start = 0u; chunk_start < pair_count; chunk_start += options.chunk_size) {
        const size_t current_chunk = pair_count - chunk_start < options.chunk_size ? pair_count - chunk_start : options.chunk_size;
        fprintf(stderr, "[boomerang pair %zu-%zu/%zu]\n", chunk_start + 1u, chunk_start + current_chunk, pair_count);
        if (use_rms) memset(sum_squared, 0, current_chunk * spectrum_bytes);
        if (use_stable) { memset(stable_mean_abs, 0, current_chunk * spectrum_length * sizeof(*stable_mean_abs)); memset(stable_m2_abs, 0, current_chunk * spectrum_length * sizeof(*stable_m2_abs)); }
        for (size_t key_index = 0u; key_index < effective_key_count; ++key_index) {
            simon32_exact_key_t schedule;
            fwht_status_t status;
            const uint64_t master_key = options.key_is_set ? options.key : master_keys[key_index];
            if (!simon32_exact_init_key_le64(&schedule, master_key, options.rounds)) { fputs("Error: unable to initialize the Simon32 key schedule.\n", stderr); goto cleanup; }
            if (options.use_codebook && (status = simon32_exact_build_forward_codebook(&schedule, codebook, spectrum_length)) != FWHT_SUCCESS) { fprintf(stderr, "Error: forward codebook construction failed: %s.\n", fwht_error_string(status)); goto cleanup; }
            for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                status = simon32_exact_fill_boomerang_linear_error_histogram(&schedule, input_differences[chunk_start + chunk_index], output_differences[chunk_start + chunk_index], codebook, spectra + chunk_index * spectrum_length, spectrum_length);
                if (status != FWHT_SUCCESS) { fprintf(stderr, "Error: boomerang-linear histogram construction failed: %s.\n", fwht_error_string(status)); goto cleanup; }
            }
            status = use_stable ? speck32_sweep_transform_chunk_f64_raw(context, spectra, spectrum_length, current_chunk) : speck32_sweep_transform_chunk_f64(context, spectra, spectrum_length, current_chunk);
            if (status != FWHT_SUCCESS) { fprintf(stderr, "Error: boomerang-linear FWHT failed: %s.\n", fwht_error_string(status)); goto cleanup; }
            for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                double* spectrum = spectra + chunk_index * spectrum_length;
                if (use_rms) simon32_exact_accumulate_squared_values(sum_squared + chunk_index * spectrum_length, spectrum, spectrum_length);
                else if (use_stable) speck32_sweep_accumulate_stable_abs(stable_mean_abs + chunk_index * spectrum_length, stable_m2_abs + chunk_index * spectrum_length, spectrum, spectrum_length, key_index + 1u);
            }
        }
        if (use_rms) for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) simon32_exact_finish_rms(spectra + chunk_index * spectrum_length, sum_squared + chunk_index * spectrum_length, spectrum_length, effective_key_count);
        simon32_bl_sweep_write_rows(output, &options, input_differences + chunk_start, output_differences + chunk_start, spectra, current_chunk, spectrum_length, stable_mean_abs, stable_m2_abs, entries);
    }
    if (fclose(output) != 0) { output = NULL; fprintf(stderr, "Error: unable to finalize ranking output (%s).\n", strerror(errno)); goto cleanup; }
    output = NULL; printf("wrote %s\n", options.csv_output_path); result = 0;
cleanup:
    if (output != NULL) fclose(output);
    fwht_destroy_context(context);
    free(master_keys); free(entries); free(codebook); free(stable_m2_abs); free(stable_mean_abs); free(sum_squared); free(spectra); free(output_differences); free(input_differences); free(output_selectors); free(input_selectors);
    return result;
}