#include "speck32_sweep_common.h"

#include "../ciphers/speck/speck32_exact.h"

typedef struct {
    unsigned int rounds;
    uint64_t seed;
    uint64_t key;
    uint32_t input_difference;
    uint32_t output_difference;
    const char* csv_output_path;
    size_t key_count;
    size_t top_k;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    speck32_sweep_discovery_mode_t discovery_mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} speck32_bl_sweep_options_t;

static void speck32_bl_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key <hex64> | --num-keys <n> [--seed <u64>]) \\\n+--input-difference <hex32> --output-difference <hex32> --csv-output <path> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>                Number of Speck32 rounds (1-22).\n"
            "  --key <hex64>               One 64-bit master key.\n"
            "  --num-keys <n>              Random master keys for RMS/stable ranking.\n"
            "  --seed <u64>                Random key seed.\n"
            "  --input-difference <hex32> Fixed nonzero boomerang input difference alpha.\n"
            "  --output-difference <hex32> Fixed nonzero ciphertext shift beta.\n"
            "  --csv-output <path>         Write ranked nonzero return-error masks gamma.\n"
            "  --top <n>                   Results to write (default: 5).\n"
            "  --backend <name>            auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>               OpenMP threads for CPU/OpenMP (default: 0).\n"
            "  --gpu-device <n>            CUDA device index for --backend gpu (default: 0).\n"
            "  --discovery-mode <m>        rms or stable (default: rms).\n"
            "  --codebook                  Precompute one forward codebook per key.\n"
            "  --dry-run                   Print the plan without allocating full-domain buffers.\n"
            "  --force                     Execute after the memory warning.\n"
            "  --unsafe-memory             Allow a CPU job beyond detected RAM.\n"
            "  --help                      Show this message.\n"
            "\n"
            "The return-error histogram is FWHTed to rank BLCT masks gamma; gamma=0 is excluded.\n",
            program);
}

static int speck32_bl_sweep_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!speck32_sweep_parse_u64_hex(text, &value) || value > UINT32_MAX) {
        return 0;
    }
    *out_value = (uint32_t)value;
    return 1;
}

static int speck32_bl_sweep_parse_options(int argc,
                                           char** argv,
                                           speck32_bl_sweep_options_t* options) {
    int argument_index;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    for (argument_index = 1; argument_index < argc; ++argument_index) {
        const char* argument = argv[argument_index];

        if (strcmp(argument, "--help") == 0) {
            speck32_bl_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(argument, "--rounds") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_rounds(argv[argument_index], &options->rounds)) goto invalid_rounds;
        } else if (strcmp(argument, "--key") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_u64_hex(argv[argument_index], &options->key)) goto invalid_key;
            options->key_is_set = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_unsigned_size(argv[argument_index], &options->key_count) || options->key_count == 0u) goto invalid_key_count;
            options->key_count_is_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_u64_hex(argv[argument_index], &options->seed)) goto invalid_seed;
            options->seed_is_set = true;
        } else if (strcmp(argument, "--input-difference") == 0) {
            if (++argument_index >= argc || !speck32_bl_sweep_parse_u32(argv[argument_index], &options->input_difference)) goto invalid_difference;
        } else if (strcmp(argument, "--output-difference") == 0) {
            if (++argument_index >= argc || !speck32_bl_sweep_parse_u32(argv[argument_index], &options->output_difference)) goto invalid_difference;
        } else if (strcmp(argument, "--csv-output") == 0) {
            if (++argument_index >= argc) goto invalid_path;
            options->csv_output_path = argv[argument_index];
        } else if (strcmp(argument, "--top") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_unsigned_size(argv[argument_index], &options->top_k) || options->top_k == 0u || options->top_k > 128u) goto invalid_top;
        } else if (strcmp(argument, "--backend") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_backend(argv[argument_index], &options->backend)) goto invalid_backend;
        } else if (strcmp(argument, "--threads") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_nonnegative_int(argv[argument_index], &options->num_threads)) goto invalid_threads;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_nonnegative_int(argv[argument_index], &options->gpu_device)) goto invalid_gpu_device;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (++argument_index >= argc || !speck32_sweep_parse_discovery_mode(argv[argument_index], &options->discovery_mode)) goto invalid_discovery;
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

invalid_rounds: fputs("Error: --rounds expects an integer in [1, 22].\n", stderr); return -1;
invalid_key: fputs("Error: --key expects a 64-bit hexadecimal value.\n", stderr); return -1;
invalid_key_count: fputs("Error: --num-keys expects a positive integer.\n", stderr); return -1;
invalid_seed: fputs("Error: --seed expects a 64-bit hexadecimal or decimal value.\n", stderr); return -1;
invalid_difference: fputs("Error: differences expect 32-bit hexadecimal values.\n", stderr); return -1;
invalid_path: fputs("Error: --csv-output expects a path.\n", stderr); return -1;
invalid_top: fputs("Error: --top expects an integer in [1, 128].\n", stderr); return -1;
invalid_backend: fputs("Error: --backend expects auto, cpu, openmp, or gpu.\n", stderr); return -1;
invalid_threads: fputs("Error: --threads expects a non-negative integer.\n", stderr); return -1;
invalid_gpu_device: fputs("Error: --gpu-device expects a non-negative integer.\n", stderr); return -1;
invalid_discovery: fputs("Error: --discovery-mode expects rms or stable.\n", stderr); return -1;
    }

    if (options->key_is_set == options->key_count_is_set) {
        fputs("Error: choose exactly one of --key or --num-keys.\n", stderr);
        return -1;
    }
    if (options->seed_is_set && !options->key_count_is_set) {
        fputs("Error: --seed is only valid with --num-keys.\n", stderr);
        return -1;
    }
    if (!speck32_exact_rounds_supported(options->rounds) || options->input_difference == 0u ||
        options->output_difference == 0u || options->csv_output_path == NULL) {
        fputs("Error: rounds, both nonzero differences, and --csv-output are required.\n", stderr);
        return -1;
    }
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE &&
        (!options->key_count_is_set || options->key_count < 2u)) {
        fputs("Error: stable discovery requires --num-keys of at least 2.\n", stderr);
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
    return 0;
}

static void speck32_bl_sweep_write_header(FILE* output,
                                          const speck32_bl_sweep_options_t* options) {
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE) {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,input_difference_hex,output_difference_hex,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n", output);
    } else {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,input_difference_hex,output_difference_hex,rank,return_error_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n", output);
    }
}

static void speck32_bl_sweep_write_rows(FILE* output,
                                        const speck32_bl_sweep_options_t* options,
                                        const speck32_sweep_top_entry_t* entries) {
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const bool use_rms = !use_stable && options->key_count_is_set && options->key_count > 1u;
    const char* metric_name = use_stable ? "mean_abs_minus_stddev" : use_rms ? "rms" : "coefficient";
    const char* key_mode = options->key_count_is_set ? "random_keys" : "single_key";
    char key_hex[32] = "";
    char key_count[32] = "";
    char seed[32] = "";
    size_t rank;

    if (options->key_count_is_set) {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed, sizeof(seed), "0x%016" PRIx64, options->seed);
    } else {
        snprintf(key_hex, sizeof(key_hex), "0x%016" PRIx64, options->key);
    }
    for (rank = 0u; rank < options->top_k && entries[rank].score >= 0.0; ++rank) {
        char metric[64];
        char absolute[64];
        speck32_sweep_format_abs_power_of_two(entries[rank].value, absolute, sizeof(absolute));
        if (use_rms) {
            strncpy(metric, absolute, sizeof(metric));
            metric[sizeof(metric) - 1u] = '\0';
        } else {
            speck32_sweep_format_signed_power_of_two(entries[rank].value, metric, sizeof(metric));
        }
        if (use_stable) {
            char mean_absolute[64];
            char stddev_absolute[64];
            speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs, mean_absolute, sizeof(mean_absolute));
            speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs, stddev_absolute, sizeof(stddev_absolute));
                fprintf(output, "%u,%s,%s,%s,%s,stable,0x%08" PRIx32 ",0x%08" PRIx32 ",%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                    options->rounds, key_mode, key_hex, key_count, seed, options->input_difference,
                    options->output_difference, rank + 1u, entries[rank].mask, metric_name, metric,
                    absolute, mean_absolute, stddev_absolute);
        } else {
                fprintf(output, "%u,%s,%s,%s,%s,0x%08" PRIx32 ",0x%08" PRIx32 ",%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                    options->rounds, key_mode, key_hex, key_count, seed, options->input_difference,
                    options->output_difference, rank + 1u, entries[rank].mask, metric_name, metric, absolute);
        }
    }
}

static int speck32_bl_sweep_run_gpu(const speck32_bl_sweep_options_t* options,
                                    const uint64_t* master_keys,
                                    size_t key_count,
                                    FILE* output) {
    const size_t spectrum_length = speck32_exact_domain_size();
    speck32_exact_gpu_context_t* context;
    speck32_exact_top_entry_t* entries;
    speck32_sweep_top_entry_t collected_entries[128];
    fwht_status_t status;

    context = speck32_exact_gpu_context_create(spectrum_length,
                                                1u,
                                                options->top_k,
                                                options->gpu_device);
    entries = (speck32_exact_top_entry_t*)malloc(options->top_k * sizeof(*entries));
    if (context == NULL || entries == NULL) {
        fputs("Error: unable to allocate GPU boomerang-linear control state.\n", stderr);
        speck32_exact_gpu_context_destroy(context);
        free(entries);
        return 1;
    }
    status = speck32_exact_gpu_boomerang_linear_sweep_chunk_topk(
        context, options->rounds, master_keys, key_count, &options->input_difference,
        &options->output_difference, 1u, options->use_codebook,
        (speck32_exact_discovery_mode_t)options->discovery_mode, options->top_k, entries);
    if (status == FWHT_SUCCESS) {
        size_t entry_index;
        for (entry_index = 0u; entry_index < options->top_k; ++entry_index) {
            collected_entries[entry_index].mask = entries[entry_index].mask;
            collected_entries[entry_index].value = entries[entry_index].value;
            collected_entries[entry_index].score = entries[entry_index].score;
            collected_entries[entry_index].mean_abs = entries[entry_index].mean_abs;
            collected_entries[entry_index].stddev_abs = entries[entry_index].stddev_abs;
        }
        speck32_bl_sweep_write_rows(output, options, collected_entries);
    } else {
        fprintf(stderr, "Error: GPU boomerang-linear sweep failed: %s.\n", fwht_error_string(status));
    }
    speck32_exact_gpu_context_destroy(context);
    free(entries);
    return status == FWHT_SUCCESS ? 0 : 1;
}

int main(int argc, char** argv) {
    speck32_bl_sweep_options_t options;
    const size_t spectrum_length = speck32_exact_domain_size();
    const size_t spectrum_bytes = speck32_exact_required_spectrum_bytes();
    const int parse_status = speck32_bl_sweep_parse_options(argc, argv, &options);
    const bool use_gpu = options.backend == FWHT_BACKEND_GPU ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    const size_t key_count = options.key_count_is_set ? options.key_count : 1u;
    const bool use_rms = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS && key_count > 1u;
    const bool use_stable = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const uint64_t aggregate_bytes = use_rms ? (uint64_t)spectrum_bytes :
        use_stable ? 2u * (uint64_t)spectrum_length * sizeof(float) : 0u;
    const uint64_t codebook_bytes = options.use_codebook ? speck32_exact_required_codebook_bytes() : 0u;
    const uint64_t pair_histogram_bytes = use_gpu ? (uint64_t)spectrum_length * sizeof(uint32_t) : 0u;
    const uint64_t total_bytes = (uint64_t)spectrum_bytes + aggregate_bytes + codebook_bytes + pair_histogram_bytes;
    uint64_t* master_keys = NULL;
    double* spectrum = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    uint32_t* codebook = NULL;
    speck32_sweep_top_entry_t* entries = NULL;
    fwht_context_t* context = NULL;
    FILE* output = NULL;
    int result = 1;
    size_t key_index;

    if (parse_status > 0) return 0;
    if (parse_status < 0) {
        speck32_bl_sweep_print_usage(argv[0]);
        return 1;
    }
    if (!speck32_sweep_prepare_random_seed(options.key_count_is_set, options.seed_is_set, &options.seed)) return 1;
    printf("Speck32 exact boomerang-linear discovery\n");
    printf("  rounds: %u\n  alpha: 0x%08" PRIx32 "\n  beta: 0x%08" PRIx32 "\n", options.rounds, options.input_difference, options.output_difference);
    printf("  backend: %s\n  key sample: %zu\n", fwht_backend_name(options.backend), key_count);
    if (options.key_count_is_set) printf("  seed: 0x%016" PRIx64 "\n", options.seed);
    printf("  spectrum memory: %.2f GiB\n  aggregation memory: %.2f GiB\n  codebook memory: %.2f GiB\n  minimum working memory: %.2f GiB\n",
           speck32_sweep_bytes_to_gib(spectrum_bytes), speck32_sweep_bytes_to_gib(aggregate_bytes),
           speck32_sweep_bytes_to_gib(codebook_bytes), speck32_sweep_bytes_to_gib(total_bytes));
    if (options.dry_run) return 0;
    if (!options.force) {
        fputs("Refusing to run without --force because this exact full-domain analysis needs huge buffers.\n", stderr);
        return 2;
    }
    if (!use_gpu && !options.unsafe_memory && speck32_sweep_detect_physical_memory_bytes() < total_bytes) {
        fputs("Refusing to run because requested memory exceeds detected RAM; add --unsafe-memory to override.\n", stderr);
        return 2;
    }
    if (options.key_count_is_set) {
        uint64_t random_state = options.seed;
        master_keys = (uint64_t*)malloc(key_count * sizeof(*master_keys));
        if (master_keys == NULL) goto cleanup;
        for (key_index = 0u; key_index < key_count; ++key_index) master_keys[key_index] = speck32_sweep_splitmix64_next(&random_state);
    }
    output = fopen(options.csv_output_path, "w");
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open ranking output (%s).\n", strerror(errno));
        goto cleanup;
    }
    speck32_bl_sweep_write_header(output, &options);
    if (use_gpu) {
        const uint64_t single_key = options.key;
        result = speck32_bl_sweep_run_gpu(&options, options.key_is_set ? &single_key : master_keys, key_count, output);
        goto cleanup;
    }
    spectrum = (double*)malloc(spectrum_bytes);
    entries = (speck32_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
    if (use_rms) sum_squared = (double*)calloc(spectrum_length, sizeof(*sum_squared));
    if (use_stable) {
        stable_mean_abs = (float*)calloc(spectrum_length, sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(spectrum_length, sizeof(*stable_m2_abs));
    }
    if (options.use_codebook) codebook = (uint32_t*)malloc(codebook_bytes);
    if (spectrum == NULL || entries == NULL || (use_rms && sum_squared == NULL) ||
        (use_stable && (stable_mean_abs == NULL || stable_m2_abs == NULL)) ||
        (options.use_codebook && codebook == NULL)) goto cleanup;
    {
        fwht_config_t config = fwht_default_config();
        config.backend = options.backend;
        config.num_threads = options.num_threads;
        config.gpu_device = options.gpu_device;
        context = fwht_create_context(&config);
    }
    if (context == NULL) goto cleanup;
    for (key_index = 0u; key_index < key_count; ++key_index) {
        const uint64_t master_key = options.key_is_set ? options.key : master_keys[key_index];
        speck32_exact_key_t schedule;
        fwht_status_t status;

        if (!speck32_exact_init_key_le64(&schedule, master_key, options.rounds)) goto cleanup;
        if (options.use_codebook && speck32_exact_build_forward_codebook(&schedule, codebook, spectrum_length) != FWHT_SUCCESS) goto cleanup;
        status = speck32_exact_fill_boomerang_linear_error_histogram(&schedule, options.input_difference,
                                                                      options.output_difference, codebook,
                                                                      spectrum, spectrum_length);
        if (status != FWHT_SUCCESS) goto cleanup;
        status = use_stable ? speck32_sweep_transform_chunk_f64_raw(context, spectrum, spectrum_length, 1u)
                            : speck32_sweep_transform_chunk_f64(context, spectrum, spectrum_length, 1u);
        if (status != FWHT_SUCCESS) goto cleanup;
        if (use_rms) speck32_exact_accumulate_squared_values(sum_squared, spectrum, spectrum_length);
        if (use_stable) speck32_sweep_accumulate_stable_abs(stable_mean_abs, stable_m2_abs, spectrum, spectrum_length, key_index + 1u);
    }
    if (use_rms) speck32_exact_finish_rms(spectrum, sum_squared, spectrum_length, key_count);
    if (use_stable) speck32_sweep_collect_stable_top_entries(stable_mean_abs, stable_m2_abs, spectrum_length, 1u, key_count, options.top_k, entries);
    else speck32_sweep_collect_top_entries(spectrum, spectrum_length, 1u, options.top_k, entries);
    if (!use_stable) {
        for (key_index = 0u; key_index < options.top_k; ++key_index) {
            entries[key_index].value = spectrum[entries[key_index].mask];
        }
    }
    speck32_bl_sweep_write_rows(output, &options, entries);
    result = 0;
cleanup:
    if (output != NULL && fclose(output) != 0) result = 1;
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(sum_squared);
    free(spectrum);
    free(entries);
    free(master_keys);
    fwht_destroy_context(context);
    return result;
}