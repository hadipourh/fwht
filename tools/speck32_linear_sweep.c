#include "speck32_sweep_common.h"

#include "../ciphers/speck/speck32_exact.h"

#define SPECK32_LINEAR_SWEEP_AUTO_CHUNK_CAP 4u

typedef enum {
    SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK = 0,
    SPECK32_LINEAR_SWEEP_FIXED_OUTPUT_MASK = 1
} speck32_linear_sweep_mode_t;

typedef struct {
    unsigned int rounds;
    uint64_t key;
    uint64_t seed;
    const char* csv_output_path;
    const char* zc_csv_output_path;
    const char* v2_csv_output_path;
    size_t top_k;
    size_t v2_top_k;
    size_t key_count;
    unsigned int selector_max_weight;
    const char* selectors_file_path;
    size_t requested_chunk_size;
    size_t chunk_size;
    size_t tail_key_count;
    double tail_fraction;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    speck32_sweep_discovery_mode_t discovery_mode;
    speck32_linear_sweep_mode_t mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool mode_is_set;
    bool v2_top_is_set;
    bool selector_weight_is_set;
    bool tail_fraction_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} speck32_linear_sweep_options_t;

static const char* speck32_linear_sweep_mode_name(speck32_linear_sweep_mode_t mode) {
    return (mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK)
        ? "fixed input masks -> all output masks"
        : "fixed output masks -> all input masks";
}

static const char* speck32_linear_sweep_fixed_side_name(speck32_linear_sweep_mode_t mode) {
    return (mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? "input" : "output";
}

static const char* speck32_linear_sweep_key_mode_name(const speck32_linear_sweep_options_t* options) {
    return options->key_count_is_set ? "random_keys" : "single_key";
}

static void speck32_linear_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key <hex64> | --num-keys <n> [--seed <u64>]) \
--fixed-side <input|output> --csv-output <path> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>          Number of Speck32 rounds (1-22).\n"
            "  --key <hex64>         One 64-bit master key in hexadecimal.\n"
            "  --num-keys <n>        Use n uniformly random 64-bit master keys and report RMS over keys.\n"
            "  --seed <u64>          Seed for the random master-key generator in multi-key mode.\n"
            "  --fixed-side <side>   Sweep fixed masks on the input or output side.\n"
            "  --selector-weight <w> Sweep masks of weight 1 or 1-2 (default: 1-2).\n"
            "  --selectors-file <path> Explicit mask list (one hex/decimal uint32 per line,\n"
            "                        '#' comments allowed); replaces --selector-weight enumeration.\n"
            "  --csv-output <path>   Output CSV file path.\n"
            "  --zc-csv-output <path>  Write all-key exact-zero correlations to this CSV.\n"
            "  --v2-top <n>          Top 2-adic Walsh candidates to store (default: 256).\n"
            "  --v2-csv-output <path>  Write top 2-adic Walsh candidates to this CSV.\n"
            "  --top <n>             Top results to store per fixed mask (default: 5).\n"
            "  --chunk-size <n>      Fixed masks to keep in memory at once. Default: auto.\n"
            "  --backend <name>      WHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>         OpenMP thread count for CPU/OpenMP backends (default: 0 = auto).\n"
            "  --gpu-device <n>      CUDA device index for --backend gpu (default: 0).\n"
            "  --discovery-mode <m>  Key aggregation: rms, stable, or lower-tail (default: rms).\n"
            "  --tail-fraction <q>   Lower-tail fraction in (0, 1] (default: 0.20).\n"
            "  --codebook            Precompute one codebook per key and reuse it across the chunk.\n"
            "  --dry-run             Print the planned analysis and memory estimate, then exit.\n"
            "  --force               Execute after the memory warning.\n"
            "  --unsafe-memory       Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help                Show this message.\n"
            "\n"
            "Notes:\n"
            "  This backend sweeps all Hamming-weight 1 and 2 masks by default; --selector-weight 1 selects only the 32 one-bit masks.\n"
            "  It keeps a small chunk of full 2^32 spectra resident so that one key schedule and one\n"
            "  optional codebook can be reused across multiple fixed masks before moving on.\n"
            "  Stable ranks mean(abs(correlation)) minus sample stddev.\n"
            "  Lower-tail ranks the mean of the lowest ceil(q * num-keys) absolute correlations.\n"
            "  Requesting either auxiliary CSV writes both: an omitted path is derived as\n"
            "  <csv-output>_zc.csv or <csv-output>_v2_top.csv.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 5 --key 0x1918111009080100 --fixed-side output \
--csv-output linear.csv --dry-run\n"
            "  %s --rounds 5 --num-keys 256 --seed 0x1234 --fixed-side input \
--csv-output linear.csv --chunk-size 2 --dry-run\n",
            program,
            program,
            program);
}

static void speck32_linear_sweep_print_plan(const speck32_linear_sweep_options_t* options,
                                            size_t selector_count,
                                            size_t spectrum_bytes,
                                            size_t accumulator_bytes,
                                            size_t codebook_bytes,
                                            size_t auxiliary_bytes) {
    const uint64_t physical_memory_bytes = speck32_sweep_detect_physical_memory_bytes();
    const uint64_t total_bytes = (uint64_t)options->chunk_size *
        ((uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes) +
        (uint64_t)codebook_bytes + (uint64_t)auxiliary_bytes;

    printf("Speck32 exact linear sweep\n");
    printf("  mode: %s\n", speck32_linear_sweep_mode_name(options->mode));
    printf("  rounds: %u\n", options->rounds);
    printf("  transform backend: %s\n", fwht_backend_name(options->backend));
    if (options->num_threads > 0) {
        printf("  OpenMP threads: %d\n", options->num_threads);
    }
    if (fwht_has_gpu()) {
        printf("  GPU device: %d\n", options->gpu_device);
    }
    printf("  total fixed masks: %zu\n", selector_count);
    if (options->key_is_set) {
        printf("  key: 0x%016" PRIx64 "\n", options->key);
    } else {
        printf("  master keys: %zu uniformly random keys\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE) {
            printf("  aggregation: stable mean(abs(correlation)) minus sample stddev\n");
        } else if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
            printf("  aggregation: lower-tail mean of the weakest %zu correlations (fraction %.6g)\n",
                   options->tail_key_count, options->tail_fraction);
        } else if (options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
            printf("  note: the same random key sample is reused for every fixed mask\n");
        }
    }
    if (options->requested_chunk_size == 0u) {
        printf("  chunk size: %zu (auto)\n", options->chunk_size);
    } else {
        printf("  chunk size: %zu\n", options->chunk_size);
    }
    if (options->requested_chunk_size == 0u &&
        (options->backend == FWHT_BACKEND_GPU ||
         (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu()))) {
        printf("  note: auto chunking uses one spectrum for GPU-capable backends; increase --chunk-size manually only if device memory allows it.\n");
    }
    printf("  chunk spectrum memory: %.2f GiB\n",
           speck32_sweep_bytes_to_gib((uint64_t)options->chunk_size * (uint64_t)spectrum_bytes));
    if (accumulator_bytes != 0u) {
        printf("  chunk sum-squared memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib((uint64_t)options->chunk_size * (uint64_t)accumulator_bytes));
    }
    if (options->use_codebook) {
        printf("  codebook memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib((uint64_t)codebook_bytes));
    } else {
        printf("  codebook memory: 0.00 GiB (streaming mode)\n");
    }
    if (auxiliary_bytes != 0u) {
        printf("  auxiliary tracking memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib(auxiliary_bytes));
        printf("  zero-correlation CSV: %s\n", options->zc_csv_output_path);
        printf("  2-adic CSV: %s (top %zu)\n", options->v2_csv_output_path, options->v2_top_k);
    }
    printf("  minimum working memory: %.2f GiB\n", speck32_sweep_bytes_to_gib(total_bytes));
    if (physical_memory_bytes != 0u) {
        printf("  detected physical memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib(physical_memory_bytes));
        if (total_bytes > physical_memory_bytes) {
            printf("  feasibility: exceeds detected physical memory\n");
        }
    }
    printf("  top results per mask: %zu\n", options->top_k);
    printf("  csv output: %s\n", options->csv_output_path);
}

static fwht_status_t speck32_linear_sweep_fill_spectrum(const speck32_exact_key_t* schedule,
                                                        const speck32_linear_sweep_options_t* options,
                                                        uint32_t fixed_mask,
                                                        const uint32_t* codebook,
                                                        double* spectrum,
                                                        size_t spectrum_length) {
    if (options->mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) {
        return speck32_exact_fill_linear_output_truth_table(schedule,
                                                            fixed_mask,
                                                            codebook,
                                                            spectrum,
                                                            spectrum_length);
    }

    return speck32_exact_fill_linear_input_truth_table(schedule,
                                                       fixed_mask,
                                                       codebook,
                                                       spectrum,
                                                       spectrum_length);
}

static void speck32_linear_sweep_write_csv_header(FILE* output,
                                                   const speck32_linear_sweep_options_t* options) {
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS) {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    } else if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,tail_fraction,tail_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    } else {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n",
              output);
    }
}

static void speck32_linear_sweep_write_rows(FILE* output,
                                            const speck32_linear_sweep_options_t* options,
                                            const uint32_t* fixed_masks,
                                            const double* spectra,
                                            size_t chunk_size,
                                            size_t spectrum_length,
                                            const float* stable_mean_abs,
                                            const float* stable_m2_abs,
                                            speck32_sweep_top_entry_t* entries) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const bool use_lower_tail = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
    const char* metric_name = use_lower_tail ? "lower_tail_mean_abs" :
        use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "correlation";
    const char* fixed_side = speck32_linear_sweep_fixed_side_name(options->mode);
    char key_hex_buffer[32];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        snprintf(key_hex_buffer, sizeof(key_hex_buffer), "0x%016" PRIx64, options->key);
        key_hex = key_hex_buffer;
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

        if (use_stable) {
            speck32_sweep_collect_stable_top_entries(stable_mean_abs + chunk_index * spectrum_length,
                                                     stable_m2_abs + chunk_index * spectrum_length,
                                                     spectrum_length,
                                                     0u,
                                                     options->key_count,
                                                     options->top_k,
                                                     entries);
        } else if (use_lower_tail) {
            speck32_sweep_collect_lower_tail_top_entries(
                stable_mean_abs + chunk_index * options->tail_key_count * spectrum_length,
                options->tail_key_count, spectrum_length, 0u, options->top_k, entries);
        } else {
            speck32_sweep_collect_top_entries(spectrum, spectrum_length, 0u, options->top_k, entries);
        }

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];
            char mean_abs_buffer[64] = "";
            char stddev_abs_buffer[64] = "";

            if (entries[rank].score < 0.0) {
                break;
            }

            speck32_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms || use_lower_tail) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                speck32_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer,
                                                         sizeof(metric_buffer));
            }
            if (use_lower_tail) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%.17g,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, speck32_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count, options->tail_fraction, options->tail_key_count,
                        fixed_side, fixed_mask, speck32_exact_hamming_weight(fixed_mask),
                        rank + 1u, entries[rank].mask, metric_name, metric_buffer, abs_buffer);
            } else if (use_stable) {
                speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                       mean_abs_buffer,
                                                       sizeof(mean_abs_buffer));
                speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                       stddev_abs_buffer,
                                                       sizeof(stddev_abs_buffer));
            }

            if (use_lower_tail) {
                continue;
            } else if (use_stable) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, speck32_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count, fixed_side, fixed_mask,
                        speck32_exact_hamming_weight(fixed_mask), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer, mean_abs_buffer, stddev_abs_buffer);
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, fixed_side, fixed_mask,
                        speck32_exact_hamming_weight(fixed_mask), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer);
            }
        }
    }
}

static void speck32_linear_sweep_write_rows_from_top(FILE* output,
                                                     const speck32_linear_sweep_options_t* options,
                                                     const uint32_t* fixed_masks,
                                                     const speck32_exact_top_entry_t* top_entries,
                                                     size_t chunk_size) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const bool use_lower_tail = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
    const char* metric_name = use_lower_tail ? "lower_tail_mean_abs" :
        use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "correlation";
    const char* fixed_side = speck32_linear_sweep_fixed_side_name(options->mode);
    char key_hex_buffer[32];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        snprintf(key_hex_buffer, sizeof(key_hex_buffer), "0x%016" PRIx64, options->key);
        key_hex = key_hex_buffer;
    }
    if (options->key_count_is_set) {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }

    for (chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const uint32_t fixed_mask = fixed_masks[chunk_index];
        const speck32_exact_top_entry_t* entries = top_entries + chunk_index * options->top_k;
        size_t rank;

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];
            char mean_abs_buffer[64] = "";
            char stddev_abs_buffer[64] = "";

            if (entries[rank].score < 0.0) {
                break;
            }

            speck32_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms || use_lower_tail) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                speck32_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer,
                                                         sizeof(metric_buffer));
            }
            if (use_lower_tail) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%.17g,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, speck32_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count, options->tail_fraction, options->tail_key_count,
                        fixed_side, fixed_mask, speck32_exact_hamming_weight(fixed_mask),
                        rank + 1u, entries[rank].mask, metric_name, metric_buffer, abs_buffer);
                continue;
            } else if (use_stable) {
                speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                       mean_abs_buffer,
                                                       sizeof(mean_abs_buffer));
                speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                       stddev_abs_buffer,
                                                       sizeof(stddev_abs_buffer));
            }

            if (use_stable) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, speck32_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count, fixed_side, fixed_mask,
                        speck32_exact_hamming_weight(fixed_mask), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer, mean_abs_buffer, stddev_abs_buffer);
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, speck32_linear_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, fixed_side, fixed_mask,
                        speck32_exact_hamming_weight(fixed_mask), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer);
            }
        }
    }
}

static void speck32_linear_sweep_write_aux_header(FILE* output,
                                                   const speck32_linear_sweep_options_t* options,
                                                   bool v2) {
    const bool discovery_mode = options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS;

    fputs(discovery_mode
              ? "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              : "rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
        fputs("tail_fraction,tail_key_count,", output);
    }
    fputs(v2
              ? "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
              : "fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n",
          output);
}

static void speck32_linear_sweep_write_aux_prefix(FILE* output,
                                                   const speck32_linear_sweep_options_t* options) {
    char key_hex_buffer[32];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";

    if (options->key_is_set) {
        snprintf(key_hex_buffer, sizeof(key_hex_buffer), "0x%016" PRIx64, options->key);
        key_hex = key_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    fprintf(output, "%u,%s,%s,%s,%s,", options->rounds,
            speck32_linear_sweep_key_mode_name(options), key_hex, num_keys_text, seed_hex);
    if (options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS) {
        fprintf(output, "%s,%zu,", speck32_sweep_discovery_mode_name(options->discovery_mode),
                options->key_count);
        if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
            fprintf(output, "%.17g,%zu,", options->tail_fraction, options->tail_key_count);
        }
    }
}

static void speck32_linear_sweep_write_zc_entry(FILE* output,
                                                 const speck32_linear_sweep_options_t* options,
                                                 uint32_t fixed_mask,
                                                 uint32_t free_mask) {
    speck32_linear_sweep_write_aux_prefix(output, options);
    fprintf(output, "%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
            speck32_linear_sweep_fixed_side_name(options->mode), fixed_mask,
            speck32_exact_hamming_weight(fixed_mask), free_mask);
}

static void speck32_linear_sweep_write_v2_entry(FILE* output,
                                                 const speck32_linear_sweep_options_t* options,
                                                 const discovery_v2_entry_t* entry,
                                                 size_t rank) {
    speck32_linear_sweep_write_aux_prefix(output, options);
    fprintf(output,
            "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
            speck32_linear_sweep_fixed_side_name(options->mode), entry->fixed_mask,
            speck32_exact_hamming_weight(entry->fixed_mask), rank, entry->free_mask,
            entry->min_walsh_v2, entry->keys_above_min_v2);
}

static void speck32_linear_sweep_collect_auxiliary(
    FILE* zc_output,
    const speck32_linear_sweep_options_t* options,
    uint32_t fixed_mask,
    size_t key_count,
    const uint64_t* zero_survivors,
    const uint8_t* min_walsh_v2,
    const uint8_t* key_count_at_min_v2,
    size_t spectrum_length,
    discovery_v2_entry_t* v2_entries,
    size_t* v2_entry_count) {
    size_t free_mask;

    for (free_mask = 1u; free_mask < spectrum_length; ++free_mask) {
        if (min_walsh_v2[free_mask] != DISCOVERY_V2_UNSEEN) {
            const discovery_v2_entry_t candidate = {
                fixed_mask,
                (uint32_t)free_mask,
                min_walsh_v2[free_mask],
                (uint8_t)(key_count - key_count_at_min_v2[free_mask])
            };

            discovery_v2_insert_top(v2_entries, v2_entry_count, options->v2_top_k, candidate);
        }
        if ((zero_survivors[free_mask >> 6u] & (UINT64_C(1) << (free_mask & 63u))) != 0u) {
            speck32_linear_sweep_write_zc_entry(zc_output, options, fixed_mask, (uint32_t)free_mask);
        }
    }
}

static void speck32_linear_sweep_collect_gpu_zc(FILE* output,
                                                const speck32_linear_sweep_options_t* options,
                                                uint32_t fixed_mask,
                                                const uint64_t* zero_survivors,
                                                size_t spectrum_length) {
    size_t free_mask;

    for (free_mask = 1u; free_mask < spectrum_length; ++free_mask) {
        if ((zero_survivors[free_mask >> 6u] & (UINT64_C(1) << (free_mask & 63u))) != 0u) {
            speck32_linear_sweep_write_zc_entry(output, options, fixed_mask, (uint32_t)free_mask);
        }
    }
}

static void speck32_linear_sweep_collect_gpu_v2(const speck32_linear_sweep_options_t* options,
                                                size_t key_count,
                                                const speck32_exact_v2_entry_t* gpu_entries,
                                                discovery_v2_entry_t* entries,
                                                size_t* entry_count) {
    size_t index;

    for (index = 0u; index < options->v2_top_k; ++index) {
        if (gpu_entries[index].min_walsh_v2 != UINT8_MAX) {
            const discovery_v2_entry_t candidate = {
                gpu_entries[index].fixed_mask,
                gpu_entries[index].free_mask,
                gpu_entries[index].min_walsh_v2,
                (uint8_t)(key_count - gpu_entries[index].key_count_at_min_v2)
            };
            discovery_v2_insert_top(entries, entry_count, options->v2_top_k, candidate);
        }
    }
}

static int speck32_linear_sweep_parse_options(int argc,
                                              char** argv,
                                              speck32_linear_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->selector_max_weight = 2u;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    options->tail_fraction = 0.20;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) {
            speck32_linear_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !speck32_sweep_parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 22].\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--key") == 0) {
            if (++index >= argc || !speck32_sweep_parse_u64_hex(argv[index], &options->key)) {
                fprintf(stderr, "Error: --key expects a 64-bit hexadecimal value.\n");
                return -1;
            }
            options->key_is_set = true;
            continue;
        }
        if (strcmp(arg, "--num-keys") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unsigned_size(argv[index], &options->key_count) ||
                options->key_count == 0u) {
                fprintf(stderr, "Error: --num-keys expects a positive integer.\n");
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(arg, "--seed") == 0) {
            if (++index >= argc || !speck32_sweep_parse_u64_hex(argv[index], &options->seed)) {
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
                options->mode = SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK;
            } else if (strcmp(argv[index], "output") == 0) {
                options->mode = SPECK32_LINEAR_SWEEP_FIXED_OUTPUT_MASK;
            } else {
                fprintf(stderr, "Error: --fixed-side expects 'input' or 'output'.\n");
                return -1;
            }
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--selector-weight") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --selector-weight expects 1 or 1-2.\n");
                return -1;
            }
            if (strcmp(argv[index], "1") == 0) {
                options->selector_max_weight = 1u;
            } else if (strcmp(argv[index], "1-2") == 0) {
                options->selector_max_weight = 2u;
            } else {
                fprintf(stderr, "Error: --selector-weight expects 1 or 1-2.\n");
                return -1;
            }
            options->selector_weight_is_set = true;
            continue;
        }
        if (strcmp(arg, "--selectors-file") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --selectors-file expects a path.\n");
                return -1;
            }
            options->selectors_file_path = argv[index];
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
        if (strcmp(arg, "--zc-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --zc-csv-output expects a path.\n");
                return -1;
            }
            options->zc_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--v2-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --v2-csv-output expects a path.\n");
                return -1;
            }
            options->v2_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--v2-top") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unsigned_size(argv[index], &options->v2_top_k) ||
                options->v2_top_k == 0u) {
                fprintf(stderr, "Error: --v2-top expects a positive integer.\n");
                return -1;
            }
            options->v2_top_is_set = true;
            continue;
        }
        if (strcmp(arg, "--top") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unsigned_size(argv[index], &options->top_k) ||
                options->top_k == 0u) {
                fprintf(stderr, "Error: --top expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--chunk-size") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unsigned_size(argv[index], &options->requested_chunk_size) ||
                options->requested_chunk_size == 0u) {
                fprintf(stderr, "Error: --chunk-size expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--backend") == 0) {
            if (++index >= argc || !speck32_sweep_parse_backend(argv[index], &options->backend)) {
                fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--threads") == 0) {
            if (++index >= argc || !speck32_sweep_parse_nonnegative_int(argv[index], &options->num_threads)) {
                fprintf(stderr, "Error: --threads expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--gpu-device") == 0) {
            if (++index >= argc || !speck32_sweep_parse_nonnegative_int(argv[index], &options->gpu_device)) {
                fprintf(stderr, "Error: --gpu-device expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--discovery-mode") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_discovery_mode(argv[index], &options->discovery_mode)) {
                fprintf(stderr, "Error: --discovery-mode expects rms, stable, or lower-tail.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--tail-fraction") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unit_fraction(argv[index], &options->tail_fraction)) {
                fprintf(stderr, "Error: --tail-fraction expects a finite value in (0, 1].\n");
                return -1;
            }
            options->tail_fraction_is_set = true;
            continue;
        }
        if (strcmp(arg, "--codebook") == 0) {
            options->use_codebook = true;
            continue;
        }
        if (strcmp(arg, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(arg, "--unsafe-memory") == 0) {
            options->unsafe_memory = true;
            continue;
        }
        if (strcmp(arg, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }

        fprintf(stderr, "Error: unknown option '%s'.\n", arg);
        return -1;
    }

    if (options->key_is_set == options->key_count_is_set) {
        fprintf(stderr, "Error: choose exactly one of --key or --num-keys.\n");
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
    if (options->selectors_file_path != NULL && options->selector_weight_is_set) {
        fprintf(stderr, "Error: choose exactly one of --selectors-file or --selector-weight.\n");
        return -1;
    }
    if (options->csv_output_path == NULL) {
        fprintf(stderr, "Error: --csv-output is required.\n");
        return -1;
    }
    if (!speck32_exact_rounds_supported(options->rounds)) {
        fprintf(stderr, "Error: --rounds must be in [1, 22].\n");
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
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE &&
        (!options->key_count_is_set || options->key_count < 2u)) {
        fprintf(stderr, "Error: --discovery-mode stable requires --num-keys of at least 2.\n");
        return -1;
    }
    if (options->tail_fraction_is_set &&
        options->discovery_mode != SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
        fputs("Error: --tail-fraction requires --discovery-mode lower-tail.\n", stderr);
        return -1;
    }
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL &&
        !options->key_count_is_set) {
        fputs("Error: --discovery-mode lower-tail requires --num-keys.\n", stderr);
        return -1;
    }
    return 0;
}

static size_t speck32_linear_sweep_enumerate_selectors(unsigned int max_weight,
                                                        uint32_t* out_masks,
                                                        size_t capacity) {
    size_t selector_count = 0u;

    if (max_weight == 1u) {
        for (unsigned int bit = 0u; bit < SPECK32_EXACT_BLOCK_BITS; ++bit) {
            if (out_masks != NULL && selector_count < capacity) {
                out_masks[selector_count] = UINT32_C(1) << bit;
            }
            ++selector_count;
        }
        return selector_count;
    }
    return speck32_exact_enumerate_hamming_weight_one_two(out_masks, capacity);
}

int main(int argc, char** argv) {
    speck32_linear_sweep_options_t options;
    speck32_exact_key_t schedule;
    fwht_context_t* ctx = NULL;
    speck32_exact_gpu_context_t* gpu_ctx = NULL;
    fwht_config_t config;
    fwht_status_t status;
    uint32_t* fixed_masks = NULL;
    uint32_t* codebook = NULL;
    uint64_t* master_keys = NULL;
    double* spectra = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    speck32_exact_top_entry_t* gpu_top_entries = NULL;
    speck32_sweep_top_entry_t* entries = NULL;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    speck32_exact_v2_entry_t* gpu_v2_entries = NULL;
    size_t selector_count;
    size_t spectrum_length;
    size_t spectrum_bytes;
    size_t accumulator_bytes;
    size_t selector_bytes;
    size_t codebook_bytes;
    size_t effective_key_count;
    size_t chunk_start;
    size_t zero_words_per_selector;
    size_t auxiliary_per_selector_bytes = 0u;
    size_t auxiliary_bytes = 0u;
    size_t v2_entry_count = 0u;
    uint64_t physical_memory_bytes;
    uint64_t total_bytes;
    char* default_zc_csv_output = NULL;
    char* default_v2_csv_output = NULL;
    char* temporary_zc_csv_output = NULL;
    char* temporary_v2_csv_output = NULL;
    int parse_status;
    bool use_rms;
    bool use_stable;
    bool use_lower_tail;
    bool use_multi_key_aggregation;
    bool use_gpu_pipeline;
    bool use_auxiliary;

    parse_status = speck32_linear_sweep_parse_options(argc, argv, &options);
    if (parse_status > 0) {
        return 0;
    }
    if (parse_status < 0) {
        speck32_linear_sweep_print_usage(argv[0]);
        return 1;
    }

    if (!speck32_sweep_prepare_random_seed(options.key_count_is_set, options.seed_is_set, &options.seed)) {
        return 1;
    }
    if (options.key_count_is_set) {
        options.seed_is_set = true;
    }

    use_auxiliary = options.zc_csv_output_path != NULL || options.v2_csv_output_path != NULL ||
        options.v2_top_is_set;
    if (use_auxiliary) {
        if (options.zc_csv_output_path == NULL) {
            default_zc_csv_output = speck32_sweep_default_derived_csv_output(options.csv_output_path,
                                                                               "_zc.csv");
            if (default_zc_csv_output == NULL) {
                return 1;
            }
            options.zc_csv_output_path = default_zc_csv_output;
        }
        if (options.v2_csv_output_path == NULL) {
            default_v2_csv_output = speck32_sweep_default_derived_csv_output(options.csv_output_path,
                                                                               "_v2_top.csv");
            if (default_v2_csv_output == NULL) {
                free(default_zc_csv_output);
                return 1;
            }
            options.v2_csv_output_path = default_v2_csv_output;
        }
        if (strcmp(options.csv_output_path, options.zc_csv_output_path) == 0 ||
            strcmp(options.csv_output_path, options.v2_csv_output_path) == 0 ||
            strcmp(options.zc_csv_output_path, options.v2_csv_output_path) == 0) {
            fputs("Error: --csv-output, --zc-csv-output, and --v2-csv-output must name different files.\n",
                  stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        if (options.key_count_is_set && options.key_count > UINT8_MAX) {
            fputs("Error: auxiliary ZC/v2 output supports at most 255 tested keys.\n", stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }

    if (options.selectors_file_path != NULL) {
        fixed_masks = speck32_sweep_read_selectors_file(options.selectors_file_path, &selector_count);
        if (fixed_masks == NULL) {
            fprintf(stderr, "Error: unable to read a nonempty selector list from '%s'.\n",
                    options.selectors_file_path);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    } else {
        selector_count = options.selector_max_weight == 1u
            ? SPECK32_EXACT_BLOCK_BITS
            : speck32_exact_hamming_weight_one_two_count();
    }
    spectrum_length = speck32_exact_domain_size();
    spectrum_bytes = speck32_exact_required_spectrum_bytes();
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    use_stable = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    use_lower_tail = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
    use_rms = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS && effective_key_count > 1u;
    if (use_lower_tail) {
        const double requested_tail = ceil(options.tail_fraction * (double)effective_key_count);

        if (!isfinite(requested_tail) || requested_tail < 1.0 ||
            requested_tail > (double)effective_key_count) {
            fputs("Error: lower-tail key count is invalid.\n", stderr);
            return 1;
        }
        options.tail_key_count = (size_t)requested_tail;
        if (options.tail_key_count > SIZE_MAX / spectrum_length ||
            options.tail_key_count * spectrum_length > SIZE_MAX / sizeof(float)) {
            fputs("Error: lower-tail aggregation memory calculation overflowed.\n", stderr);
            return 1;
        }
    }
    use_multi_key_aggregation = use_rms || use_stable || use_lower_tail;
    accumulator_bytes = use_lower_tail
        ? options.tail_key_count * spectrum_length * sizeof(float)
        : use_multi_key_aggregation ? spectrum_bytes : 0u;
    zero_words_per_selector = (spectrum_length + 63u) / 64u;
    if (use_auxiliary) {
        if (zero_words_per_selector > SIZE_MAX / sizeof(*zero_survivors) ||
            spectrum_length > SIZE_MAX / (2u * sizeof(*min_walsh_v2)) ||
            options.v2_top_k > SIZE_MAX / sizeof(*v2_entries)) {
            fputs("Error: auxiliary discovery memory calculation overflowed.\n", stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        auxiliary_per_selector_bytes = zero_words_per_selector * sizeof(*zero_survivors) +
            2u * spectrum_length * sizeof(*min_walsh_v2);
    }
    selector_bytes = spectrum_bytes + accumulator_bytes + auxiliary_per_selector_bytes;
    codebook_bytes = options.use_codebook ? speck32_exact_required_codebook_bytes() : 0u;
    options.chunk_size = (options.requested_chunk_size != 0u)
        ? options.requested_chunk_size
        : speck32_sweep_choose_auto_chunk_size(selector_count,
                                               selector_bytes,
                                               codebook_bytes + (use_auxiliary
                                                                     ? options.v2_top_k * sizeof(*v2_entries)
                                                                     : 0u),
                                               SPECK32_LINEAR_SWEEP_AUTO_CHUNK_CAP);
    if (options.requested_chunk_size == 0u &&
        (options.backend == FWHT_BACKEND_GPU ||
         (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu())) &&
        options.chunk_size > 1u) {
        options.chunk_size = 1u;
    }
    if (options.chunk_size > selector_count) {
        options.chunk_size = selector_count;
    }

    auxiliary_bytes = use_auxiliary
        ? options.chunk_size * auxiliary_per_selector_bytes +
            options.v2_top_k * sizeof(*v2_entries)
        : 0u;
    total_bytes = (uint64_t)options.chunk_size * (uint64_t)selector_bytes +
        (uint64_t)codebook_bytes + (use_auxiliary ? options.v2_top_k * sizeof(*v2_entries) : 0u);
    physical_memory_bytes = speck32_sweep_detect_physical_memory_bytes();
    use_gpu_pipeline = (options.backend == FWHT_BACKEND_GPU) ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    if (use_auxiliary && use_gpu_pipeline) {
        const size_t temporary_bytes = speck32_exact_gpu_auxiliary_temporary_bytes(
            options.chunk_size, options.v2_top_k);
        if (temporary_bytes == SIZE_MAX || UINT64_MAX - total_bytes < temporary_bytes) {
            fputs("Error: GPU auxiliary candidate memory calculation overflowed.\n", stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        auxiliary_bytes += temporary_bytes;
        total_bytes += temporary_bytes;
    }

    speck32_linear_sweep_print_plan(&options,
                                    selector_count,
                                    spectrum_bytes,
                                    accumulator_bytes,
                                    codebook_bytes,
                                    auxiliary_bytes);
    if (options.dry_run) {
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 0;
    }
    if (!options.force) {
        fprintf(stderr,
                "Refusing to run without --force because the exact Speck32 linear sweep needs huge buffers.\n");
        return 2;
    }
    if (!use_gpu_pipeline &&
        physical_memory_bytes != 0u &&
        total_bytes > physical_memory_bytes &&
        !options.unsafe_memory) {
        fprintf(stderr,
                "Refusing to run because the requested memory (%.2f GiB) exceeds detected physical memory (%.2f GiB).\n"
                "Use --dry-run to inspect the plan, or add --unsafe-memory if you intentionally want to oversubscribe RAM.\n",
                speck32_sweep_bytes_to_gib(total_bytes),
                speck32_sweep_bytes_to_gib(physical_memory_bytes));
        return 2;
    }

    if (options.selectors_file_path == NULL) {
        fixed_masks = (uint32_t*)malloc(selector_count * sizeof(*fixed_masks));
        if (fixed_masks == NULL) {
            fprintf(stderr, "Error: unable to allocate the fixed-mask list (%s).\n", strerror(errno));
            return 1;
        }
        if (speck32_linear_sweep_enumerate_selectors(options.selector_max_weight,
                                                      fixed_masks,
                                                      selector_count) != selector_count) {
            fprintf(stderr, "Error: unable to enumerate the fixed masks.\n");
            free(fixed_masks);
            return 1;
        }
    }

    if (use_gpu_pipeline) {
        output = fopen(options.csv_output_path, "w");
        if (output == NULL) {
            fprintf(stderr,
                    "Error: unable to open %s for writing (%s).\n",
                    options.csv_output_path,
                    strerror(errno));
            free(fixed_masks);
            return 1;
        }
        speck32_linear_sweep_write_csv_header(output, &options);

        if (options.key_count_is_set) {
            size_t key_index;
            uint64_t random_state = options.seed;

            master_keys = (uint64_t*)malloc(effective_key_count * sizeof(*master_keys));
            if (master_keys == NULL) {
                fprintf(stderr, "Error: unable to allocate the master-key list (%s).\n", strerror(errno));
                fclose(output);
                free(fixed_masks);
                return 1;
            }

            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                master_keys[key_index] = speck32_sweep_splitmix64_next(&random_state);
            }
        }

        gpu_top_entries = (speck32_exact_top_entry_t*)malloc(options.chunk_size * options.top_k * sizeof(*gpu_top_entries));
        if (gpu_top_entries == NULL) {
            fprintf(stderr, "Error: unable to allocate the GPU top-k buffer (%s).\n", strerror(errno));
            free(master_keys);
            fclose(output);
            free(fixed_masks);
            return 1;
        }
        if (use_auxiliary) {
            zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                                sizeof(*zero_survivors));
            v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
            gpu_v2_entries = (speck32_exact_v2_entry_t*)malloc(options.v2_top_k * sizeof(*gpu_v2_entries));
            temporary_zc_csv_output = speck32_sweep_temporary_output_path(options.zc_csv_output_path);
            temporary_v2_csv_output = speck32_sweep_temporary_output_path(options.v2_csv_output_path);
            if (zero_survivors == NULL || v2_entries == NULL || gpu_v2_entries == NULL ||
                temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL ||
                (zc_output = fopen(temporary_zc_csv_output, "w")) == NULL ||
                (v2_output = fopen(temporary_v2_csv_output, "w")) == NULL) {
                fprintf(stderr, "Error: unable to create GPU auxiliary output (%s).\n", strerror(errno));
                if (zc_output != NULL) fclose(zc_output);
                if (v2_output != NULL) fclose(v2_output);
                if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
                if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
                free(temporary_v2_csv_output); free(temporary_zc_csv_output);
                free(gpu_v2_entries); free(v2_entries); free(zero_survivors);
                free(gpu_top_entries); free(master_keys); fclose(output); free(fixed_masks);
                return 1;
            }
            speck32_linear_sweep_write_aux_header(zc_output, &options, false);
            speck32_linear_sweep_write_aux_header(v2_output, &options, true);
        }

        gpu_ctx = speck32_exact_gpu_context_create(spectrum_length,
                                                   options.chunk_size,
                                                   options.top_k,
                                                   options.gpu_device);
        if (gpu_ctx == NULL) {
            fprintf(stderr,
                    "Error: unable to create the Speck32 GPU context."
                    " Check CUDA availability and device memory.\n");
            free(gpu_top_entries);
            free(master_keys);
            fclose(output);
            free(fixed_masks);
            return 1;
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;

            fprintf(stderr,
                    "[%s %zu-%zu/%zu]\n",
                    speck32_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u,
                    chunk_start + current_chunk,
                    selector_count);

            if (use_auxiliary) {
                status = use_lower_tail
                    ? speck32_exact_gpu_linear_sweep_chunk_aux_lower_tail(
                        gpu_ctx, options.rounds, master_keys, effective_key_count,
                        (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                        fixed_masks + chunk_start, current_chunk, options.use_codebook ? 1 : 0,
                        options.tail_key_count, options.top_k, gpu_top_entries, zero_survivors,
                        zero_words_per_selector, options.v2_top_k, gpu_v2_entries)
                    : speck32_exact_gpu_linear_sweep_chunk_aux(
                        gpu_ctx, options.rounds, master_keys, effective_key_count,
                        (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                        fixed_masks + chunk_start, current_chunk, options.use_codebook ? 1 : 0,
                        (speck32_exact_discovery_mode_t)options.discovery_mode, options.top_k,
                        gpu_top_entries, zero_survivors, zero_words_per_selector,
                        options.v2_top_k, gpu_v2_entries);
            } else if (options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE) {
                status = speck32_exact_gpu_linear_discovery_chunk_stable(
                    gpu_ctx, options.rounds, master_keys, effective_key_count,
                    (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                    fixed_masks + chunk_start, current_chunk, options.use_codebook ? 1 : 0,
                    options.top_k, gpu_top_entries);
            } else if (use_lower_tail) {
                status = speck32_exact_gpu_linear_discovery_chunk_lower_tail(
                    gpu_ctx, options.rounds, master_keys, effective_key_count,
                    (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                    fixed_masks + chunk_start, current_chunk, options.use_codebook ? 1 : 0,
                    options.tail_key_count, options.top_k, gpu_top_entries);
            } else if (effective_key_count == 1u) {
                const uint64_t single_key = options.key_is_set ? options.key : master_keys[0u];

                status = speck32_exact_gpu_linear_sweep_chunk_topk(
                    gpu_ctx,
                    options.rounds,
                    &single_key,
                    1u,
                    (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                    fixed_masks + chunk_start,
                    current_chunk,
                    options.use_codebook ? 1 : 0,
                    options.top_k,
                    gpu_top_entries);
            } else {
                status = speck32_exact_gpu_linear_sweep_chunk_topk(
                    gpu_ctx,
                    options.rounds,
                    master_keys,
                    effective_key_count,
                    (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0,
                    fixed_masks + chunk_start,
                    current_chunk,
                    options.use_codebook ? 1 : 0,
                    options.top_k,
                    gpu_top_entries);
            }

            if (status != FWHT_SUCCESS) {
                fprintf(stderr,
                        "Error: GPU linear sweep failed: %s.\n",
                        fwht_error_string(status));
                speck32_exact_gpu_context_destroy(gpu_ctx);
                free(gpu_top_entries);
                free(master_keys);
                fclose(output);
                free(fixed_masks);
                return 1;
            }

            speck32_linear_sweep_write_rows_from_top(output,
                                                     &options,
                                                     fixed_masks + chunk_start,
                                                     gpu_top_entries,
                                                     current_chunk);
            if (use_auxiliary) {
                size_t chunk_index;
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_linear_sweep_collect_gpu_zc(
                        zc_output, &options, fixed_masks[chunk_start + chunk_index],
                        zero_survivors + chunk_index * zero_words_per_selector, spectrum_length);
                }
                speck32_linear_sweep_collect_gpu_v2(
                    &options, effective_key_count, gpu_v2_entries, v2_entries, &v2_entry_count);
            }
        }

        if (use_auxiliary) {
            size_t rank;
            for (rank = 0u; rank < v2_entry_count; ++rank) {
                speck32_linear_sweep_write_v2_entry(v2_output, &options, v2_entries + rank, rank + 1u);
            }
            fclose(zc_output);
            fclose(v2_output);
            if (rename(temporary_zc_csv_output, options.zc_csv_output_path) != 0 ||
                rename(temporary_v2_csv_output, options.v2_csv_output_path) != 0) {
                fprintf(stderr, "Error: unable to finalize GPU auxiliary CSV output (%s).\n", strerror(errno));
                free(temporary_v2_csv_output); free(temporary_zc_csv_output);
                speck32_exact_gpu_context_destroy(gpu_ctx); free(gpu_v2_entries); free(v2_entries);
                free(zero_survivors); free(gpu_top_entries); free(master_keys); fclose(output); free(fixed_masks);
                return 1;
            }
            free(temporary_v2_csv_output); free(temporary_zc_csv_output);
        }

        speck32_exact_gpu_context_destroy(gpu_ctx);
        free(gpu_v2_entries);
        free(v2_entries);
        free(zero_survivors);
        free(gpu_top_entries);
        free(master_keys);
        fclose(output);
        free(fixed_masks);
        printf("wrote %s\n", options.csv_output_path);
        return 0;
    }

    spectra = (double*)malloc(options.chunk_size * spectrum_bytes);
    if (spectra == NULL) {
        fprintf(stderr,
                "Error: unable to allocate the chunk spectrum buffer (%.2f GiB, %s).\n",
                speck32_sweep_bytes_to_gib((uint64_t)options.chunk_size * (uint64_t)spectrum_bytes),
                strerror(errno));
        free(fixed_masks);
        return 1;
    }

    if (use_rms) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the chunk RMS buffer (%.2f GiB, %s).\n",
                    speck32_sweep_bytes_to_gib((uint64_t)options.chunk_size * (uint64_t)accumulator_bytes),
                    strerror(errno));
            free(spectra);
            free(fixed_masks);
            return 1;
        }
    }
    if (use_stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_m2_abs));
        if (stable_mean_abs == NULL || stable_m2_abs == NULL) {
            fprintf(stderr, "Error: unable to allocate stable discovery buffers (%s).\n", strerror(errno));
            free(stable_m2_abs); free(stable_mean_abs); free(sum_squared);
            free(spectra); free(fixed_masks);
            return 1;
        }
    }
    if (use_lower_tail) {
        size_t lower_tail_elements;

        if (options.chunk_size > SIZE_MAX / options.tail_key_count ||
            options.chunk_size * options.tail_key_count > SIZE_MAX / spectrum_length) {
            fputs("Error: lower-tail chunk memory calculation overflowed.\n", stderr);
            free(sum_squared); free(spectra); free(fixed_masks);
            return 1;
        }
        lower_tail_elements = options.chunk_size * options.tail_key_count * spectrum_length;
        stable_mean_abs = (float*)malloc(lower_tail_elements * sizeof(*stable_mean_abs));
        if (stable_mean_abs == NULL) {
            fprintf(stderr, "Error: unable to allocate lower-tail discovery buffer (%s).\n", strerror(errno));
            free(sum_squared); free(spectra); free(fixed_masks);
            return 1;
        }
    }

    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the codebook buffer (%.2f GiB, %s).\n",
                    speck32_sweep_bytes_to_gib((uint64_t)codebook_bytes),
                    strerror(errno));
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            return 1;
        }
    }

    entries = (speck32_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the top-k buffer (%s).\n", strerror(errno));
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(fixed_masks);
        return 1;
    }

    if (use_auxiliary) {
        zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                            sizeof(*zero_survivors));
        min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*min_walsh_v2));
        key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length *
                                                sizeof(*key_count_at_min_v2));
        v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
        if (zero_survivors == NULL || min_walsh_v2 == NULL || key_count_at_min_v2 == NULL ||
            v2_entries == NULL) {
            fprintf(stderr, "Error: unable to allocate auxiliary discovery buffers (%s).\n", strerror(errno));
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }

    output = fopen(options.csv_output_path, "w");
    if (output == NULL) {
        fprintf(stderr,
                "Error: unable to open %s for writing (%s).\n",
                options.csv_output_path,
                strerror(errno));
        free(entries);
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(fixed_masks);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    speck32_linear_sweep_write_csv_header(output, &options);

    if (options.key_count_is_set) {
        size_t key_index;
        uint64_t random_state = options.seed;

        master_keys = (uint64_t*)malloc(effective_key_count * sizeof(*master_keys));
        if (master_keys == NULL) {
            fprintf(stderr, "Error: unable to allocate the master-key list (%s).\n", strerror(errno));
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            return 1;
        }

        for (key_index = 0u; key_index < effective_key_count; ++key_index) {
            master_keys[key_index] = speck32_sweep_splitmix64_next(&random_state);
        }
    }

    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.num_threads;
    config.gpu_device = options.gpu_device;
    ctx = fwht_create_context(&config);
    if (ctx == NULL) {
        fprintf(stderr, "Error: unable to create the FWHT context.\n");
        free(master_keys);
        fclose(output);
        free(entries);
        free(codebook);
        free(sum_squared);
        free(spectra);
        free(fixed_masks);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }

    if (use_auxiliary) {
        temporary_zc_csv_output = speck32_sweep_temporary_output_path(options.zc_csv_output_path);
        temporary_v2_csv_output = speck32_sweep_temporary_output_path(options.v2_csv_output_path);
        if (temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL) {
            fprintf(stderr, "Error: unable to allocate temporary auxiliary output paths (%s).\n", strerror(errno));
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        zc_output = fopen(temporary_zc_csv_output, "w");
        v2_output = fopen(temporary_v2_csv_output, "w");
        if (zc_output == NULL || v2_output == NULL) {
            fprintf(stderr, "Error: unable to open auxiliary CSV output (%s).\n", strerror(errno));
            if (v2_output != NULL) fclose(v2_output);
            if (zc_output != NULL) fclose(zc_output);
            remove(temporary_zc_csv_output);
            remove(temporary_v2_csv_output);
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        speck32_linear_sweep_write_aux_header(zc_output, &options, false);
        speck32_linear_sweep_write_aux_header(v2_output, &options, true);
    }

    if (!use_multi_key_aggregation) {
        const uint64_t master_key = options.key_is_set ? options.key : master_keys[0u];

        if (!speck32_exact_init_key_le64(&schedule, master_key, options.rounds)) {
            fprintf(stderr, "Error: unable to initialize the Speck32 key schedule.\n");
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            return 1;
        }

        if (options.use_codebook) {
            if (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) {
                status = speck32_exact_build_inverse_codebook(&schedule, codebook, spectrum_length);
            } else {
                status = speck32_exact_build_forward_codebook(&schedule, codebook, spectrum_length);
            }
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n", fwht_error_string(status));
                fwht_destroy_context(ctx);
                free(master_keys);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(fixed_masks);
                return 1;
            }
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;
            size_t chunk_index;

            fprintf(stderr,
                    "[%s %zu-%zu/%zu]\n",
                    speck32_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u,
                    chunk_start + current_chunk,
                    selector_count);

            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_initialize_auxiliary(
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length);
                }
            }

            for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                status = speck32_linear_sweep_fill_spectrum(&schedule,
                                                            &options,
                                                            fixed_masks[chunk_start + chunk_index],
                                                            codebook,
                                                            spectra + chunk_index * spectrum_length,
                                                            spectrum_length);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear analysis failed: %s.\n", fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(fixed_masks);
                    return 1;
                }
            }

            status = use_auxiliary
                ? speck32_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                : speck32_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: linear FWHT transform failed: %s.\n", fwht_error_string(status));
                fwht_destroy_context(ctx);
                free(master_keys);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(fixed_masks);
                return 1;
            }

            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_update_auxiliary(
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                }
                speck32_sweep_normalize_f64_contiguous(spectra, spectrum_length, current_chunk);
            }

            speck32_linear_sweep_write_rows(output,
                                            &options,
                                            fixed_masks + chunk_start,
                                            spectra,
                                            current_chunk,
                                            spectrum_length,
                                            NULL,
                                            NULL,
                                            entries);
            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_linear_sweep_collect_auxiliary(
                        zc_output,
                        &options,
                        fixed_masks[chunk_start + chunk_index],
                        effective_key_count,
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length,
                        v2_entries,
                        &v2_entry_count);
                }
            }
        }
    } else {
        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;
            size_t key_index;

            if (use_rms) memset(sum_squared, 0, current_chunk * spectrum_bytes);
            if (use_stable) {
                memset(stable_mean_abs, 0, current_chunk * spectrum_length * sizeof(*stable_mean_abs));
                memset(stable_m2_abs, 0, current_chunk * spectrum_length * sizeof(*stable_m2_abs));
            }
            if (use_lower_tail) {
                for (key_index = 0u; key_index < current_chunk; ++key_index) {
                    speck32_sweep_initialize_lower_tail(
                        stable_mean_abs + key_index * options.tail_key_count * spectrum_length,
                        options.tail_key_count, spectrum_length);
                }
            }
            if (use_auxiliary) {
                for (key_index = 0u; key_index < current_chunk; ++key_index) {
                    speck32_sweep_initialize_auxiliary(
                        zero_survivors + key_index * zero_words_per_selector,
                        min_walsh_v2 + key_index * spectrum_length,
                        key_count_at_min_v2 + key_index * spectrum_length,
                        spectrum_length);
                }
            }
            fprintf(stderr,
                    "[%s %zu-%zu/%zu]\n",
                    speck32_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u,
                    chunk_start + current_chunk,
                    selector_count);

            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                size_t chunk_index;

                if (!speck32_exact_init_key_le64(&schedule, master_keys[key_index], options.rounds)) {
                    fprintf(stderr, "Error: unable to initialize the Speck32 key schedule.\n");
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(fixed_masks);
                    return 1;
                }

                if (options.use_codebook) {
                    if (options.mode == SPECK32_LINEAR_SWEEP_FIXED_INPUT_MASK) {
                        status = speck32_exact_build_inverse_codebook(&schedule, codebook, spectrum_length);
                    } else {
                        status = speck32_exact_build_forward_codebook(&schedule, codebook, spectrum_length);
                    }
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: codebook construction failed: %s.\n", fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        free(master_keys);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(fixed_masks);
                        return 1;
                    }
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    status = speck32_linear_sweep_fill_spectrum(&schedule,
                                                                &options,
                                                                fixed_masks[chunk_start + chunk_index],
                                                                codebook,
                                                                spectra + chunk_index * spectrum_length,
                                                                spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: linear analysis failed: %s.\n", fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        free(master_keys);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(fixed_masks);
                        return 1;
                    }
                }

                status = (use_auxiliary || use_stable || use_lower_tail)
                    ? speck32_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                    : speck32_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear FWHT transform failed: %s.\n", fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(fixed_masks);
                    return 1;
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    double* spectrum = spectra + chunk_index * spectrum_length;
                    if (use_auxiliary) {
                        speck32_sweep_update_auxiliary(
                            zero_survivors + chunk_index * zero_words_per_selector,
                            min_walsh_v2 + chunk_index * spectrum_length,
                            key_count_at_min_v2 + chunk_index * spectrum_length,
                            spectrum,
                            spectrum_length);
                    }
                    if (use_rms) {
                        if (use_auxiliary) {
                            speck32_sweep_normalize_f64_contiguous(spectrum, spectrum_length, 1u);
                        }
                        speck32_exact_accumulate_squared_values(sum_squared + chunk_index * spectrum_length,
                                                                spectrum,
                                                                spectrum_length);
                    } else if (use_stable) {
                        speck32_sweep_accumulate_stable_abs(stable_mean_abs + chunk_index * spectrum_length,
                                                            stable_m2_abs + chunk_index * spectrum_length,
                                                            spectrum,
                                                            spectrum_length,
                                                            key_index + 1u);
                    } else if (use_lower_tail) {
                        speck32_sweep_accumulate_lower_tail(
                            stable_mean_abs + chunk_index * options.tail_key_count * spectrum_length,
                            options.tail_key_count, spectrum, spectrum_length);
                    }
                }
            }

            if (use_rms) {
                size_t chunk_index;
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_exact_finish_rms(spectra + chunk_index * spectrum_length,
                                             sum_squared + chunk_index * spectrum_length,
                                             spectrum_length,
                                             effective_key_count);
                }
            }

            speck32_linear_sweep_write_rows(output,
                                            &options,
                                            fixed_masks + chunk_start,
                                            spectra,
                                            current_chunk,
                                            spectrum_length,
                                            stable_mean_abs,
                                            stable_m2_abs,
                                            entries);
            if (use_auxiliary) {
                size_t chunk_index;

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_linear_sweep_collect_auxiliary(
                        zc_output,
                        &options,
                        fixed_masks[chunk_start + chunk_index],
                        effective_key_count,
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length,
                        v2_entries,
                        &v2_entry_count);
                }
            }
        }
    }

    if (use_auxiliary) {
        size_t entry_index;

        for (entry_index = 0u; entry_index < v2_entry_count; ++entry_index) {
            speck32_linear_sweep_write_v2_entry(v2_output, &options, v2_entries + entry_index,
                                                entry_index + 1u);
        }
        if (fclose(zc_output) != 0 || fclose(v2_output) != 0 ||
            rename(temporary_zc_csv_output, options.zc_csv_output_path) != 0 ||
            rename(temporary_v2_csv_output, options.v2_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize auxiliary CSV output (%s).\n", strerror(errno));
            remove(temporary_zc_csv_output);
            remove(temporary_v2_csv_output);
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
    }

    fwht_destroy_context(ctx);
    free(master_keys);
    fclose(output);
    free(entries);
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(sum_squared);
    free(spectra);
    free(fixed_masks);
    free(v2_entries);
    free(key_count_at_min_v2);
    free(min_walsh_v2);
    free(zero_survivors);
    printf("wrote %s\n", options.csv_output_path);
    if (use_auxiliary) {
        printf("wrote %s\n", options.zc_csv_output_path);
        printf("wrote %s\n", options.v2_csv_output_path);
    }
    free(default_v2_csv_output);
    free(default_zc_csv_output);
    return 0;
}