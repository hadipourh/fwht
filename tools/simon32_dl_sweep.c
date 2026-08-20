#include "speck32_sweep_common.h"

#include "../ciphers/simon/simon32_exact.h"

#define SIMON32_DL_SWEEP_AUTO_CHUNK_CAP 4u

typedef struct {
    unsigned int rounds;
    uint64_t key;
    uint64_t seed;
    const char* csv_output_path;
    const char* zc_csv_output_path;
    const char* v2_csv_output_path;
    const char* ddt_v2_csv_output_path;
    const char* ddt_zero_csv_output_path;
    const char* selectors_file_path;
    size_t top_k;
    size_t v2_top_k;
    size_t ddt_top_k;
    size_t key_count;
    unsigned int selector_max_weight;
    size_t requested_chunk_size;
    size_t chunk_size;
    size_t tail_key_count;
    double tail_fraction;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    speck32_sweep_discovery_mode_t discovery_mode;
    simon32_exact_gpu_dl_histogram_mode_t histogram_mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool v2_top_is_set;
    bool ddt_top_is_set;
    bool selector_weight_is_set;
    bool tail_fraction_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} simon32_dl_sweep_options_t;

#define SIMON32_DL_SWEEP_DISCOVERY_LOWER_TAIL \
    ((speck32_sweep_discovery_mode_t)SIMON32_EXACT_DISCOVERY_LOWER_TAIL)

static bool simon32_dl_sweep_is_lower_tail(const simon32_dl_sweep_options_t* options) {
    return options->discovery_mode == SIMON32_DL_SWEEP_DISCOVERY_LOWER_TAIL;
}

static int simon32_dl_sweep_parse_discovery_mode(const char* text,
                                                  speck32_sweep_discovery_mode_t* out_mode) {
    if (text != NULL && strcmp(text, "lower-tail") == 0) {
        *out_mode = SIMON32_DL_SWEEP_DISCOVERY_LOWER_TAIL;
        return 1;
    }
    return speck32_sweep_parse_discovery_mode(text, out_mode);
}

static const char* simon32_dl_sweep_discovery_mode_name(
    const simon32_dl_sweep_options_t* options) {
    return simon32_dl_sweep_is_lower_tail(options)
        ? "lower-tail"
        : speck32_sweep_discovery_mode_name(options->discovery_mode);
}

static const char* simon32_dl_sweep_key_mode_name(const simon32_dl_sweep_options_t* options) {
    return options->key_count_is_set ? "random_keys" : "single_key";
}

static const char* simon32_dl_sweep_histogram_mode_name(
    simon32_exact_gpu_dl_histogram_mode_t mode) {
    switch (mode) {
        case SIMON32_EXACT_GPU_DL_HISTOGRAM_PAIR: return "pair";
        case SIMON32_EXACT_GPU_DL_HISTOGRAM_DIRECT: return "direct";
        default: return "auto";
    }
}

static int simon32_dl_sweep_parse_histogram_mode(
    const char* text,
    simon32_exact_gpu_dl_histogram_mode_t* out_mode) {
    if (strcmp(text, "auto") == 0) {
        *out_mode = SIMON32_EXACT_GPU_DL_HISTOGRAM_AUTO;
    } else if (strcmp(text, "pair") == 0) {
        *out_mode = SIMON32_EXACT_GPU_DL_HISTOGRAM_PAIR;
    } else if (strcmp(text, "direct") == 0) {
        *out_mode = SIMON32_EXACT_GPU_DL_HISTOGRAM_DIRECT;
    } else {
        return 0;
    }
    return 1;
}

static void simon32_dl_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key <hex64> | --num-keys <n> [--seed <u64>]) \
[--csv-output <path> | --zc-csv-output <path> | --v2-csv-output <path>] [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>          Number of Simon32 rounds (1-32).\n"
            "  --key <hex64>         One 64-bit master key in hexadecimal.\n"
            "  --num-keys <n>        Use n uniformly random 64-bit master keys and report RMS over keys.\n"
            "  --seed <u64>          Seed for the random master-key generator in multi-key mode.\n"
            "  --selector-weight <w> Sweep input differences of weight 1 or 1-2 (default: 1-2).\n"
            "  --csv-output <path>   Write discovery ranking results to this CSV.\n"
            "  --zc-csv-output <path>  Write all-key exact-zero coefficients to this CSV.\n"
            "  --v2-top <n>          Enable and retain the top 2-adic Walsh candidates (default: 256).\n"
            "  --v2-csv-output <path>  Write top 2-adic Walsh candidates to this CSV.\n"
            "  --selectors-file <path> Explicit input-difference list (one hex/decimal uint32 per\n"
            "                        line, '#' comments allowed); replaces --selector-weight enumeration.\n"
            "  --ddt-top <n>         Cap on retained pre-FWHT DDT candidates (default: 256).\n"
            "  --ddt-v2-csv-output <path>  Write the top nonzero pre-FWHT DDT cells, ranked by\n"
            "                        minimum 2-adic valuation across tested keys, to this CSV.\n"
            "  --ddt-zero-csv-output <path>  Write up to --ddt-top pre-FWHT DDT cells that are exactly\n"
            "                        zero for every tested key to this CSV, plus the true total count.\n"
            "  --top <n>             Top nontrivial output masks to store per fixed input difference (default: 5).\n"
            "  --chunk-size <n>      Fixed input differences to keep in memory at once. Default: auto.\n"
            "  --dl-histogram-mode <m>  GPU DL histogram: auto, pair, or direct (default: auto).\n"
            "  --backend <name>      WHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>         OpenMP thread count for CPU/OpenMP backends (default: 0 = auto).\n"
            "  --gpu-device <n>      CUDA device index for --backend gpu (default: 0).\n"
            "  --discovery-mode <m>  Key aggregation: rms, stable, or lower-tail (default: rms).\n"
            "  --tail-fraction <q>   Lower-tail fraction in (0, 1] (default: 0.20).\n"
            "  --codebook            Precompute one forward codebook per key and reuse it across the chunk.\n"
            "  --dry-run             Print the planned analysis and memory estimate, then exit.\n"
            "  --force               Execute after the memory warning.\n"
            "  --unsafe-memory       Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help                Show this message.\n"
            "\n"
            "Notes:\n"
            "  This backend sweeps all Hamming-weight 1 and 2 input differences by default; --selector-weight 1 selects only the 32 one-bit differences.\n"
            "  It keeps a small chunk of full 2^32 spectra resident so that one key schedule and one\n"
            "  optional forward codebook can be reused across multiple fixed input differences before\n"
            "  moving on.\n"
            "  Stable ranks mean(abs(coefficient)) minus sample stddev.\n"
            "  Lower-tail ranks the mean of the lowest ceil(q * num-keys) absolute coefficients.\n"
            "  The zero output mask is excluded because its differential-linear coefficient is always 1.\n"
            "  --csv-output enables ranking; ZC and 2-adic Walsh analysis are independent\n"
            "  optional consumers and do not enable one another.\n"
            "  --ddt-v2-csv-output/--ddt-zero-csv-output reuse the pre-FWHT derivative histogram\n"
            "  already held for each (key, input difference) pair. GPU runs retain DDT metadata on\n"
            "  device and copy back only bounded finalists/counts; these options are independent of\n"
            "  --csv-output, --zc-csv-output, and --v2-csv-output.\n"
            "  Direct GPU histograms save the 16 GiB pair-count buffer but currently do not\n"
            "  support DDT auxiliary outputs.\n"
            "  The zero DDT cell at output difference 0 is always excluded: for a permutation it is\n"
            "  identically zero for every nonzero input difference, so it is never an interesting cell.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 5 --key 0x1918111009080100 --csv-output dl.csv --dry-run\n"
            "  %s --rounds 5 --num-keys 256 --seed 0x1234 --csv-output dl.csv --chunk-size 2 --dry-run\n",
            program,
            program,
            program);
}

static void simon32_dl_sweep_print_plan(const simon32_dl_sweep_options_t* options,
                                        size_t selector_count,
                                        size_t spectrum_bytes,
                                        size_t accumulator_bytes,
                                        size_t codebook_bytes,
                                        size_t auxiliary_bytes) {
    const uint64_t physical_memory_bytes = speck32_sweep_detect_physical_memory_bytes();
    const bool use_gpu_pipeline = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    const bool use_ranking = options->csv_output_path != NULL;
    const bool use_zc = options->zc_csv_output_path != NULL;
    const bool use_walsh_v2 = options->v2_csv_output_path != NULL || options->v2_top_is_set;
    const bool use_ddt = options->ddt_v2_csv_output_path != NULL ||
        options->ddt_zero_csv_output_path != NULL;
    const bool ddt_only_gpu = use_gpu_pipeline && use_ddt && !use_ranking && !use_zc && !use_walsh_v2;
    const uint64_t pair_histogram_bytes =
        use_gpu_pipeline && (use_ddt || options->histogram_mode == SIMON32_EXACT_GPU_DL_HISTOGRAM_PAIR)
            ? (uint64_t)options->chunk_size * (uint64_t)spectrum_bytes / 2u
            : 0u;
    const uint64_t total_bytes = (ddt_only_gpu ? 0u : (uint64_t)options->chunk_size *
        ((uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes)) +
        (uint64_t)codebook_bytes + (uint64_t)auxiliary_bytes + pair_histogram_bytes;

    printf("Simon32 exact differential-linear sweep\n");
    printf("  rounds: %u\n", options->rounds);
    printf("  transform backend: %s\n", fwht_backend_name(options->backend));
    if (options->num_threads > 0) {
        printf("  OpenMP threads: %d\n", options->num_threads);
    }
    if (fwht_has_gpu()) {
        printf("  GPU device: %d\n", options->gpu_device);
    }
    if (use_gpu_pipeline) {
        printf("  GPU DL histogram mode: %s\n",
               simon32_dl_sweep_histogram_mode_name(options->histogram_mode));
        if (pair_histogram_bytes != 0u) {
            printf("  GPU pair-count histogram memory: %.2f GiB\n",
                   speck32_sweep_bytes_to_gib((uint64_t)options->chunk_size *
                                               (uint64_t)spectrum_bytes / 2u));
        } else if (options->histogram_mode == SIMON32_EXACT_GPU_DL_HISTOGRAM_AUTO) {
            printf("  GPU pair-count histogram memory: 16.00 GiB per selector when auto selects pair mode\n");
        }
    }
    printf("  total fixed input differences: %zu\n", selector_count);
    if (options->key_is_set) {
        printf("  key: 0x%016" PRIx64 "\n", options->key);
    } else {
        printf("  master keys: %zu uniformly random keys\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (use_ranking && simon32_dl_sweep_is_lower_tail(options)) {
            printf("  aggregation: lower-tail mean of the weakest %zu coefficients (fraction %.6g)\n",
                   options->tail_key_count, options->tail_fraction);
        } else if (use_ranking && options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE) {
            printf("  aggregation: stable mean(abs(coefficient)) minus sample stddev\n");
        } else if (use_ranking && options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
            printf("  note: the same random key sample is reused for every input difference\n");
        } else if (!use_ranking && options->key_count > 1u) {
            printf("  key properties: exact intersection/minimum over the tested key sample\n");
            printf("  note: the same random key sample is reused for every input difference\n");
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
    if (ddt_only_gpu) {
        printf("  chunk spectrum memory: 0.00 GiB (DDT-only GPU path skips expansion and FWHT)\n");
    } else {
        printf("  chunk spectrum memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib((uint64_t)options->chunk_size * (uint64_t)spectrum_bytes));
    }
    if (accumulator_bytes != 0u) {
        printf("  chunk aggregation memory: %.2f GiB\n",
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
    }
    if (use_zc) {
        printf("  zero-correlation CSV: %s\n", options->zc_csv_output_path);
    }
    if (use_walsh_v2) {
        printf("  2-adic CSV: %s (top %zu)\n", options->v2_csv_output_path, options->v2_top_k);
    }
    if (options->ddt_v2_csv_output_path != NULL) {
        printf("  pre-FWHT DDT 2-adic CSV: %s (top %zu)\n",
               options->ddt_v2_csv_output_path, options->ddt_top_k);
    }
    if (options->ddt_zero_csv_output_path != NULL) {
        printf("  pre-FWHT DDT zero-cell CSV: %s (up to %zu rows, plus true total count)\n",
               options->ddt_zero_csv_output_path, options->ddt_top_k);
    }
    printf("  minimum working memory: %.2f GiB\n", speck32_sweep_bytes_to_gib(total_bytes));
    if (physical_memory_bytes != 0u) {
        printf("  detected physical memory: %.2f GiB\n",
               speck32_sweep_bytes_to_gib(physical_memory_bytes));
        if (total_bytes > physical_memory_bytes) {
            printf("  feasibility: exceeds detected physical memory\n");
        }
    }
    if (use_ranking) {
        printf("  top results per input difference: %zu\n", options->top_k);
        printf("  ranking CSV: %s\n", options->csv_output_path);
    }
}

static fwht_status_t simon32_dl_sweep_fill_spectrum(const simon32_exact_key_t* schedule,
                                                    uint32_t input_difference,
                                                    const uint32_t* codebook,
                                                    double* spectrum,
                                                    size_t spectrum_length) {
    return simon32_exact_fill_dl_output_histogram_from_input_difference(schedule,
                                                                        input_difference,
                                                                        codebook,
                                                                        spectrum,
                                                                        spectrum_length);
}

static void simon32_dl_sweep_write_csv_header(FILE* output,
                                               const simon32_dl_sweep_options_t* options) {
    if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS) {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    } else if (simon32_dl_sweep_is_lower_tail(options)) {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,tail_fraction,tail_key_count,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    } else {
        fputs("rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n",
              output);
    }
}

static void simon32_dl_sweep_write_rows(FILE* output,
                                        const simon32_dl_sweep_options_t* options,
                                        const uint32_t* input_differences,
                                        const double* spectra,
                                        size_t chunk_size,
                                        size_t spectrum_length,
                                        const float* stable_mean_abs,
                                        const float* stable_m2_abs,
                                        speck32_sweep_top_entry_t* entries) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const bool use_lower_tail = simon32_dl_sweep_is_lower_tail(options);
    const char* metric_name = use_lower_tail ? "lower_tail_mean_abs" :
        use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "coefficient";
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
        const uint32_t input_difference = input_differences[chunk_index];
        const double* spectrum = spectra + chunk_index * spectrum_length;
        size_t rank;

        if (use_stable) {
            speck32_sweep_collect_stable_top_entries(stable_mean_abs + chunk_index * spectrum_length,
                                                     stable_m2_abs + chunk_index * spectrum_length,
                                                     spectrum_length,
                                                     1u,
                                                     options->key_count,
                                                     options->top_k,
                                                     entries);
        } else if (use_lower_tail) {
            speck32_sweep_collect_lower_tail_top_entries(
                stable_mean_abs + chunk_index * options->tail_key_count * spectrum_length,
                options->tail_key_count, spectrum_length, 1u, options->top_k, entries);
        } else {
            speck32_sweep_collect_top_entries(spectrum, spectrum_length, 1u, options->top_k, entries);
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
            if (use_stable) {
                speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                       mean_abs_buffer,
                                                       sizeof(mean_abs_buffer));
                speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                       stddev_abs_buffer,
                                                       sizeof(stddev_abs_buffer));
            }

            if (use_lower_tail) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%.17g,%zu,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, simon32_dl_sweep_discovery_mode_name(options),
                        options->key_count, options->tail_fraction, options->tail_key_count,
                        input_difference, simon32_exact_hamming_weight(input_difference),
                        rank + 1u, entries[rank].mask, metric_name, metric_buffer, abs_buffer);
            } else if (use_stable) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, simon32_dl_sweep_discovery_mode_name(options),
                        options->key_count, input_difference,
                        simon32_exact_hamming_weight(input_difference), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer, mean_abs_buffer, stddev_abs_buffer);
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        num_keys_text, seed_hex, input_difference,
                        simon32_exact_hamming_weight(input_difference), rank + 1u, entries[rank].mask,
                        metric_name, metric_buffer, abs_buffer);
            }
        }
    }
}

static void simon32_dl_sweep_write_aux_header(FILE* output,
                                               const simon32_dl_sweep_options_t* options,
                                               bool v2) {
    const bool discovery_mode = options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS;

    fputs(discovery_mode
              ? "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              : "rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (simon32_dl_sweep_is_lower_tail(options)) {
        fputs("tail_fraction,tail_key_count,", output);
    }
    fputs(v2
              ? "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
              : "fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,property\n",
          output);
}

static void simon32_dl_sweep_write_aux_prefix(FILE* output,
                                               const simon32_dl_sweep_options_t* options) {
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
            simon32_dl_sweep_key_mode_name(options), key_hex, num_keys_text, seed_hex);
    if (options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS) {
        fprintf(output, "%s,%zu,", simon32_dl_sweep_discovery_mode_name(options),
                options->key_count);
        if (simon32_dl_sweep_is_lower_tail(options)) {
            fprintf(output, "%.17g,%zu,", options->tail_fraction, options->tail_key_count);
        }
    }
}

static void simon32_dl_sweep_write_zc_entry(FILE* output,
                                             const simon32_dl_sweep_options_t* options,
                                             uint32_t input_difference,
                                             uint32_t output_mask) {
    simon32_dl_sweep_write_aux_prefix(output, options);
    fprintf(output, "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
            input_difference, simon32_exact_hamming_weight(input_difference), output_mask);
}

static void simon32_dl_sweep_write_v2_entry(FILE* output,
                                             const simon32_dl_sweep_options_t* options,
                                             const discovery_v2_entry_t* entry,
                                             size_t rank) {
    simon32_dl_sweep_write_aux_prefix(output, options);
    fprintf(output,
            "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
            entry->fixed_mask, simon32_exact_hamming_weight(entry->fixed_mask), rank,
            entry->free_mask, entry->min_walsh_v2, entry->keys_above_min_v2);
}

static void simon32_dl_sweep_collect_auxiliary(
    FILE* zc_output,
    const simon32_dl_sweep_options_t* options,
    uint32_t input_difference,
    size_t key_count,
    const uint64_t* zero_survivors,
    const uint8_t* min_walsh_v2,
    const uint8_t* key_count_at_min_v2,
    size_t spectrum_length,
    discovery_v2_entry_t* v2_entries,
    size_t* v2_entry_count) {
    size_t output_mask;

    for (output_mask = 1u; output_mask < spectrum_length; ++output_mask) {
        if (min_walsh_v2 != NULL && min_walsh_v2[output_mask] != DISCOVERY_V2_UNSEEN) {
            const discovery_v2_entry_t candidate = {
                input_difference,
                (uint32_t)output_mask,
                min_walsh_v2[output_mask],
                (uint8_t)(key_count - key_count_at_min_v2[output_mask])
            };

            discovery_v2_insert_top(v2_entries, v2_entry_count, options->v2_top_k, candidate);
        }
        if (zc_output != NULL && zero_survivors != NULL &&
            (zero_survivors[output_mask >> 6u] & (UINT64_C(1) << (output_mask & 63u))) != 0u) {
            simon32_dl_sweep_write_zc_entry(zc_output, options, input_difference,
                                             (uint32_t)output_mask);
        }
    }
}

/* --ddt-v2-csv-output / --ddt-zero-csv-output: ranks the pre-FWHT derivative
 * histogram itself (DDT_E(delta,gamma), the exact pair count for each output
 * difference) rather than the post-FWHT coefficient spectrum. Reuses the same
 * discovery_v2_entry_t/discovery_v2_insert_top machinery as the Walsh-side
 * --v2-csv-output above, just fed the histogram before it is transformed. */
static void simon32_dl_sweep_write_ddt_aux_header(FILE* output,
                                                   const simon32_dl_sweep_options_t* options,
                                                   bool v2) {
    const bool discovery_mode = options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS;

    fputs(discovery_mode
              ? "rounds,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              : "rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (simon32_dl_sweep_is_lower_tail(options)) {
        fputs("tail_fraction,tail_key_count,", output);
    }
    fputs(v2
              ? "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_difference_hex,min_ddt_v2,keys_above_min_ddt_v2,property\n"
              : "fixed_input_difference_hex,fixed_input_difference_weight,output_difference_hex,total_zero_ddt_cells,property\n",
          output);
}

static void simon32_dl_sweep_write_ddt_v2_entry(FILE* output,
                                                 const simon32_dl_sweep_options_t* options,
                                                 const discovery_v2_entry_t* entry,
                                                 size_t rank) {
    simon32_dl_sweep_write_aux_prefix(output, options);
    fprintf(output,
            "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,ddt_divisible_by_2_power_all_tested_keys\n",
            entry->fixed_mask, simon32_exact_hamming_weight(entry->fixed_mask), rank,
            entry->free_mask, entry->min_walsh_v2, entry->keys_above_min_v2);
}

static void simon32_dl_sweep_write_ddt_zero_entry(FILE* output,
                                                   const simon32_dl_sweep_options_t* options,
                                                   const discovery_v2_entry_t* entry,
                                                   uint64_t total_zero_count) {
    simon32_dl_sweep_write_aux_prefix(output, options);
    fprintf(output,
            "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%" PRIu64 ",DDT_all_tested_keys_exact_zero\n",
            entry->fixed_mask, simon32_exact_hamming_weight(entry->fixed_mask),
            entry->free_mask, total_zero_count);
}

static void simon32_dl_sweep_collect_ddt_auxiliary(
    const simon32_dl_sweep_options_t* options,
    uint32_t input_difference,
    size_t key_count,
    const uint64_t* ddt_zero_survivors,
    const uint8_t* ddt_min_v2,
    const uint8_t* ddt_key_count_at_min_v2,
    size_t spectrum_length,
    discovery_v2_entry_t* ddt_v2_entries,
    size_t* ddt_v2_entry_count,
    discovery_v2_entry_t* ddt_zero_entries,
    size_t* ddt_zero_entry_count,
    uint64_t* ddt_total_zero_count) {
    if (ddt_min_v2 != NULL) {
        size_t output_difference;

        for (output_difference = 1u; output_difference < spectrum_length; ++output_difference) {
            if (ddt_min_v2[output_difference] != DISCOVERY_V2_UNSEEN) {
                const discovery_v2_entry_t candidate = {
                    input_difference,
                    (uint32_t)output_difference,
                    ddt_min_v2[output_difference],
                    (uint8_t)(key_count - ddt_key_count_at_min_v2[output_difference])
                };

                discovery_v2_insert_top(ddt_v2_entries, ddt_v2_entry_count, options->ddt_top_k, candidate);
            }
        }
    }
    discovery_zero_collect_top(ddt_zero_survivors, spectrum_length, input_difference,
                               ddt_zero_entries, ddt_zero_entry_count, options->ddt_top_k,
                               ddt_total_zero_count);
}

static int simon32_dl_sweep_parse_options(int argc,
                                          char** argv,
                                          simon32_dl_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->ddt_top_k = 256u;
    options->selector_max_weight = 2u;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    options->histogram_mode = SIMON32_EXACT_GPU_DL_HISTOGRAM_AUTO;
    options->tail_fraction = 0.20;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) {
            simon32_dl_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !speck32_sweep_parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 32].\n");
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
        if (strcmp(arg, "--ddt-v2-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --ddt-v2-csv-output expects a path.\n");
                return -1;
            }
            options->ddt_v2_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--ddt-zero-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --ddt-zero-csv-output expects a path.\n");
                return -1;
            }
            options->ddt_zero_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--ddt-top") == 0) {
            if (++index >= argc ||
                !speck32_sweep_parse_unsigned_size(argv[index], &options->ddt_top_k) ||
                options->ddt_top_k == 0u) {
                fprintf(stderr, "Error: --ddt-top expects a positive integer.\n");
                return -1;
            }
            options->ddt_top_is_set = true;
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
        if (strcmp(arg, "--dl-histogram-mode") == 0) {
            if (++index >= argc ||
                !simon32_dl_sweep_parse_histogram_mode(argv[index], &options->histogram_mode)) {
                fprintf(stderr, "Error: --dl-histogram-mode expects auto, pair, or direct.\n");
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
                !simon32_dl_sweep_parse_discovery_mode(argv[index], &options->discovery_mode)) {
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
    if (options->csv_output_path == NULL && options->v2_top_is_set &&
        options->v2_csv_output_path == NULL) {
        fprintf(stderr, "Error: --v2-top without --csv-output requires --v2-csv-output.\n");
        return -1;
    }
    if (options->csv_output_path == NULL && options->zc_csv_output_path == NULL &&
        options->v2_csv_output_path == NULL &&
        options->ddt_v2_csv_output_path == NULL && options->ddt_zero_csv_output_path == NULL) {
        fprintf(stderr, "Error: request ranking with --csv-output, ZC with --zc-csv-output, Walsh-v2 with --v2-csv-output, or pre-FWHT DDT discovery with --ddt-v2-csv-output/--ddt-zero-csv-output.\n");
        return -1;
    }
    if (options->ddt_top_is_set && options->ddt_v2_csv_output_path == NULL &&
        options->ddt_zero_csv_output_path == NULL) {
        fprintf(stderr, "Error: --ddt-top has no effect without --ddt-v2-csv-output or --ddt-zero-csv-output.\n");
        return -1;
    }
    if ((options->ddt_v2_csv_output_path != NULL || options->ddt_zero_csv_output_path != NULL) &&
        options->histogram_mode == SIMON32_EXACT_GPU_DL_HISTOGRAM_DIRECT) {
        fprintf(stderr,
                "Error: --dl-histogram-mode direct does not support DDT auxiliary output; use auto or pair.\n");
        return -1;
    }
    if (options->selectors_file_path != NULL && options->selector_weight_is_set) {
        fprintf(stderr, "Error: choose exactly one of --selectors-file or --selector-weight.\n");
        return -1;
    }
    if (!simon32_exact_rounds_supported(options->rounds)) {
        fprintf(stderr, "Error: --rounds must be in [1, 32].\n");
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
    if (options->csv_output_path != NULL && options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE &&
        (!options->key_count_is_set || options->key_count < 2u)) {
        fprintf(stderr, "Error: --discovery-mode stable requires --num-keys of at least 2.\n");
        return -1;
    }
    if (options->tail_fraction_is_set && !simon32_dl_sweep_is_lower_tail(options)) {
        fputs("Error: --tail-fraction requires --discovery-mode lower-tail.\n", stderr);
        return -1;
    }
    if (simon32_dl_sweep_is_lower_tail(options) &&
        (options->csv_output_path == NULL || !options->key_count_is_set)) {
        fputs("Error: --discovery-mode lower-tail requires --csv-output and --num-keys.\n", stderr);
        return -1;
    }

    return 0;
}

static fwht_status_t simon32_dl_sweep_build_codebook(const simon32_dl_sweep_options_t* options,
                                                      const simon32_exact_key_t* schedule,
                                                      uint32_t* codebook,
                                                      size_t codebook_length) {
    const bool use_gpu = options->backend == FWHT_BACKEND_GPU ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    if (use_gpu) {
        return simon32_exact_gpu_build_forward_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device);
    }
    return simon32_exact_build_forward_codebook(schedule, codebook, codebook_length);
}

static size_t simon32_dl_sweep_enumerate_selectors(unsigned int max_weight,
                                                    uint32_t* out_differences,
                                                    size_t capacity) {
    size_t selector_count = 0u;

    if (max_weight == 1u) {
        for (unsigned int bit = 0u; bit < SIMON32_EXACT_BLOCK_BITS; ++bit) {
            if (out_differences != NULL && selector_count < capacity) {
                out_differences[selector_count] = UINT32_C(1) << bit;
            }
            ++selector_count;
        }
        return selector_count;
    }
    return simon32_exact_enumerate_hamming_weight_one_two(out_differences, capacity);
}

static void simon32_dl_sweep_write_gpu_rows(
    FILE* output,
    const simon32_dl_sweep_options_t* options,
    const uint32_t* input_differences,
    const simon32_exact_top_entry_t* top_entries,
    size_t chunk_size) {
    const bool use_rms = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    const bool use_lower_tail = simon32_dl_sweep_is_lower_tail(options);
    const char* metric_name = use_lower_tail ? "lower_tail_mean_abs" :
        use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "coefficient";
    char key_hex[32] = "";
    char key_count[32] = "";
    char seed_hex[32] = "";

    if (options->key_is_set) {
        snprintf(key_hex, sizeof(key_hex), "0x%016" PRIx64, options->key);
    } else {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
    }
    for (size_t chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const simon32_exact_top_entry_t* entries = top_entries + chunk_index * options->top_k;
        const uint32_t input_difference = input_differences[chunk_index];

        for (size_t rank = 0u; rank < options->top_k && entries[rank].score >= 0.0; ++rank) {
            char metric[64];
            char absolute[64];
            char mean_absolute[64] = "";
            char stddev_absolute[64] = "";

            speck32_sweep_format_abs_power_of_two(entries[rank].value, absolute, sizeof(absolute));
            if (use_rms || use_lower_tail) {
                strncpy(metric, absolute, sizeof(metric));
                metric[sizeof(metric) - 1u] = '\0';
            } else {
                speck32_sweep_format_signed_power_of_two(entries[rank].value, metric, sizeof(metric));
            }
            if (use_lower_tail) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,%.17g,%zu,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        key_count, seed_hex, simon32_dl_sweep_discovery_mode_name(options),
                        options->key_count, options->tail_fraction, options->tail_key_count,
                        input_difference, simon32_exact_hamming_weight(input_difference),
                        rank + 1u, entries[rank].mask, metric_name, metric, absolute);
            } else if (use_stable) {
                speck32_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                       mean_absolute,
                                                       sizeof(mean_absolute));
                speck32_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                       stddev_absolute,
                                                       sizeof(stddev_absolute));
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        key_count, seed_hex, simon32_dl_sweep_discovery_mode_name(options),
                        options->key_count, input_difference,
                        simon32_exact_hamming_weight(input_difference), rank + 1u, entries[rank].mask,
                        metric_name, metric, absolute, mean_absolute, stddev_absolute);
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds, simon32_dl_sweep_key_mode_name(options), key_hex,
                        key_count, seed_hex, input_difference,
                        simon32_exact_hamming_weight(input_difference), rank + 1u, entries[rank].mask,
                        metric_name, metric, absolute);
            }
        }
    }
}

static void simon32_dl_sweep_collect_gpu_zc(FILE* output,
                                             const simon32_dl_sweep_options_t* options,
                                             uint32_t input_difference,
                                             const uint64_t* zero_survivors,
                                             size_t spectrum_length) {
    for (size_t output_mask = 1u; output_mask < spectrum_length; ++output_mask) {
        if ((zero_survivors[output_mask >> 6u] &
             (UINT64_C(1) << (output_mask & 63u))) != 0u) {
            simon32_dl_sweep_write_zc_entry(output, options, input_difference,
                                             (uint32_t)output_mask);
        }
    }
}

static void simon32_dl_sweep_collect_gpu_v2(const simon32_dl_sweep_options_t* options,
                                             size_t key_count,
                                             const simon32_exact_v2_entry_t* gpu_entries,
                                             discovery_v2_entry_t* entries,
                                             size_t* entry_count) {
    for (size_t index = 0u; index < options->v2_top_k; ++index) {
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

static void simon32_dl_sweep_collect_gpu_ddt_v2(const simon32_dl_sweep_options_t* options,
                                                size_t key_count,
                                                const simon32_exact_v2_entry_t* gpu_entries,
                                                discovery_v2_entry_t* entries,
                                                size_t* entry_count) {
    for (size_t index = 0u; index < options->ddt_top_k; ++index) {
        if (gpu_entries[index].min_walsh_v2 != UINT8_MAX) {
            const discovery_v2_entry_t candidate = {
                gpu_entries[index].fixed_mask,
                gpu_entries[index].free_mask,
                gpu_entries[index].min_walsh_v2,
                (uint8_t)(key_count - gpu_entries[index].key_count_at_min_v2)
            };
            discovery_v2_insert_top(entries, entry_count, options->ddt_top_k, candidate);
        }
    }
}

static void simon32_dl_sweep_collect_gpu_ddt_zero(
    const simon32_dl_sweep_options_t* options,
    const simon32_exact_zero_entry_t* gpu_entries,
    size_t entry_count,
    uint64_t total_zero_count,
    discovery_v2_entry_t* entries,
    size_t* retained_entry_count,
    uint64_t* total_count) {
    *total_count += total_zero_count;
    entry_count = total_zero_count < entry_count ? (size_t)total_zero_count : entry_count;
    for (size_t index = 0u; index < entry_count && *retained_entry_count < options->ddt_top_k; ++index) {
        if (gpu_entries[index].reserved == 0u) {
            continue;
        }
        entries[*retained_entry_count].fixed_mask = gpu_entries[index].fixed_mask;
        entries[*retained_entry_count].free_mask = gpu_entries[index].free_mask;
        entries[*retained_entry_count].min_walsh_v2 = 0u;
        entries[*retained_entry_count].keys_above_min_v2 = 0u;
        ++*retained_entry_count;
    }
}

static int simon32_dl_sweep_run_gpu(const simon32_dl_sweep_options_t* options,
                                    const uint32_t* input_differences,
                                    size_t selector_count,
                                    size_t spectrum_length,
                                    size_t key_count,
                                    bool use_ranking,
                                    bool use_zc,
                                    bool use_walsh_v2,
                                    bool use_ddt_v2,
                                    bool use_ddt_zero) {
    simon32_exact_gpu_context_t* gpu_context = NULL;
    simon32_exact_top_entry_t* top_entries = NULL;
    simon32_exact_v2_entry_t* gpu_v2_entries = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    simon32_exact_v2_entry_t* gpu_ddt_v2_entries = NULL;
    simon32_exact_zero_entry_t* gpu_ddt_zero_entries = NULL;
    uint64_t* gpu_ddt_zero_counts = NULL;
    discovery_v2_entry_t* ddt_v2_entries = NULL;
    discovery_v2_entry_t* ddt_zero_entries = NULL;
    uint64_t* master_keys = NULL;
    uint64_t* zero_survivors = NULL;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    FILE* ddt_v2_output = NULL;
    FILE* ddt_zero_output = NULL;
    char* temporary_zc_output = NULL;
    char* temporary_v2_output = NULL;
    char* temporary_ddt_v2_output = NULL;
    char* temporary_ddt_zero_output = NULL;
    uint64_t random_state = options->seed;
    const size_t zero_words_per_selector = (spectrum_length + 63u) / 64u;
    const bool use_ddt = use_ddt_v2 || use_ddt_zero;
    const bool use_auxiliary = use_zc || use_walsh_v2;
    size_t v2_entry_count = 0u;
    size_t ddt_v2_entry_count = 0u;
    size_t ddt_zero_entry_count = 0u;
    uint64_t ddt_total_zero_count = 0u;
    int result = 1;

    output = use_ranking ? fopen(options->csv_output_path, "w") : tmpfile();
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open ranking output (%s).\n", strerror(errno));
        return 1;
    }
    if (use_ranking) {
        simon32_dl_sweep_write_csv_header(output, options);
    }
    master_keys = (uint64_t*)malloc(key_count * sizeof(*master_keys));
    top_entries = (simon32_exact_top_entry_t*)malloc(
        options->chunk_size * options->top_k * sizeof(*top_entries));
    if (use_zc) {
        zero_survivors = (uint64_t*)malloc(options->chunk_size * zero_words_per_selector *
                                            sizeof(*zero_survivors));
    }
    if (use_walsh_v2) {
        gpu_v2_entries = (simon32_exact_v2_entry_t*)malloc(options->v2_top_k *
                                                            sizeof(*gpu_v2_entries));
        v2_entries = (discovery_v2_entry_t*)malloc(options->v2_top_k * sizeof(*v2_entries));
    }
    if (use_ddt_v2) {
        gpu_ddt_v2_entries = (simon32_exact_v2_entry_t*)malloc(
            options->ddt_top_k * sizeof(*gpu_ddt_v2_entries));
        ddt_v2_entries = (discovery_v2_entry_t*)malloc(options->ddt_top_k * sizeof(*ddt_v2_entries));
    }
    if (use_ddt_zero) {
        gpu_ddt_zero_entries = (simon32_exact_zero_entry_t*)malloc(
            options->chunk_size * options->ddt_top_k * sizeof(*gpu_ddt_zero_entries));
        gpu_ddt_zero_counts = (uint64_t*)malloc(options->chunk_size * sizeof(*gpu_ddt_zero_counts));
        ddt_zero_entries = (discovery_v2_entry_t*)malloc(options->ddt_top_k * sizeof(*ddt_zero_entries));
    }
    if (master_keys == NULL || top_entries == NULL ||
        (use_zc && zero_survivors == NULL) ||
        (use_walsh_v2 && (gpu_v2_entries == NULL || v2_entries == NULL)) ||
        (use_ddt_v2 && (gpu_ddt_v2_entries == NULL || ddt_v2_entries == NULL)) ||
        (use_ddt_zero && (gpu_ddt_zero_entries == NULL || gpu_ddt_zero_counts == NULL ||
                          ddt_zero_entries == NULL))) {
        fputs("Error: unable to allocate GPU sweep control state.\n", stderr);
        goto cleanup;
    }
    for (size_t key_index = 0u; key_index < key_count; ++key_index) {
        master_keys[key_index] = options->key_is_set ? options->key :
            speck32_sweep_splitmix64_next(&random_state);
    }
    if (use_zc) {
        temporary_zc_output = speck32_sweep_temporary_output_path(options->zc_csv_output_path);
        if (temporary_zc_output == NULL || (zc_output = fopen(temporary_zc_output, "w")) == NULL) {
            fprintf(stderr, "Error: unable to create ZC CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
        simon32_dl_sweep_write_aux_header(zc_output, options, false);
    }
    if (use_walsh_v2) {
        temporary_v2_output = speck32_sweep_temporary_output_path(options->v2_csv_output_path);
        if (temporary_v2_output == NULL || (v2_output = fopen(temporary_v2_output, "w")) == NULL) {
            fprintf(stderr, "Error: unable to create Walsh-v2 CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
        simon32_dl_sweep_write_aux_header(v2_output, options, true);
    }
    if (use_ddt_v2) {
        temporary_ddt_v2_output = speck32_sweep_temporary_output_path(options->ddt_v2_csv_output_path);
        if (temporary_ddt_v2_output == NULL ||
            (ddt_v2_output = fopen(temporary_ddt_v2_output, "w")) == NULL) {
            fprintf(stderr, "Error: unable to create GPU DDT-v2 CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
        simon32_dl_sweep_write_ddt_aux_header(ddt_v2_output, options, true);
    }
    if (use_ddt_zero) {
        temporary_ddt_zero_output = speck32_sweep_temporary_output_path(options->ddt_zero_csv_output_path);
        if (temporary_ddt_zero_output == NULL ||
            (ddt_zero_output = fopen(temporary_ddt_zero_output, "w")) == NULL) {
            fprintf(stderr, "Error: unable to create GPU DDT-zero CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
        simon32_dl_sweep_write_ddt_aux_header(ddt_zero_output, options, false);
    }
    gpu_context = simon32_exact_gpu_context_create(spectrum_length,
                                                    options->chunk_size,
                                                    options->top_k,
                                                    options->gpu_device);
    if (gpu_context == NULL) {
        fputs("Error: unable to create the SIMON GPU sweep context.\n", stderr);
        goto cleanup;
    }
    for (size_t chunk_start = 0u; chunk_start < selector_count; chunk_start += options->chunk_size) {
        const size_t current_chunk = selector_count - chunk_start < options->chunk_size
            ? selector_count - chunk_start : options->chunk_size;
        fwht_status_t status;

        fprintf(stderr, "[input-difference %zu-%zu/%zu]\n",
                chunk_start + 1u, chunk_start + current_chunk, selector_count);
        if (use_auxiliary || use_ddt) {
            status = simon32_exact_gpu_dl_sweep_chunk_aux_ddt(
                gpu_context, options->rounds, master_keys, key_count,
                input_differences + chunk_start, current_chunk, options->use_codebook,
                (simon32_exact_discovery_mode_t)options->discovery_mode,
                simon32_dl_sweep_is_lower_tail(options) ? options->tail_key_count : 0u,
                options->top_k, top_entries,
                use_auxiliary ? zero_survivors : NULL,
                (use_auxiliary || use_ddt_zero) ? zero_words_per_selector : 0u,
                use_auxiliary ? options->v2_top_k : 0u,
                use_auxiliary ? gpu_v2_entries : NULL,
                use_ddt_v2 ? 1 : 0, use_ddt_zero ? 1 : 0, options->ddt_top_k,
                gpu_ddt_v2_entries, gpu_ddt_zero_entries, gpu_ddt_zero_counts,
                options->histogram_mode);
            if (status == FWHT_SUCCESS) {
                if (use_zc) {
                    for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                        simon32_dl_sweep_collect_gpu_zc(
                            zc_output, options, input_differences[chunk_start + chunk_index],
                            zero_survivors + chunk_index * zero_words_per_selector, spectrum_length);
                    }
                }
                if (use_walsh_v2) {
                    simon32_dl_sweep_collect_gpu_v2(options, key_count, gpu_v2_entries,
                                                    v2_entries, &v2_entry_count);
                }
                if (use_ddt_v2) {
                    simon32_dl_sweep_collect_gpu_ddt_v2(options, key_count, gpu_ddt_v2_entries,
                                                        ddt_v2_entries, &ddt_v2_entry_count);
                }
                if (use_ddt_zero) {
                    for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                        simon32_dl_sweep_collect_gpu_ddt_zero(
                            options,
                            gpu_ddt_zero_entries + chunk_index * options->ddt_top_k,
                            options->ddt_top_k,
                            gpu_ddt_zero_counts[chunk_index],
                            ddt_zero_entries,
                            &ddt_zero_entry_count,
                            &ddt_total_zero_count);
                    }
                }
            }
        } else if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE) {
            status = simon32_exact_gpu_dl_discovery_chunk_stable(
                gpu_context, options->rounds, master_keys, key_count,
                input_differences + chunk_start, current_chunk, options->use_codebook,
                options->top_k, top_entries);
        } else if (simon32_dl_sweep_is_lower_tail(options)) {
            status = simon32_exact_gpu_dl_discovery_chunk_lower_tail(
                gpu_context, options->rounds, master_keys, key_count,
                input_differences + chunk_start, current_chunk, options->use_codebook,
                options->tail_key_count, options->top_k, top_entries);
        } else {
            status = simon32_exact_gpu_dl_sweep_chunk_topk(
                gpu_context, options->rounds, master_keys, key_count,
                input_differences + chunk_start, current_chunk, options->use_codebook,
                options->top_k, top_entries);
        }

        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU differential-linear sweep failed: %s.\n",
                    fwht_error_string(status));
            goto cleanup;
        }
        if (use_ranking) {
            simon32_dl_sweep_write_gpu_rows(output, options,
                                             input_differences + chunk_start,
                                             top_entries, current_chunk);
        }
    }
    if (use_walsh_v2) {
        for (size_t rank = 0u; rank < v2_entry_count; ++rank) {
            simon32_dl_sweep_write_v2_entry(v2_output, options, v2_entries + rank, rank + 1u);
        }
    }
    if (zc_output != NULL) {
        fclose(zc_output);
        zc_output = NULL;
        if (rename(temporary_zc_output, options->zc_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize ZC CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
    }
    if (v2_output != NULL) {
        fclose(v2_output);
        v2_output = NULL;
        if (rename(temporary_v2_output, options->v2_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize Walsh-v2 CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
    }
    if (use_ddt_v2) {
        for (size_t rank = 0u; rank < ddt_v2_entry_count; ++rank) {
            simon32_dl_sweep_write_ddt_v2_entry(ddt_v2_output, options, ddt_v2_entries + rank, rank + 1u);
        }
    }
    if (use_ddt_zero) {
        for (size_t index = 0u; index < ddt_zero_entry_count; ++index) {
            simon32_dl_sweep_write_ddt_zero_entry(ddt_zero_output, options, ddt_zero_entries + index,
                                                  ddt_total_zero_count);
        }
    }
    if (ddt_v2_output != NULL) {
        fclose(ddt_v2_output);
        ddt_v2_output = NULL;
        if (rename(temporary_ddt_v2_output, options->ddt_v2_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize GPU DDT-v2 CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
    }
    if (ddt_zero_output != NULL) {
        fclose(ddt_zero_output);
        ddt_zero_output = NULL;
        if (rename(temporary_ddt_zero_output, options->ddt_zero_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize GPU DDT-zero CSV output (%s).\n", strerror(errno));
            goto cleanup;
        }
    }
    result = 0;

cleanup:
    if (gpu_context != NULL) simon32_exact_gpu_context_destroy(gpu_context);
    if (zc_output != NULL) fclose(zc_output);
    if (v2_output != NULL) fclose(v2_output);
    if (ddt_v2_output != NULL) fclose(ddt_v2_output);
    if (ddt_zero_output != NULL) fclose(ddt_zero_output);
    if (temporary_zc_output != NULL && result != 0) remove(temporary_zc_output);
    if (temporary_v2_output != NULL && result != 0) remove(temporary_v2_output);
    if (temporary_ddt_v2_output != NULL && result != 0) remove(temporary_ddt_v2_output);
    if (temporary_ddt_zero_output != NULL && result != 0) remove(temporary_ddt_zero_output);
    free(temporary_v2_output);
    free(temporary_zc_output);
    free(temporary_ddt_v2_output);
    free(temporary_ddt_zero_output);
    free(v2_entries);
    free(gpu_v2_entries);
    free(ddt_v2_entries);
    free(gpu_ddt_v2_entries);
    free(ddt_zero_entries);
    free(gpu_ddt_zero_entries);
    free(gpu_ddt_zero_counts);
    free(zero_survivors);
    free(top_entries);
    free(master_keys);
    fclose(output);
    return result;
}

int main(int argc, char** argv) {
    simon32_dl_sweep_options_t options;
    simon32_exact_key_t schedule;
    fwht_context_t* ctx = NULL;
    fwht_config_t config;
    fwht_status_t status;
    uint32_t* input_differences = NULL;
    uint32_t* codebook = NULL;
    uint64_t* master_keys = NULL;
    double* spectra = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    speck32_sweep_top_entry_t* entries = NULL;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    uint64_t* ddt_zero_survivors = NULL;
    uint8_t* ddt_min_v2 = NULL;
    uint8_t* ddt_key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* ddt_v2_entries = NULL;
    discovery_v2_entry_t* ddt_zero_entries = NULL;
    FILE* ddt_v2_output = NULL;
    FILE* ddt_zero_output = NULL;
    char* temporary_ddt_v2_csv_output = NULL;
    char* temporary_ddt_zero_csv_output = NULL;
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
    size_t ddt_v2_entry_count = 0u;
    size_t ddt_zero_entry_count = 0u;
    uint64_t ddt_total_zero_count = 0u;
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
    bool use_multi_key_processing;
    bool use_ranking;
    bool use_zc;
    bool use_walsh_v2;
    bool use_discovery;
    bool use_ddt_v2;
    bool use_ddt_zero;
    bool use_ddt;
    bool use_gpu_pipeline;

    parse_status = simon32_dl_sweep_parse_options(argc, argv, &options);
    if (parse_status > 0) {
        return 0;
    }
    if (parse_status < 0) {
        simon32_dl_sweep_print_usage(argv[0]);
        return 1;
    }

    if (!speck32_sweep_prepare_random_seed(options.key_count_is_set, options.seed_is_set, &options.seed)) {
        return 1;
    }
    if (options.key_count_is_set) {
        options.seed_is_set = true;
    }

    use_ranking = options.csv_output_path != NULL;
    use_zc = options.zc_csv_output_path != NULL;
    use_walsh_v2 = options.v2_csv_output_path != NULL || options.v2_top_is_set;
    use_discovery = use_zc || use_walsh_v2;
    use_ddt_v2 = options.ddt_v2_csv_output_path != NULL;
    use_ddt_zero = options.ddt_zero_csv_output_path != NULL;
    use_ddt = use_ddt_v2 || use_ddt_zero;
    use_gpu_pipeline = options.backend == FWHT_BACKEND_GPU ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    if (use_walsh_v2) {
        if (options.v2_csv_output_path == NULL) {
            default_v2_csv_output = speck32_sweep_default_derived_csv_output(options.csv_output_path,
                                                                               "_v2_top.csv");
            if (default_v2_csv_output == NULL) {
                return 1;
            }
            options.v2_csv_output_path = default_v2_csv_output;
        }
    }
    if ((use_ranking && use_zc && strcmp(options.csv_output_path, options.zc_csv_output_path) == 0) ||
        (use_ranking && use_walsh_v2 && strcmp(options.csv_output_path, options.v2_csv_output_path) == 0) ||
        (use_zc && use_walsh_v2 && strcmp(options.zc_csv_output_path, options.v2_csv_output_path) == 0) ||
        (use_ranking && use_ddt_v2 && strcmp(options.csv_output_path, options.ddt_v2_csv_output_path) == 0) ||
        (use_ranking && use_ddt_zero && strcmp(options.csv_output_path, options.ddt_zero_csv_output_path) == 0) ||
        (use_zc && use_ddt_v2 && strcmp(options.zc_csv_output_path, options.ddt_v2_csv_output_path) == 0) ||
        (use_zc && use_ddt_zero && strcmp(options.zc_csv_output_path, options.ddt_zero_csv_output_path) == 0) ||
        (use_walsh_v2 && use_ddt_v2 && strcmp(options.v2_csv_output_path, options.ddt_v2_csv_output_path) == 0) ||
        (use_walsh_v2 && use_ddt_zero && strcmp(options.v2_csv_output_path, options.ddt_zero_csv_output_path) == 0) ||
        (use_ddt_v2 && use_ddt_zero && strcmp(options.ddt_v2_csv_output_path, options.ddt_zero_csv_output_path) == 0)) {
        fputs("Error: requested CSV outputs must name different files.\n", stderr);
        free(default_v2_csv_output);
        return 1;
    }
    if (use_walsh_v2 && options.key_count_is_set && options.key_count > UINT8_MAX) {
        fputs("Error: Walsh-v2 output supports at most 255 tested keys.\n", stderr);
        free(default_v2_csv_output);
        return 1;
    }
    if (use_ddt_v2 && options.key_count_is_set && options.key_count > UINT8_MAX) {
        fputs("Error: DDT-v2 output supports at most 255 tested keys.\n", stderr);
        free(default_v2_csv_output);
        return 1;
    }

    if (options.selectors_file_path != NULL) {
        input_differences = speck32_sweep_read_selectors_file(options.selectors_file_path, &selector_count);
        if (input_differences == NULL) {
            fprintf(stderr, "Error: unable to read a nonempty selector list from '%s'.\n",
                    options.selectors_file_path);
            free(default_v2_csv_output);
            return 1;
        }
    } else {
        selector_count = options.selector_max_weight == 1u
            ? SIMON32_EXACT_BLOCK_BITS
            : simon32_exact_hamming_weight_one_two_count();
    }
    spectrum_length = simon32_exact_domain_size();
    spectrum_bytes = simon32_exact_required_spectrum_bytes();
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    use_stable = use_ranking && options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    use_lower_tail = use_ranking && simon32_dl_sweep_is_lower_tail(&options);
    use_rms = use_ranking && options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS &&
        effective_key_count > 1u;
    if (use_lower_tail) {
        const double requested_tail = ceil(options.tail_fraction * (double)effective_key_count);

        if (!isfinite(requested_tail) || requested_tail < 1.0 ||
            requested_tail > (double)effective_key_count) {
            fputs("Error: lower-tail key count is invalid.\n", stderr);
            free(default_v2_csv_output);
            return 1;
        }
        options.tail_key_count = (size_t)requested_tail;
        if (options.tail_key_count > SIZE_MAX / spectrum_length ||
            options.tail_key_count * spectrum_length > SIZE_MAX / sizeof(float)) {
            fputs("Error: lower-tail aggregation memory calculation overflowed.\n", stderr);
            free(default_v2_csv_output);
            return 1;
        }
    }
    use_multi_key_aggregation = use_rms || use_stable || use_lower_tail;
    use_multi_key_processing = effective_key_count > 1u || use_lower_tail;
    accumulator_bytes = use_lower_tail
        ? options.tail_key_count * spectrum_length * sizeof(float)
        : use_multi_key_aggregation ? spectrum_bytes : 0u;
    zero_words_per_selector = (spectrum_length + 63u) / 64u;
    if (use_discovery || use_ddt) {
        if ((use_zc && zero_words_per_selector > SIZE_MAX / sizeof(*zero_survivors)) ||
            (use_walsh_v2 && (spectrum_length > SIZE_MAX / (2u * sizeof(*min_walsh_v2)) ||
                              options.v2_top_k > SIZE_MAX / sizeof(*v2_entries))) ||
            (use_ddt_zero && zero_words_per_selector > SIZE_MAX / sizeof(*ddt_zero_survivors)) ||
            (use_ddt_v2 && (spectrum_length > SIZE_MAX / (2u * sizeof(*ddt_min_v2)) ||
                            options.ddt_top_k > SIZE_MAX / sizeof(*ddt_v2_entries))) ||
            (use_ddt_zero && options.ddt_top_k > SIZE_MAX / sizeof(*ddt_zero_entries))) {
            fputs("Error: auxiliary discovery memory calculation overflowed.\n", stderr);
            free(default_v2_csv_output);
            return 1;
        }
        if (use_zc) {
            auxiliary_per_selector_bytes += zero_words_per_selector * sizeof(*zero_survivors);
        }
        if (use_walsh_v2) {
            auxiliary_per_selector_bytes += 2u * spectrum_length * sizeof(*min_walsh_v2);
        }
        if (use_ddt_zero) {
            auxiliary_per_selector_bytes += zero_words_per_selector * sizeof(*ddt_zero_survivors);
        }
        if (use_ddt_v2) {
            auxiliary_per_selector_bytes += 2u * spectrum_length * sizeof(*ddt_min_v2);
        }
    }
    selector_bytes = spectrum_bytes + accumulator_bytes + auxiliary_per_selector_bytes;
    codebook_bytes = options.use_codebook ? simon32_exact_required_codebook_bytes() : 0u;
    options.chunk_size = (options.requested_chunk_size != 0u)
        ? options.requested_chunk_size
        : speck32_sweep_choose_auto_chunk_size(selector_count,
                                               selector_bytes,
                                               codebook_bytes + (use_walsh_v2
                                                                     ? options.v2_top_k * sizeof(*v2_entries)
                                                                     : 0u) +
                                                   (use_ddt_v2 ? options.ddt_top_k * sizeof(*ddt_v2_entries) : 0u) +
                                                   (use_ddt_zero ? options.ddt_top_k * sizeof(*ddt_zero_entries) : 0u),
                                               SIMON32_DL_SWEEP_AUTO_CHUNK_CAP);
    if (options.requested_chunk_size == 0u &&
        (options.backend == FWHT_BACKEND_GPU ||
         (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu())) &&
        options.chunk_size > 1u) {
        options.chunk_size = 1u;
    }
    if (options.chunk_size > selector_count) {
        options.chunk_size = selector_count;
    }
    if (use_gpu_pipeline && options.use_codebook && options.chunk_size == 1u) {
        fputs("Note: disabling --codebook for a GPU chunk of one selector; it cannot be reused.\n", stderr);
        options.use_codebook = false;
        codebook_bytes = 0u;
    }

    auxiliary_bytes = (use_discovery || use_ddt)
        ? options.chunk_size * auxiliary_per_selector_bytes +
            (use_walsh_v2 ? options.v2_top_k * sizeof(*v2_entries) : 0u) +
            (use_ddt_v2 ? options.ddt_top_k * sizeof(*ddt_v2_entries) : 0u) +
            (use_ddt_zero ? options.ddt_top_k * sizeof(*ddt_zero_entries) : 0u)
        : 0u;
    total_bytes = (uint64_t)options.chunk_size * (uint64_t)selector_bytes +
        (uint64_t)codebook_bytes + (use_walsh_v2 ? options.v2_top_k * sizeof(*v2_entries) : 0u) +
        (use_ddt_v2 ? options.ddt_top_k * sizeof(*ddt_v2_entries) : 0u) +
        (use_ddt_zero ? options.ddt_top_k * sizeof(*ddt_zero_entries) : 0u);
    physical_memory_bytes = speck32_sweep_detect_physical_memory_bytes();

    simon32_dl_sweep_print_plan(&options,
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
                "Refusing to run without --force because the exact Simon32 differential-linear sweep needs huge buffers.\n");
        return 2;
    }
    if (!use_gpu_pipeline && physical_memory_bytes != 0u &&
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
        input_differences = (uint32_t*)malloc(selector_count * sizeof(*input_differences));
        if (input_differences == NULL) {
            fprintf(stderr, "Error: unable to allocate the input-difference list (%s).\n", strerror(errno));
            return 1;
        }
        if (simon32_dl_sweep_enumerate_selectors(options.selector_max_weight,
                                                  input_differences,
                                                  selector_count) != selector_count) {
            fprintf(stderr, "Error: unable to enumerate the input differences.\n");
            free(input_differences);
            return 1;
        }
    }

    if (use_gpu_pipeline) {
        const int gpu_result = simon32_dl_sweep_run_gpu(&options,
                                                        input_differences,
                                                        selector_count,
                                                        spectrum_length,
                                                        effective_key_count,
                                                        use_ranking,
                                                        use_zc,
                                                        use_walsh_v2,
                                                        use_ddt_v2,
                                                        use_ddt_zero);
        free(input_differences);
        free(default_v2_csv_output);
        return gpu_result;
    }

    spectra = (double*)malloc(options.chunk_size * spectrum_bytes);
    if (spectra == NULL) {
        fprintf(stderr,
                "Error: unable to allocate the chunk spectrum buffer (%.2f GiB, %s).\n",
                speck32_sweep_bytes_to_gib((uint64_t)options.chunk_size * (uint64_t)spectrum_bytes),
                strerror(errno));
        free(input_differences);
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
            free(input_differences);
            return 1;
        }
    }
    if (use_stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_m2_abs));
        if (stable_mean_abs == NULL || stable_m2_abs == NULL) {
            fprintf(stderr, "Error: unable to allocate stable discovery buffers (%s).\n", strerror(errno));
            free(stable_m2_abs); free(stable_mean_abs); free(sum_squared);
            free(spectra); free(input_differences);
            return 1;
        }
    }
    if (use_lower_tail) {
        size_t lower_tail_elements;

        if (options.chunk_size > SIZE_MAX / options.tail_key_count ||
            options.chunk_size * options.tail_key_count > SIZE_MAX / spectrum_length) {
            fputs("Error: lower-tail chunk memory calculation overflowed.\n", stderr);
            free(sum_squared);
            free(spectra);
            free(input_differences);
            return 1;
        }
        lower_tail_elements = options.chunk_size * options.tail_key_count * spectrum_length;
        stable_mean_abs = (float*)malloc(lower_tail_elements * sizeof(*stable_mean_abs));
        if (stable_mean_abs == NULL) {
            fprintf(stderr, "Error: unable to allocate lower-tail discovery buffer (%s).\n", strerror(errno));
            free(sum_squared);
            free(spectra);
            free(input_differences);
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
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(input_differences);
            return 1;
        }
    }

    if (use_ranking) {
        entries = (speck32_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
    }
    if (use_ranking && entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the top-k buffer (%s).\n", strerror(errno));
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(input_differences);
        return 1;
    }

    if (use_zc) {
        zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                            sizeof(*zero_survivors));
    }
    if (use_walsh_v2) {
        min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*min_walsh_v2));
        key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length *
                                                sizeof(*key_count_at_min_v2));
        v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
    }
    if (use_ddt_zero) {
        ddt_zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                                sizeof(*ddt_zero_survivors));
        ddt_zero_entries = (discovery_v2_entry_t*)malloc(options.ddt_top_k * sizeof(*ddt_zero_entries));
    }
    if (use_ddt_v2) {
        ddt_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*ddt_min_v2));
        ddt_key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length *
                                                    sizeof(*ddt_key_count_at_min_v2));
        ddt_v2_entries = (discovery_v2_entry_t*)malloc(options.ddt_top_k * sizeof(*ddt_v2_entries));
    }
    if ((use_zc && zero_survivors == NULL) ||
        (use_walsh_v2 && (min_walsh_v2 == NULL || key_count_at_min_v2 == NULL || v2_entries == NULL)) ||
        (use_ddt_zero && (ddt_zero_survivors == NULL || ddt_zero_entries == NULL)) ||
        (use_ddt_v2 && (ddt_min_v2 == NULL || ddt_key_count_at_min_v2 == NULL || ddt_v2_entries == NULL))) {
        fprintf(stderr, "Error: unable to allocate requested discovery buffers (%s).\n", strerror(errno));
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(ddt_v2_entries);
        free(ddt_zero_entries);
        free(ddt_key_count_at_min_v2);
        free(ddt_min_v2);
        free(ddt_zero_survivors);
        free(entries);
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(input_differences);
        free(default_v2_csv_output);
        return 1;
    }

    output = use_ranking ? fopen(options.csv_output_path, "w") : tmpfile();
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open ranking output (%s).\n", strerror(errno));
        free(entries);
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(input_differences);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(ddt_v2_entries);
        free(ddt_zero_entries);
        free(ddt_key_count_at_min_v2);
        free(ddt_min_v2);
        free(ddt_zero_survivors);
        free(default_v2_csv_output);
        return 1;
    }
    if (use_ranking) {
        simon32_dl_sweep_write_csv_header(output, &options);
    }

    if (options.key_count_is_set) {
        size_t key_index;
        uint64_t random_state = options.seed;

        master_keys = (uint64_t*)malloc(effective_key_count * sizeof(*master_keys));
        if (master_keys == NULL) {
            fprintf(stderr, "Error: unable to allocate the master-key list (%s).\n", strerror(errno));
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(input_differences);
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
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(input_differences);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(ddt_v2_entries);
        free(ddt_zero_entries);
        free(ddt_key_count_at_min_v2);
        free(ddt_min_v2);
        free(ddt_zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }

    if (use_zc) {
        temporary_zc_csv_output = speck32_sweep_temporary_output_path(options.zc_csv_output_path);
    }
    if (use_walsh_v2) {
        temporary_v2_csv_output = speck32_sweep_temporary_output_path(options.v2_csv_output_path);
    }
    if (use_ddt_v2) {
        temporary_ddt_v2_csv_output = speck32_sweep_temporary_output_path(options.ddt_v2_csv_output_path);
    }
    if (use_ddt_zero) {
        temporary_ddt_zero_csv_output = speck32_sweep_temporary_output_path(options.ddt_zero_csv_output_path);
    }
    if ((use_zc && temporary_zc_csv_output == NULL) ||
        (use_walsh_v2 && temporary_v2_csv_output == NULL) ||
        (use_ddt_v2 && temporary_ddt_v2_csv_output == NULL) ||
        (use_ddt_zero && temporary_ddt_zero_csv_output == NULL)) {
            fprintf(stderr, "Error: unable to allocate temporary auxiliary output paths (%s).\n", strerror(errno));
            free(temporary_ddt_zero_csv_output);
            free(temporary_ddt_v2_csv_output);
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
            free(input_differences);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(ddt_v2_entries);
            free(ddt_zero_entries);
            free(ddt_key_count_at_min_v2);
            free(ddt_min_v2);
            free(ddt_zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
    }
    if (use_zc) {
        zc_output = fopen(temporary_zc_csv_output, "w");
    }
    if (use_walsh_v2) {
        v2_output = fopen(temporary_v2_csv_output, "w");
    }
    if (use_ddt_v2) {
        ddt_v2_output = fopen(temporary_ddt_v2_csv_output, "w");
    }
    if (use_ddt_zero) {
        ddt_zero_output = fopen(temporary_ddt_zero_csv_output, "w");
    }
    if ((use_zc && zc_output == NULL) || (use_walsh_v2 && v2_output == NULL) ||
        (use_ddt_v2 && ddt_v2_output == NULL) || (use_ddt_zero && ddt_zero_output == NULL)) {
            fprintf(stderr, "Error: unable to open auxiliary CSV output (%s).\n", strerror(errno));
            if (ddt_zero_output != NULL) fclose(ddt_zero_output);
            if (ddt_v2_output != NULL) fclose(ddt_v2_output);
            if (v2_output != NULL) fclose(v2_output);
            if (zc_output != NULL) fclose(zc_output);
            remove(temporary_zc_csv_output);
            remove(temporary_v2_csv_output);
            remove(temporary_ddt_v2_csv_output);
            remove(temporary_ddt_zero_csv_output);
            free(temporary_ddt_zero_csv_output);
            free(temporary_ddt_v2_csv_output);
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
            free(input_differences);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(ddt_v2_entries);
            free(ddt_zero_entries);
            free(ddt_key_count_at_min_v2);
            free(ddt_min_v2);
            free(ddt_zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
    }
    if (use_zc) {
        simon32_dl_sweep_write_aux_header(zc_output, &options, false);
    }
    if (use_walsh_v2) {
        simon32_dl_sweep_write_aux_header(v2_output, &options, true);
    }
    if (use_ddt_v2) {
        simon32_dl_sweep_write_ddt_aux_header(ddt_v2_output, &options, true);
    }
    if (use_ddt_zero) {
        simon32_dl_sweep_write_ddt_aux_header(ddt_zero_output, &options, false);
    }

    if (!use_multi_key_processing) {
        const uint64_t master_key = options.key_is_set ? options.key : master_keys[0u];

        if (!simon32_exact_init_key_le64(&schedule, master_key, options.rounds)) {
            fprintf(stderr, "Error: unable to initialize the Simon32 key schedule.\n");
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(input_differences);
            return 1;
        }

        if (options.use_codebook) {
            status = simon32_dl_sweep_build_codebook(&options, &schedule, codebook, spectrum_length);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n", fwht_error_string(status));
                fwht_destroy_context(ctx);
                free(master_keys);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(input_differences);
                return 1;
            }
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;
            size_t chunk_index;

            fprintf(stderr,
                    "[input-difference %zu-%zu/%zu]\n",
                    chunk_start + 1u,
                    chunk_start + current_chunk,
                    selector_count);

            if (use_discovery) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_initialize_discovery(
                        use_zc ? zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_walsh_v2 ? min_walsh_v2 + chunk_index * spectrum_length : NULL,
                        use_walsh_v2 ? key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectrum_length);
                }
            }
            if (use_ddt) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_initialize_discovery(
                        use_ddt_zero ? ddt_zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_ddt_v2 ? ddt_min_v2 + chunk_index * spectrum_length : NULL,
                        use_ddt_v2 ? ddt_key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectrum_length);
                }
            }

            for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                status = simon32_dl_sweep_fill_spectrum(&schedule,
                                                        input_differences[chunk_start + chunk_index],
                                                        codebook,
                                                        spectra + chunk_index * spectrum_length,
                                                        spectrum_length);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: differential-linear analysis failed: %s.\n", fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(input_differences);
                    return 1;
                }
            }

            /* DDT tracking reuses this pre-FWHT histogram in place, before the
             * transform below overwrites spectra with the coefficient spectrum. */
            if (use_ddt) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_update_discovery(
                        use_ddt_zero ? ddt_zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_ddt_v2 ? ddt_min_v2 + chunk_index * spectrum_length : NULL,
                        use_ddt_v2 ? ddt_key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                }
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    simon32_dl_sweep_collect_ddt_auxiliary(
                        &options,
                        input_differences[chunk_start + chunk_index],
                        effective_key_count,
                        use_ddt_zero ? ddt_zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_ddt_v2 ? ddt_min_v2 + chunk_index * spectrum_length : NULL,
                        use_ddt_v2 ? ddt_key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectrum_length,
                        ddt_v2_entries,
                        &ddt_v2_entry_count,
                        ddt_zero_entries,
                        &ddt_zero_entry_count,
                        &ddt_total_zero_count);
                }
            }

            status = use_discovery
                ? speck32_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                : speck32_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: differential-linear FWHT transform failed: %s.\n", fwht_error_string(status));
                fwht_destroy_context(ctx);
                free(master_keys);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(input_differences);
                return 1;
            }

            if (use_discovery) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_update_discovery(
                        use_zc ? zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_walsh_v2 ? min_walsh_v2 + chunk_index * spectrum_length : NULL,
                        use_walsh_v2 ? key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                }
                if (use_ranking) {
                    speck32_sweep_normalize_f64_contiguous(spectra, spectrum_length, current_chunk);
                }
            }

            if (use_ranking) {
                simon32_dl_sweep_write_rows(output,
                                            &options,
                                            input_differences + chunk_start,
                                            spectra,
                                            current_chunk,
                                            spectrum_length,
                                            NULL,
                                            NULL,
                                            entries);
            }
            if (use_discovery) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    simon32_dl_sweep_collect_auxiliary(
                        zc_output,
                        &options,
                        input_differences[chunk_start + chunk_index],
                        effective_key_count,
                        use_zc ? zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_walsh_v2 ? min_walsh_v2 + chunk_index * spectrum_length : NULL,
                        use_walsh_v2 ? key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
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
            } else if (use_lower_tail) {
                for (size_t chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    speck32_sweep_initialize_lower_tail(
                        stable_mean_abs + chunk_index * options.tail_key_count * spectrum_length,
                        options.tail_key_count, spectrum_length);
                }
            }
            if (use_discovery) {
                for (key_index = 0u; key_index < current_chunk; ++key_index) {
                    speck32_sweep_initialize_discovery(
                        use_zc ? zero_survivors + key_index * zero_words_per_selector : NULL,
                        use_walsh_v2 ? min_walsh_v2 + key_index * spectrum_length : NULL,
                        use_walsh_v2 ? key_count_at_min_v2 + key_index * spectrum_length : NULL,
                        spectrum_length);
                }
            }
            if (use_ddt) {
                for (key_index = 0u; key_index < current_chunk; ++key_index) {
                    speck32_sweep_initialize_discovery(
                        use_ddt_zero ? ddt_zero_survivors + key_index * zero_words_per_selector : NULL,
                        use_ddt_v2 ? ddt_min_v2 + key_index * spectrum_length : NULL,
                        use_ddt_v2 ? ddt_key_count_at_min_v2 + key_index * spectrum_length : NULL,
                        spectrum_length);
                }
            }
            fprintf(stderr,
                    "[input-difference %zu-%zu/%zu]\n",
                    chunk_start + 1u,
                    chunk_start + current_chunk,
                    selector_count);

            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                size_t chunk_index;

                if (!simon32_exact_init_key_le64(&schedule, master_keys[key_index], options.rounds)) {
                    fprintf(stderr, "Error: unable to initialize the Simon32 key schedule.\n");
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(input_differences);
                    return 1;
                }

                if (options.use_codebook) {
                    status = simon32_dl_sweep_build_codebook(&options, &schedule, codebook, spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: codebook construction failed: %s.\n", fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        free(master_keys);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(input_differences);
                        return 1;
                    }
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    status = simon32_dl_sweep_fill_spectrum(&schedule,
                                                            input_differences[chunk_start + chunk_index],
                                                            codebook,
                                                            spectra + chunk_index * spectrum_length,
                                                            spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: differential-linear analysis failed: %s.\n", fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        free(master_keys);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(input_differences);
                        return 1;
                    }
                }

                /* DDT tracking reuses this pre-FWHT histogram in place, before the
                 * transform below overwrites spectra with the coefficient spectrum. */
                if (use_ddt) {
                    for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                        speck32_sweep_update_discovery(
                            use_ddt_zero ? ddt_zero_survivors + chunk_index * zero_words_per_selector : NULL,
                            use_ddt_v2 ? ddt_min_v2 + chunk_index * spectrum_length : NULL,
                            use_ddt_v2 ? ddt_key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                            spectra + chunk_index * spectrum_length,
                            spectrum_length);
                    }
                }

                status = (use_discovery || use_stable || use_lower_tail)
                    ? speck32_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                    : speck32_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: differential-linear FWHT transform failed: %s.\n", fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    free(master_keys);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(input_differences);
                    return 1;
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    double* spectrum = spectra + chunk_index * spectrum_length;
                    if (use_discovery) {
                        speck32_sweep_update_discovery(
                            use_zc ? zero_survivors + chunk_index * zero_words_per_selector : NULL,
                            use_walsh_v2 ? min_walsh_v2 + chunk_index * spectrum_length : NULL,
                            use_walsh_v2 ? key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                            spectrum,
                            spectrum_length);
                    }
                    if (use_rms) {
                        if (use_discovery) {
                            speck32_sweep_normalize_f64_contiguous(spectrum, spectrum_length, 1u);
                        }
                        simon32_exact_accumulate_squared_values(sum_squared + chunk_index * spectrum_length,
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
                    simon32_exact_finish_rms(spectra + chunk_index * spectrum_length,
                                             sum_squared + chunk_index * spectrum_length,
                                             spectrum_length,
                                             effective_key_count);
                }
            }

            if (use_ranking) {
                simon32_dl_sweep_write_rows(output,
                                            &options,
                                            input_differences + chunk_start,
                                            spectra,
                                            current_chunk,
                                            spectrum_length,
                                            stable_mean_abs,
                                            stable_m2_abs,
                                            entries);
            }
            if (use_discovery) {
                size_t chunk_index;

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    simon32_dl_sweep_collect_auxiliary(
                        zc_output,
                        &options,
                        input_differences[chunk_start + chunk_index],
                        effective_key_count,
                        use_zc ? zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_walsh_v2 ? min_walsh_v2 + chunk_index * spectrum_length : NULL,
                        use_walsh_v2 ? key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectrum_length,
                        v2_entries,
                        &v2_entry_count);
                }
            }
            if (use_ddt) {
                size_t chunk_index;

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    simon32_dl_sweep_collect_ddt_auxiliary(
                        &options,
                        input_differences[chunk_start + chunk_index],
                        effective_key_count,
                        use_ddt_zero ? ddt_zero_survivors + chunk_index * zero_words_per_selector : NULL,
                        use_ddt_v2 ? ddt_min_v2 + chunk_index * spectrum_length : NULL,
                        use_ddt_v2 ? ddt_key_count_at_min_v2 + chunk_index * spectrum_length : NULL,
                        spectrum_length,
                        ddt_v2_entries,
                        &ddt_v2_entry_count,
                        ddt_zero_entries,
                        &ddt_zero_entry_count,
                        &ddt_total_zero_count);
                }
            }
        }
    }

    if (use_discovery) {
        size_t entry_index;
        int auxiliary_output_error = 0;

        if (use_walsh_v2) {
            for (entry_index = 0u; entry_index < v2_entry_count; ++entry_index) {
                simon32_dl_sweep_write_v2_entry(v2_output, &options, v2_entries + entry_index,
                                                entry_index + 1u);
            }
        }
        if ((use_zc && fclose(zc_output) != 0) || (use_walsh_v2 && fclose(v2_output) != 0) ||
            (use_zc && rename(temporary_zc_csv_output, options.zc_csv_output_path) != 0) ||
            (use_walsh_v2 && rename(temporary_v2_csv_output, options.v2_csv_output_path) != 0)) {
            auxiliary_output_error = 1;
        }
        if (auxiliary_output_error) {
            fprintf(stderr, "Error: unable to finalize auxiliary CSV output (%s).\n", strerror(errno));
            if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
            if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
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
            free(input_differences);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(ddt_v2_entries);
            free(ddt_zero_entries);
            free(ddt_key_count_at_min_v2);
            free(ddt_min_v2);
            free(ddt_zero_survivors);
            free(default_v2_csv_output);
            return 1;
        }
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
    }

    if (use_ddt) {
        size_t entry_index;
        int ddt_output_error = 0;

        if (use_ddt_v2) {
            for (entry_index = 0u; entry_index < ddt_v2_entry_count; ++entry_index) {
                simon32_dl_sweep_write_ddt_v2_entry(ddt_v2_output, &options, ddt_v2_entries + entry_index,
                                                    entry_index + 1u);
            }
        }
        if (use_ddt_zero) {
            for (entry_index = 0u; entry_index < ddt_zero_entry_count; ++entry_index) {
                simon32_dl_sweep_write_ddt_zero_entry(ddt_zero_output, &options, ddt_zero_entries + entry_index,
                                                      ddt_total_zero_count);
            }
        }
        if ((use_ddt_v2 && fclose(ddt_v2_output) != 0) || (use_ddt_zero && fclose(ddt_zero_output) != 0) ||
            (use_ddt_v2 && rename(temporary_ddt_v2_csv_output, options.ddt_v2_csv_output_path) != 0) ||
            (use_ddt_zero && rename(temporary_ddt_zero_csv_output, options.ddt_zero_csv_output_path) != 0)) {
            ddt_output_error = 1;
        }
        if (ddt_output_error) {
            fprintf(stderr, "Error: unable to finalize DDT CSV output (%s).\n", strerror(errno));
            if (temporary_ddt_v2_csv_output != NULL) remove(temporary_ddt_v2_csv_output);
            if (temporary_ddt_zero_csv_output != NULL) remove(temporary_ddt_zero_csv_output);
            free(temporary_ddt_v2_csv_output);
            free(temporary_ddt_zero_csv_output);
            fwht_destroy_context(ctx);
            free(master_keys);
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(input_differences);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(ddt_v2_entries);
            free(ddt_zero_entries);
            free(ddt_key_count_at_min_v2);
            free(ddt_min_v2);
            free(ddt_zero_survivors);
            free(default_v2_csv_output);
            return 1;
        }
        free(temporary_ddt_v2_csv_output);
        free(temporary_ddt_zero_csv_output);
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
    free(input_differences);
    free(v2_entries);
    free(key_count_at_min_v2);
    free(min_walsh_v2);
    free(zero_survivors);
    free(ddt_v2_entries);
    free(ddt_zero_entries);
    free(ddt_key_count_at_min_v2);
    free(ddt_min_v2);
    free(ddt_zero_survivors);
    if (use_ranking) {
        printf("wrote %s\n", options.csv_output_path);
    }
    if (use_zc) {
        printf("wrote %s\n", options.zc_csv_output_path);
    }
    if (use_walsh_v2) {
        printf("wrote %s\n", options.v2_csv_output_path);
    }
    if (use_ddt_v2) {
        printf("wrote %s\n", options.ddt_v2_csv_output_path);
    }
    if (use_ddt_zero) {
        printf("wrote %s (total zero DDT cells found: %" PRIu64 ")\n",
               options.ddt_zero_csv_output_path, ddt_total_zero_count);
    }
    free(default_v2_csv_output);
    return 0;
}
