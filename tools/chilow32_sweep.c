#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chilow32_cli_common.h"
#include "../ciphers/chilow/chilow32_exact.h"
#include "discovery_zc_v2.h"
#include "speck32_sweep_common.h"

typedef enum {
    CHILOW32_SWEEP_LINEAR,
    CHILOW32_SWEEP_DL
} chilow32_sweep_kind_t;

static const char* chilow32_sweep_progress_label(chilow32_sweep_kind_t kind,
                                                   bool fixed_input_side) {
    if (kind == CHILOW32_SWEEP_DL) return "input-difference";
    return fixed_input_side ? "input" : "output";
}

typedef struct {
    chilow32_cli_parameters_t parameters;
    uint64_t seed;
    unsigned int rounds;
    size_t key_count;
    size_t top_k;
    size_t v2_top_k;
    size_t requested_chunk_size;
    size_t chunk_size;
    unsigned int selector_max_weight;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    const char* csv_output_path;
    const char* zc_csv_output_path;
    const char* v2_csv_output_path;
    speck32_sweep_discovery_mode_t discovery_mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool key_high_is_set;
    bool key_low_is_set;
    bool tweak_is_set;
    bool fixed_input_side;
    bool fixed_side_is_set;
    bool v2_top_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} chilow32_sweep_options_t;

static int chilow32_sweep_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!speck32_sweep_parse_u64_hex(text, &value) || value > UINT32_MAX) return 0;
    *out_value = (uint32_t)value;
    return 1;
}

static int chilow32_sweep_parse_rounds(const char* text, unsigned int* out_value) {
    size_t value;

    if (!speck32_sweep_parse_unsigned_size(text, &value) || value > UINT_MAX) return 0;
    *out_value = (unsigned int)value;
    return 1;
}

static int chilow32_sweep_parse_selector_weight(const char* text,
                                              unsigned int* out_value) {
    if (strcmp(text, "1") == 0) {
        *out_value = 1u;
        return 1;
    }
    if (strcmp(text, "1-2") == 0) {
        *out_value = 2u;
        return 1;
    }
    return 0;
}

static int chilow32_sweep_parse_options(int argc,
                                     char** argv,
                                     chilow32_sweep_kind_t kind,
                                     chilow32_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->selector_max_weight = 2u;
    options->fixed_input_side = true;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;

    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];

        if (strcmp(argument, "--help") == 0) return 1;
        if (strcmp(argument, "--codebook") == 0) {
            options->use_codebook = true;
            continue;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(argument, "--unsafe-memory") == 0) {
            options->unsafe_memory = true;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (++index >= argc) return -1;
        if (strcmp(argument, "--rounds") == 0) {
            if (!chilow32_sweep_parse_rounds(argv[index], &options->rounds)) return -1;
        } else if (strcmp(argument, "--key-high") == 0) {
            if (!speck32_sweep_parse_u64_hex(argv[index], &options->parameters.key_high)) return -1;
            options->key_high_is_set = true;
        } else if (strcmp(argument, "--key-low") == 0) {
            if (!speck32_sweep_parse_u64_hex(argv[index], &options->parameters.key_low)) return -1;
            options->key_low_is_set = true;
        } else if (strcmp(argument, "--tweak") == 0) {
            if (!speck32_sweep_parse_u64_hex(argv[index], &options->parameters.tweak)) return -1;
            options->tweak_is_set = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->key_count) ||
                options->key_count == 0u) return -1;
            options->key_count_is_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!speck32_sweep_parse_u64_hex(argv[index], &options->seed)) return -1;
            options->seed_is_set = true;
        } else if (strcmp(argument, "--fixed-side") == 0 && kind == CHILOW32_SWEEP_LINEAR) {
            if (strcmp(argv[index], "input") == 0) options->fixed_input_side = true;
            else if (strcmp(argv[index], "output") == 0) options->fixed_input_side = false;
            else return -1;
            options->fixed_side_is_set = true;
        } else if (strcmp(argument, "--selector-weight") == 0) {
            if (!chilow32_sweep_parse_selector_weight(argv[index], &options->selector_max_weight)) return -1;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output_path = argv[index];
        } else if (strcmp(argument, "--zc-csv-output") == 0) {
            options->zc_csv_output_path = argv[index];
        } else if (strcmp(argument, "--v2-csv-output") == 0) {
            options->v2_csv_output_path = argv[index];
        } else if (strcmp(argument, "--v2-top") == 0) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->v2_top_k) ||
                options->v2_top_k == 0u) return -1;
            options->v2_top_is_set = true;
        } else if (strcmp(argument, "--top") == 0) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->top_k) ||
                options->top_k == 0u) return -1;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->requested_chunk_size) ||
                options->requested_chunk_size == 0u) return -1;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!speck32_sweep_parse_backend(argv[index], &options->backend)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!speck32_sweep_parse_nonnegative_int(argv[index], &options->num_threads)) return -1;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            if (!speck32_sweep_parse_nonnegative_int(argv[index], &options->gpu_device)) return -1;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (!speck32_sweep_parse_discovery_mode(argv[index], &options->discovery_mode)) return -1;
        } else {
            return -1;
        }
    }

    options->key_is_set = options->key_high_is_set || options->key_low_is_set || options->tweak_is_set;
    if (options->key_is_set == options->key_count_is_set ||
        (options->key_is_set &&
         (!options->key_high_is_set || !options->key_low_is_set || !options->tweak_is_set)) ||
        (options->seed_is_set && !options->key_count_is_set) ||
        (options->csv_output_path == NULL && options->zc_csv_output_path == NULL &&
         options->v2_csv_output_path == NULL) ||
        (kind == CHILOW32_SWEEP_LINEAR && !options->fixed_side_is_set) ||
        !chilow32_exact_rounds_supported(options->rounds) ||
        (options->v2_top_is_set && options->v2_csv_output_path == NULL) ||
        (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE &&
         (options->csv_output_path == NULL || !options->key_count_is_set ||
          options->key_count < 2u)) ||
        (options->v2_csv_output_path != NULL && options->key_count_is_set &&
         options->key_count > UINT8_MAX) ||
        (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) ||
        (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu())) return -1;
    return speck32_sweep_prepare_random_seed(options->key_count_is_set,
                                              options->seed_is_set,
                                              &options->seed)
        ? 0
        : -1;
}

static void chilow32_sweep_print_usage(const char* program, chilow32_sweep_kind_t kind) {
    fprintf(stderr,
            "Usage: %s --rounds <n> \\\n"
            "       (--key-high <hex64> --key-low <hex64> --tweak <hex64> | --num-keys <n> [--seed <u64>]) \\\n"
            "       [--csv-output <path> | --zc-csv-output <path> | --v2-csv-output <path>] [options]\n"
            "\n"
            "Exact ChiLow-32 %s selector discovery.\n"
            "\n"
            "Options:\n"
            "  --rounds <n>           Complete ChiLow-32 decryption rounds (1-8).\n"
            "  --key-high <hex64>     High 64 bits of one 128-bit master key.\n"
            "  --key-low <hex64>      Low 64 bits of one 128-bit master key.\n"
            "  --tweak <hex64>        One 64-bit tweak for a single configuration.\n"
            "  --num-keys <n>         Deterministically sample key/tweak configurations.\n"
            "  --seed <u64>           Seed for sampled configurations; random when omitted.\n"
            "  --fixed-side <side>    input or output (linear only).\n"
            "  --selector-weight <w>  1 or 1-2 (default: 1-2).\n"
            "  --csv-output <path>    Write ranking CSV.\n"
            "  --zc-csv-output <path> Write all-key exact-zero coefficients.\n"
            "  --v2-csv-output <path> Write top all-key Walsh v2 candidates.\n"
            "  --v2-top <n>           Number of v2 candidates (default: 256).\n"
            "  --top <n>              Ranking rows per selector (default: 5).\n"
            "  --chunk-size <n>       Selectors retained at once (default: auto).\n"
            "  --backend <name>       auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>          OpenMP worker count (default: runtime).\n"
            "  --gpu-device <n>       CUDA device index (default: 0).\n"
            "  --discovery-mode <m>   rms or stable (default: rms).\n"
            "  --codebook             Materialize a 16 GiB full-block codebook per key.\n"
            "  --force                Required to execute the 2^32 spectra.\n"
            "  --unsafe-memory        Override detected-RAM guard.\n"
            "  --dry-run              Print the plan without allocating spectra.\n"
            "  --help                 Show this message.\n"
            "\n"
            "The default sweep covers all 528 masks of Hamming weight 1 or 2. %s\n",
            program,
            kind == CHILOW32_SWEEP_LINEAR ? "linear" : "differential-linear",
            kind == CHILOW32_SWEEP_LINEAR
                ? "A fixed input mask sweeps output masks; a fixed output mask sweeps input masks."
                : "The zero output mask is excluded from ranking because its coefficient is always 1.");
}


static void chilow32_sweep_format_parameters(const chilow32_cli_parameters_t* parameters,
                                              char key_high[19],
                                              char key_low[19],
                                              char tweak[19]) {
    snprintf(key_high, 19u, "0x%016" PRIx64, parameters->key_high);
    snprintf(key_low, 19u, "0x%016" PRIx64, parameters->key_low);
    snprintf(tweak, 19u, "0x%016" PRIx64, parameters->tweak);
}

static size_t chilow32_sweep_enumerate_selectors(unsigned int max_weight,
                                               uint32_t out_values[528]) {
    size_t count = 0u;
    unsigned int bit;

    for (bit = 0u; bit < CHILOW32_EXACT_BLOCK_BITS; ++bit) {
        out_values[count++] = UINT32_C(1) << bit;
    }
    if (max_weight == 1u) return count;
    for (bit = 0u; bit < CHILOW32_EXACT_BLOCK_BITS; ++bit) {
        unsigned int paired_bit;

        for (paired_bit = bit + 1u; paired_bit < CHILOW32_EXACT_BLOCK_BITS; ++paired_bit) {
            out_values[count++] = (UINT32_C(1) << bit) | (UINT32_C(1) << paired_bit);
        }
    }
    return count;
}

static void chilow32_sweep_write_header(FILE* output,
                                     chilow32_sweep_kind_t kind,
                                     bool stable) {
    fputs("rounds,key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys,seed_hex,",
          output);
    if (stable) fputs("discovery_mode,discovery_key_count,", output);
    if (kind == CHILOW32_SWEEP_LINEAR) {
        fputs("fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2",
              output);
    } else {
        fputs("fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2",
              output);
    }
    if (stable) fputs(",mean_abs_pow2,stddev_abs_pow2", output);
    fputc('\n', output);
}

static void chilow32_sweep_write_metadata_prefix(FILE* output,
                                              const chilow32_sweep_options_t* options,
                                              bool stable) {
    char key_high[19] = "";
    char key_low[19] = "";
    char tweak[19] = "";
    char key_count[32] = "";
    char seed_hex[32] = "";

    if (options->key_is_set) {
        chilow32_sweep_format_parameters(&options->parameters, key_high, key_low, tweak);
    } else {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
    }
    fprintf(output,
            "%u,%s,%s,%s,%s,%s,%s,",
            options->rounds,
            options->key_count_is_set ? "random_configurations" : "single_configuration",
            key_high,
            key_low,
            tweak,
            key_count,
            seed_hex);
    if (stable) fprintf(output, "stable,%zu,", options->key_count);
}

static void chilow32_sweep_write_rows(FILE* output,
                                   const chilow32_sweep_options_t* options,
                                   chilow32_sweep_kind_t kind,
                                   uint32_t selector,
                                   const speck32_sweep_top_entry_t* entries,
                                   size_t entry_count,
                                   bool rms,
                                   bool stable) {
    size_t index;

    for (index = 0u; index < entry_count && isfinite(entries[index].score); ++index) {
        char metric[64];
        char absolute[64];
        char mean_absolute[64] = "";
        char standard_deviation[64] = "";
        const char* metric_name = stable ? "mean_abs_minus_stddev" :
            rms ? "rms" : kind == CHILOW32_SWEEP_LINEAR ? "correlation" : "coefficient";

        speck32_sweep_format_abs_power_of_two(entries[index].value,
                                               absolute,
                                               sizeof(absolute));
        if (rms || stable) {
            strncpy(metric, absolute, sizeof(metric));
            metric[sizeof(metric) - 1u] = '\0';
        } else {
            speck32_sweep_format_signed_power_of_two(entries[index].value,
                                                      metric,
                                                      sizeof(metric));
        }
        if (stable) {
            speck32_sweep_format_abs_power_of_two(entries[index].mean_abs,
                                                   mean_absolute,
                                                   sizeof(mean_absolute));
            speck32_sweep_format_abs_power_of_two(entries[index].stddev_abs,
                                                   standard_deviation,
                                                   sizeof(standard_deviation));
        }
        chilow32_sweep_write_metadata_prefix(output, options, stable);
        if (kind == CHILOW32_SWEEP_LINEAR) {
            fprintf(output,
                    "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s",
                    options->fixed_input_side ? "input" : "output",
                    selector,
                    chilow32_exact_hamming_weight(selector),
                    index + 1u,
                    entries[index].mask,
                    metric_name,
                    metric,
                    absolute);
        } else {
            fprintf(output,
                    "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s",
                    selector,
                    chilow32_exact_hamming_weight(selector),
                    index + 1u,
                    entries[index].mask,
                    metric_name,
                    metric,
                    absolute);
        }
        if (stable) fprintf(output, ",%s,%s", mean_absolute, standard_deviation);
        fputc('\n', output);
    }
}

static void chilow32_sweep_write_aux_header(FILE* output,
                                         chilow32_sweep_kind_t kind,
                                         bool stable,
                                         bool v2) {
    fputs("rounds,key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys,seed_hex,",
          output);
    if (stable) fputs("discovery_mode,discovery_key_count,", output);
    if (kind == CHILOW32_SWEEP_LINEAR) {
        fputs(v2
                  ? "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                  : "fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n",
              output);
    } else {
        fputs(v2
                  ? "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                  : "fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,property\n",
              output);
    }
}

static void chilow32_sweep_write_zc_entry(FILE* output,
                                       const chilow32_sweep_options_t* options,
                                       chilow32_sweep_kind_t kind,
                                       uint32_t selector,
                                       uint32_t free_mask) {
    chilow32_sweep_write_metadata_prefix(output, options,
                                      options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE);
    if (kind == CHILOW32_SWEEP_LINEAR) {
        fprintf(output,
                "%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                options->fixed_input_side ? "input" : "output",
                selector,
                chilow32_exact_hamming_weight(selector),
                free_mask);
    } else {
        fprintf(output,
                "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                selector,
                chilow32_exact_hamming_weight(selector),
                free_mask);
    }
}

static void chilow32_sweep_write_v2_entry(FILE* output,
                                       const chilow32_sweep_options_t* options,
                                       chilow32_sweep_kind_t kind,
                                       const discovery_v2_entry_t* entry,
                                       size_t rank) {
    chilow32_sweep_write_metadata_prefix(output, options,
                                      options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE);
    if (kind == CHILOW32_SWEEP_LINEAR) {
        fprintf(output,
                "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                options->fixed_input_side ? "input" : "output",
                entry->fixed_mask,
                chilow32_exact_hamming_weight(entry->fixed_mask),
                rank,
                entry->free_mask,
                entry->min_walsh_v2,
                entry->keys_above_min_v2);
    } else {
        fprintf(output,
                "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                entry->fixed_mask,
                chilow32_exact_hamming_weight(entry->fixed_mask),
                rank,
                entry->free_mask,
                entry->min_walsh_v2,
                entry->keys_above_min_v2);
    }
}

static void chilow32_sweep_update_auxiliary(uint64_t* zero_survivors,
                                          uint8_t* min_walsh_v2,
                                          uint8_t* key_count_at_min_v2,
                                          const double* spectrum,
                                          size_t spectrum_length) {
    const size_t zero_word_count = (spectrum_length + 63u) / 64u;
    long long word_index;

    if (spectrum == NULL || (min_walsh_v2 == NULL) != (key_count_at_min_v2 == NULL)) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (zero_word_count >= (size_t)(1u << 14))
#endif
    for (word_index = 0; word_index < (long long)zero_word_count; ++word_index) {
        const size_t first_mask = (size_t)word_index * 64u;
        const size_t end_mask = first_mask + 64u < spectrum_length
            ? first_mask + 64u
            : spectrum_length;
        uint64_t survivors = zero_survivors == NULL ? 0u : zero_survivors[(size_t)word_index];
        size_t mask_index;

        for (mask_index = first_mask; mask_index < end_mask; ++mask_index) {
            const int64_t walsh_numerator =
                (int64_t)llround(spectrum[mask_index] * 4294967296.0);

            if (mask_index == 0u) continue;
            if (min_walsh_v2 != NULL) {
                discovery_v2_update(min_walsh_v2 + mask_index,
                                    key_count_at_min_v2 + mask_index,
                                    walsh_numerator);
            }
            if (zero_survivors != NULL && walsh_numerator != 0) {
                survivors &= ~(UINT64_C(1) << (mask_index & 63u));
            }
        }
        if (zero_survivors != NULL) zero_survivors[(size_t)word_index] = survivors;
    }
}

static void chilow32_sweep_accumulate_squared(double* sum_squared,
                                            const double* spectrum,
                                            size_t spectrum_length) {
    long long index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        const double value = spectrum[(size_t)index];
        sum_squared[(size_t)index] += value * value;
    }
}

static void chilow32_sweep_finish_rms(double* spectrum,
                                   const double* sum_squared,
                                   size_t spectrum_length,
                                   size_t key_count) {
    long long index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] = sqrt(sum_squared[(size_t)index] / (double)key_count);
    }
}

static void chilow32_sweep_accumulate_stable(float* mean_abs,
                                          float* m2_abs,
                                          const double* spectrum,
                                          size_t spectrum_length,
                                          size_t sample_count) {
    long long index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        const size_t value_index = (size_t)index;
        const float scaled_abs = (float)(fabs(spectrum[value_index]) * 65536.0);
        const float delta = scaled_abs - mean_abs[value_index];
        const float next_mean = mean_abs[value_index] + delta / (float)sample_count;

        mean_abs[value_index] = next_mean;
        m2_abs[value_index] += delta * (scaled_abs - next_mean);
    }
}

static fwht_status_t chilow32_sweep_build_codebook(
    const chilow32_sweep_options_t* options,
    chilow32_sweep_kind_t kind,
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t* codebook,
    size_t codebook_length) {
    return kind == CHILOW32_SWEEP_LINEAR && options->fixed_input_side
        ? chilow32_exact_build_inverse_codebook(inverse_context, schedule, codebook, codebook_length)
        : chilow32_exact_build_forward_codebook(schedule, codebook, codebook_length);
}

static fwht_status_t chilow32_sweep_fill_spectrum(const chilow32_sweep_options_t* options,
                                               chilow32_sweep_kind_t kind,
                                               const chilow32_exact_context_t* inverse_context,
                                               const chilow32_exact_key_t* schedule,
                                               uint32_t selector,
                                               const uint32_t* codebook,
                                               fwht_context_t* context,
                                               double* spectrum,
                                               size_t spectrum_length) {
    if (options->backend == FWHT_BACKEND_GPU) {
        if (kind == CHILOW32_SWEEP_LINEAR) {
            return options->fixed_input_side
                ? chilow32_exact_gpu_linear_output_spectrum_from_input_mask(
                    inverse_context, schedule, selector, options->use_codebook,
                    spectrum, spectrum_length, options->gpu_device)
                : chilow32_exact_gpu_linear_input_spectrum_from_output_mask(
                    schedule, selector, options->use_codebook,
                    spectrum, spectrum_length, options->gpu_device);
        }
        return chilow32_exact_gpu_dl_output_spectrum_from_input_difference(
            schedule, selector, options->use_codebook,
            spectrum, spectrum_length, options->gpu_device);
    }
    if (kind == CHILOW32_SWEEP_LINEAR) {
        return options->fixed_input_side
            ? chilow32_exact_linear_output_spectrum_from_input_mask(
                inverse_context, schedule, selector, codebook, context, spectrum, spectrum_length)
            : chilow32_exact_linear_input_spectrum_from_output_mask(
                schedule, selector, codebook, context, spectrum, spectrum_length);
    }
    return chilow32_exact_dl_output_spectrum_from_input_difference(
        schedule, selector, codebook, context, spectrum, spectrum_length);
}

static int chilow32_sweep_size_multiply(size_t left, size_t right, size_t* out_value) {
    if (left != 0u && right > SIZE_MAX / left) return 0;
    *out_value = left * right;
    return 1;
}

static void chilow32_sweep_print_plan(const chilow32_sweep_options_t* options,
                                   chilow32_sweep_kind_t kind,
                                   size_t selector_count,
                                   size_t total_bytes,
                                   size_t selector_bytes,
                                   size_t codebook_bytes) {
    printf("ChiLow-32 exact 32-bit-block %s sweep\n",
           kind == CHILOW32_SWEEP_LINEAR ? "linear" : "differential-linear");
        printf("  rounds: %u\n", options->rounds);
    if (kind == CHILOW32_SWEEP_LINEAR) {
        printf("  fixed side: %s\n", options->fixed_input_side ? "input" : "output");
    }
    printf("  selectors: %zu\n  backend: %s\n  chunk size: %zu%s\n",
           selector_count,
           fwht_backend_name(options->backend),
           options->chunk_size,
           options->requested_chunk_size == 0u ? " (auto)" : "");
    if (options->key_is_set) {
        printf("  ");
        chilow32_cli_print_parameters(&options->parameters);
        putchar('\n');
    } else {
        printf("  sampled configurations: %zu\n  seed: 0x%016" PRIx64 "\n",
               options->key_count, options->seed);
    }
    printf("  selector working memory: %.2f GiB\n  codebook memory: %.2f GiB\n"
           "  minimum working memory: %.2f GiB\n",
           speck32_sweep_bytes_to_gib(selector_bytes),
           speck32_sweep_bytes_to_gib(codebook_bytes),
           speck32_sweep_bytes_to_gib(total_bytes));
    if (options->csv_output_path != NULL) printf("  ranking CSV: %s\n", options->csv_output_path);
    if (options->zc_csv_output_path != NULL) printf("  zero-correlation CSV: %s\n", options->zc_csv_output_path);
    if (options->v2_csv_output_path != NULL) printf("  2-adic CSV: %s (top %zu)\n",
                                                   options->v2_csv_output_path,
                                                   options->v2_top_k);
}

#ifndef CHILOW32_SWEEP_NO_ENTRYPOINT
int main(int argc, char** argv) {
    const char* program_name = strrchr(argv[0], '/');
    const char* executable_name = program_name == NULL ? argv[0] : program_name + 1u;
    const chilow32_sweep_kind_t kind = strstr(executable_name, "_dl_") != NULL
        ? CHILOW32_SWEEP_DL
        : CHILOW32_SWEEP_LINEAR;
    chilow32_sweep_options_t options;
    uint32_t selectors[528];
    size_t selector_count;
    size_t spectrum_length;
    size_t spectrum_bytes;
    size_t key_count;
    size_t zero_word_count;
    size_t selector_bytes;
    size_t total_bytes;
    size_t codebook_bytes;
    size_t spectrum_buffer_bytes;
    size_t zero_bytes = 0u;
    size_t v2_bytes = 0u;
    size_t accumulator_bytes = 0u;
    size_t stable_bytes = 0u;
    bool rms;
    bool stable;
    bool need_ranking;
    bool need_zc;
    bool need_v2;
    double* spectra = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    uint32_t* codebook = NULL;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    size_t v2_entry_count = 0u;
    fwht_context_t* context = NULL;
    chilow32_exact_context_t inverse_context;
    bool inverse_context_ready = false;
    fwht_config_t config;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    int result = EXIT_FAILURE;
    int parse_result = chilow32_sweep_parse_options(argc, argv, kind, &options);

    if (parse_result != 0) {
        chilow32_sweep_print_usage(argv[0], kind);
        return parse_result > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    selector_count = chilow32_sweep_enumerate_selectors(options.selector_max_weight, selectors);
    spectrum_length = chilow32_exact_domain_size();
    spectrum_bytes = chilow32_exact_required_spectrum_bytes();
    key_count = options.key_count_is_set ? options.key_count : 1u;
    rms = options.csv_output_path != NULL && key_count > 1u &&
        options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS;
    stable = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    need_ranking = options.csv_output_path != NULL;
    need_zc = options.zc_csv_output_path != NULL;
    need_v2 = options.v2_csv_output_path != NULL;
    zero_word_count = (spectrum_length + 63u) / 64u;
    codebook_bytes = options.use_codebook ? chilow32_exact_required_codebook_bytes() : 0u;
    if (spectrum_length == 0u || spectrum_bytes == 0u ||
        !chilow32_sweep_size_multiply(spectrum_length, sizeof(uint64_t), &zero_bytes)) {
        fputs("ChiLow-32 sweep memory calculation overflowed.\n", stderr);
        return EXIT_FAILURE;
    }
    zero_bytes = need_zc ? zero_word_count * sizeof(uint64_t) : 0u;
    if (need_v2 && !chilow32_sweep_size_multiply(spectrum_length, 2u, &v2_bytes)) {
        fputs("ChiLow-32 sweep auxiliary memory calculation overflowed.\n", stderr);
        return EXIT_FAILURE;
    }
    accumulator_bytes = rms ? spectrum_bytes : 0u;
    stable_bytes = stable ? 2u * spectrum_length * sizeof(float) : 0u;
    selector_bytes = spectrum_bytes + accumulator_bytes + stable_bytes + zero_bytes + v2_bytes;
    options.chunk_size = options.requested_chunk_size == 0u
        ? speck32_sweep_choose_auto_chunk_size(selector_count,
                                                selector_bytes,
                                                codebook_bytes,
                                                4u)
        : options.requested_chunk_size;
    if (options.chunk_size == 0u || !chilow32_sweep_size_multiply(options.chunk_size,
                                                                selector_bytes,
                                                                &total_bytes) ||
        total_bytes > SIZE_MAX - codebook_bytes ||
        !chilow32_sweep_size_multiply(options.chunk_size, spectrum_bytes,
                                   &spectrum_buffer_bytes)) {
        fputs("ChiLow-32 sweep batch size is invalid.\n", stderr);
        return EXIT_FAILURE;
    }
    total_bytes += codebook_bytes;
    chilow32_sweep_print_plan(&options,
                           kind,
                           selector_count,
                           total_bytes,
                           selector_bytes,
                           codebook_bytes);
    if (options.dry_run) return EXIT_SUCCESS;
    if (!options.force) {
        fputs("Refusing ChiLow-32 selector sweep without --force.\n", stderr);
        return EXIT_FAILURE;
    }
    if (!options.unsafe_memory && speck32_sweep_detect_physical_memory_bytes() != 0u &&
        total_bytes > speck32_sweep_detect_physical_memory_bytes()) {
        fputs("Refusing ChiLow-32 selector sweep above detected physical memory; use --unsafe-memory to override.\n",
              stderr);
        return EXIT_FAILURE;
    }
    if (!chilow32_exact_context_init(&inverse_context)) {
        fputs("Unable to initialize the ChiLow-32 inverse context.\n", stderr);
        return EXIT_FAILURE;
    }
    inverse_context_ready = true;
    spectra = (double*)malloc(spectrum_buffer_bytes);
    if (rms) sum_squared = (double*)calloc(options.chunk_size * spectrum_length,
                                           sizeof(*sum_squared));
    if (stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length,
                                         sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length,
                                       sizeof(*stable_m2_abs));
    }
    if (need_zc) zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_bytes);
    if (need_v2) {
        min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
    }
    if (options.use_codebook) codebook = (uint32_t*)malloc(codebook_bytes);
    if (spectra == NULL || (rms && sum_squared == NULL) ||
        (stable && (stable_mean_abs == NULL || stable_m2_abs == NULL)) ||
        (need_zc && zero_survivors == NULL) ||
        (need_v2 && (min_walsh_v2 == NULL || key_count_at_min_v2 == NULL ||
                     v2_entries == NULL)) ||
        (options.use_codebook && codebook == NULL)) {
        fputs("Unable to allocate ChiLow-32 sweep working memory.\n", stderr);
        goto cleanup;
    }
    if (options.backend != FWHT_BACKEND_GPU) {
        config = fwht_default_config();
        config.backend = options.backend;
        config.num_threads = options.num_threads;
        config.gpu_device = options.gpu_device;
        context = fwht_create_context(&config);
        if (context == NULL) {
            fputs("Unable to create the selected FWHT context.\n", stderr);
            goto cleanup;
        }
    }
    if (need_ranking) {
        output = fopen(options.csv_output_path, "w");
        if (output == NULL) goto cleanup;
        chilow32_sweep_write_header(output, kind, stable);
    }
    if (need_zc) {
        zc_output = fopen(options.zc_csv_output_path, "w");
        if (zc_output == NULL) goto cleanup;
        chilow32_sweep_write_aux_header(zc_output, kind, stable, false);
    }
    if (need_v2) {
        v2_output = fopen(options.v2_csv_output_path, "w");
        if (v2_output == NULL) goto cleanup;
        chilow32_sweep_write_aux_header(v2_output, kind, stable, true);
    }

    for (size_t selector_start = 0u; selector_start < selector_count;
         selector_start += options.chunk_size) {
        const size_t active_selector_count = selector_count - selector_start < options.chunk_size
            ? selector_count - selector_start
            : options.chunk_size;

        fprintf(stderr,
                "[%s %zu-%zu/%zu]\n",
                chilow32_sweep_progress_label(kind, options.fixed_input_side),
                selector_start + 1u,
                selector_start + active_selector_count,
                selector_count);
        if (need_zc) memset(zero_survivors, 0xff, active_selector_count * zero_bytes);
        if (need_v2) {
            memset(min_walsh_v2,
                   DISCOVERY_V2_UNSEEN,
                   active_selector_count * spectrum_length);
            memset(key_count_at_min_v2, 0, active_selector_count * spectrum_length);
        }
        if (rms) memset(sum_squared, 0, active_selector_count * spectrum_bytes);
        if (stable) {
            memset(stable_mean_abs, 0, active_selector_count * spectrum_length * sizeof(*stable_mean_abs));
            memset(stable_m2_abs, 0, active_selector_count * spectrum_length * sizeof(*stable_m2_abs));
        }
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            chilow32_exact_key_t schedule;
            chilow32_cli_parameters_t parameters;

            if (options.key_is_set) {
                parameters = options.parameters;
            } else {
                chilow32_cli_derive_parameters(options.seed, key_index, &parameters);
            }
            if (!chilow32_exact_init_key(&schedule,
                                         parameters.key_high,
                                         parameters.key_low,
                                         parameters.tweak,
                                         options.rounds)) {
                fputs("Unable to initialize the ChiLow-32 key schedule.\n", stderr);
                goto cleanup;
            }
            if (options.use_codebook &&
                chilow32_sweep_build_codebook(&options,
                                               kind,
                                               &inverse_context,
                                               &schedule,
                                               codebook,
                                               spectrum_length) != FWHT_SUCCESS) {
                fputs("ChiLow-32 codebook construction failed.\n", stderr);
                goto cleanup;
            }
            for (size_t local_index = 0u; local_index < active_selector_count; ++local_index) {
                double* spectrum = spectra + local_index * spectrum_length;
                const fwht_status_t status = chilow32_sweep_fill_spectrum(
                    &options,
                    kind,
                    &inverse_context,
                    &schedule,
                    selectors[selector_start + local_index],
                    codebook,
                    context,
                    spectrum,
                    spectrum_length);

                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "ChiLow-32 selector analysis failed: %s.\n",
                            fwht_error_string(status));
                    goto cleanup;
                }
                if (need_zc || need_v2) {
                    chilow32_sweep_update_auxiliary(
                        need_zc ? zero_survivors + local_index * zero_word_count : NULL,
                        need_v2 ? min_walsh_v2 + local_index * spectrum_length : NULL,
                        need_v2 ? key_count_at_min_v2 + local_index * spectrum_length : NULL,
                        spectrum,
                        spectrum_length);
                }
                if (rms) {
                    chilow32_sweep_accumulate_squared(sum_squared + local_index * spectrum_length,
                                                    spectrum,
                                                    spectrum_length);
                }
                if (stable) {
                    chilow32_sweep_accumulate_stable(stable_mean_abs + local_index * spectrum_length,
                                                   stable_m2_abs + local_index * spectrum_length,
                                                   spectrum,
                                                   spectrum_length,
                                                   key_index + 1u);
                }
            }
        }
        for (size_t local_index = 0u; local_index < active_selector_count; ++local_index) {
            const uint32_t selector = selectors[selector_start + local_index];
            speck32_sweep_top_entry_t* entries = NULL;

            if (need_ranking) {
                entries = (speck32_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
                if (entries == NULL) goto cleanup;
                if (stable) {
                    speck32_sweep_collect_stable_top_entries(
                        stable_mean_abs + local_index * spectrum_length,
                        stable_m2_abs + local_index * spectrum_length,
                        spectrum_length,
                        kind == CHILOW32_SWEEP_DL ? 1u : 0u,
                        key_count,
                        options.top_k,
                        entries);
                } else {
                    double* spectrum = spectra + local_index * spectrum_length;

                    if (rms) {
                        chilow32_sweep_finish_rms(spectrum,
                                               sum_squared + local_index * spectrum_length,
                                               spectrum_length,
                                               key_count);
                    }
                    speck32_sweep_collect_top_entries(spectrum,
                                                      spectrum_length,
                                                      kind == CHILOW32_SWEEP_DL ? 1u : 0u,
                                                      options.top_k,
                                                      entries);
                }
                chilow32_sweep_write_rows(output,
                                       &options,
                                       kind,
                                       selector,
                                       entries,
                                       options.top_k,
                                       rms,
                                       stable);
                free(entries);
            }
            if (need_zc) {
                const uint64_t* survivors = zero_survivors + local_index * zero_word_count;

                for (size_t mask = 1u; mask < spectrum_length; ++mask) {
                    if ((survivors[mask >> 6u] & (UINT64_C(1) << (mask & 63u))) != 0u) {
                        chilow32_sweep_write_zc_entry(zc_output, &options, kind, selector, (uint32_t)mask);
                    }
                }
            }
            if (need_v2) {
                const uint8_t* minimum = min_walsh_v2 + local_index * spectrum_length;
                const uint8_t* minimum_count = key_count_at_min_v2 + local_index * spectrum_length;

                for (size_t mask = 1u; mask < spectrum_length; ++mask) {
                    if (minimum[mask] != DISCOVERY_V2_UNSEEN) {
                        const discovery_v2_entry_t entry = {
                            selector,
                            (uint32_t)mask,
                            minimum[mask],
                            (uint8_t)(key_count - minimum_count[mask])
                        };
                        discovery_v2_insert_top(v2_entries,
                                                &v2_entry_count,
                                                options.v2_top_k,
                                                entry);
                    }
                }
            }
        }
    }
    if (need_v2) {
        for (size_t index = 0u; index < v2_entry_count; ++index) {
            chilow32_sweep_write_v2_entry(v2_output,
                                       &options,
                                       kind,
                                       v2_entries + index,
                                       index + 1u);
        }
    }
    result = EXIT_SUCCESS;

cleanup:
    if (output != NULL) fclose(output);
    if (zc_output != NULL) fclose(zc_output);
    if (v2_output != NULL) fclose(v2_output);
    fwht_destroy_context(context);
    if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
    free(v2_entries);
    free(key_count_at_min_v2);
    free(min_walsh_v2);
    free(zero_survivors);
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(sum_squared);
    free(spectra);
    return result;
}
#endif