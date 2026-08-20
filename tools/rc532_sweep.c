#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ciphers/rc5/rc532_exact.h"
#include "discovery_zc_v2.h"
#include "speck32_sweep_common.h"

typedef enum {
    RC532_SWEEP_LINEAR,
    RC532_SWEEP_DL
} rc532_sweep_kind_t;

typedef struct {
    uint8_t key[RC532_EXACT_KEY_BYTES];
    uint64_t seed;
    unsigned int total_rounds;
    unsigned int offset;
    unsigned int rounds;
    size_t key_count;
    size_t top_k;
    size_t v2_top_k;
    size_t requested_chunk_size;
    size_t chunk_size;
    size_t tail_key_count;
    double tail_fraction;
    unsigned int selector_max_weight;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    const char* csv_output_path;
    const char* zc_csv_output_path;
    const char* v2_csv_output_path;
    const char* ddt_v2_csv_output_path;
    const char* ddt_zero_csv_output_path;
    const char* selectors_file_path;
    size_t ddt_top_k;
    speck32_sweep_discovery_mode_t discovery_mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool rounds_is_set;
    bool final_half_round;
    bool fixed_input_side;
    bool fixed_side_is_set;
    bool v2_top_is_set;
    bool ddt_top_is_set;
    bool selector_weight_is_set;
    bool tail_fraction_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
} rc532_sweep_options_t;

static int rc532_sweep_hex_digit_value(char digit) {
    if (digit >= '0' && digit <= '9') return digit - '0';
    if (digit >= 'a' && digit <= 'f') return digit - 'a' + 10;
    if (digit >= 'A' && digit <= 'F') return digit - 'A' + 10;
    return -1;
}

static int rc532_sweep_parse_key(const char* text,
                                 uint8_t out_key[RC532_EXACT_KEY_BYTES]) {
    size_t index;

    if (text == NULL || out_key == NULL) return 0;
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) text += 2;
    if (strlen(text) != 2u * RC532_EXACT_KEY_BYTES) return 0;
    for (index = 0u; index < RC532_EXACT_KEY_BYTES; ++index) {
        const int high = rc532_sweep_hex_digit_value(text[2u * index]);
        const int low = rc532_sweep_hex_digit_value(text[2u * index + 1u]);

        if (high < 0 || low < 0) return 0;
        out_key[index] = (uint8_t)((high << 4u) | low);
    }
    return 1;
}

static int rc532_sweep_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!speck32_sweep_parse_u64_hex(text, &value) || value > UINT32_MAX) return 0;
    *out_value = (uint32_t)value;
    return 1;
}

static int rc532_sweep_parse_rounds(const char* text, unsigned int* out_value) {
    size_t value;

    if (!speck32_sweep_parse_unsigned_size(text, &value) || value > UINT_MAX) return 0;
    *out_value = (unsigned int)value;
    return 1;
}

static int rc532_sweep_parse_selector_weight(const char* text,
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

static int rc532_sweep_paths_conflict(const char* left, const char* right) {
    return left != NULL && right != NULL && strcmp(left, right) == 0;
}

static int rc532_sweep_parse_options(int argc,
                                     char** argv,
                                     rc532_sweep_kind_t kind,
                                     rc532_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->total_rounds = 12u;
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->ddt_top_k = 256u;
    options->selector_max_weight = 2u;
    options->fixed_input_side = true;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = SPECK32_SWEEP_DISCOVERY_RMS;
    options->tail_fraction = 0.20;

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
        if (strcmp(argument, "--final-half-round") == 0) {
            options->final_half_round = true;
            continue;
        }
        if (++index >= argc) return -1;
        if (strcmp(argument, "--total-rounds") == 0) {
            if (!rc532_sweep_parse_rounds(argv[index], &options->total_rounds)) return -1;
        } else if (strcmp(argument, "--offset") == 0) {
            if (!rc532_sweep_parse_rounds(argv[index], &options->offset)) return -1;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!rc532_sweep_parse_rounds(argv[index], &options->rounds)) return -1;
            options->rounds_is_set = true;
        } else if (strcmp(argument, "--key") == 0) {
            if (!rc532_sweep_parse_key(argv[index], options->key)) return -1;
            options->key_is_set = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->key_count) ||
                options->key_count == 0u) return -1;
            options->key_count_is_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!speck32_sweep_parse_u64_hex(argv[index], &options->seed)) return -1;
            options->seed_is_set = true;
        } else if (strcmp(argument, "--fixed-side") == 0 && kind == RC532_SWEEP_LINEAR) {
            if (strcmp(argv[index], "input") == 0) options->fixed_input_side = true;
            else if (strcmp(argv[index], "output") == 0) options->fixed_input_side = false;
            else return -1;
            options->fixed_side_is_set = true;
        } else if (strcmp(argument, "--selector-weight") == 0) {
            if (!rc532_sweep_parse_selector_weight(argv[index], &options->selector_max_weight)) return -1;
            options->selector_weight_is_set = true;
        } else if (strcmp(argument, "--selectors-file") == 0) {
            options->selectors_file_path = argv[index];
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
        } else if (strcmp(argument, "--ddt-v2-csv-output") == 0 && kind == RC532_SWEEP_DL) {
            options->ddt_v2_csv_output_path = argv[index];
        } else if (strcmp(argument, "--ddt-zero-csv-output") == 0 && kind == RC532_SWEEP_DL) {
            options->ddt_zero_csv_output_path = argv[index];
        } else if (strcmp(argument, "--ddt-top") == 0 && kind == RC532_SWEEP_DL) {
            if (!speck32_sweep_parse_unsigned_size(argv[index], &options->ddt_top_k) ||
                options->ddt_top_k == 0u) return -1;
            options->ddt_top_is_set = true;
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
        } else if (strcmp(argument, "--tail-fraction") == 0) {
            if (!speck32_sweep_parse_unit_fraction(argv[index], &options->tail_fraction)) return -1;
            options->tail_fraction_is_set = true;
        } else {
            return -1;
        }
    }

    if (options->key_is_set == options->key_count_is_set ||
        (options->seed_is_set && !options->key_count_is_set) ||
        (options->csv_output_path == NULL && options->zc_csv_output_path == NULL &&
         options->v2_csv_output_path == NULL && options->ddt_v2_csv_output_path == NULL &&
         options->ddt_zero_csv_output_path == NULL) ||
        (kind == RC532_SWEEP_LINEAR && !options->fixed_side_is_set) ||
        (options->selectors_file_path != NULL && options->selector_weight_is_set) ||
        !rc532_exact_rounds_supported(options->total_rounds)) return -1;
    if (!options->rounds_is_set) {
        options->rounds = options->offset == 0u
            ? options->total_rounds
            : options->total_rounds - options->offset + 1u;
    }
    if (!rc532_exact_round_window_half_supported(options->total_rounds,
                                                  options->offset,
                                                  options->rounds,
                                                  options->final_half_round ? 1u : 0u) ||
        (options->v2_top_is_set && options->v2_csv_output_path == NULL) ||
        (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE &&
         (options->csv_output_path == NULL || !options->key_count_is_set ||
          options->key_count < 2u)) ||
        (options->tail_fraction_is_set &&
         options->discovery_mode != SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) ||
        (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL &&
         (options->csv_output_path == NULL || !options->key_count_is_set)) ||
        (options->v2_csv_output_path != NULL && options->key_count_is_set &&
         options->key_count > UINT8_MAX) ||
        (options->ddt_v2_csv_output_path != NULL && options->key_count_is_set &&
         options->key_count > UINT8_MAX) ||
        (options->ddt_top_is_set && options->ddt_v2_csv_output_path == NULL &&
         options->ddt_zero_csv_output_path == NULL) ||
        rc532_sweep_paths_conflict(options->csv_output_path, options->zc_csv_output_path) ||
        rc532_sweep_paths_conflict(options->csv_output_path, options->v2_csv_output_path) ||
        rc532_sweep_paths_conflict(options->csv_output_path, options->ddt_v2_csv_output_path) ||
        rc532_sweep_paths_conflict(options->csv_output_path, options->ddt_zero_csv_output_path) ||
        rc532_sweep_paths_conflict(options->zc_csv_output_path, options->v2_csv_output_path) ||
        rc532_sweep_paths_conflict(options->zc_csv_output_path, options->ddt_v2_csv_output_path) ||
        rc532_sweep_paths_conflict(options->zc_csv_output_path, options->ddt_zero_csv_output_path) ||
        rc532_sweep_paths_conflict(options->v2_csv_output_path, options->ddt_v2_csv_output_path) ||
        rc532_sweep_paths_conflict(options->v2_csv_output_path, options->ddt_zero_csv_output_path) ||
        rc532_sweep_paths_conflict(options->ddt_v2_csv_output_path, options->ddt_zero_csv_output_path) ||
        (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) ||
        (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) ||
        (options->backend == FWHT_BACKEND_GPU && options->use_codebook)) return -1;
    return speck32_sweep_prepare_random_seed(options->key_count_is_set,
                                              options->seed_is_set,
                                              &options->seed)
        ? 0
        : -1;
}

static void rc532_sweep_print_usage(const char* program, rc532_sweep_kind_t kind) {
    fprintf(stderr,
            "Usage: %s [--total-rounds <n>] [--offset <n>] [--rounds <n>] [--final-half-round] \\\n"
            "       (--key <hex128> | --num-keys <n> [--seed <u64>]) \\\n"
            "       [--csv-output <path> | --zc-csv-output <path> | --v2-csv-output <path>] [options]\n"
            "\n"
            "Exact RC5-16/r/16 32-bit-block %s selector discovery.\n"
            "\n"
            "Options:\n"
            "  --total-rounds <n>     Expanded RC5 round count (default: 12).\n"
            "  --offset <n>           First conventional round; zero includes whitening.\n"
            "  --rounds <n>           RC5 round-window length (default: through the final round).\n"
            "  --final-half-round     Apply the A update of the next conventional round.\n"
            "  --key <hex128>         One 128-bit RC5 key, in byte order as written.\n"
            "  --num-keys <n>         Deterministically sample n master keys.\n"
            "  --seed <u64>           Seed for sampled keys; random when omitted.\n"
            "  --fixed-side <side>    input or output (linear only).\n"
            "  --selector-weight <w>  1 or 1-2 (default: 1-2).\n"
            "  --selectors-file <path> Explicit selector list (one hex/decimal uint32 per line,\n"
            "                        '#' comments and blank lines skipped); mutually exclusive\n"
            "                        with --selector-weight.\n"
            "  --csv-output <path>    Write ranking CSV.\n"
            "  --zc-csv-output <path> Write all-key exact-zero coefficients.\n"
            "  --v2-csv-output <path> Write top all-key Walsh v2 candidates.\n"
            "  --v2-top <n>           Number of v2 candidates (default: 256).\n"
            "%s"
            "  --top <n>              Ranking rows per selector (default: 5).\n"
            "  --chunk-size <n>       Selectors retained at once (default: auto).\n"
            "  --backend <name>       auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>          OpenMP worker count (default: runtime).\n"
            "  --gpu-device <n>       CUDA device index (default: 0).\n"
            "  --discovery-mode <m>   rms, stable, or lower-tail (default: rms).\n"
            "  --tail-fraction <q>    Lower-tail fraction in (0, 1] (default: 0.20).\n"
            "  --codebook             Materialize a 16 GiB full-block codebook per key.\n"
            "  --force                Required to execute the 2^32 spectra.\n"
            "  --unsafe-memory        Override detected-RAM guard.\n"
            "  --dry-run              Print the plan without allocating spectra.\n"
            "  --help                 Show this message.\n"
            "\n"
            "The default sweep covers all 528 masks of Hamming weight 1 or 2.\n"
            "Lower-tail ranks the mean of the weakest ceil(q * num-keys) absolute coefficients.\n"
            "%s"
            "\n"
            "%s\n",
            program,
            kind == RC532_SWEEP_LINEAR ? "linear" : "differential-linear",
            kind == RC532_SWEEP_DL
                ? "  --ddt-top <n>           Cap on retained pre-FWHT DDT candidates (default: 256).\n"
                  "  --ddt-v2-csv-output <path>  Write top nonzero pre-FWHT DDT cells, ranked by\n"
                  "                        minimum 2-adic valuation across tested keys.\n"
                  "  --ddt-zero-csv-output <path>  Write up to --ddt-top pre-FWHT DDT cells that are\n"
                  "                        exactly zero for every tested key, plus the true total count.\n"
                : "",
            kind == RC532_SWEEP_DL
                ? "--ddt-v2-csv-output/--ddt-zero-csv-output reuse the pre-FWHT derivative histogram\n"
                  "already held for each (key, input-difference) pair; supported on --backend cpu,\n"
                  "openmp, and gpu (device-resident). The zero DDT cell at output difference 0 is\n"
                  "always excluded: for a permutation it is identically zero for every nonzero input\n"
                  "difference.\n"
                : "",
            kind == RC532_SWEEP_LINEAR
                ? "A fixed input mask sweeps output masks; a fixed output mask sweeps input masks."
                : "The zero output mask is excluded from ranking because its coefficient is always 1.");
}

static void rc532_sweep_format_key(const uint8_t key[RC532_EXACT_KEY_BYTES],
                                   char buffer[2u * RC532_EXACT_KEY_BYTES + 3u]) {
    size_t index;

    buffer[0] = '0';
    buffer[1] = 'x';
    for (index = 0u; index < RC532_EXACT_KEY_BYTES; ++index) {
        snprintf(buffer + 2u + 2u * index, 3u, "%02x", key[index]);
    }
}

static void rc532_sweep_sample_key(uint64_t* state,
                                   uint8_t key[RC532_EXACT_KEY_BYTES]) {
    size_t word_index;

    for (word_index = 0u; word_index < RC532_EXACT_KEY_BYTES / sizeof(uint64_t);
         ++word_index) {
        const uint64_t word = speck32_sweep_splitmix64_next(state);
        size_t byte_index;

        for (byte_index = 0u; byte_index < sizeof(word); ++byte_index) {
            key[word_index * sizeof(word) + byte_index] =
                (uint8_t)(word >> (8u * byte_index));
        }
    }
}

static size_t rc532_sweep_enumerate_selectors(unsigned int max_weight,
                                               uint32_t out_values[528]) {
    size_t count = 0u;
    unsigned int bit;

    for (bit = 0u; bit < RC532_EXACT_BLOCK_BITS; ++bit) {
        out_values[count++] = UINT32_C(1) << bit;
    }
    if (max_weight == 1u) return count;
    for (bit = 0u; bit < RC532_EXACT_BLOCK_BITS; ++bit) {
        unsigned int paired_bit;

        for (paired_bit = bit + 1u; paired_bit < RC532_EXACT_BLOCK_BITS; ++paired_bit) {
            out_values[count++] = (UINT32_C(1) << bit) | (UINT32_C(1) << paired_bit);
        }
    }
    return count;
}

static void rc532_sweep_write_header(FILE* output,
                                     rc532_sweep_kind_t kind,
                                     bool stable,
                                     bool lower_tail) {
    fputs("total_rounds,offset,rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (stable || lower_tail) {
        fputs("discovery_mode,discovery_key_count,", output);
    }
    if (lower_tail) fputs("tail_fraction,tail_key_count,", output);
    if (kind == RC532_SWEEP_LINEAR) {
        fputs("fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2",
              output);
    } else {
        fputs("fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2",
              output);
    }
    if (stable) fputs(",mean_abs_pow2,stddev_abs_pow2", output);
    fputc('\n', output);
}

static void rc532_sweep_write_metadata_prefix(FILE* output,
                                              const rc532_sweep_options_t* options) {
    char key_hex[2u * RC532_EXACT_KEY_BYTES + 3u] = "";
    char key_count[32] = "";
    char seed_hex[32] = "";

    if (options->key_is_set) {
        rc532_sweep_format_key(options->key, key_hex);
    } else {
        snprintf(key_count, sizeof(key_count), "%zu", options->key_count);
        snprintf(seed_hex, sizeof(seed_hex), "0x%016" PRIx64, options->seed);
    }
        fprintf(output,
            "%u,%u,%u,%s,%s,%s,%s,",
            options->total_rounds,
            options->offset,
            options->rounds,
            options->key_count_is_set ? "random_keys" : "single_key",
            key_hex,
            key_count,
            seed_hex);
    if (options->discovery_mode != SPECK32_SWEEP_DISCOVERY_RMS) {
        fprintf(output, "%s,%zu,",
                speck32_sweep_discovery_mode_name(options->discovery_mode),
                options->key_count);
        if (options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL) {
            fprintf(output, "%.17g,%zu,", options->tail_fraction, options->tail_key_count);
        }
    }
}

static void rc532_sweep_write_rows(FILE* output,
                                   const rc532_sweep_options_t* options,
                                   rc532_sweep_kind_t kind,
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
        const bool lower_tail = options->discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
        const char* metric_name = lower_tail ? "lower_tail_mean_abs" :
            stable ? "mean_abs_minus_stddev" :
            rms ? "rms" : kind == RC532_SWEEP_LINEAR ? "correlation" : "coefficient";

        speck32_sweep_format_abs_power_of_two(entries[index].value,
                                               absolute,
                                               sizeof(absolute));
        if (rms || stable || lower_tail) {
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
        rc532_sweep_write_metadata_prefix(output, options);
        if (kind == RC532_SWEEP_LINEAR) {
            fprintf(output,
                    "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s",
                    options->fixed_input_side ? "input" : "output",
                    selector,
                    rc532_exact_hamming_weight(selector),
                    index + 1u,
                    entries[index].mask,
                    metric_name,
                    metric,
                    absolute);
        } else {
            fprintf(output,
                    "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s",
                    selector,
                    rc532_exact_hamming_weight(selector),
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

static void rc532_sweep_write_aux_header(FILE* output,
                                         rc532_sweep_kind_t kind,
                                         bool discovery_mode,
                                         bool lower_tail,
                                         bool v2) {
    fputs("total_rounds,offset,rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (discovery_mode) fputs("discovery_mode,discovery_key_count,", output);
    if (lower_tail) fputs("tail_fraction,tail_key_count,", output);
    if (kind == RC532_SWEEP_LINEAR) {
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

static void rc532_sweep_write_zc_entry(FILE* output,
                                       const rc532_sweep_options_t* options,
                                       rc532_sweep_kind_t kind,
                                       uint32_t selector,
                                       uint32_t free_mask) {
    rc532_sweep_write_metadata_prefix(output, options);
    if (kind == RC532_SWEEP_LINEAR) {
        fprintf(output,
                "%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                options->fixed_input_side ? "input" : "output",
                selector,
                rc532_exact_hamming_weight(selector),
                free_mask);
    } else {
        fprintf(output,
                "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                selector,
                rc532_exact_hamming_weight(selector),
                free_mask);
    }
}

static void rc532_sweep_write_v2_entry(FILE* output,
                                       const rc532_sweep_options_t* options,
                                       rc532_sweep_kind_t kind,
                                       const discovery_v2_entry_t* entry,
                                       size_t rank) {
    rc532_sweep_write_metadata_prefix(output, options);
    if (kind == RC532_SWEEP_LINEAR) {
        fprintf(output,
                "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                options->fixed_input_side ? "input" : "output",
                entry->fixed_mask,
                rc532_exact_hamming_weight(entry->fixed_mask),
                rank,
                entry->free_mask,
                entry->min_walsh_v2,
                entry->keys_above_min_v2);
    } else {
        fprintf(output,
                "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                entry->fixed_mask,
                rc532_exact_hamming_weight(entry->fixed_mask),
                rank,
                entry->free_mask,
                entry->min_walsh_v2,
                entry->keys_above_min_v2);
    }
}

/* --ddt-v2-csv-output / --ddt-zero-csv-output rank the pre-FWHT derivative
 * histogram itself (DDT_E(delta,gamma), the exact per-key derivative pair
 * count for each output mask) rather than the post-FWHT coefficient
 * spectrum. Reuses the same discovery_v2_entry_t/discovery_v2_insert_top
 * machinery as --v2-csv-output above, just fed the histogram before it is
 * transformed. DL only, so the column names below are fixed to the DL
 * naming already used by rc532_sweep_write_aux_header/rc532_sweep_write_v2_entry. */
static void rc532_sweep_write_ddt_aux_header(FILE* output,
                                             bool discovery_mode,
                                             bool lower_tail,
                                             bool v2) {
    fputs("total_rounds,offset,rounds,key_mode,key_hex,num_keys,seed_hex,",
          output);
    if (discovery_mode) fputs("discovery_mode,discovery_key_count,", output);
    if (lower_tail) fputs("tail_fraction,tail_key_count,", output);
    fputs(v2
              ? "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_ddt_v2,keys_above_min_ddt_v2,property\n"
              : "fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,total_zero_ddt_cells,property\n",
          output);
}

static void rc532_sweep_write_ddt_v2_entry(FILE* output,
                                           const rc532_sweep_options_t* options,
                                           const discovery_v2_entry_t* entry,
                                           size_t rank) {
    rc532_sweep_write_metadata_prefix(output, options);
    fprintf(output,
            "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,ddt_divisible_by_2_power_all_tested_keys\n",
            entry->fixed_mask,
            rc532_exact_hamming_weight(entry->fixed_mask),
            rank,
            entry->free_mask,
            entry->min_walsh_v2,
            entry->keys_above_min_v2);
}

static void rc532_sweep_write_ddt_zero_entry(FILE* output,
                                             const rc532_sweep_options_t* options,
                                             const discovery_v2_entry_t* entry,
                                             uint64_t total_zero_count) {
    rc532_sweep_write_metadata_prefix(output, options);
    fprintf(output,
            "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",%" PRIu64 ",DDT_all_tested_keys_exact_zero\n",
            entry->fixed_mask,
            rc532_exact_hamming_weight(entry->fixed_mask),
            entry->free_mask,
            total_zero_count);
}

static void rc532_sweep_update_auxiliary(uint64_t* zero_survivors,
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

static void rc532_sweep_accumulate_squared(double* sum_squared,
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

static void rc532_sweep_finish_rms(double* spectrum,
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

static void rc532_sweep_accumulate_stable(float* mean_abs,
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

static void rc532_sweep_initialize_lower_tail(float* lower_tail,
                                              size_t tail_key_count,
                                              size_t spectrum_length) {
    speck32_sweep_initialize_lower_tail(lower_tail, tail_key_count, spectrum_length);
}

static void rc532_sweep_accumulate_lower_tail(float* lower_tail,
                                              size_t tail_key_count,
                                              const double* spectrum,
                                              size_t spectrum_length) {
    speck32_sweep_accumulate_lower_tail(lower_tail, tail_key_count, spectrum, spectrum_length);
}

static fwht_status_t rc532_sweep_build_codebook(const rc532_exact_key_t* schedule,
                                                 uint32_t* codebook,
                                                 size_t codebook_length) {
    return rc532_exact_build_codebook(schedule, codebook, codebook_length);
}

static fwht_status_t rc532_sweep_fill_spectrum(const rc532_sweep_options_t* options,
                                               rc532_sweep_kind_t kind,
                                               const rc532_exact_key_t* schedule,
                                               uint32_t selector,
                                               const uint32_t* codebook,
                                               fwht_context_t* context,
                                               double* spectrum,
                                               size_t spectrum_length) {
    if (options->backend == FWHT_BACKEND_GPU) {
        if (kind == RC532_SWEEP_LINEAR) {
            return options->fixed_input_side
                ? rc532_exact_gpu_linear_output_spectrum_from_input_mask(
                    schedule, selector, spectrum, spectrum_length, options->gpu_device)
                : rc532_exact_gpu_linear_input_spectrum_from_output_mask(
                    schedule, selector, spectrum, spectrum_length, options->gpu_device);
        }
        return rc532_exact_gpu_dl_output_spectrum_from_input_difference(
            schedule, selector, spectrum, spectrum_length, options->gpu_device);
    }
    if (kind == RC532_SWEEP_LINEAR) {
        return options->fixed_input_side
            ? rc532_exact_linear_output_spectrum_from_input_mask(
                schedule, selector, codebook, context, spectrum, spectrum_length)
            : rc532_exact_linear_input_spectrum_from_output_mask(
                schedule, selector, codebook, context, spectrum, spectrum_length);
    }
    return rc532_exact_dl_output_spectrum_from_input_difference(
        schedule, selector, codebook, context, spectrum, spectrum_length);
}

/* Mirrors rc532_exact.c's private transform_normalize() exactly (same FWHT
 * entry points, same 1/2^32 normalization constant) so that hooking the
 * pre-FWHT DDT histogram in main() and then transforming it here produces a
 * bit-identical spectrum to the all-in-one
 * rc532_exact_dl_output_spectrum_from_input_difference() used when DDT
 * tracking is not requested. Only used by main()'s CPU/OpenMP DDT branch --
 * the GPU DDT branch (rc532_exact_gpu_ddt_state_update) transforms and
 * normalizes on device instead. context is always non-NULL here because
 * the CPU/OpenMP backends both create an fwht_context_t in main(). */
static fwht_status_t rc532_sweep_transform_normalize(fwht_context_t* context,
                                                      double* spectrum,
                                                      size_t spectrum_length) {
    fwht_status_t status = context == NULL ? fwht_f64(spectrum, spectrum_length)
                                           : fwht_transform_f64(context, spectrum, spectrum_length);
    long long index;

    if (status != FWHT_SUCCESS) return status;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= 1.0 / 4294967296.0;
    }
    return FWHT_SUCCESS;
}

static int rc532_sweep_size_multiply(size_t left, size_t right, size_t* out_value) {
    if (left != 0u && right > SIZE_MAX / left) return 0;
    *out_value = left * right;
    return 1;
}

static void rc532_sweep_print_plan(const rc532_sweep_options_t* options,
                                   rc532_sweep_kind_t kind,
                                   size_t selector_count,
                                   size_t total_bytes,
                                   size_t selector_bytes,
                                   size_t codebook_bytes) {
    printf("RC5-16/r/16 exact 32-bit-block %s sweep\n",
           kind == RC532_SWEEP_LINEAR ? "linear" : "differential-linear");
    printf("  total rounds: %u\n  offset/window: %u/%u\n",
           options->total_rounds, options->offset, options->rounds);
    if (options->final_half_round) puts("  final half round: enabled");
    if (kind == RC532_SWEEP_LINEAR) {
        printf("  fixed side: %s\n", options->fixed_input_side ? "input" : "output");
    }
    printf("  selectors: %zu\n  backend: %s\n  chunk size: %zu%s\n",
           selector_count,
           fwht_backend_name(options->backend),
           options->chunk_size,
           options->requested_chunk_size == 0u ? " (auto)" : "");
    if (options->key_is_set) {
        char key_hex[2u * RC532_EXACT_KEY_BYTES + 3u];
        rc532_sweep_format_key(options->key, key_hex);
        printf("  key: %s\n", key_hex);
    } else {
        printf("  sampled keys: %zu\n  seed: 0x%016" PRIx64 "\n",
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
    if (options->ddt_v2_csv_output_path != NULL) {
        printf("  pre-FWHT DDT 2-adic CSV: %s (top %zu)\n",
               options->ddt_v2_csv_output_path, options->ddt_top_k);
    }
    if (options->ddt_zero_csv_output_path != NULL) {
        printf("  pre-FWHT DDT zero-cell CSV: %s (up to %zu rows, plus true total count)\n",
               options->ddt_zero_csv_output_path, options->ddt_top_k);
    }
}

#ifndef RC532_SWEEP_NO_ENTRYPOINT
int main(int argc, char** argv) {
    const char* program_name = strrchr(argv[0], '/');
    const char* executable_name = program_name == NULL ? argv[0] : program_name + 1u;
    const rc532_sweep_kind_t kind = strstr(executable_name, "_dl_") != NULL
        ? RC532_SWEEP_DL
        : RC532_SWEEP_LINEAR;
    rc532_sweep_options_t options;
    uint32_t builtin_selectors[528];
    uint32_t* selectors_file_values = NULL;
    uint32_t* selectors = builtin_selectors;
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
    size_t ddt_zero_bytes = 0u;
    size_t ddt_v2_bytes = 0u;
    size_t ddt_entries_bytes = 0u;
    size_t accumulator_bytes = 0u;
    size_t stable_bytes = 0u;
    size_t lower_tail_bytes = 0u;
    bool rms;
    bool stable;
    bool lower_tail;
    bool need_ranking;
    bool need_zc;
    bool need_v2;
    bool need_ddt_v2;
    bool need_ddt_zero;
    bool need_ddt;
    bool use_gpu_linear_accumulator;
    double* spectra = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    float* lower_tail_values = NULL;
    uint32_t* codebook = NULL;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    size_t v2_entry_count = 0u;
    uint64_t* ddt_zero_survivors = NULL;
    uint8_t* ddt_min_v2 = NULL;
    uint8_t* ddt_key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* ddt_v2_entries = NULL;
    discovery_v2_entry_t* ddt_zero_entries = NULL;
    size_t ddt_v2_entry_count = 0u;
    size_t ddt_zero_entry_count = 0u;
    uint64_t ddt_total_zero_count = 0u;
    rc532_gpu_ddt_state_t* gpu_ddt_state = NULL;
    rc532_gpu_linear_state_t* gpu_linear_state = NULL;
    fwht_context_t* context = NULL;
    fwht_config_t config;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    FILE* ddt_v2_output = NULL;
    FILE* ddt_zero_output = NULL;
    int result = EXIT_FAILURE;
    int parse_result = rc532_sweep_parse_options(argc, argv, kind, &options);

    if (parse_result != 0) {
        rc532_sweep_print_usage(argv[0], kind);
        return parse_result > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (options.selectors_file_path != NULL) {
        selectors_file_values = speck32_sweep_read_selectors_file(options.selectors_file_path,
                                                                    &selector_count);
        if (selectors_file_values == NULL) {
            fputs("Unable to read RC5-32 selectors file.\n", stderr);
            return EXIT_FAILURE;
        }
        selectors = selectors_file_values;
    } else {
        selector_count = rc532_sweep_enumerate_selectors(options.selector_max_weight, builtin_selectors);
    }
    spectrum_length = rc532_exact_analysis_domain_size();
    spectrum_bytes = rc532_exact_required_spectrum_bytes();
    key_count = options.key_count_is_set ? options.key_count : 1u;
    rms = options.csv_output_path != NULL && key_count > 1u &&
        options.discovery_mode == SPECK32_SWEEP_DISCOVERY_RMS;
    stable = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_STABLE;
    lower_tail = options.discovery_mode == SPECK32_SWEEP_DISCOVERY_LOWER_TAIL;
    if (lower_tail) {
        options.tail_key_count = (size_t)ceil(options.tail_fraction * (double)key_count);
        if (options.tail_key_count == 0u || options.tail_key_count > key_count) {
            fputs("RC5-32 lower-tail key count is invalid.\n", stderr);
            free(selectors_file_values);
            return EXIT_FAILURE;
        }
    }
    need_ranking = options.csv_output_path != NULL;
    need_zc = options.zc_csv_output_path != NULL;
    need_v2 = options.v2_csv_output_path != NULL;
    need_ddt_v2 = options.ddt_v2_csv_output_path != NULL;
    need_ddt_zero = options.ddt_zero_csv_output_path != NULL;
    need_ddt = need_ddt_v2 || need_ddt_zero;
    use_gpu_linear_accumulator = options.backend == FWHT_BACKEND_GPU &&
        kind == RC532_SWEEP_LINEAR && !stable && !lower_tail &&
        (!need_ranking || rms) && (rms || need_zc || need_v2);
    zero_word_count = (spectrum_length + 63u) / 64u;
    codebook_bytes = options.use_codebook ? rc532_exact_required_codebook_bytes() : 0u;
    if (spectrum_length == 0u || spectrum_bytes == 0u ||
        !rc532_sweep_size_multiply(spectrum_length, sizeof(uint64_t), &zero_bytes)) {
        fputs("RC5-32 sweep memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    zero_bytes = need_zc ? zero_word_count * sizeof(uint64_t) : 0u;
    if (need_v2 && !rc532_sweep_size_multiply(spectrum_length, 2u, &v2_bytes)) {
        fputs("RC5-32 sweep auxiliary memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    if (need_ddt_zero && !rc532_sweep_size_multiply(spectrum_length, sizeof(uint64_t), &ddt_zero_bytes)) {
        fputs("RC5-32 sweep memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    ddt_zero_bytes = need_ddt_zero ? zero_word_count * sizeof(uint64_t) : 0u;
    if (need_ddt_v2 && !rc532_sweep_size_multiply(spectrum_length, 2u, &ddt_v2_bytes)) {
        fputs("RC5-32 sweep auxiliary memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    if ((need_ddt_v2 || need_ddt_zero) &&
        options.ddt_top_k > SIZE_MAX / sizeof(discovery_v2_entry_t)) {
        fputs("RC5-32 sweep auxiliary memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    ddt_entries_bytes = (need_ddt_v2 ? options.ddt_top_k * sizeof(discovery_v2_entry_t) : 0u) +
        (need_ddt_zero ? options.ddt_top_k * sizeof(discovery_v2_entry_t) : 0u);
    accumulator_bytes = rms ? spectrum_bytes : 0u;
    stable_bytes = stable ? 2u * spectrum_length * sizeof(float) : 0u;
    if (lower_tail &&
        (!rc532_sweep_size_multiply(options.tail_key_count, spectrum_length, &lower_tail_bytes) ||
         !rc532_sweep_size_multiply(lower_tail_bytes, sizeof(float), &lower_tail_bytes))) {
        fputs("RC5-32 lower-tail memory calculation overflowed.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    selector_bytes = spectrum_bytes + accumulator_bytes + stable_bytes + lower_tail_bytes + zero_bytes +
        v2_bytes + ddt_zero_bytes + ddt_v2_bytes;
    options.chunk_size = options.requested_chunk_size == 0u
        ? speck32_sweep_choose_auto_chunk_size(selector_count,
                                                selector_bytes,
                                                codebook_bytes,
                                                4u)
        : options.requested_chunk_size;
    if (options.chunk_size == 0u || !rc532_sweep_size_multiply(options.chunk_size,
                                                                selector_bytes,
                                                                &total_bytes) ||
        total_bytes > SIZE_MAX - codebook_bytes - ddt_entries_bytes ||
        !rc532_sweep_size_multiply(options.chunk_size, spectrum_bytes,
                                   &spectrum_buffer_bytes)) {
        fputs("RC5-32 sweep batch size is invalid.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    total_bytes += codebook_bytes + ddt_entries_bytes;
    rc532_sweep_print_plan(&options,
                           kind,
                           selector_count,
                           total_bytes,
                           selector_bytes,
                           codebook_bytes);
    if (options.dry_run) {
        free(selectors_file_values);
        return EXIT_SUCCESS;
    }
    if (!options.force) {
        fputs("Refusing RC5-32 selector sweep without --force.\n", stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    if (!options.unsafe_memory && speck32_sweep_detect_physical_memory_bytes() != 0u &&
        total_bytes > speck32_sweep_detect_physical_memory_bytes()) {
        fputs("Refusing RC5-32 selector sweep above detected physical memory; use --unsafe-memory to override.\n",
              stderr);
        free(selectors_file_values);
        return EXIT_FAILURE;
    }
    if (!use_gpu_linear_accumulator || rms) {
        spectra = (double*)malloc(spectrum_buffer_bytes);
    }
    if (rms && !use_gpu_linear_accumulator) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length,
                                      sizeof(*sum_squared));
    }
    if (stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length,
                                         sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length,
                                       sizeof(*stable_m2_abs));
    }
    if (lower_tail) {
        size_t lower_tail_element_count;

        if (!rc532_sweep_size_multiply(options.chunk_size, options.tail_key_count,
                                       &lower_tail_element_count) ||
            !rc532_sweep_size_multiply(lower_tail_element_count, spectrum_length,
                                       &lower_tail_element_count)) {
            fputs("RC5-32 lower-tail allocation calculation overflowed.\n", stderr);
            goto cleanup;
        }
        lower_tail_values = (float*)malloc(lower_tail_element_count * sizeof(*lower_tail_values));
    }
    if (need_zc) zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_bytes);
    if (need_v2) {
        min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
    }
    if (need_ddt_zero) {
        ddt_zero_survivors = (uint64_t*)malloc(options.chunk_size * ddt_zero_bytes);
        ddt_zero_entries = (discovery_v2_entry_t*)malloc(options.ddt_top_k * sizeof(*ddt_zero_entries));
    }
    if (need_ddt_v2) {
        ddt_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        ddt_key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length);
        ddt_v2_entries = (discovery_v2_entry_t*)malloc(options.ddt_top_k * sizeof(*ddt_v2_entries));
    }
    if (options.use_codebook) codebook = (uint32_t*)malloc(codebook_bytes);
    if (((!use_gpu_linear_accumulator || rms) && spectra == NULL) ||
        (rms && !use_gpu_linear_accumulator && sum_squared == NULL) ||
        (stable && (stable_mean_abs == NULL || stable_m2_abs == NULL)) ||
        (lower_tail && lower_tail_values == NULL) ||
        (need_zc && zero_survivors == NULL) ||
        (need_v2 && (min_walsh_v2 == NULL || key_count_at_min_v2 == NULL ||
                     v2_entries == NULL)) ||
        (need_ddt_zero && (ddt_zero_survivors == NULL || ddt_zero_entries == NULL)) ||
        (need_ddt_v2 && (ddt_min_v2 == NULL || ddt_key_count_at_min_v2 == NULL ||
                         ddt_v2_entries == NULL)) ||
        (options.use_codebook && codebook == NULL)) {
        fputs("Unable to allocate RC5-32 sweep working memory.\n", stderr);
        goto cleanup;
    }
    if (options.backend != FWHT_BACKEND_GPU) {
        config = fwht_default_config();
        config.backend = options.backend;
        config.num_threads = options.num_threads;
        context = fwht_create_context(&config);
        if (context == NULL) {
            fputs("Unable to create the selected FWHT context.\n", stderr);
            goto cleanup;
        }
    }
    if (need_ranking) {
        output = fopen(options.csv_output_path, "w");
        if (output == NULL) goto cleanup;
        rc532_sweep_write_header(output, kind, stable, lower_tail);
    }
    if (need_zc) {
        zc_output = fopen(options.zc_csv_output_path, "w");
        if (zc_output == NULL) goto cleanup;
        rc532_sweep_write_aux_header(zc_output, kind, stable || lower_tail, lower_tail, false);
    }
    if (need_v2) {
        v2_output = fopen(options.v2_csv_output_path, "w");
        if (v2_output == NULL) goto cleanup;
        rc532_sweep_write_aux_header(v2_output, kind, stable || lower_tail, lower_tail, true);
    }
    if (need_ddt_v2) {
        ddt_v2_output = fopen(options.ddt_v2_csv_output_path, "w");
        if (ddt_v2_output == NULL) goto cleanup;
        rc532_sweep_write_ddt_aux_header(ddt_v2_output, stable || lower_tail, lower_tail, true);
    }
    if (need_ddt_zero) {
        ddt_zero_output = fopen(options.ddt_zero_csv_output_path, "w");
        if (ddt_zero_output == NULL) goto cleanup;
        rc532_sweep_write_ddt_aux_header(ddt_zero_output, stable || lower_tail, lower_tail, false);
    }

    for (size_t selector_start = 0u; selector_start < selector_count;
         selector_start += options.chunk_size) {
        const size_t active_selector_count = selector_count - selector_start < options.chunk_size
            ? selector_count - selector_start
            : options.chunk_size;
        uint64_t state = options.seed;

        if (need_zc && !use_gpu_linear_accumulator) {
            memset(zero_survivors, 0xff, active_selector_count * zero_bytes);
        }
        if (need_v2 && !use_gpu_linear_accumulator) {
            memset(min_walsh_v2,
                   DISCOVERY_V2_UNSEEN,
                   active_selector_count * spectrum_length);
            memset(key_count_at_min_v2, 0, active_selector_count * spectrum_length);
        }
        if (use_gpu_linear_accumulator) {
            gpu_linear_state = rc532_exact_gpu_linear_state_create(
                active_selector_count,
                options.fixed_input_side ? 1 : 0,
                rms ? 1 : 0,
                need_zc ? 1 : 0,
                need_v2 ? 1 : 0,
                options.gpu_device);
            if (gpu_linear_state == NULL) {
                fputs("Unable to create the RC5-32 GPU linear accumulator.\n", stderr);
                goto cleanup;
            }
        }
        if (need_ddt && options.backend == FWHT_BACKEND_GPU) {
            /* Device-resident equivalent of the host memsets below: the
             * accumulator arrays are initialized on device inside _create
             * and stay there across the whole key loop for this chunk,
             * copied into ddt_zero_survivors/ddt_min_v2/ddt_key_count_at_min_v2
             * only once, by _finalize, after the key loop. */
            gpu_ddt_state = rc532_exact_gpu_ddt_state_create(active_selector_count,
                                                              need_ddt_zero ? 1 : 0,
                                                              need_ddt_v2 ? 1 : 0,
                                                              options.gpu_device);
            if (gpu_ddt_state == NULL) {
                fputs("Unable to create the RC5-32 GPU DDT accumulator.\n", stderr);
                goto cleanup;
            }
        } else {
            if (need_ddt_zero) memset(ddt_zero_survivors, 0xff, active_selector_count * ddt_zero_bytes);
            if (need_ddt_v2) {
                memset(ddt_min_v2,
                       DISCOVERY_V2_UNSEEN,
                       active_selector_count * spectrum_length);
                memset(ddt_key_count_at_min_v2, 0, active_selector_count * spectrum_length);
            }
        }
        if (rms && !use_gpu_linear_accumulator) {
            memset(sum_squared, 0, active_selector_count * spectrum_bytes);
        }
        if (stable) {
            memset(stable_mean_abs, 0, active_selector_count * spectrum_length * sizeof(*stable_mean_abs));
            memset(stable_m2_abs, 0, active_selector_count * spectrum_length * sizeof(*stable_m2_abs));
        }
        if (lower_tail) {
            rc532_sweep_initialize_lower_tail(lower_tail_values,
                                              options.tail_key_count,
                                              active_selector_count * spectrum_length);
        }
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            rc532_exact_key_t schedule;
            uint8_t key[RC532_EXACT_KEY_BYTES];

            if (options.key_is_set) memcpy(key, options.key, sizeof(key));
            else rc532_sweep_sample_key(&state, key);
            if (!rc532_exact_init_key(&schedule, key, options.total_rounds) ||
                !rc532_exact_set_round_window_half(&schedule,
                                                    options.offset,
                                                    options.rounds,
                                                    options.final_half_round ? 1u : 0u)) {
                fputs("Unable to initialize the RC5-32 round window.\n", stderr);
                goto cleanup;
            }
            if (options.use_codebook &&
                rc532_sweep_build_codebook(&schedule, codebook, spectrum_length) != FWHT_SUCCESS) {
                fputs("RC5-32 codebook construction failed.\n", stderr);
                goto cleanup;
            }
            for (size_t local_index = 0u; local_index < active_selector_count; ++local_index) {
                double* spectrum = spectra == NULL ? NULL : spectra + local_index * spectrum_length;
                fwht_status_t status;

                if (use_gpu_linear_accumulator) {
                    status = rc532_exact_gpu_linear_state_update(
                        gpu_linear_state,
                        &schedule,
                        selectors[selector_start + local_index],
                        local_index,
                        options.gpu_device);
                } else if (need_ddt && options.backend == FWHT_BACKEND_GPU) {
                    /* Device-resident equivalent of the CPU branch below: the
                     * histogram is built and reduced into gpu_ddt_state's
                     * persistent device accumulators without ever leaving the
                     * GPU. need_spectrum requests the transformed, normalized
                     * spectrum back too (reusing the same device histogram,
                     * no second encryption pass) only when some other output
                     * for this selector also needs it this key. */
                    const bool need_spectrum = need_ranking || need_zc || need_v2 ||
                        rms || stable || lower_tail;

                    status = rc532_exact_gpu_ddt_state_update(
                        gpu_ddt_state,
                        &schedule,
                        selectors[selector_start + local_index],
                        local_index,
                        need_spectrum ? 1 : 0,
                        need_spectrum ? spectrum : NULL,
                        need_spectrum ? spectrum_length : 0u,
                        options.gpu_device);
                } else if (need_ddt) {
                    /* DDT tracking needs the raw pre-FWHT derivative histogram,
                     * so split the usual all-in-one fill-and-transform call:
                     * fill the histogram, hook the DDT accumulators on it in
                     * place, then transform+normalize it ourselves. This
                     * mirrors rc532_exact_dl_output_spectrum_from_input_difference's
                     * own fill+transform sequence bit-for-bit. */
                    status = rc532_exact_fill_dl_output_histogram(
                        &schedule,
                        selectors[selector_start + local_index],
                        codebook,
                        spectrum,
                        spectrum_length);
                    if (status == FWHT_SUCCESS) {
                        speck32_sweep_update_discovery(
                            need_ddt_zero ? ddt_zero_survivors + local_index * zero_word_count : NULL,
                            need_ddt_v2 ? ddt_min_v2 + local_index * spectrum_length : NULL,
                            need_ddt_v2 ? ddt_key_count_at_min_v2 + local_index * spectrum_length : NULL,
                            spectrum,
                            spectrum_length);
                        status = rc532_sweep_transform_normalize(context, spectrum, spectrum_length);
                    }
                } else {
                    status = rc532_sweep_fill_spectrum(
                        &options,
                        kind,
                        &schedule,
                        selectors[selector_start + local_index],
                        codebook,
                        context,
                        spectrum,
                        spectrum_length);
                }

                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "RC5-32 selector analysis failed: %s.\n",
                            fwht_error_string(status));
                    goto cleanup;
                }
                if (!use_gpu_linear_accumulator && (need_zc || need_v2)) {
                    rc532_sweep_update_auxiliary(
                        need_zc ? zero_survivors + local_index * zero_word_count : NULL,
                        need_v2 ? min_walsh_v2 + local_index * spectrum_length : NULL,
                        need_v2 ? key_count_at_min_v2 + local_index * spectrum_length : NULL,
                        spectrum,
                        spectrum_length);
                }
                if (rms && !use_gpu_linear_accumulator) {
                    rc532_sweep_accumulate_squared(sum_squared + local_index * spectrum_length,
                                                    spectrum,
                                                    spectrum_length);
                }
                if (stable) {
                    rc532_sweep_accumulate_stable(stable_mean_abs + local_index * spectrum_length,
                                                   stable_m2_abs + local_index * spectrum_length,
                                                   spectrum,
                                                   spectrum_length,
                                                   key_index + 1u);
                }
                if (lower_tail) {
                    rc532_sweep_accumulate_lower_tail(
                        lower_tail_values + local_index * options.tail_key_count * spectrum_length,
                        options.tail_key_count,
                        spectrum,
                        spectrum_length);
                }
            }
        }
        if (gpu_linear_state != NULL) {
            const fwht_status_t linear_status = rc532_exact_gpu_linear_state_finalize(
                gpu_linear_state,
                key_count,
                rms ? spectra : NULL,
                need_zc ? zero_survivors : NULL,
                need_v2 ? min_walsh_v2 : NULL,
                need_v2 ? key_count_at_min_v2 : NULL);

            rc532_exact_gpu_linear_state_destroy(gpu_linear_state);
            gpu_linear_state = NULL;
            if (linear_status != FWHT_SUCCESS) {
                fprintf(stderr, "RC5-32 GPU linear finalize failed: %s.\n",
                        fwht_error_string(linear_status));
                goto cleanup;
            }
        }
        if (gpu_ddt_state != NULL) {
            /* Copies the device-resident accumulators (built across the whole
             * key loop above) into the same host arrays the CPU path fills
             * directly, so the per-selector collection loop right below --
             * shared between both backends -- doesn't need to know which
             * backend produced them. */
            fwht_status_t ddt_status = rc532_exact_gpu_ddt_state_finalize(
                gpu_ddt_state,
                need_ddt_zero ? ddt_zero_survivors : NULL,
                need_ddt_v2 ? ddt_min_v2 : NULL,
                need_ddt_v2 ? ddt_key_count_at_min_v2 : NULL);

            rc532_exact_gpu_ddt_state_destroy(gpu_ddt_state);
            gpu_ddt_state = NULL;
            if (ddt_status != FWHT_SUCCESS) {
                fprintf(stderr, "RC5-32 GPU DDT finalize failed: %s.\n",
                        fwht_error_string(ddt_status));
                goto cleanup;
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
                        kind == RC532_SWEEP_DL ? 1u : 0u,
                        key_count,
                        options.top_k,
                        entries);
                } else if (lower_tail) {
                    speck32_sweep_collect_lower_tail_top_entries(
                        lower_tail_values + local_index * options.tail_key_count * spectrum_length,
                        options.tail_key_count,
                        spectrum_length,
                        kind == RC532_SWEEP_DL ? 1u : 0u,
                        options.top_k,
                        entries);
                } else {
                    double* spectrum = spectra + local_index * spectrum_length;

                    if (rms && !use_gpu_linear_accumulator) {
                        rc532_sweep_finish_rms(spectrum,
                                               sum_squared + local_index * spectrum_length,
                                               spectrum_length,
                                               key_count);
                    }
                    speck32_sweep_collect_top_entries(spectrum,
                                                      spectrum_length,
                                                      kind == RC532_SWEEP_DL ? 1u : 0u,
                                                      options.top_k,
                                                      entries);
                }
                rc532_sweep_write_rows(output,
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
                        rc532_sweep_write_zc_entry(zc_output, &options, kind, selector, (uint32_t)mask);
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
            if (need_ddt_v2) {
                const uint8_t* minimum = ddt_min_v2 + local_index * spectrum_length;
                const uint8_t* minimum_count = ddt_key_count_at_min_v2 + local_index * spectrum_length;

                for (size_t mask = 1u; mask < spectrum_length; ++mask) {
                    if (minimum[mask] != DISCOVERY_V2_UNSEEN) {
                        const discovery_v2_entry_t entry = {
                            selector,
                            (uint32_t)mask,
                            minimum[mask],
                            (uint8_t)(key_count - minimum_count[mask])
                        };
                        discovery_v2_insert_top(ddt_v2_entries,
                                                &ddt_v2_entry_count,
                                                options.ddt_top_k,
                                                entry);
                    }
                }
            }
            if (need_ddt_zero) {
                discovery_zero_collect_top(ddt_zero_survivors + local_index * zero_word_count,
                                           spectrum_length,
                                           selector,
                                           ddt_zero_entries,
                                           &ddt_zero_entry_count,
                                           options.ddt_top_k,
                                           &ddt_total_zero_count);
            }
            fprintf(stderr,
                    "[%zu/%zu] 0x%08" PRIx32 "\n",
                    selector_start + local_index + 1u,
                    selector_count,
                    selector);
        }
    }
    if (need_v2) {
        for (size_t index = 0u; index < v2_entry_count; ++index) {
            rc532_sweep_write_v2_entry(v2_output,
                                       &options,
                                       kind,
                                       v2_entries + index,
                                       index + 1u);
        }
    }
    if (need_ddt_v2) {
        for (size_t index = 0u; index < ddt_v2_entry_count; ++index) {
            rc532_sweep_write_ddt_v2_entry(ddt_v2_output,
                                           &options,
                                           ddt_v2_entries + index,
                                           index + 1u);
        }
    }
    if (need_ddt_zero) {
        for (size_t index = 0u; index < ddt_zero_entry_count; ++index) {
            rc532_sweep_write_ddt_zero_entry(ddt_zero_output,
                                             &options,
                                             ddt_zero_entries + index,
                                             ddt_total_zero_count);
        }
    }
    result = EXIT_SUCCESS;

cleanup:
    if (gpu_ddt_state != NULL) rc532_exact_gpu_ddt_state_destroy(gpu_ddt_state);
    if (gpu_linear_state != NULL) rc532_exact_gpu_linear_state_destroy(gpu_linear_state);
    if (output != NULL) fclose(output);
    if (zc_output != NULL) fclose(zc_output);
    if (v2_output != NULL) fclose(v2_output);
    if (ddt_v2_output != NULL) fclose(ddt_v2_output);
    if (ddt_zero_output != NULL) fclose(ddt_zero_output);
    fwht_destroy_context(context);
    free(v2_entries);
    free(ddt_v2_entries);
    free(ddt_zero_entries);
    free(key_count_at_min_v2);
    free(ddt_key_count_at_min_v2);
    free(min_walsh_v2);
    free(ddt_min_v2);
    free(zero_survivors);
    free(ddt_zero_survivors);
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(lower_tail_values);
    free(sum_squared);
    free(spectra);
    free(selectors_file_values);
    return result;
}
#endif