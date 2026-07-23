#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fwht.h"
#include "smallpresent.h"

#ifndef SMALLPRESENT_DIFFERENTIAL_LINEAR
#define SMALLPRESENT_DIFFERENTIAL_LINEAR 0
#endif

#define SMALLPRESENT_MAX_STATISTICS_BYTES (UINT64_C(8) * 1024u * 1024u * 1024u)
#define SMALLPRESENT_V2_UNSEEN UINT8_C(0xfe)

typedef enum {
    SMALLPRESENT_DISCOVERY_STABLE,
    SMALLPRESENT_DISCOVERY_RMS
} smallpresent_discovery_mode_t;

typedef struct {
    unsigned int ns;
    unsigned int rounds;
    unsigned int selector_max_weight;
    size_t selector_chunk_size;
    size_t key_count;
    size_t top_k;
    size_t v2_top_k;
    uint64_t seed;
    int fixed_input;
    smallpresent_discovery_mode_t discovery_mode;
    fwht_backend_t backend;
    int force;
    int dry_run;
    const char* csv_output;
    const char* zc_csv_output;
    const char* v2_csv_output;
} smallpresent_sweep_options_t;

typedef struct {
    uint32_t mask;
    double score;
    double mean_abs;
    double stddev_abs;
} smallpresent_sweep_entry_t;

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint8_t min_walsh_v2;
    size_t keys_above_min_v2;
} smallpresent_v2_entry_t;

static int smallpresent_parse_u64(const char* text, uint64_t* value) {
    char* end = NULL;
    unsigned long long parsed;

    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *value = (uint64_t)parsed;
    return 1;
}

static uint64_t smallpresent_next_random_u64(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void smallpresent_random_key(uint64_t* state, uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    uint64_t low = smallpresent_next_random_u64(state);
    const uint64_t high = smallpresent_next_random_u64(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        key[SMALLPRESENT_KEY_BYTES - 1u - index] = (uint8_t)low;
        low >>= 8u;
    }
    key[1] = (uint8_t)(high >> 8u);
    key[0] = (uint8_t)high;
}

static unsigned int smallpresent_hamming_weight(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount(value);
#else
    unsigned int result = 0u;

    while (value != 0u) {
        value &= value - 1u;
        ++result;
    }
    return result;
#endif
}

#if !SMALLPRESENT_DIFFERENTIAL_LINEAR
static unsigned int smallpresent_parity(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_parity(value);
#else
    unsigned int result = 0u;

    while (value != 0u) {
        result ^= value & 1u;
        value >>= 1u;
    }
    return result;
#endif
}
#endif

static size_t smallpresent_enumerate_selectors(unsigned int block_bits,
                                                unsigned int max_weight,
                                                uint32_t* selectors) {
    size_t count = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < block_bits; ++first_bit) {
        selectors[count++] = UINT32_C(1) << first_bit;
    }
    if (max_weight == 1u) {
        return count;
    }
    for (first_bit = 0u; first_bit < block_bits; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < block_bits; ++second_bit) {
            selectors[count++] = (UINT32_C(1) << first_bit) | (UINT32_C(1) << second_bit);
        }
    }
    return count;
}

static int smallpresent_build_codebook(const smallpresent_schedule_t* schedule,
                                       uint32_t* codebook,
                                       size_t domain_size,
                                       int inverse) {
    size_t point;

    if (inverse) {
        for (point = 0u; point < domain_size; ++point) {
            const uint32_t output = (uint32_t)smallpresent_encrypt_block(schedule, point);
            codebook[output] = (uint32_t)point;
        }
    } else {
        for (point = 0u; point < domain_size; ++point) {
            codebook[point] = (uint32_t)smallpresent_encrypt_block(schedule, point);
        }
    }
    return 1;
}

static fwht_status_t smallpresent_fill_spectrum(const uint32_t* codebook,
                                                size_t domain_size,
                                                uint32_t fixed_mask,
                                                double* spectrum,
                                                fwht_backend_t backend) {
    size_t point;
    fwht_status_t status;

#if SMALLPRESENT_DIFFERENTIAL_LINEAR
    memset(spectrum, 0, domain_size * sizeof(*spectrum));
    for (point = 0u; point < domain_size; ++point) {
        const uint32_t output_difference = codebook[point] ^ codebook[point ^ fixed_mask];

        spectrum[output_difference] += 1.0;
    }
#else
    for (point = 0u; point < domain_size; ++point) {
        spectrum[point] = smallpresent_parity(codebook[point] & fixed_mask) ? -1.0 : 1.0;
    }
#endif
    status = fwht_f64_backend(spectrum, domain_size, backend);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return FWHT_SUCCESS;
}

static int smallpresent_entry_better(const smallpresent_sweep_entry_t* left,
                                     const smallpresent_sweep_entry_t* right) {
    return left->score > right->score ||
        (left->score == right->score && left->mask < right->mask);
}

static int smallpresent_find_stable_top(const float* mean_abs,
                                        const float* m2_abs,
                                        size_t domain_size,
                                        size_t key_count,
                                        size_t top_k,
                                        smallpresent_sweep_entry_t* entries) {
    size_t mask;
    size_t index;

    for (index = 0u; index < top_k; ++index) {
        entries[index].score = -INFINITY;
    }
    for (mask = 0u; mask < domain_size; ++mask) {
        smallpresent_sweep_entry_t candidate;
        size_t insertion;
        const double variance = m2_abs[mask] > 0.0f
            ? (double)m2_abs[mask] / (double)(key_count - 1u)
            : 0.0;

        candidate.mask = (uint32_t)mask;
        candidate.mean_abs = mean_abs[mask];
        candidate.stddev_abs = sqrt(variance);
        candidate.score = candidate.mean_abs - candidate.stddev_abs;
        if (!smallpresent_entry_better(&candidate, &entries[top_k - 1u])) {
            continue;
        }
        entries[top_k - 1u] = candidate;
        insertion = top_k - 1u;
        while (insertion > 0u && smallpresent_entry_better(&entries[insertion], &entries[insertion - 1u])) {
            const smallpresent_sweep_entry_t temporary = entries[insertion - 1u];

            entries[insertion - 1u] = entries[insertion];
            entries[insertion] = temporary;
            --insertion;
        }
    }
    return isfinite(entries[top_k - 1u].score);
}

static int smallpresent_find_rms_top(const float* sum_squared,
                                     size_t domain_size,
                                     size_t key_count,
                                     size_t top_k,
                                     smallpresent_sweep_entry_t* entries) {
    size_t mask;
    size_t index;

    for (index = 0u; index < top_k; ++index) {
        entries[index].score = -INFINITY;
    }
    for (mask = 0u; mask < domain_size; ++mask) {
        smallpresent_sweep_entry_t candidate;
        size_t insertion;

        candidate.mask = (uint32_t)mask;
        candidate.score = sqrt((double)sum_squared[mask] / (double)key_count);
        candidate.mean_abs = 0.0;
        candidate.stddev_abs = 0.0;
        if (!smallpresent_entry_better(&candidate, &entries[top_k - 1u])) {
            continue;
        }
        entries[top_k - 1u] = candidate;
        insertion = top_k - 1u;
        while (insertion > 0u && smallpresent_entry_better(&entries[insertion], &entries[insertion - 1u])) {
            const smallpresent_sweep_entry_t temporary = entries[insertion - 1u];

            entries[insertion - 1u] = entries[insertion];
            entries[insertion] = temporary;
            --insertion;
        }
    }
    return isfinite(entries[top_k - 1u].score);
}

static void smallpresent_format_pow2(double value, char* buffer, size_t buffer_size) {
    if (value <= 0.0) {
        snprintf(buffer, buffer_size, "0");
    } else {
        snprintf(buffer, buffer_size, "2^(%.4f)", log2(value));
    }
}

static uint8_t smallpresent_nonzero_walsh_v2(double walsh_numerator) {
    const uint64_t magnitude = (uint64_t)fabs(walsh_numerator);

#if defined(__GNUC__) || defined(__clang__)
    return (uint8_t)__builtin_ctzll(magnitude);
#else
    uint8_t valuation = 0u;
    uint64_t value = magnitude;

    while ((value & UINT64_C(1)) == 0u) {
        ++valuation;
        value >>= 1u;
    }
    return valuation;
#endif
}

static int smallpresent_v2_entry_better(const smallpresent_v2_entry_t* left,
                                        const smallpresent_v2_entry_t* right) {
    if (left->min_walsh_v2 != right->min_walsh_v2) {
        return left->min_walsh_v2 > right->min_walsh_v2;
    }
    if (left->keys_above_min_v2 != right->keys_above_min_v2) {
        return left->keys_above_min_v2 > right->keys_above_min_v2;
    }
    if (left->fixed_mask != right->fixed_mask) {
        return left->fixed_mask < right->fixed_mask;
    }
    return left->free_mask < right->free_mask;
}

static void smallpresent_insert_v2_top(smallpresent_v2_entry_t* entries,
                                       size_t* entry_count,
                                       size_t entry_capacity,
                                       smallpresent_v2_entry_t candidate) {
    size_t insertion;

    if (*entry_count < entry_capacity) {
        entries[*entry_count] = candidate;
        insertion = *entry_count;
        ++*entry_count;
    } else {
        if (!smallpresent_v2_entry_better(&candidate, &entries[entry_capacity - 1u])) {
            return;
        }
        entries[entry_capacity - 1u] = candidate;
        insertion = entry_capacity - 1u;
    }
    while (insertion > 0u && smallpresent_v2_entry_better(&entries[insertion], &entries[insertion - 1u])) {
        const smallpresent_v2_entry_t temporary = entries[insertion - 1u];

        entries[insertion - 1u] = entries[insertion];
        entries[insertion] = temporary;
        --insertion;
    }
}

static char* smallpresent_default_derived_csv_output(const char* csv_output,
                                                      const char* suffix) {
    const size_t output_length = strlen(csv_output);
    const size_t suffix_length = strlen(suffix);
    const size_t base_length = output_length >= 4u && strcmp(csv_output + output_length - 4u, ".csv") == 0
        ? output_length - 4u
        : output_length;
    char* derived_csv_output = (char*)malloc(base_length + suffix_length + 1u);

    if (derived_csv_output == NULL) {
        return NULL;
    }
    memcpy(derived_csv_output, csv_output, base_length);
    memcpy(derived_csv_output + base_length, suffix, suffix_length + 1u);
    return derived_csv_output;
}

static char* smallpresent_temporary_output_path(const char* output_path) {
    const size_t output_length = strlen(output_path);
    const size_t temporary_length = output_length + 6u + 3u * sizeof(long);
    char* temporary_path = (char*)malloc(temporary_length);

    if (temporary_path == NULL) {
        return NULL;
    }
    snprintf(temporary_path,
             temporary_length,
             "%s.tmp.%ld",
             output_path,
             (long)getpid());
    return temporary_path;
}

static void smallpresent_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --ns N --rounds R --num-keys K --seed U64 --csv-output PATH [options]\n\n"
            "Runs exact CPU-only SmallPRESENT "
#if SMALLPRESENT_DIFFERENTIAL_LINEAR
            "differential-linear"
#else
            "linear"
#endif
            " discovery over every free mask.\n"
            "R means R complete AddRoundKey/S-box/pLayer rounds followed by the whitening key XOR.\n"
            "Options: --discovery-mode stable|rms, --fixed-side input|output, --selector-weight 1|1-2,\n"
            "         --selector-chunk-size N, --top N, --zc-csv-output PATH, --v2-top N, --v2-csv-output PATH,\n"
            "         --backend auto|cpu|openmp, --dry-run, --force.\n"
            "stable ranks mean(|c|)-sampleStdDev(|c|); rms ranks root mean square correlation over the keys.\n"
            "Every run writes nontrivial all-tested-key zero-correlation pairs to <csv-output>_zc.csv\n"
            "and top all-tested-key 2-adic Walsh-numerator candidates to <csv-output>_v2_top.csv\n"
            "unless their respective output options override those paths.\n"
            "Exact discovery supports 1 <= ns <= %u; ns gives a %u*ns-bit block.\n",
            program,
            SMALLPRESENT_MAX_EXACT_NS,
            4u);
}

static int smallpresent_parse(int argc, char** argv, smallpresent_sweep_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->selector_max_weight = 2u;
    options->top_k = 16u;
    options->v2_top_k = 256u;
    options->fixed_input = SMALLPRESENT_DIFFERENTIAL_LINEAR ? 1 : 0;
    options->discovery_mode = SMALLPRESENT_DISCOVERY_STABLE;
    options->backend = FWHT_BACKEND_AUTO;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        uint64_t value;

        if (strcmp(argument, "--help") == 0) {
            return 1;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = 1;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = 1;
            continue;
        }
        if (++index >= argc) {
            return -1;
        }
        if (strcmp(argument, "--ns") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->ns = (unsigned int)value;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->rounds = (unsigned int)value;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->key_count = (size_t)value;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!smallpresent_parse_u64(argv[index], &options->seed)) return -1;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output = argv[index];
        } else if (strcmp(argument, "--zc-csv-output") == 0) {
            options->zc_csv_output = argv[index];
        } else if (strcmp(argument, "--v2-csv-output") == 0) {
            options->v2_csv_output = argv[index];
        } else if (strcmp(argument, "--top") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->top_k = (size_t)value;
        } else if (strcmp(argument, "--v2-top") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->v2_top_k = (size_t)value;
        } else if (strcmp(argument, "--fixed-side") == 0) {
            if (strcmp(argv[index], "input") == 0) options->fixed_input = 1;
            else if (strcmp(argv[index], "output") == 0) options->fixed_input = 0;
            else return -1;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (strcmp(argv[index], "stable") == 0) {
                options->discovery_mode = SMALLPRESENT_DISCOVERY_STABLE;
            } else if (strcmp(argv[index], "rms") == 0) {
                options->discovery_mode = SMALLPRESENT_DISCOVERY_RMS;
            } else {
                return -1;
            }
        } else if (strcmp(argument, "--selector-weight") == 0) {
            if (strcmp(argv[index], "1") == 0) options->selector_max_weight = 1u;
            else if (strcmp(argv[index], "1-2") == 0) options->selector_max_weight = 2u;
            else return -1;
        } else if (strcmp(argument, "--selector-chunk-size") == 0) {
            if (!smallpresent_parse_u64(argv[index], &value) || value == 0u || value > SIZE_MAX) return -1;
            options->selector_chunk_size = (size_t)value;
        } else if (strcmp(argument, "--backend") == 0) {
            if (strcmp(argv[index], "auto") == 0) options->backend = FWHT_BACKEND_AUTO;
            else if (strcmp(argv[index], "cpu") == 0) options->backend = FWHT_BACKEND_CPU;
            else if (strcmp(argv[index], "openmp") == 0) options->backend = FWHT_BACKEND_OPENMP;
            else return -1;
        } else {
            return -1;
        }
    }
    return options->ns >= 1u && options->ns <= SMALLPRESENT_MAX_EXACT_NS &&
        options->rounds >= 1u && options->rounds <= SMALLPRESENT_MAX_ROUNDS &&
        options->key_count >= (options->discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? 2u : 1u) &&
        options->key_count <= UINT16_MAX &&
        options->top_k >= 1u && options->v2_top_k >= 1u && options->csv_output != NULL ? 0 : -1;
}

int main(int argc, char** argv) {
    smallpresent_sweep_options_t options;
    const int parse_status = smallpresent_parse(argc, argv, &options);
    const unsigned int block_bits = 4u * options.ns;
    const size_t domain_size = smallpresent_domain_size(options.ns);
    uint32_t selectors[406];
    size_t selector_count;
    size_t active_selector_count;
    size_t zero_words_per_selector;
    uint64_t ranking_accumulator_bytes;
    uint64_t zero_survivor_bytes;
    uint64_t v2_state_bytes;
    uint64_t v2_floor_count_bytes;
    uint64_t v2_entries_bytes;
    uint64_t total_accumulator_bytes;
    uint32_t* codebook;
    double* spectrum;
    float* mean_abs;
    float* m2_abs;
    float* sum_squared;
    uint64_t* zero_survivors;
    uint8_t* min_v2;
    uint16_t* min_v2_floor_count;
    smallpresent_v2_entry_t* v2_entries;
    smallpresent_schedule_t* schedules;
    FILE* output;
    FILE* zc_output;
    FILE* v2_output;
    char* default_zc_csv_output = NULL;
    char* default_v2_csv_output = NULL;
    char* temporary_csv_output = NULL;
    char* temporary_zc_csv_output = NULL;
    char* temporary_v2_csv_output = NULL;
    uint64_t random_state;
    size_t key_index;
    size_t selector_index;
    size_t v2_entry_count = 0u;
    const double correlation_normalization = 1.0 / (double)domain_size;
    const char* analysis_name = SMALLPRESENT_DIFFERENTIAL_LINEAR ? "differential-linear" : "linear";

    if (parse_status != 0) {
        smallpresent_usage(argv[0]);
        return parse_status > 0 ? 0 : 1;
    }
    if (options.zc_csv_output == NULL) {
        default_zc_csv_output = smallpresent_default_derived_csv_output(options.csv_output, "_zc.csv");
        if (default_zc_csv_output == NULL) {
            fputs("Unable to allocate the default zero-correlation CSV path.\n", stderr);
            return 1;
        }
        options.zc_csv_output = default_zc_csv_output;
    }
    if (options.v2_csv_output == NULL) {
        default_v2_csv_output = smallpresent_default_derived_csv_output(options.csv_output, "_v2_top.csv");
        if (default_v2_csv_output == NULL) {
            fputs("Unable to allocate the default 2-adic CSV path.\n", stderr);
            free(default_zc_csv_output);
            return 1;
        }
        options.v2_csv_output = default_v2_csv_output;
    }
    if (strcmp(options.csv_output, options.zc_csv_output) == 0 ||
        strcmp(options.csv_output, options.v2_csv_output) == 0 ||
        strcmp(options.zc_csv_output, options.v2_csv_output) == 0) {
        fputs("--csv-output, --zc-csv-output, and --v2-csv-output must name different files.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    selector_count = smallpresent_enumerate_selectors(block_bits, options.selector_max_weight, selectors);
    active_selector_count = options.selector_chunk_size == 0u ||
        options.selector_chunk_size > selector_count ? selector_count : options.selector_chunk_size;
    zero_words_per_selector = (domain_size + 63u) / 64u;
    if (domain_size > UINT64_MAX / (sizeof(float) *
                                    (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? 2u : 1u)) ||
        active_selector_count > UINT64_MAX / ((uint64_t)domain_size * sizeof(float) *
                                               (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? 2u : 1u))) {
        fputs("SmallPRESENT discovery memory calculation overflowed.\n", stderr);
        free(default_zc_csv_output);
        return 1;
    }
    if (zero_words_per_selector > UINT64_MAX / sizeof(uint64_t) ||
        active_selector_count > UINT64_MAX / ((uint64_t)zero_words_per_selector * sizeof(uint64_t))) {
        fputs("SmallPRESENT zero-correlation memory calculation overflowed.\n", stderr);
        free(default_zc_csv_output);
        return 1;
    }
    if (domain_size > UINT64_MAX || active_selector_count > UINT64_MAX / (uint64_t)domain_size) {
        fputs("SmallPRESENT 2-adic tracking memory calculation overflowed.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    if (options.v2_top_k > UINT64_MAX / sizeof(*v2_entries)) {
        fputs("SmallPRESENT 2-adic top-candidate memory calculation overflowed.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    ranking_accumulator_bytes = (uint64_t)active_selector_count * (uint64_t)domain_size * sizeof(float) *
        (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? 2u : 1u);
    zero_survivor_bytes = (uint64_t)active_selector_count * (uint64_t)zero_words_per_selector * sizeof(uint64_t);
    v2_state_bytes = (uint64_t)active_selector_count * (uint64_t)domain_size * sizeof(*min_v2);
    v2_floor_count_bytes = (uint64_t)active_selector_count * (uint64_t)domain_size * sizeof(*min_v2_floor_count);
    v2_entries_bytes = (uint64_t)options.v2_top_k * sizeof(*v2_entries);
    if (ranking_accumulator_bytes > UINT64_MAX - zero_survivor_bytes ||
        ranking_accumulator_bytes + zero_survivor_bytes > UINT64_MAX - v2_state_bytes ||
        ranking_accumulator_bytes + zero_survivor_bytes + v2_state_bytes > UINT64_MAX - v2_floor_count_bytes ||
        ranking_accumulator_bytes + zero_survivor_bytes + v2_state_bytes + v2_floor_count_bytes > UINT64_MAX - v2_entries_bytes) {
        fputs("SmallPRESENT discovery memory calculation overflowed.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    total_accumulator_bytes = ranking_accumulator_bytes + zero_survivor_bytes +
        v2_state_bytes + v2_floor_count_bytes + v2_entries_bytes;
    if (total_accumulator_bytes > SMALLPRESENT_MAX_STATISTICS_BYTES) {
        fprintf(stderr,
                "SmallPRESENT discovery needs %.2f GiB of %s plus zero-correlation/2-adic tracking; the CPU limit is 8 GiB. Reduce --ns or use --selector-weight 1.\n",
                (double)total_accumulator_bytes / (1024.0 * 1024.0 * 1024.0),
                options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? "Welford statistics" : "RMS accumulators");
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    if (options.top_k > domain_size ||
        options.v2_top_k > selector_count * (domain_size - 1u)) {
        fprintf(stderr, "--top and --v2-top must not exceed their candidate counts.\n");
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
        printf("SmallPRESENT-%u %s %s discovery: %zu selectors in chunks of %zu, %u complete rounds, %zu keys, domain=2^%u\n",
            options.ns,
            analysis_name,
            options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? "stable" : "rms",
            selector_count,
            active_selector_count,
            options.rounds,
            options.key_count,
            block_bits);
        printf("CPU memory: %.2f MiB codebook, %.2f MiB spectrum, %.2f MiB %s, %.2f MiB zero-correlation tracking, %.2f MiB 2-adic tracking\n",
           (double)(domain_size * sizeof(*codebook)) / (1024.0 * 1024.0),
           (double)(domain_size * sizeof(*spectrum)) / (1024.0 * 1024.0),
            (double)ranking_accumulator_bytes / (1024.0 * 1024.0),
            options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? "Welford statistics" : "RMS accumulators",
            (double)zero_survivor_bytes / (1024.0 * 1024.0),
                (double)(v2_state_bytes + v2_floor_count_bytes + v2_entries_bytes) / (1024.0 * 1024.0));
    printf("Zero-correlation %s CSV: %s\n", analysis_name, options.zc_csv_output);
            printf("2-adic %s CSV: %s\n", analysis_name, options.v2_csv_output);
    if (options.dry_run) {
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 0;
    }
    if (!options.force) {
        fputs("Refusing discovery without --force.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 2;
    }
    temporary_csv_output = smallpresent_temporary_output_path(options.csv_output);
    temporary_zc_csv_output = smallpresent_temporary_output_path(options.zc_csv_output);
    temporary_v2_csv_output = smallpresent_temporary_output_path(options.v2_csv_output);
    if (temporary_csv_output == NULL || temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL) {
        fputs("Unable to allocate temporary discovery output paths.\n", stderr);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    codebook = (uint32_t*)malloc(domain_size * sizeof(*codebook));
    spectrum = (double*)malloc(domain_size * sizeof(*spectrum));
    mean_abs = options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE
        ? (float*)calloc(active_selector_count * domain_size, sizeof(*mean_abs)) : NULL;
    m2_abs = options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE
        ? (float*)calloc(active_selector_count * domain_size, sizeof(*m2_abs)) : NULL;
    sum_squared = options.discovery_mode == SMALLPRESENT_DISCOVERY_RMS
        ? (float*)calloc(active_selector_count * domain_size, sizeof(*sum_squared)) : NULL;
    zero_survivors = (uint64_t*)malloc(active_selector_count * zero_words_per_selector * sizeof(*zero_survivors));
    min_v2 = (uint8_t*)malloc(active_selector_count * domain_size * sizeof(*min_v2));
    min_v2_floor_count = (uint16_t*)malloc(active_selector_count * domain_size * sizeof(*min_v2_floor_count));
    v2_entries = (smallpresent_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
    schedules = (smallpresent_schedule_t*)malloc(options.key_count * sizeof(*schedules));
    if (codebook == NULL || spectrum == NULL ||
        (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE && (mean_abs == NULL || m2_abs == NULL)) ||
        (options.discovery_mode == SMALLPRESENT_DISCOVERY_RMS && sum_squared == NULL) ||
        zero_survivors == NULL || min_v2 == NULL || min_v2_floor_count == NULL ||
        v2_entries == NULL || schedules == NULL) {
        fputs("Unable to allocate exact-discovery buffers. Reduce --ns or --selector-weight.\n", stderr);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    random_state = options.seed;
    for (key_index = 0u; key_index < options.key_count; ++key_index) {
        uint8_t key[SMALLPRESENT_KEY_BYTES];

        smallpresent_random_key(&random_state, key);
        if (!smallpresent_init_schedule(&schedules[key_index], key, options.ns, options.rounds)) {
            fputs("Unable to initialize SmallPRESENT schedule.\n", stderr);
            free(schedules);
            free(v2_entries);
            free(min_v2_floor_count);
            free(min_v2);
            free(zero_survivors);
            free(sum_squared);
            free(m2_abs);
            free(mean_abs);
            free(spectrum);
            free(codebook);
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            free(temporary_csv_output);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }
    output = fopen(temporary_csv_output, "w");
    if (output == NULL) {
        perror(temporary_csv_output);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    zc_output = fopen(temporary_zc_csv_output, "w");
    if (zc_output == NULL) {
        perror(temporary_zc_csv_output);
        fclose(output);
        remove(temporary_csv_output);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    v2_output = fopen(temporary_v2_csv_output, "w");
    if (v2_output == NULL) {
        perror(temporary_v2_csv_output);
        fclose(zc_output);
        fclose(output);
        remove(temporary_zc_csv_output);
        remove(temporary_csv_output);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
#if SMALLPRESENT_DIFFERENTIAL_LINEAR
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_difference_hex,fixed_difference_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n", output);
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_difference_hex,fixed_difference_weight,free_mask_hex,property\n", zc_output);
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_difference_hex,fixed_difference_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n", v2_output);
#else
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n", output);
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n", zc_output);
    fputs("ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n", v2_output);
#endif
    for (selector_index = 0u; selector_index < selector_count; selector_index += active_selector_count) {
        const size_t chunk_selector_count = selector_count - selector_index < active_selector_count
            ? selector_count - selector_index
            : active_selector_count;
        size_t chunk_selector_index;

        if (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE) {
            memset(mean_abs, 0, chunk_selector_count * domain_size * sizeof(*mean_abs));
            memset(m2_abs, 0, chunk_selector_count * domain_size * sizeof(*m2_abs));
        } else {
            memset(sum_squared, 0, chunk_selector_count * domain_size * sizeof(*sum_squared));
        }
        memset(zero_survivors, 0xff, chunk_selector_count * zero_words_per_selector * sizeof(*zero_survivors));
        memset(min_v2, SMALLPRESENT_V2_UNSEEN, chunk_selector_count * domain_size * sizeof(*min_v2));
        memset(min_v2_floor_count, 0, chunk_selector_count * domain_size * sizeof(*min_v2_floor_count));
        for (key_index = 0u; key_index < options.key_count; ++key_index) {
            const int codebook_inverse = SMALLPRESENT_DIFFERENTIAL_LINEAR
                ? !options.fixed_input
                : options.fixed_input;

            if (!smallpresent_build_codebook(&schedules[key_index], codebook, domain_size, codebook_inverse)) {
                fputs("Unable to build SmallPRESENT codebook.\n", stderr);
                fclose(output);
                return 1;
            }
            for (chunk_selector_index = 0u; chunk_selector_index < chunk_selector_count; ++chunk_selector_index) {
                const uint32_t selector = selectors[selector_index + chunk_selector_index];
                float* selector_mean = options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE
                    ? mean_abs + chunk_selector_index * domain_size : NULL;
                float* selector_m2 = options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE
                    ? m2_abs + chunk_selector_index * domain_size : NULL;
                float* selector_sum_squared = options.discovery_mode == SMALLPRESENT_DISCOVERY_RMS
                    ? sum_squared + chunk_selector_index * domain_size : NULL;
                uint64_t* selector_zero_survivors = zero_survivors +
                    chunk_selector_index * zero_words_per_selector;
                uint8_t* selector_min_v2 = min_v2 + chunk_selector_index * domain_size;
                uint16_t* selector_min_v2_floor_count = min_v2_floor_count +
                    chunk_selector_index * domain_size;
                size_t mask;
                fwht_status_t status = smallpresent_fill_spectrum(codebook,
                                                                  domain_size,
                                                                  selector,
                                                                  spectrum,
                                                                  options.backend);

                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "FWHT failed: %s\n", fwht_error_string(status));
                    fclose(output);
                    return 1;
                }
                for (mask = 0u; mask < domain_size; ++mask) {
                    const double walsh_numerator = spectrum[mask];
                    const float sample = (float)(fabs(walsh_numerator) * correlation_normalization);

                    if (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE) {
                        const float delta = sample - selector_mean[mask];
                        const float next_mean = selector_mean[mask] + delta / (float)(key_index + 1u);

                        selector_mean[mask] = next_mean;
                        selector_m2[mask] += delta * (sample - next_mean);
                    } else {
                        selector_sum_squared[mask] += sample * sample;
                    }
                    if (walsh_numerator != 0.0) {
                        const uint8_t valuation = smallpresent_nonzero_walsh_v2(walsh_numerator);

                        if (selector_min_v2[mask] == SMALLPRESENT_V2_UNSEEN ||
                            valuation < selector_min_v2[mask]) {
                            selector_min_v2[mask] = valuation;
                            selector_min_v2_floor_count[mask] = 1u;
                        } else if (valuation == selector_min_v2[mask]) {
                            ++selector_min_v2_floor_count[mask];
                        }
                    }
                    if (walsh_numerator != 0.0) {
                        selector_zero_survivors[mask >> 6u] &= ~(UINT64_C(1) << (mask & 63u));
                    }
                }
            }
            fprintf(stderr,
                    "[selectors %zu-%zu/%zu, key %zu/%zu]\n",
                    selector_index + 1u,
                    selector_index + chunk_selector_count,
                    selector_count,
                    key_index + 1u,
                    options.key_count);
        }
        for (chunk_selector_index = 0u; chunk_selector_index < chunk_selector_count; ++chunk_selector_index) {
        smallpresent_sweep_entry_t* entries = (smallpresent_sweep_entry_t*)malloc(options.top_k * sizeof(*entries));
        const uint32_t selector = selectors[selector_index + chunk_selector_index];
        const uint8_t* selector_min_v2 = min_v2 + chunk_selector_index * domain_size;
        const uint16_t* selector_min_v2_floor_count = min_v2_floor_count +
            chunk_selector_index * domain_size;
        size_t rank;

        if (entries == NULL ||
            (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE
                ? !smallpresent_find_stable_top(mean_abs + chunk_selector_index * domain_size,
                                                 m2_abs + chunk_selector_index * domain_size,
                                                 domain_size,
                                                 options.key_count,
                                                 options.top_k,
                                                 entries)
                : !smallpresent_find_rms_top(sum_squared + chunk_selector_index * domain_size,
                                              domain_size,
                                              options.key_count,
                                              options.top_k,
                                                 entries))) {
            fputs("Unable to rank SmallPRESENT candidates.\n", stderr);
            free(entries);
            fclose(output);
            return 1;
        }
        for (rank = 0u; rank < options.top_k; ++rank) {
            char score[32];

            smallpresent_format_pow2(entries[rank].score, score, sizeof(score));
                if (options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE) {
                char mean[32];
                char deviation[32];

                smallpresent_format_pow2(entries[rank].mean_abs, mean, sizeof(mean));
                smallpresent_format_pow2(entries[rank].stddev_abs, deviation, sizeof(deviation));
                fprintf(output,
                    "%u,%u,%u,random_keys,%zu,0x%016" PRIx64 ",stable,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",mean_abs_minus_stddev,+%s,%s,%s,%s\n",
                    options.ns,
                    block_bits,
                    options.rounds,
                    options.key_count,
                    options.seed,
                    options.key_count,
                    options.fixed_input ? "input" : "output",
                    selector,
                    smallpresent_hamming_weight(selector),
                    rank + 1u,
                    entries[rank].mask,
                    score,
                    score,
                    mean,
                    deviation);
                } else {
                fprintf(output,
                    "%u,%u,%u,random_keys,%zu,0x%016" PRIx64 ",rms,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",rms,%s,%s,,\n",
                    options.ns,
                    block_bits,
                    options.rounds,
                    options.key_count,
                    options.seed,
                    options.key_count,
                    options.fixed_input ? "input" : "output",
                    selector,
                    smallpresent_hamming_weight(selector),
                    rank + 1u,
                    entries[rank].mask,
                    score,
                    score);
                }
        }
        for (size_t mask = 1u; mask < domain_size; ++mask) {
            const uint64_t* selector_zero_survivors = zero_survivors +
                chunk_selector_index * zero_words_per_selector;

            if (selector_min_v2[mask] != SMALLPRESENT_V2_UNSEEN) {
                const smallpresent_v2_entry_t candidate = {
                    selector,
                    (uint32_t)mask,
                    selector_min_v2[mask],
                    options.key_count - selector_min_v2_floor_count[mask]
                };

                smallpresent_insert_v2_top(v2_entries,
                                            &v2_entry_count,
                                            options.v2_top_k,
                                            candidate);
            }

            if ((selector_zero_survivors[mask >> 6u] & (UINT64_C(1) << (mask & 63u))) == 0u) {
                continue;
            }
                fprintf(zc_output,
                    "%u,%u,%u,random_keys,%zu,0x%016" PRIx64 ",%s,%zu,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                    options.ns,
                    block_bits,
                    options.rounds,
                    options.key_count,
                    options.seed,
                    options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? "stable" : "rms",
                    options.key_count,
                    options.fixed_input ? "input" : "output",
                    selector,
                    smallpresent_hamming_weight(selector),
                    (uint32_t)mask);
        }
        free(entries);
        }
    }
    for (size_t index = 0u; index < v2_entry_count; ++index) {
        const smallpresent_v2_entry_t* entry = &v2_entries[index];

        fprintf(v2_output,
                "%u,%u,%u,random_keys,%zu,0x%016" PRIx64 ",%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%zu,walsh_divisible_by_2_power_all_tested_keys\n",
                options.ns,
                block_bits,
                options.rounds,
                options.key_count,
                options.seed,
                options.discovery_mode == SMALLPRESENT_DISCOVERY_STABLE ? "stable" : "rms",
                options.key_count,
                options.fixed_input ? "input" : "output",
                entry->fixed_mask,
                smallpresent_hamming_weight(entry->fixed_mask),
                index + 1u,
                entry->free_mask,
                entry->min_walsh_v2,
                entry->keys_above_min_v2);
    }
    {
        const int output_close_status = fclose(output);
        const int zc_close_status = fclose(zc_output);
        const int v2_close_status = fclose(v2_output);

        if (output_close_status != 0 || zc_close_status != 0 || v2_close_status != 0) {
        perror("Unable to close SmallPRESENT discovery output");
        remove(temporary_csv_output);
        remove(temporary_zc_csv_output);
        remove(temporary_v2_csv_output);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
        }
    }
    if (rename(temporary_csv_output, options.csv_output) != 0 ||
        rename(temporary_zc_csv_output, options.zc_csv_output) != 0 ||
        rename(temporary_v2_csv_output, options.v2_csv_output) != 0) {
        perror("Unable to publish SmallPRESENT discovery output");
        remove(temporary_csv_output);
        remove(temporary_zc_csv_output);
        remove(temporary_v2_csv_output);
        free(schedules);
        free(v2_entries);
        free(min_v2_floor_count);
        free(min_v2);
        free(zero_survivors);
        free(sum_squared);
        free(m2_abs);
        free(mean_abs);
        free(spectrum);
        free(codebook);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        free(temporary_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    free(schedules);
    free(v2_entries);
    free(min_v2_floor_count);
    free(min_v2);
    free(zero_survivors);
    free(sum_squared);
    free(m2_abs);
    free(mean_abs);
    free(spectrum);
    free(codebook);
    free(temporary_v2_csv_output);
    free(temporary_zc_csv_output);
    free(temporary_csv_output);
    free(default_v2_csv_output);
    free(default_zc_csv_output);
    return 0;
}