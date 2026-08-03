#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fwht.h"
#include "smallpresent.h"

#define SMALLPRESENT_COMPARISON_MAX_NS 2u
#define SMALLPRESENT_COMPARISON_MAX_TOP 1024u

typedef enum {
    SMALLPRESENT_COMPARISON_AVERAGE,
    SMALLPRESENT_COMPARISON_STABLE
} smallpresent_comparison_mode_t;

typedef enum {
    SMALLPRESENT_ATTACK_BOOMERANG,
    SMALLPRESENT_ATTACK_DIFFERENTIAL_LINEAR,
    SMALLPRESENT_ATTACK_BOOMERANG_LINEAR
} smallpresent_attack_t;

typedef struct {
    unsigned int ns;
    unsigned int rounds;
    size_t key_count;
    size_t top_k;
    uint64_t seed;
    int threads;
    int force;
    int dry_run;
    fwht_backend_t backend;
    smallpresent_comparison_mode_t mode;
    const char* csv_output;
} smallpresent_comparison_options_t;

typedef struct {
    uint32_t input_difference;
    uint32_t output_difference;
    uint32_t return_error_mask;
    double score;
    double mean;
    double stddev;
} smallpresent_comparison_entry_t;

static int smallpresent_comparison_parse_u64(const char* text, uint64_t* value) {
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

static uint64_t smallpresent_comparison_next_random_u64(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void smallpresent_comparison_random_key(uint64_t* state,
                                               uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    uint64_t low = smallpresent_comparison_next_random_u64(state);
    const uint64_t high = smallpresent_comparison_next_random_u64(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        key[SMALLPRESENT_KEY_BYTES - 1u - index] = (uint8_t)low;
        low >>= 8u;
    }
    key[1] = (uint8_t)(high >> 8u);
    key[0] = (uint8_t)high;
}

static void smallpresent_comparison_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --ns N --rounds R --num-keys K --seed U64 --csv-output PATH [options]\n\n"
            "Exactly compares every nonzero input/output pair for SmallPRESENT-1 or SmallPRESENT-2.\n"
            "The CSV contains ranked boomerang probabilities, differential-linear squared\n"
            "correlations, and boomerang-linear squared correlations.\n\n"
            "Options: --discovery-mode average|stable (default: average), --top N,\n"
            "         --backend auto|cpu|openmp (default: auto), --threads N, --dry-run, --force.\n"
            "stable ranks mean(metric)-sampleStdDev(metric), so it requires at least two keys.\n"
            "R means R complete AddRoundKey/S-box/pLayer rounds followed by whitening.\n",
            program);
}

static int smallpresent_comparison_parse(int argc,
                                         char** argv,
                                         smallpresent_comparison_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 20u;
    options->backend = FWHT_BACKEND_AUTO;
    options->mode = SMALLPRESENT_COMPARISON_AVERAGE;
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
            if (!smallpresent_comparison_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->ns = (unsigned int)value;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!smallpresent_comparison_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->rounds = (unsigned int)value;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!smallpresent_comparison_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->key_count = (size_t)value;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!smallpresent_comparison_parse_u64(argv[index], &options->seed)) return -1;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output = argv[index];
        } else if (strcmp(argument, "--top") == 0) {
            if (!smallpresent_comparison_parse_u64(argv[index], &value) || value == 0u ||
                value > SMALLPRESENT_COMPARISON_MAX_TOP) return -1;
            options->top_k = (size_t)value;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!smallpresent_comparison_parse_u64(argv[index], &value) || value > INT_MAX) return -1;
            options->threads = (int)value;
        } else if (strcmp(argument, "--backend") == 0) {
            if (strcmp(argv[index], "auto") == 0) options->backend = FWHT_BACKEND_AUTO;
            else if (strcmp(argv[index], "cpu") == 0) options->backend = FWHT_BACKEND_CPU;
            else if (strcmp(argv[index], "openmp") == 0) options->backend = FWHT_BACKEND_OPENMP;
            else return -1;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (strcmp(argv[index], "average") == 0) options->mode = SMALLPRESENT_COMPARISON_AVERAGE;
            else if (strcmp(argv[index], "stable") == 0) options->mode = SMALLPRESENT_COMPARISON_STABLE;
            else return -1;
        } else {
            return -1;
        }
    }
    if (options->ns == 0u || options->ns > SMALLPRESENT_COMPARISON_MAX_NS ||
        options->rounds == 0u || options->rounds > SMALLPRESENT_MAX_ROUNDS ||
        options->key_count == 0u || options->csv_output == NULL) {
        return -1;
    }
    if (options->mode == SMALLPRESENT_COMPARISON_STABLE && options->key_count < 2u) {
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        return -1;
    }
    return 0;
}

static void smallpresent_comparison_accumulate(float* mean,
                                               float* m2,
                                               size_t index,
                                               float sample,
                                               size_t sample_count) {
    const float previous_mean = mean[index];
    const float delta = sample - previous_mean;
    const float next_mean = previous_mean + delta / (float)sample_count;

    mean[index] = next_mean;
    if (m2 != NULL) {
        m2[index] += delta * (sample - next_mean);
    }
}

static int smallpresent_comparison_entry_better(const smallpresent_comparison_entry_t* left,
                                                const smallpresent_comparison_entry_t* right) {
    if (left->score != right->score) return left->score > right->score;
    if (left->input_difference != right->input_difference) {
        return left->input_difference < right->input_difference;
    }
    if (left->output_difference != right->output_difference) {
        return left->output_difference < right->output_difference;
    }
    return left->return_error_mask < right->return_error_mask;
}

static void smallpresent_comparison_insert_entry(smallpresent_comparison_entry_t* entries,
                                                 size_t entry_count,
                                                 smallpresent_comparison_entry_t candidate) {
    size_t insertion;

    if (!smallpresent_comparison_entry_better(&candidate, &entries[entry_count - 1u])) {
        return;
    }
    entries[entry_count - 1u] = candidate;
    insertion = entry_count - 1u;
    while (insertion > 0u &&
           smallpresent_comparison_entry_better(&entries[insertion], &entries[insertion - 1u])) {
        const smallpresent_comparison_entry_t temporary = entries[insertion - 1u];

        entries[insertion - 1u] = entries[insertion];
        entries[insertion] = temporary;
        --insertion;
    }
}

static size_t smallpresent_comparison_candidate_count(smallpresent_attack_t attack,
                                                       size_t difference_count) {
    const size_t pair_count = difference_count * difference_count;

    return attack == SMALLPRESENT_ATTACK_BOOMERANG_LINEAR
        ? pair_count * difference_count
        : pair_count;
}

static void smallpresent_comparison_decode_index(smallpresent_attack_t attack,
                                                 size_t index,
                                                 size_t difference_count,
                                                 smallpresent_comparison_entry_t* entry) {
    const size_t pair_index = attack == SMALLPRESENT_ATTACK_BOOMERANG_LINEAR
        ? index / difference_count
        : index;

    entry->input_difference = (uint32_t)(pair_index / difference_count + 1u);
    entry->output_difference = (uint32_t)(pair_index % difference_count + 1u);
    entry->return_error_mask = attack == SMALLPRESENT_ATTACK_BOOMERANG_LINEAR
        ? (uint32_t)(index % difference_count + 1u)
        : 0u;
}

static void smallpresent_comparison_select_top(smallpresent_attack_t attack,
                                               const float* mean,
                                               const float* m2,
                                               size_t difference_count,
                                               size_t key_count,
                                               size_t top_k,
                                               smallpresent_comparison_entry_t* entries) {
    const size_t candidate_count = smallpresent_comparison_candidate_count(attack, difference_count);
    size_t entry_index;
    size_t candidate_index;

    for (entry_index = 0u; entry_index < top_k; ++entry_index) {
        entries[entry_index].score = -INFINITY;
    }
    for (candidate_index = 0u; candidate_index < candidate_count; ++candidate_index) {
        smallpresent_comparison_entry_t candidate;

        smallpresent_comparison_decode_index(attack, candidate_index, difference_count, &candidate);
        candidate.mean = mean[candidate_index];
        candidate.stddev = m2 == NULL ? 0.0 : sqrt((double)m2[candidate_index] / (double)(key_count - 1u));
        candidate.score = candidate.mean - candidate.stddev;
        smallpresent_comparison_insert_entry(entries, top_k, candidate);
    }
}

static const char* smallpresent_comparison_attack_name(smallpresent_attack_t attack) {
    switch (attack) {
        case SMALLPRESENT_ATTACK_BOOMERANG:
            return "boomerang";
        case SMALLPRESENT_ATTACK_DIFFERENTIAL_LINEAR:
            return "differential_linear";
        case SMALLPRESENT_ATTACK_BOOMERANG_LINEAR:
        default:
            return "boomerang_linear";
    }
}

static const char* smallpresent_comparison_metric_name(smallpresent_attack_t attack,
                                                        smallpresent_comparison_mode_t mode) {
    const char* suffix = mode == SMALLPRESENT_COMPARISON_STABLE
        ? "mean_minus_stddev_"
        : "mean_";
    const char* measure = attack == SMALLPRESENT_ATTACK_BOOMERANG
        ? "probability"
        : "squared_correlation";
    static char name[64];

    snprintf(name, sizeof(name), "%s%s", suffix, measure);
    return name;
}

static int smallpresent_comparison_write_rows(FILE* output,
                                              smallpresent_attack_t attack,
                                              const smallpresent_comparison_options_t* options,
                                              const float* mean,
                                              const float* m2,
                                              size_t difference_count) {
    smallpresent_comparison_entry_t* entries;
    size_t rank;

    entries = (smallpresent_comparison_entry_t*)malloc(options->top_k * sizeof(*entries));
    if (entries == NULL) {
        return 0;
    }
    smallpresent_comparison_select_top(attack,
                                       mean,
                                       m2,
                                       difference_count,
                                       options->key_count,
                                       options->top_k,
                                       entries);
    for (rank = 0u; rank < options->top_k; ++rank) {
        const smallpresent_comparison_entry_t* entry = entries + rank;

        fprintf(output,
                "%s,%u,%u,%u,random_keys,%zu,0x%016" PRIx64 ",%s,%zu,%zu,0x%08" PRIx32
                ",0x%08" PRIx32 ",",
                smallpresent_comparison_attack_name(attack),
                options->ns,
                4u * options->ns,
                options->rounds,
                options->key_count,
                options->seed,
                options->mode == SMALLPRESENT_COMPARISON_STABLE ? "stable" : "average",
                options->key_count,
                rank + 1u,
                entry->input_difference,
                entry->output_difference);
        if (attack == SMALLPRESENT_ATTACK_BOOMERANG_LINEAR) {
            fprintf(output, "0x%08" PRIx32, entry->return_error_mask);
        }
        fprintf(output,
                ",%s,%.17g,%.17g,%.17g\n",
                smallpresent_comparison_metric_name(attack, options->mode),
                entry->score,
                entry->mean,
                entry->stddev);
    }
    free(entries);
    return 1;
}

int main(int argc, char** argv) {
    smallpresent_comparison_options_t options;
    const int parse_status = smallpresent_comparison_parse(argc, argv, &options);
    const size_t domain_size = smallpresent_domain_size(options.ns);
    const size_t difference_count = domain_size - 1u;
    const size_t pair_count = difference_count * difference_count;
    const size_t boomerang_linear_count = pair_count * difference_count;
    const int use_stable = options.mode == SMALLPRESENT_COMPARISON_STABLE;
    const uint64_t statistics_bytes = (uint64_t)(2u * pair_count + boomerang_linear_count) *
        sizeof(float) * (use_stable ? 2u : 1u);
    uint32_t* forward = NULL;
    uint32_t* inverse = NULL;
    double* spectrum = NULL;
    float *boomerang_mean = NULL, *boomerang_m2 = NULL;
    float *dl_mean = NULL, *dl_m2 = NULL;
    float *bl_mean = NULL, *bl_m2 = NULL;
    FILE* output = NULL;
    uint64_t random_state;
    size_t key_index;
    int result = 1;

    if (parse_status != 0) {
        smallpresent_comparison_usage(argv[0]);
        return parse_status > 0 ? 0 : 1;
    }
    if (options.top_k > pair_count) {
        fprintf(stderr, "--top must not exceed the %zu boomerang/DL candidates.\n", pair_count);
        return 1;
    }
    if (options.threads > 0) {
#ifdef _OPENMP
        omp_set_num_threads(options.threads);
#else
        fputs("--threads requires an OpenMP build.\n", stderr);
        return 1;
#endif
    }
    printf("SmallPRESENT-%u all-pairs comparison: %zu nonzero differences, %zu (input, output) pairs\n",
           options.ns,
           difference_count,
           pair_count);
    printf("  rounds: %u\n  keys: %zu\n  seed: 0x%016" PRIx64 "\n  aggregation: %s\n",
           options.rounds,
           options.key_count,
           options.seed,
           use_stable ? "mean(metric) minus sample standard deviation" : "mean(metric)");
    printf("  boomerang-linear candidates: %zu\n  statistics memory: %.2f MiB\n",
           boomerang_linear_count,
           (double)statistics_bytes / (1024.0 * 1024.0));
    if (options.dry_run) {
        return 0;
    }
    if (!options.force) {
        fputs("Refusing to execute without --force.\n", stderr);
        return 2;
    }

    forward = (uint32_t*)malloc(domain_size * sizeof(*forward));
    inverse = (uint32_t*)malloc(domain_size * sizeof(*inverse));
    spectrum = (double*)malloc(domain_size * sizeof(*spectrum));
    boomerang_mean = (float*)calloc(pair_count, sizeof(*boomerang_mean));
    dl_mean = (float*)calloc(pair_count, sizeof(*dl_mean));
    bl_mean = (float*)calloc(boomerang_linear_count, sizeof(*bl_mean));
    if (use_stable) {
        boomerang_m2 = (float*)calloc(pair_count, sizeof(*boomerang_m2));
        dl_m2 = (float*)calloc(pair_count, sizeof(*dl_m2));
        bl_m2 = (float*)calloc(boomerang_linear_count, sizeof(*bl_m2));
    }
    if (forward == NULL || inverse == NULL || spectrum == NULL || boomerang_mean == NULL ||
        dl_mean == NULL || bl_mean == NULL ||
        (use_stable && (boomerang_m2 == NULL || dl_m2 == NULL || bl_m2 == NULL))) {
        fputs("Unable to allocate SmallPRESENT comparison buffers.\n", stderr);
        goto cleanup;
    }

    random_state = options.seed;
    for (key_index = 0u; key_index < options.key_count; ++key_index) {
        uint8_t key[SMALLPRESENT_KEY_BYTES];
        smallpresent_schedule_t schedule;
        size_t plaintext;
        size_t input_difference;

        smallpresent_comparison_random_key(&random_state, key);
        if (!smallpresent_init_schedule(&schedule, key, options.ns, options.rounds)) {
            fputs("Unable to initialize a SmallPRESENT key schedule.\n", stderr);
            goto cleanup;
        }
        for (plaintext = 0u; plaintext < domain_size; ++plaintext) {
            const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(&schedule, plaintext);

            forward[plaintext] = ciphertext;
            inverse[ciphertext] = (uint32_t)plaintext;
        }
        for (input_difference = 1u; input_difference < domain_size; ++input_difference) {
            size_t output_difference;

            memset(spectrum, 0, domain_size * sizeof(*spectrum));
            for (plaintext = 0u; plaintext < domain_size; ++plaintext) {
                const uint32_t derivative = forward[plaintext] ^ forward[plaintext ^ input_difference];

                spectrum[derivative] += 1.0;
            }
            if (fwht_f64_backend(spectrum, domain_size, options.backend) != FWHT_SUCCESS) {
                fputs("Differential-linear FWHT failed.\n", stderr);
                goto cleanup;
            }
            for (output_difference = 1u; output_difference < domain_size; ++output_difference) {
                const size_t pair_index = (input_difference - 1u) * difference_count +
                    (output_difference - 1u);
                const double correlation = spectrum[output_difference] / (double)domain_size;
                const float potential = (float)(correlation * correlation);

                smallpresent_comparison_accumulate(dl_mean,
                                                   dl_m2,
                                                   pair_index,
                                                   potential,
                                                   key_index + 1u);
            }
            for (output_difference = 1u; output_difference < domain_size; ++output_difference) {
                const size_t pair_index = (input_difference - 1u) * difference_count +
                    (output_difference - 1u);
                size_t return_error_mask;

                memset(spectrum, 0, domain_size * sizeof(*spectrum));
                for (plaintext = 0u; plaintext < domain_size; ++plaintext) {
                    const size_t paired_plaintext = plaintext ^ input_difference;

                    if (plaintext < paired_plaintext) {
                        const uint32_t error = inverse[forward[plaintext] ^ output_difference] ^
                            inverse[forward[paired_plaintext] ^ output_difference] ^ input_difference;

                        spectrum[error] += 2.0;
                    }
                }
                smallpresent_comparison_accumulate(boomerang_mean,
                                                   boomerang_m2,
                                                   pair_index,
                                                   (float)(spectrum[0] / (double)domain_size),
                                                   key_index + 1u);
                if (fwht_f64_backend(spectrum, domain_size, options.backend) != FWHT_SUCCESS) {
                    fputs("Boomerang-linear FWHT failed.\n", stderr);
                    goto cleanup;
                }
                for (return_error_mask = 1u; return_error_mask < domain_size; ++return_error_mask) {
                    const size_t candidate_index = pair_index * difference_count +
                        (return_error_mask - 1u);
                    const double correlation = spectrum[return_error_mask] / (double)domain_size;
                    const float potential = (float)(correlation * correlation);

                    smallpresent_comparison_accumulate(bl_mean,
                                                       bl_m2,
                                                       candidate_index,
                                                       potential,
                                                       key_index + 1u);
                }
            }
        }
        fprintf(stderr, "[key %zu/%zu]\n", key_index + 1u, options.key_count);
    }

    output = fopen(options.csv_output, "w");
    if (output == NULL) {
        perror(options.csv_output);
        goto cleanup;
    }
    fputs("attack,ns,block_bits,rounds,key_mode,num_keys,seed_hex,discovery_mode,discovery_key_count,rank,input_difference_hex,output_difference_hex,return_error_mask_hex,metric_name,metric,mean,stddev\n",
          output);
    if (!smallpresent_comparison_write_rows(output,
                                            SMALLPRESENT_ATTACK_BOOMERANG,
                                            &options,
                                            boomerang_mean,
                                            boomerang_m2,
                                            difference_count) ||
        !smallpresent_comparison_write_rows(output,
                                            SMALLPRESENT_ATTACK_DIFFERENTIAL_LINEAR,
                                            &options,
                                            dl_mean,
                                            dl_m2,
                                            difference_count) ||
        !smallpresent_comparison_write_rows(output,
                                            SMALLPRESENT_ATTACK_BOOMERANG_LINEAR,
                                            &options,
                                            bl_mean,
                                            bl_m2,
                                            difference_count)) {
        fputs("Unable to rank comparison results.\n", stderr);
        goto cleanup;
    }
    if (fclose(output) != 0) {
        output = NULL;
        perror(options.csv_output);
        goto cleanup;
    }
    output = NULL;
    printf("wrote %s\n", options.csv_output);
    result = 0;

cleanup:
    if (output != NULL) fclose(output);
    free(bl_m2);
    free(bl_mean);
    free(dl_m2);
    free(dl_mean);
    free(boomerang_m2);
    free(boomerang_mean);
    free(spectrum);
    free(inverse);
    free(forward);
    return result;
}