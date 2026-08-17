#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "../ciphers/katan/katan32_exact.h"
#include "discovery_zc_v2.h"

typedef enum { KATAN32_SWEEP_LINEAR, KATAN32_SWEEP_DL } katan32_sweep_kind_t;

#define KATAN32_SWEEP_GPU_TOP_K_MAX 64u
#define KATAN32_SWEEP_NORMALIZATION_SCALE 4294967296.0

typedef struct {
    unsigned int start_round;
    unsigned int rounds;
    uint8_t key[KATAN32_EXACT_KEY_BYTES];
    uint64_t seed;
    size_t key_count;
    size_t top_k;
    size_t v2_top_k;
    size_t chunk_size;
    size_t selector_limit;
    unsigned int selector_max_weight;
    int threads;
    int gpu_device;
    fwht_backend_t backend;
    bool has_key;
    bool has_key_count;
    bool has_seed;
    bool fixed_input;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool discovery_stable;
    const char* csv_output;
    const char* zc_csv_output;
    const char* v2_csv_output;
} katan32_sweep_options_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
} katan32_sweep_entry_t;

#define KATAN32_SWEEP_STABLE_SCALE 65536.0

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

static char* katan32_sweep_default_derived_csv_output(const char* csv_output,
                                                       const char* suffix) {
    const size_t output_length = strlen(csv_output);
    const size_t suffix_length = strlen(suffix);
    const size_t base_length = output_length >= 4u &&
        strcmp(csv_output + output_length - 4u, ".csv") == 0
        ? output_length - 4u
        : output_length;
    char* derived_output = (char*)malloc(base_length + suffix_length + 1u);

    if (derived_output == NULL) {
        return NULL;
    }
    memcpy(derived_output, csv_output, base_length);
    memcpy(derived_output + base_length, suffix, suffix_length + 1u);
    return derived_output;
}

static char* katan32_sweep_temporary_output_path(const char* output_path) {
    const size_t output_length = strlen(output_path);
    const size_t temporary_length = output_length + 6u + 3u * sizeof(long);
    char* temporary_path = (char*)malloc(temporary_length);

    if (temporary_path == NULL) {
        return NULL;
    }
    snprintf(temporary_path, temporary_length, "%s.tmp.%ld", output_path, (long)getpid());
    return temporary_path;
}

static int64_t katan32_sweep_recover_walsh_numerator(double normalized_value) {
    return (int64_t)llround(normalized_value * KATAN32_SWEEP_NORMALIZATION_SCALE);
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

static void katan32_sweep_format_key(const uint8_t key[KATAN32_EXACT_KEY_BYTES],
                                     char buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u]) {
    size_t index;

    buffer[0] = '0';
    buffer[1] = 'x';
    for (index = 0u; index < KATAN32_EXACT_KEY_BYTES; ++index) {
        snprintf(buffer + 2u + 2u * index, 3u, "%02x", key[KATAN32_EXACT_KEY_BYTES - 1u - index]);
    }
}

static void katan32_sweep_format_signed_power_of_two(double value,
                                                      char* buffer,
                                                      size_t buffer_size) {
    const char* sign;
    double exponent;

    if (buffer == NULL || buffer_size == 0u) {
        return;
    }
    if (value == 0.0 || !isfinite(value)) {
        snprintf(buffer, buffer_size, "0");
        return;
    }
    sign = value < 0.0 ? "-" : "+";
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) {
        exponent = 0.0;
    }
    snprintf(buffer, buffer_size, "%s2^(%.4f)", sign, exponent);
}

static void katan32_sweep_format_abs_power_of_two(double value,
                                                   char* buffer,
                                                   size_t buffer_size) {
    double exponent;

    if (buffer == NULL || buffer_size == 0u) {
        return;
    }
    if (value == 0.0 || !isfinite(value)) {
        snprintf(buffer, buffer_size, "0");
        return;
    }
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) {
        exponent = 0.0;
    }
    snprintf(buffer, buffer_size, "2^(%.4f)", exponent);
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

static void katan32_sweep_write_csv_header(FILE* output,
                                           katan32_sweep_kind_t kind,
                                           bool discovery_mode) {
    if (kind == KATAN32_SWEEP_LINEAR) {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    } else {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,metric_name,metric_pow2,abs_metric_pow2\n",
              output);
    }
}

static void katan32_sweep_write_entries(FILE* output,
                                        const katan32_sweep_options_t* options,
                                        katan32_sweep_kind_t kind,
                                        uint32_t selector,
                                        const katan32_sweep_entry_t* entries,
                                        size_t entry_count,
                                        bool rms,
                                        bool discovery_stable) {
    const char* key_mode = options->has_key_count ? "random_keys" : "single_key";
    const char* metric_name = discovery_stable
        ? "mean_abs_minus_stddev"
        : rms
        ? "rms"
        : (kind == KATAN32_SWEEP_LINEAR ? "correlation" : "coefficient");
    const char* fixed_side = options->fixed_input ? "input" : "output";
    char key_hex_buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    char discovery_key_count_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    const char* discovery_key_count_text = "";
    size_t index;

    if (options->has_key) {
#if 0
static void katan32_sweep_write_zc_csv_header(FILE* output,
                                               katan32_sweep_kind_t kind,
                                               bool discovery_mode) {
    if (kind == KATAN32_SWEEP_LINEAR) {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n",
              output);
    } else {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,property\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,property\n",
              output);
    }
}

static void katan32_sweep_write_v2_csv_header(FILE* output,
                                               katan32_sweep_kind_t kind,
                                               bool discovery_mode) {
    if (kind == KATAN32_SWEEP_LINEAR) {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n",
              output);
    } else {
        fputs(discovery_mode
                  ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
                  : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_walsh_v2,keys_above_min_v2,property\n",
              output);
    }
}

static void katan32_sweep_write_zc_entry(FILE* output,
                                         const katan32_sweep_options_t* options,
                                         katan32_sweep_kind_t kind,
                                         uint32_t selector,
                                         uint32_t free_mask) {
    const bool discovery_mode = options->discovery_stable;
    const char* key_mode = options->has_key_count ? "random_keys" : "single_key";
    const char* fixed_side = options->fixed_input ? "input" : "output";
    const char* discovery_name = "stable";
    char key_hex_buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";

    if (options->has_key) {
        katan32_sweep_format_key(options->key, key_hex_buffer);
        key_hex = key_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    if (kind == KATAN32_SWEEP_LINEAR) {
        if (discovery_mode) {
            fprintf(output,
                    "%u,%u,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                    options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                    discovery_name, options->key_count, fixed_side, selector,
                    katan32_exact_hamming_weight(selector), free_mask);
        } else {
            fprintf(output,
                    "%u,%u,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                    options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                    fixed_side, selector, katan32_exact_hamming_weight(selector), free_mask);
        }
    } else if (discovery_mode) {
        fprintf(output,
                "%u,%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                discovery_name, options->key_count, selector, katan32_exact_hamming_weight(selector), free_mask);
    } else {
        fprintf(output,
                "%u,%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                selector, katan32_exact_hamming_weight(selector), free_mask);
    }
}

static void katan32_sweep_write_v2_entry(FILE* output,
                                         const katan32_sweep_options_t* options,
                                         katan32_sweep_kind_t kind,
                                         const discovery_v2_entry_t* entry,
                                         size_t rank) {
    const bool discovery_mode = options->discovery_stable;
    const char* key_mode = options->has_key_count ? "random_keys" : "single_key";
    const char* fixed_side = options->fixed_input ? "input" : "output";
    const char* discovery_name = "stable";
    char key_hex_buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";

    if (options->has_key) {
        katan32_sweep_format_key(options->key, key_hex_buffer);
        key_hex = key_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    if (kind == KATAN32_SWEEP_LINEAR) {
        if (discovery_mode) {
            fprintf(output,
                    "%u,%u,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                    options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                    discovery_name, options->key_count, fixed_side, entry->fixed_mask,
                    katan32_exact_hamming_weight(entry->fixed_mask), rank, entry->free_mask,
                    entry->min_walsh_v2, entry->keys_above_min_v2);
        } else {
            fprintf(output,
                    "%u,%u,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                    options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                    fixed_side, entry->fixed_mask, katan32_exact_hamming_weight(entry->fixed_mask), rank,
                    entry->free_mask, entry->min_walsh_v2, entry->keys_above_min_v2);
        }
    } else if (discovery_mode) {
        fprintf(output,
                "%u,%u,%s,%s,%s,%s,%s,%zu,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                discovery_name, options->key_count, entry->fixed_mask,
                katan32_exact_hamming_weight(entry->fixed_mask), rank, entry->free_mask,
                entry->min_walsh_v2, entry->keys_above_min_v2);
    } else {
        fprintf(output,
                "%u,%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                options->rounds, options->start_round, key_mode, key_hex, num_keys_text, seed_hex,
                entry->fixed_mask, katan32_exact_hamming_weight(entry->fixed_mask), rank,
                entry->free_mask, entry->min_walsh_v2, entry->keys_above_min_v2);
    }
}

static void katan32_sweep_update_auxiliary(uint64_t* zero_survivors,
                                            uint8_t* min_walsh_v2,
                                            uint8_t* key_count_at_min_v2,
                                            const double* normalized_spectrum,
                                            size_t spectrum_length) {
    const size_t word_count = (spectrum_length + 63u) / 64u;
    long long word_index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (word_count >= (size_t)(1u << 14))
#endif
    for (word_index = 0; word_index < (long long)word_count; ++word_index) {
        const size_t first_mask = (size_t)word_index * 64u;
        const size_t end_mask = first_mask + 64u < spectrum_length ? first_mask + 64u : spectrum_length;
        uint64_t survivors = zero_survivors[(size_t)word_index];
        size_t mask_index;

        for (mask_index = first_mask; mask_index < end_mask; ++mask_index) {
            const int64_t walsh_numerator =
                katan32_sweep_recover_walsh_numerator(normalized_spectrum[mask_index]);

            if (mask_index == 0u) {
                continue;
            }
            discovery_v2_update(min_walsh_v2 + mask_index,
                                key_count_at_min_v2 + mask_index,
                                walsh_numerator);
            if (walsh_numerator != 0) {
                survivors &= ~(UINT64_C(1) << (mask_index & 63u));
            }
        }
        zero_survivors[(size_t)word_index] = survivors;
    }
}

static void katan32_sweep_collect_auxiliary(FILE* zc_output,
                                             const katan32_sweep_options_t* options,
                                             katan32_sweep_kind_t kind,
                                             uint32_t selector,
                                             size_t key_count,
                                             const uint64_t* zero_survivors,
                                             const uint8_t* min_walsh_v2,
                                             const uint8_t* key_count_at_min_v2,
                                             size_t spectrum_length,
                                             discovery_v2_entry_t* v2_entries,
                                             size_t* v2_entry_count) {
    size_t mask_index;

    for (mask_index = 1u; mask_index < spectrum_length; ++mask_index) {
        if (min_walsh_v2[mask_index] != DISCOVERY_V2_UNSEEN) {
            const discovery_v2_entry_t candidate = {
                selector,
                (uint32_t)mask_index,
                min_walsh_v2[mask_index],
                (uint8_t)(key_count - key_count_at_min_v2[mask_index])
            };

            discovery_v2_insert_top(v2_entries,
                                    v2_entry_count,
        katan32_sweep_format_key(options->key, key_hex_buffer);
                                    candidate);
        }
        if ((zero_survivors[mask_index >> 6u] & (UINT64_C(1) << (mask_index & 63u))) != 0u) {
            katan32_sweep_write_zc_entry(zc_output, options, kind, selector, (uint32_t)mask_index);
        }
    }
}
#endif
    katan32_sweep_format_key(options->key, key_hex_buffer);
    key_hex = key_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    if (discovery_stable) {
        snprintf(discovery_key_count_buffer,
                 sizeof(discovery_key_count_buffer),
                 "%zu",
                 options->key_count);
        discovery_key_count_text = discovery_key_count_buffer;
    }

    for (index = 0u; index < entry_count && isfinite(entries[index].score); ++index) {
        char metric_buffer[64];
        char abs_buffer[64];
        char mean_abs_buffer[64] = "";
        char stddev_abs_buffer[64] = "";

        katan32_sweep_format_abs_power_of_two(entries[index].value, abs_buffer, sizeof(abs_buffer));
        if (rms) {
            strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
            metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
        } else {
            katan32_sweep_format_signed_power_of_two(entries[index].value,
                                                      metric_buffer,
                                                      sizeof(metric_buffer));
        }
        if (discovery_stable) {
            katan32_sweep_format_abs_power_of_two(entries[index].mean_abs,
                                                   mean_abs_buffer,
                                                   sizeof(mean_abs_buffer));
            katan32_sweep_format_abs_power_of_two(entries[index].stddev_abs,
                                                   stddev_abs_buffer,
                                                   sizeof(stddev_abs_buffer));
        }
        if (kind == KATAN32_SWEEP_LINEAR) {
            if (discovery_stable) {
                fprintf(output,
                        "%u,%u,%s,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds,
                        options->start_round,
                        key_mode,
                        key_hex,
                        num_keys_text,
                        seed_hex,
                        "stable",
                        discovery_key_count_text,
                        fixed_side,
                        selector,
                        katan32_exact_hamming_weight(selector),
                        index + 1u,
                        entries[index].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        mean_abs_buffer,
                        stddev_abs_buffer);
            } else {
                fprintf(output,
                        "%u,%u,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds,
                        options->start_round,
                        key_mode,
                        key_hex,
                        num_keys_text,
                        seed_hex,
                        fixed_side,
                        selector,
                        katan32_exact_hamming_weight(selector),
                        index + 1u,
                        entries[index].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer);
            }
        } else {
            if (discovery_stable) {
                fprintf(output,
                        "%u,%u,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s\n",
                        options->rounds,
                        options->start_round,
                        key_mode,
                        key_hex,
                        num_keys_text,
                        seed_hex,
                        "stable",
                        discovery_key_count_text,
                        selector,
                        katan32_exact_hamming_weight(selector),
                        index + 1u,
                        entries[index].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        mean_abs_buffer,
                        stddev_abs_buffer);
            } else {
                fprintf(output,
                        "%u,%u,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s\n",
                        options->rounds,
                        options->start_round,
                        key_mode,
                        key_hex,
                        num_keys_text,
                        seed_hex,
                        selector,
                        katan32_exact_hamming_weight(selector),
                        index + 1u,
                        entries[index].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer);
            }
        }
    }
}

static void katan32_sweep_write_aux_header(FILE* output,
                                           katan32_sweep_kind_t kind,
                                           bool discovery_mode,
                                           bool v2) {
    const char* linear_suffix = v2
        ? "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
        : "fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property\n";
    const char* dl_suffix = v2
        ? "fixed_input_difference_hex,fixed_input_difference_weight,rank,output_mask_hex,min_walsh_v2,keys_above_min_v2,property\n"
        : "fixed_input_difference_hex,fixed_input_difference_weight,output_mask_hex,property\n";

    fputs(discovery_mode
              ? "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              : "rounds,start_round,key_mode,key_hex,num_keys,seed_hex,",
          output);
    fputs(kind == KATAN32_SWEEP_LINEAR ? linear_suffix : dl_suffix, output);
}

static void katan32_sweep_write_aux_prefix(FILE* output,
                                           const katan32_sweep_options_t* options) {
    const bool discovery_mode = options->discovery_stable;
    char key_hex_buffer[2u * KATAN32_EXACT_KEY_BYTES + 3u];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_mode = options->has_key_count ? "random_keys" : "single_key";
    const char* key_hex = "";
    const char* num_keys = "";
    const char* seed_hex = "";

    if (options->has_key) {
        katan32_sweep_format_key(options->key, key_hex_buffer);
        key_hex = key_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    fprintf(output, "%u,%u,%s,%s,%s,%s,", options->rounds, options->start_round,
            key_mode, key_hex, num_keys, seed_hex);
    if (discovery_mode) {
        fprintf(output, "stable,%zu,", options->key_count);
    }
}

static void katan32_sweep_write_zc_entry(FILE* output,
                                         const katan32_sweep_options_t* options,
                                         katan32_sweep_kind_t kind,
                                         uint32_t selector,
                                         uint32_t free_mask) {
    katan32_sweep_write_aux_prefix(output, options);
    if (kind == KATAN32_SWEEP_LINEAR) {
        fprintf(output, "%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                options->fixed_input ? "input" : "output", selector,
                katan32_exact_hamming_weight(selector), free_mask);
    } else {
        fprintf(output, "0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero\n",
                selector, katan32_exact_hamming_weight(selector), free_mask);
    }
}

static void katan32_sweep_write_v2_entry(FILE* output,
                                         const katan32_sweep_options_t* options,
                                         katan32_sweep_kind_t kind,
                                         const discovery_v2_entry_t* entry,
                                         size_t rank) {
    katan32_sweep_write_aux_prefix(output, options);
    if (kind == KATAN32_SWEEP_LINEAR) {
        fprintf(output, "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                options->fixed_input ? "input" : "output", entry->fixed_mask,
                katan32_exact_hamming_weight(entry->fixed_mask), rank, entry->free_mask,
                entry->min_walsh_v2, entry->keys_above_min_v2);
    } else {
        fprintf(output, "0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys\n",
                entry->fixed_mask, katan32_exact_hamming_weight(entry->fixed_mask), rank,
                entry->free_mask, entry->min_walsh_v2, entry->keys_above_min_v2);
    }
}

static void katan32_sweep_update_auxiliary(uint64_t* zero_survivors,
                                            uint8_t* min_walsh_v2,
                                            uint8_t* key_count_at_min_v2,
                                            const double* normalized_spectrum,
                                            size_t spectrum_length) {
    const size_t word_count = (spectrum_length + 63u) / 64u;
    long long word_index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (word_count >= (size_t)(1u << 14))
#endif
    for (word_index = 0; word_index < (long long)word_count; ++word_index) {
        const size_t first_mask = (size_t)word_index * 64u;
        const size_t end_mask = first_mask + 64u < spectrum_length ? first_mask + 64u : spectrum_length;
        uint64_t survivors = zero_survivors[(size_t)word_index];
        size_t mask_index;

        for (mask_index = first_mask; mask_index < end_mask; ++mask_index) {
            const int64_t walsh_numerator =
                katan32_sweep_recover_walsh_numerator(normalized_spectrum[mask_index]);

            if (mask_index == 0u) continue;
            discovery_v2_update(min_walsh_v2 + mask_index,
                                key_count_at_min_v2 + mask_index,
                                walsh_numerator);
            if (walsh_numerator != 0) survivors &= ~(UINT64_C(1) << (mask_index & 63u));
        }
        zero_survivors[(size_t)word_index] = survivors;
    }
}

static void katan32_sweep_collect_auxiliary(FILE* zc_output,
                                             const katan32_sweep_options_t* options,
                                             katan32_sweep_kind_t kind,
                                             uint32_t selector,
                                             size_t key_count,
                                             const uint64_t* zero_survivors,
                                             const uint8_t* min_walsh_v2,
                                             const uint8_t* key_count_at_min_v2,
                                             size_t spectrum_length,
                                             discovery_v2_entry_t* v2_entries,
                                             size_t* v2_entry_count) {
    size_t mask_index;

    for (mask_index = 1u; mask_index < spectrum_length; ++mask_index) {
        if (min_walsh_v2[mask_index] != DISCOVERY_V2_UNSEEN) {
            const discovery_v2_entry_t candidate = {
                selector, (uint32_t)mask_index, min_walsh_v2[mask_index],
                (uint8_t)(key_count - key_count_at_min_v2[mask_index])
            };

            discovery_v2_insert_top(v2_entries, v2_entry_count, options->v2_top_k, candidate);
        }
        if ((zero_survivors[mask_index >> 6u] & (UINT64_C(1) << (mask_index & 63u))) != 0u) {
            katan32_sweep_write_zc_entry(zc_output, options, kind, selector, (uint32_t)mask_index);
        }
    }
}

static void katan32_sweep_collect_gpu_auxiliary(
    FILE* zc_output,
    const katan32_sweep_options_t* options,
    katan32_sweep_kind_t kind,
    uint32_t selector,
    const uint64_t* zero_survivors,
    size_t spectrum_length,
    const katan32_exact_aux_v2_entry_t* gpu_v2_entries,
    size_t gpu_v2_entry_count,
    discovery_v2_entry_t* v2_entries,
    size_t* v2_entry_count) {
    size_t mask_index;

    for (mask_index = 1u; mask_index < spectrum_length; ++mask_index) {
        if ((zero_survivors[mask_index >> 6u] & (UINT64_C(1) << (mask_index & 63u))) != 0u) {
            katan32_sweep_write_zc_entry(zc_output, options, kind, selector, (uint32_t)mask_index);
        }
    }
    for (mask_index = 0u; mask_index < gpu_v2_entry_count; ++mask_index) {
        const katan32_exact_aux_v2_entry_t* gpu_entry = gpu_v2_entries + mask_index;
        const discovery_v2_entry_t entry = {
            gpu_entry->fixed_mask,
            gpu_entry->free_mask,
            gpu_entry->min_walsh_v2,
            gpu_entry->keys_above_min_v2,
        };

        discovery_v2_insert_top(v2_entries, v2_entry_count, options->v2_top_k, entry);
    }
}

static int katan32_sweep_find_top(const double* spectrum,
                                  size_t spectrum_length,
                                  size_t top_k,
                                  bool skip_zero,
                                  katan32_sweep_entry_t* entries) {
    size_t index;

    if (spectrum == NULL || entries == NULL || top_k == 0u) {
        return 0;
    }
    for (index = 0u; index < top_k; ++index) {
        entries[index].score = -1.0;
    }
    for (index = skip_zero ? 1u : 0u; index < spectrum_length; ++index) {
        katan32_sweep_insert(entries, top_k, (uint32_t)index, spectrum[index]);
    }
    return entries[top_k - 1u].score >= 0.0;
}

static double katan32_sweep_stable_score(float mean_abs,
                                         float m2_abs,
                                         size_t key_count,
                                         double* out_mean_abs,
                                         double* out_stddev_abs) {
    const double variance_scaled = m2_abs > 0.0f
        ? (double)m2_abs / (double)(key_count - 1u)
        : 0.0;

    *out_mean_abs = (double)mean_abs / KATAN32_SWEEP_STABLE_SCALE;
    *out_stddev_abs = sqrt(variance_scaled) / KATAN32_SWEEP_STABLE_SCALE;
    return *out_mean_abs - *out_stddev_abs;
}

static int katan32_sweep_find_stable_top(const float* mean_abs,
                                         const float* m2_abs,
                                         size_t spectrum_length,
                                         size_t key_count,
                                         size_t top_k,
                                         bool skip_zero,
                                         katan32_sweep_entry_t* entries) {
    size_t index;

    if (mean_abs == NULL || m2_abs == NULL || entries == NULL || key_count < 2u || top_k == 0u) {
        return 0;
    }
    for (index = 0u; index < top_k; ++index) {
        entries[index].score = -INFINITY;
    }
    for (index = skip_zero ? 1u : 0u; index < spectrum_length; ++index) {
        katan32_sweep_entry_t candidate;
        size_t insertion;

        candidate.mask = (uint32_t)index;
        candidate.score = katan32_sweep_stable_score(mean_abs[index],
                                  m2_abs[index],
                                                      key_count,
                                                      &candidate.mean_abs,
                                                      &candidate.stddev_abs);
        candidate.value = candidate.score;
        if (candidate.score < entries[top_k - 1u].score ||
            (candidate.score == entries[top_k - 1u].score && candidate.mask > entries[top_k - 1u].mask)) {
            continue;
        }
        entries[top_k - 1u] = candidate;
        insertion = top_k - 1u;
        while (insertion > 0u &&
               (entries[insertion].score > entries[insertion - 1u].score ||
                (entries[insertion].score == entries[insertion - 1u].score &&
                 entries[insertion].mask < entries[insertion - 1u].mask))) {
            const katan32_sweep_entry_t temporary = entries[insertion - 1u];

            entries[insertion - 1u] = entries[insertion];
            entries[insertion] = temporary;
            --insertion;
        }
    }
    return isfinite(entries[top_k - 1u].score);
}

static void katan32_sweep_write_top(FILE* output,
                                    const katan32_sweep_options_t* options,
                                    katan32_sweep_kind_t kind,
                                    const double* spectrum,
                                    size_t spectrum_length,
                                    uint32_t selector,
                                    size_t top_k,
                                    bool rms,
                                    bool skip_zero) {
    katan32_sweep_entry_t* entries = (katan32_sweep_entry_t*)malloc(top_k * sizeof(*entries));
    if (entries == NULL) return;
    if (katan32_sweep_find_top(spectrum, spectrum_length, top_k, skip_zero, entries)) {
        katan32_sweep_write_entries(output,
                        options,
                        kind,
                        selector,
                        entries,
                        top_k,
                        rms,
                        false);
    }
    free(entries);
}

static void katan32_sweep_write_gpu_top(FILE* output,
                                        const katan32_sweep_options_t* options,
                                        katan32_sweep_kind_t kind,
                                        const katan32_exact_top_entry_t* entries,
                                        uint32_t selector,
                                        size_t top_k,
                                        bool rms,
                                        bool discovery_stable) {
    katan32_sweep_entry_t* cpu_entries;
    size_t index;

    cpu_entries = (katan32_sweep_entry_t*)malloc(top_k * sizeof(*cpu_entries));
    if (cpu_entries == NULL) {
        return;
    }
    for (index = 0u; index < top_k; ++index) {
        cpu_entries[index].mask = entries[index].mask;
        cpu_entries[index].value = entries[index].value;
        cpu_entries[index].score = entries[index].score;
        cpu_entries[index].mean_abs = entries[index].mean_abs;
        cpu_entries[index].stddev_abs = entries[index].stddev_abs;
    }
    katan32_sweep_write_entries(output,
                                options,
                                kind,
                                selector,
                                cpu_entries,
                                top_k,
                                rms,
                                discovery_stable);
    free(cpu_entries);
}

static size_t katan32_sweep_enumerate_selectors(unsigned int max_weight,
                                                 uint32_t out_selectors[528]) {
    size_t selector_count = 0u;
    unsigned int bit;

    if (max_weight == 1u) {
        for (bit = 0u; bit < KATAN32_EXACT_BLOCK_BITS; ++bit) {
            out_selectors[selector_count++] = UINT32_C(1) << bit;
        }
        return selector_count;
    }
    return katan32_exact_enumerate_hamming_weight_one_two(out_selectors, 528u);
}

static void katan32_sweep_usage(const char* program, katan32_sweep_kind_t kind) {
    fprintf(stderr,
            "Usage: %s --rounds N [--start-round S] (--key HEX80 | --num-keys N [--seed U64]) "
            "--csv-output PATH [options]\n\n"
            "Options: --fixed-side input|output (linear only), --selector-weight 1|1-2, --selector-limit N, --top N, --zc-csv-output PATH, --v2-top N, --v2-csv-output PATH, --chunk-size N, --threads N, --codebook, "
            "--backend auto|cpu|openmp|gpu, --gpu-device N, --discovery-mode rms|stable, --dry-run, --force, --unsafe-memory.\n"
            "Stable ranks mean(abs(coefficient)) minus sampleStdDev(abs(coefficient)).\n"
            "Runs write all-tested-key zero correlations to <csv-output>_zc.csv and top 2-adic Walsh-numerator candidates "
            "to <csv-output>_v2_top.csv unless their output options override those paths. GPU runs retain raw spectra on device, "
            "copy packed ZC words, and copy only compact v2 finalists.\n"
            "The default %s sweep evaluates all 528 Hamming-weight-1/2 selectors; --selector-weight 1 evaluates 32 HW1 selectors.\n",
            program, kind == KATAN32_SWEEP_LINEAR ? "linear" : "differential-linear");
}

static int katan32_sweep_parse(int argc,
                               char** argv,
                               katan32_sweep_kind_t kind,
                               katan32_sweep_options_t* options) {
    int index;
    memset(options, 0, sizeof(*options));
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->chunk_size = 1u;
    options->selector_max_weight = 2u;
    options->fixed_input = true;
    options->backend = FWHT_BACKEND_AUTO;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) return 1;
        if (strcmp(argument, "--codebook") == 0) { options->use_codebook = true; continue; }
        if (strcmp(argument, "--force") == 0) { options->force = true; continue; }
        if (strcmp(argument, "--unsafe-memory") == 0) { options->unsafe_memory = true; continue; }
        if (strcmp(argument, "--dry-run") == 0) { options->dry_run = true; continue; }
        if (strcmp(argument, "--discovery-stable") == 0) { options->discovery_stable = true; continue; }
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
        } else if (strcmp(argument, "--zc-csv-output") == 0) {
            options->zc_csv_output = argv[index];
        } else if (strcmp(argument, "--v2-csv-output") == 0) {
            options->v2_csv_output = argv[index];
        } else if (strcmp(argument, "--top") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->top_k) || options->top_k == 0u) return -1;
        } else if (strcmp(argument, "--v2-top") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->v2_top_k) || options->v2_top_k == 0u) return -1;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->chunk_size) || options->chunk_size == 0u) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            size_t threads;
            if (!katan32_sweep_parse_size(argv[index], &threads) || threads > INT_MAX) return -1;
            options->threads = (int)threads;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            size_t gpu_device;
            if (!katan32_sweep_parse_size(argv[index], &gpu_device) || gpu_device > INT_MAX) return -1;
            options->gpu_device = (int)gpu_device;
        } else if (strcmp(argument, "--fixed-side") == 0 && kind == KATAN32_SWEEP_LINEAR) {
            if (strcmp(argv[index], "input") == 0) options->fixed_input = true;
            else if (strcmp(argv[index], "output") == 0) options->fixed_input = false;
            else return -1;
        } else if (strcmp(argument, "--selector-weight") == 0) {
            if (strcmp(argv[index], "1") == 0) options->selector_max_weight = 1u;
            else if (strcmp(argv[index], "1-2") == 0) options->selector_max_weight = 2u;
            else return -1;
        } else if (strcmp(argument, "--selector-limit") == 0) {
            if (!katan32_sweep_parse_size(argv[index], &options->selector_limit) ||
                options->selector_limit == 0u) return -1;
        } else if (strcmp(argument, "--backend") == 0) {
            if (strcmp(argv[index], "auto") == 0) options->backend = FWHT_BACKEND_AUTO;
            else if (strcmp(argv[index], "cpu") == 0) options->backend = FWHT_BACKEND_CPU;
            else if (strcmp(argv[index], "openmp") == 0) options->backend = FWHT_BACKEND_OPENMP;
            else if (strcmp(argv[index], "gpu") == 0) options->backend = FWHT_BACKEND_GPU;
            else return -1;
        } else if (strcmp(argument, "--discovery-mode") == 0) {
            if (strcmp(argv[index], "rms") == 0) {
                options->discovery_stable = false;
            } else if (strcmp(argv[index], "stable") == 0) {
                options->discovery_stable = true;
            } else {
                return -1;
            }
        } else return -1;
    }
    if (options->has_key == options->has_key_count || (options->has_seed && !options->has_key_count) ||
        options->csv_output == NULL || !katan32_exact_round_window_supported(options->start_round, options->rounds)) return -1;
    if (options->discovery_stable &&
        (!options->has_key_count || options->key_count < 2u || options->chunk_size != 1u)) return -1;
    if (options->has_key_count && options->key_count > UINT8_MAX) return -1;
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
            ? katan32_exact_gpu_build_forward_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device)
            : katan32_exact_gpu_build_inverse_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device);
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
    size_t selector_count;
    const size_t spectrum_length = katan32_exact_domain_size();
    const size_t spectrum_bytes = katan32_exact_required_spectrum_bytes();
    size_t codebook_bytes;
    size_t spectrum_buffer_bytes;
    size_t accumulator_bytes;
    int parse_status = katan32_sweep_parse(argc, argv, kind, &options);
    size_t key_count;
    bool rms;
    uint64_t total_bytes;
    size_t gpu_auxiliary_metadata_bytes;
    size_t gpu_auxiliary_reduction_bytes;
    size_t gpu_zero_transfer_bytes;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    double* spectrum;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    uint32_t* codebook = NULL;
    fwht_context_t* context;
    fwht_config_t config;
    size_t selector_start;
    bool use_gpu_pipeline;
    size_t zero_words_per_selector;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    size_t v2_entry_count = 0u;
    char* default_zc_csv_output = NULL;
    char* default_v2_csv_output = NULL;
    char* temporary_zc_csv_output = NULL;
    char* temporary_v2_csv_output = NULL;

    if (parse_status != 0) {
        katan32_sweep_usage(argv[0], kind);
        return parse_status > 0 ? 0 : 1;
    }
    selector_count = katan32_sweep_enumerate_selectors(options.selector_max_weight, selectors);
    if (options.selector_limit != 0u && options.selector_limit < selector_count) {
        selector_count = options.selector_limit;
    }
    codebook_bytes = options.use_codebook ? katan32_exact_required_codebook_bytes() : 0u;
    key_count = options.has_key_count ? options.key_count : 1u;
    rms = key_count > 1u && !options.discovery_stable;
    use_gpu_pipeline = options.backend == FWHT_BACKEND_GPU ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    zero_words_per_selector = (spectrum_length + 63u) / 64u;
    gpu_auxiliary_metadata_bytes = use_gpu_pipeline
        ? katan32_exact_gpu_auxiliary_metadata_bytes(options.chunk_size)
        : 0u;
    gpu_auxiliary_reduction_bytes = use_gpu_pipeline
        ? katan32_exact_gpu_auxiliary_reduction_bytes(options.v2_top_k)
        : 0u;
    gpu_zero_transfer_bytes = 0u;
    if (use_gpu_pipeline && (gpu_auxiliary_metadata_bytes == 0u ||
                             gpu_auxiliary_reduction_bytes == 0u ||
                             options.chunk_size > SIZE_MAX / zero_words_per_selector ||
                             options.chunk_size * zero_words_per_selector >
                                 SIZE_MAX / sizeof(uint64_t))) {
        fputs("KATAN32 GPU auxiliary discovery memory calculation overflowed.\n", stderr);
        return 1;
    }
    if (use_gpu_pipeline) {
        gpu_zero_transfer_bytes = options.chunk_size * zero_words_per_selector * sizeof(uint64_t);
    }
    if (options.zc_csv_output == NULL) {
        default_zc_csv_output = katan32_sweep_default_derived_csv_output(options.csv_output, "_zc.csv");
        if (default_zc_csv_output == NULL) return 1;
        options.zc_csv_output = default_zc_csv_output;
    }
    if (options.v2_csv_output == NULL) {
        default_v2_csv_output = katan32_sweep_default_derived_csv_output(options.csv_output, "_v2_top.csv");
        if (default_v2_csv_output == NULL) {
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
    if (spectrum_bytes == 0u || options.chunk_size > SIZE_MAX / spectrum_bytes) {
        fprintf(stderr, "Invalid spectrum batch size.\n");
        return 1;
    }
    spectrum_buffer_bytes = options.chunk_size * spectrum_bytes;
    accumulator_bytes = (rms || options.discovery_stable)
        ? spectrum_buffer_bytes : 0u;
    total_bytes = (uint64_t)spectrum_buffer_bytes + (uint64_t)accumulator_bytes +
        codebook_bytes;
    printf("KATAN32 %s sweep: %zu selectors, rounds=%u, start_round=%u, %.2f GiB per spectrum\n",
           kind == KATAN32_SWEEP_LINEAR ? "linear" : "differential-linear",
           selector_count, options.rounds, options.start_round, (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
    if (options.discovery_stable) {
        printf("Stable discovery aggregates every free mask over %zu keys; GPU device memory is about 80 GiB at --chunk-size 1.\n",
               key_count);
    }
    if (use_gpu_pipeline) {
        printf("GPU auxiliary discovery allocates %.2f GiB metadata per %zu-selector chunk "
             "(2 bytes plus 1 bit per mask), %.2f MiB of v2 reduction buffers, and "
             "a %.2f GiB packed-ZC host transfer buffer.\n",
               (double)gpu_auxiliary_metadata_bytes / (1024.0 * 1024.0 * 1024.0),
               options.chunk_size,
             (double)gpu_auxiliary_reduction_bytes / (1024.0 * 1024.0),
             (double)gpu_zero_transfer_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (options.dry_run) {
        printf("Zero-correlation CSV: %s\n2-adic CSV: %s\n", options.zc_csv_output, options.v2_csv_output);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 0;
    }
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
        katan32_exact_gpu_context_t* gpu_context = NULL;
        katan32_exact_top_entry_t* gpu_top_entries = NULL;
        katan32_exact_aux_v2_entry_t* gpu_v2_entries = NULL;
        size_t* gpu_v2_counts = NULL;
        uint64_t* gpu_zero_survivors = NULL;
        discovery_v2_entry_t* gpu_global_v2_entries = NULL;
        katan32_exact_key_t* schedules = NULL;
        uint64_t state = options.seed;
        size_t gpu_global_v2_entry_count = 0u;
        int result = 1;

        if (options.top_k > KATAN32_SWEEP_GPU_TOP_K_MAX ||
            options.chunk_size > SIZE_MAX / zero_words_per_selector ||
            options.chunk_size > SIZE_MAX / options.v2_top_k) {
            fprintf(stderr,
                    "GPU KATAN32 sweep supports --top values up to %u and valid auxiliary chunk sizes.\n",
                    KATAN32_SWEEP_GPU_TOP_K_MAX);
            goto gpu_cleanup;
        }
        schedules = (katan32_exact_key_t*)malloc(key_count * sizeof(*schedules));
        gpu_top_entries = (katan32_exact_top_entry_t*)malloc(
            options.chunk_size * options.top_k * sizeof(*gpu_top_entries));
        gpu_zero_survivors = (uint64_t*)malloc(
            options.chunk_size * zero_words_per_selector * sizeof(*gpu_zero_survivors));
        gpu_v2_entries = (katan32_exact_aux_v2_entry_t*)malloc(
            options.chunk_size * options.v2_top_k * sizeof(*gpu_v2_entries));
        gpu_v2_counts = (size_t*)malloc(options.chunk_size * sizeof(*gpu_v2_counts));
        gpu_global_v2_entries = (discovery_v2_entry_t*)malloc(
            options.v2_top_k * sizeof(*gpu_global_v2_entries));
        if (schedules == NULL || gpu_top_entries == NULL || gpu_zero_survivors == NULL ||
            gpu_v2_entries == NULL || gpu_v2_counts == NULL || gpu_global_v2_entries == NULL) {
            goto gpu_cleanup;
        }
        for (size_t key_index = 0u; key_index < key_count; ++key_index) {
            uint8_t key[KATAN32_EXACT_KEY_BYTES];

            if (options.has_key) {
                memcpy(key, options.key, sizeof(key));
            } else {
                katan32_sweep_random_key(&state, key);
            }
            if (!katan32_exact_init_key(&schedules[key_index], key, options.start_round, options.rounds)) {
                goto gpu_cleanup;
            }
        }
        gpu_context = katan32_exact_gpu_context_create(spectrum_length,
                                                        options.chunk_size,
                                                        options.top_k,
                                                        options.gpu_device);
        if (gpu_context == NULL) {
            fprintf(stderr,
                    "Unable to create the KATAN32 GPU sweep context; check CUDA availability and device memory.\n");
            goto gpu_cleanup;
        }
        output = fopen(options.csv_output, "w");
        temporary_zc_csv_output = katan32_sweep_temporary_output_path(options.zc_csv_output);
        temporary_v2_csv_output = katan32_sweep_temporary_output_path(options.v2_csv_output);
        if (output == NULL || temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL) {
            goto gpu_cleanup;
        }
        zc_output = fopen(temporary_zc_csv_output, "w");
        v2_output = fopen(temporary_v2_csv_output, "w");
        if (zc_output == NULL || v2_output == NULL) {
            goto gpu_cleanup;
        }
        katan32_sweep_write_csv_header(output,
                                        kind,
                                        options.discovery_stable);
        katan32_sweep_write_aux_header(zc_output, kind,
                                       options.discovery_stable, false);
        katan32_sweep_write_aux_header(v2_output, kind,
                                       options.discovery_stable, true);
        if (!options.use_codebook) {
            fprintf(stderr, "GPU KATAN32 sweeps retain the required permutation codebook on device.\n");
        }
        for (selector_start = 0u; selector_start < selector_count; selector_start += options.chunk_size) {
            const size_t active_selector_count = selector_count - selector_start < options.chunk_size
                ? selector_count - selector_start
                : options.chunk_size;
            fwht_status_t status;

            if (options.discovery_stable) {
                status = kind == KATAN32_SWEEP_LINEAR
                    ? katan32_exact_gpu_linear_discovery_chunk_stable_auxiliary(
                        gpu_context, schedules, key_count, options.fixed_input ? 1 : 0,
                        selectors + selector_start, active_selector_count, options.top_k,
                        gpu_top_entries, gpu_zero_survivors, zero_words_per_selector,
                        options.v2_top_k, gpu_v2_entries, gpu_v2_counts)
                    : katan32_exact_gpu_dl_discovery_chunk_stable_auxiliary(
                        gpu_context, schedules, key_count, selectors + selector_start,
                        active_selector_count, options.top_k, gpu_top_entries,
                        gpu_zero_survivors, zero_words_per_selector, options.v2_top_k,
                        gpu_v2_entries, gpu_v2_counts);
            } else {
                status = kind == KATAN32_SWEEP_LINEAR
                    ? katan32_exact_gpu_linear_sweep_chunk_topk_auxiliary(
                        gpu_context, schedules, key_count, options.fixed_input ? 1 : 0,
                        selectors + selector_start, active_selector_count, options.top_k,
                        gpu_top_entries, gpu_zero_survivors, zero_words_per_selector,
                        options.v2_top_k, gpu_v2_entries, gpu_v2_counts)
                    : katan32_exact_gpu_dl_sweep_chunk_topk_auxiliary(
                        gpu_context, schedules, key_count, selectors + selector_start,
                        active_selector_count, options.top_k, gpu_top_entries,
                        gpu_zero_survivors, zero_words_per_selector, options.v2_top_k,
                        gpu_v2_entries, gpu_v2_counts);
            }

            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "KATAN32 GPU sweep failed: %s\n", fwht_error_string(status));
                goto gpu_cleanup;
            }
            for (size_t local_index = 0u; local_index < active_selector_count; ++local_index) {
                const size_t selector_index = selector_start + local_index;

                katan32_sweep_write_gpu_top(output,
                                              &options,
                                              kind,
                                              gpu_top_entries + local_index * options.top_k,
                                              selectors[selector_index],
                                              options.top_k,
                                              rms,
                                              options.discovery_stable);
                katan32_sweep_collect_gpu_auxiliary(
                    zc_output, &options, kind, selectors[selector_index],
                    gpu_zero_survivors + local_index * zero_words_per_selector,
                    spectrum_length,
                    gpu_v2_entries + local_index * options.v2_top_k,
                    gpu_v2_counts[local_index],
                    gpu_global_v2_entries,
                    &gpu_global_v2_entry_count);
                fprintf(stderr, "[%zu/%zu] 0x%08" PRIx32 "\n",
                        selector_index + 1u,
                        selector_count,
                        selectors[selector_index]);
            }
        }
        for (size_t index = 0u; index < gpu_global_v2_entry_count; ++index) {
            katan32_sweep_write_v2_entry(v2_output, &options, kind,
                                          gpu_global_v2_entries + index, index + 1u);
        }
        if (fclose(output) != 0) goto gpu_cleanup;
        output = NULL;
        if (fclose(zc_output) != 0) goto gpu_cleanup;
        zc_output = NULL;
        if (fclose(v2_output) != 0) goto gpu_cleanup;
        v2_output = NULL;
        if (rename(temporary_zc_csv_output, options.zc_csv_output) != 0 ||
            rename(temporary_v2_csv_output, options.v2_csv_output) != 0) {
            goto gpu_cleanup;
        }
        result = 0;

gpu_cleanup:
        if (output != NULL) fclose(output);
        if (zc_output != NULL) fclose(zc_output);
        if (v2_output != NULL) fclose(v2_output);
        if (result != 0) {
            if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
            if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
        }
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        katan32_exact_gpu_context_destroy(gpu_context);
        free(gpu_global_v2_entries);
        free(gpu_v2_counts);
        free(gpu_v2_entries);
        free(gpu_zero_survivors);
        free(gpu_top_entries);
        free(schedules);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return result;
    }
    if (zero_words_per_selector > SIZE_MAX / sizeof(*zero_survivors) ||
        options.chunk_size > SIZE_MAX / zero_words_per_selector ||
        options.v2_top_k > SIZE_MAX / sizeof(*v2_entries)) {
        fputs("KATAN32 auxiliary discovery memory calculation overflowed.\n", stderr);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    spectrum = (double*)malloc(spectrum_buffer_bytes);
    zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector * sizeof(*zero_survivors));
    min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*min_walsh_v2));
    key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*key_count_at_min_v2));
    v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
    if (spectrum == NULL || zero_survivors == NULL || min_walsh_v2 == NULL ||
        key_count_at_min_v2 == NULL || v2_entries == NULL) {
        free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(spectrum);
        free(default_v2_csv_output); free(default_zc_csv_output);
        return 1;
    }
    if (rms) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) { free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(spectrum); free(default_v2_csv_output); free(default_zc_csv_output); return 1; }
    }
    if (options.discovery_stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_m2_abs));
        if (stable_mean_abs == NULL || stable_m2_abs == NULL) {
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectrum);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }
    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) { free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(stable_m2_abs); free(stable_mean_abs); free(sum_squared); free(spectrum); free(default_v2_csv_output); free(default_zc_csv_output); return 1; }
    }
    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.threads;
    config.gpu_device = options.gpu_device;
    context = fwht_create_context(&config);
    if (context == NULL) { free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(codebook); free(stable_m2_abs); free(stable_mean_abs); free(sum_squared); free(spectrum); free(default_v2_csv_output); free(default_zc_csv_output); return 1; }
    output = fopen(options.csv_output, "w");
    temporary_zc_csv_output = katan32_sweep_temporary_output_path(options.zc_csv_output);
    temporary_v2_csv_output = katan32_sweep_temporary_output_path(options.v2_csv_output);
    if (output == NULL || temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL) {
        if (output != NULL) fclose(output);
        free(temporary_v2_csv_output); free(temporary_zc_csv_output); fwht_destroy_context(context); free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(codebook); free(stable_m2_abs); free(stable_mean_abs); free(sum_squared); free(spectrum); free(default_v2_csv_output); free(default_zc_csv_output); return 1;
    }
    zc_output = fopen(temporary_zc_csv_output, "w");
    v2_output = fopen(temporary_v2_csv_output, "w");
    if (zc_output == NULL || v2_output == NULL) {
        if (v2_output != NULL) fclose(v2_output);
        if (zc_output != NULL) fclose(zc_output);
        fclose(output); remove(temporary_zc_csv_output); remove(temporary_v2_csv_output); free(temporary_v2_csv_output); free(temporary_zc_csv_output); fwht_destroy_context(context); free(v2_entries); free(key_count_at_min_v2); free(min_walsh_v2); free(zero_survivors); free(codebook); free(stable_m2_abs); free(stable_mean_abs); free(sum_squared); free(spectrum); free(default_v2_csv_output); free(default_zc_csv_output); return 1;
    }
    katan32_sweep_write_csv_header(output,
                                   kind,
                                   options.discovery_stable);
    katan32_sweep_write_aux_header(zc_output, kind,
                                   options.discovery_stable, false);
    katan32_sweep_write_aux_header(v2_output, kind,
                                   options.discovery_stable, true);

    for (selector_start = 0u; selector_start < selector_count; selector_start += options.chunk_size) {
        size_t selector_end = selector_start + options.chunk_size;
        size_t selector_index;
        size_t active_selector_count;
        uint64_t state = options.seed;
        size_t key_index;
        const bool forward = (kind == KATAN32_SWEEP_LINEAR && !options.fixed_input) || kind == KATAN32_SWEEP_DL;
        if (selector_end > selector_count) selector_end = selector_count;
        active_selector_count = selector_end - selector_start;
        memset(zero_survivors, 0xff, active_selector_count * zero_words_per_selector * sizeof(*zero_survivors));
        memset(min_walsh_v2, DISCOVERY_V2_UNSEEN, active_selector_count * spectrum_length * sizeof(*min_walsh_v2));
        memset(key_count_at_min_v2, 0, active_selector_count * spectrum_length * sizeof(*key_count_at_min_v2));
        if (options.discovery_stable) {
            uint8_t key[KATAN32_EXACT_KEY_BYTES];
            katan32_exact_key_t schedule;
            fwht_status_t status;

                        memset(stable_mean_abs, 0, active_selector_count * spectrum_length * sizeof(*stable_mean_abs));
                        memset(stable_m2_abs,
                                     0,
                                     active_selector_count * spectrum_length * sizeof(*stable_m2_abs));
            for (key_index = 0u; key_index < key_count; ++key_index) {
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
                    float* selector_mean_abs = stable_mean_abs + local_index * spectrum_length;
                    float* selector_m2_abs = stable_m2_abs + local_index * spectrum_length;
                    size_t mask_index;

                    status = kind == KATAN32_SWEEP_LINEAR
                        ? (options.fixed_input
                            ? katan32_exact_linear_output_spectrum_from_input_mask(&schedule, selector, codebook, context,
                                                                                    selector_spectrum, spectrum_length)
                            : katan32_exact_linear_input_spectrum_from_output_mask(&schedule, selector, codebook, context,
                                                                                    selector_spectrum, spectrum_length))
                        : katan32_exact_dl_output_spectrum_from_input_difference(&schedule, selector, codebook, context,
                                                                                   selector_spectrum, spectrum_length);
                    if (status != FWHT_SUCCESS) { fclose(output); return 1; }
                    katan32_sweep_update_auxiliary(zero_survivors + local_index * zero_words_per_selector,
                                                    min_walsh_v2 + local_index * spectrum_length,
                                                    key_count_at_min_v2 + local_index * spectrum_length,
                                                    selector_spectrum,
                                                    spectrum_length);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
                    for (mask_index = 0u; mask_index < spectrum_length; ++mask_index) {
                        const float scaled_abs = (float)(fabs(selector_spectrum[mask_index]) *
                                                         KATAN32_SWEEP_STABLE_SCALE);

                        const float previous_mean = selector_mean_abs[mask_index];
                        const float delta = scaled_abs - previous_mean;
                        const float next_mean = previous_mean + delta / (float)(key_index + 1u);

                        selector_mean_abs[mask_index] = next_mean;
                        selector_m2_abs[mask_index] += delta * (scaled_abs - next_mean);
                    }
                }
            }
            for (selector_index = selector_start; selector_index < selector_end; ++selector_index) {
                const size_t local_index = selector_index - selector_start;
                const uint32_t selector = selectors[selector_index];
                katan32_sweep_entry_t* entries = (katan32_sweep_entry_t*)malloc(
                    options.top_k * sizeof(*entries));

                if (entries == NULL ||
                    !katan32_sweep_find_stable_top(stable_mean_abs + local_index * spectrum_length,
                                                    stable_m2_abs + local_index * spectrum_length,
                                                    spectrum_length,
                                                    key_count,
                                                    options.top_k,
                                                    kind == KATAN32_SWEEP_DL,
                                                    entries)) {
                    free(entries);
                    fclose(output);
                    return 1;
                }
                katan32_sweep_write_entries(output,
                                            &options,
                                            kind,
                                            selector,
                                            entries,
                                            options.top_k,
                                            false,
                                            true);
                         katan32_sweep_collect_auxiliary(zc_output, &options, kind, selector, key_count,
                                                    zero_survivors + local_index * zero_words_per_selector,
                                                    min_walsh_v2 + local_index * spectrum_length,
                                                    key_count_at_min_v2 + local_index * spectrum_length,
                                                    spectrum_length, v2_entries, &v2_entry_count);
                free(entries);
                fprintf(stderr, "[%zu/%zu] 0x%08" PRIx32 "\n", selector_index + 1u, selector_count, selector);
            }
            continue;
        }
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
                katan32_sweep_update_auxiliary(zero_survivors + local_index * zero_words_per_selector,
                                                min_walsh_v2 + local_index * spectrum_length,
                                                key_count_at_min_v2 + local_index * spectrum_length,
                                                selector_spectrum,
                                                spectrum_length);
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
            katan32_sweep_write_top(output,
                                    &options,
                                    kind,
                                    selector_spectrum,
                                    spectrum_length,
                                    selector,
                                    options.top_k,
                                    rms,
                                    kind == KATAN32_SWEEP_DL);
            katan32_sweep_collect_auxiliary(zc_output, &options, kind, selector, key_count,
                                             zero_survivors + local_index * zero_words_per_selector,
                                             min_walsh_v2 + local_index * spectrum_length,
                                             key_count_at_min_v2 + local_index * spectrum_length,
                                             spectrum_length, v2_entries, &v2_entry_count);
            fprintf(stderr, "[%zu/%zu] 0x%08" PRIx32 "\n", selector_index + 1u, selector_count, selector);
        }
    }
    for (size_t index = 0u; index < v2_entry_count; ++index) {
        katan32_sweep_write_v2_entry(v2_output, &options, kind, v2_entries + index, index + 1u);
    }
    if (fclose(output) != 0 || fclose(zc_output) != 0 || fclose(v2_output) != 0 ||
        rename(temporary_zc_csv_output, options.zc_csv_output) != 0 ||
        rename(temporary_v2_csv_output, options.v2_csv_output) != 0) {
        remove(temporary_zc_csv_output);
        remove(temporary_v2_csv_output);
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
        fwht_destroy_context(context);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectrum);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    free(temporary_v2_csv_output);
    free(temporary_zc_csv_output);
    fwht_destroy_context(context);
    free(v2_entries);
    free(key_count_at_min_v2);
    free(min_walsh_v2);
    free(zero_survivors);
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(sum_squared);
    free(spectrum);
    free(default_v2_csv_output);
    free(default_zc_csv_output);
    return 0;
}
