#ifndef LIBFWHT_TOOLS_BEANIE_SWEEP_COMMON_H
#define LIBFWHT_TOOLS_BEANIE_SWEEP_COMMON_H

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/fwht.h"
#include "discovery_zc_v2.h"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__APPLE__) || defined(__linux__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
} beanie_sweep_top_entry_t;

typedef enum {
    BEANIE_SWEEP_DISCOVERY_RMS = 0,
    BEANIE_SWEEP_DISCOVERY_STABLE = 1
} beanie_sweep_discovery_mode_t;

#define BEANIE_SWEEP_STABLE_SCALE 65536.0

static int beanie_sweep_parse_discovery_mode(const char* text,
                                             beanie_sweep_discovery_mode_t* out_mode) {
    if (text == NULL || out_mode == NULL) {
        return 0;
    }
    if (strcmp(text, "rms") == 0) {
        *out_mode = BEANIE_SWEEP_DISCOVERY_RMS;
        return 1;
    }
    if (strcmp(text, "stable") == 0) {
        *out_mode = BEANIE_SWEEP_DISCOVERY_STABLE;
        return 1;
    }
    return 0;
}

static const char* beanie_sweep_discovery_mode_name(beanie_sweep_discovery_mode_t mode) {
    switch (mode) {
        case BEANIE_SWEEP_DISCOVERY_STABLE:
            return "stable";
        case BEANIE_SWEEP_DISCOVERY_RMS:
        default:
            return "rms";
    }
}

static int beanie_sweep_parse_backend(const char* text, fwht_backend_t* out_backend) {
    if (text == NULL || out_backend == NULL) {
        return 0;
    }
    if (strcmp(text, "auto") == 0) {
        *out_backend = FWHT_BACKEND_AUTO;
        return 1;
    }
    if (strcmp(text, "cpu") == 0) {
        *out_backend = FWHT_BACKEND_CPU;
        return 1;
    }
    if (strcmp(text, "openmp") == 0) {
        *out_backend = FWHT_BACKEND_OPENMP;
        return 1;
    }
    if (strcmp(text, "gpu") == 0) {
        *out_backend = FWHT_BACKEND_GPU;
        return 1;
    }
    return 0;
}

static int beanie_sweep_parse_u64_hex(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }

    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }

    *out_value = (uint64_t)parsed;
    return 1;
}

static int beanie_sweep_parse_unsigned_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }

    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }

    *out_value = (size_t)parsed;
    return 1;
}

static int beanie_sweep_parse_nonnegative_int(const char* text, int* out_value) {
    size_t parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    if (!beanie_sweep_parse_unsigned_size(text, &parsed) || parsed > (size_t)INT_MAX) {
        return 0;
    }

    *out_value = (int)parsed;
    return 1;
}

static int beanie_sweep_parse_rounds(const char* text, unsigned int* out_rounds) {
    size_t parsed;

    if (!beanie_sweep_parse_unsigned_size(text, &parsed) || parsed > UINT32_MAX) {
        return 0;
    }

    *out_rounds = (unsigned int)parsed;
    return 1;
}

static int beanie_sweep_parse_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int beanie_sweep_parse_u128_hex(const char* text, uint8_t out[16]) {
    const char* p;
    size_t len;
    size_t i;
    char padded[33];

    if (text == NULL || out == NULL) {
        return 0;
    }
    p = text;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        p += 2;
    }
    len = strlen(p);
    if (len > 32u) {
        return 0;
    }

    memset(padded, '0', 32u);
    padded[32] = '\0';
    memcpy(padded + (32u - len), p, len);

    for (i = 0u; i < 16u; ++i) {
        const int hi = beanie_sweep_parse_hex_nibble(padded[2u * i]);
        const int lo = beanie_sweep_parse_hex_nibble(padded[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            return 0;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
}

static void beanie_sweep_format_u128_hex(const uint8_t key[16], char* buf, size_t buf_size) {
    snprintf(buf, buf_size,
             "0x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x",
             key[0],  key[1],  key[2],  key[3],
             key[4],  key[5],  key[6],  key[7],
             key[8],  key[9],  key[10], key[11],
             key[12], key[13], key[14], key[15]);
}

static int beanie_sweep_read_os_random_u64(uint64_t* out_value) {
    FILE* handle;
    size_t read_count;

    if (out_value == NULL) {
        return 0;
    }

    handle = fopen("/dev/urandom", "rb");
    if (handle == NULL) {
        return 0;
    }

    read_count = fread(out_value, 1u, sizeof(*out_value), handle);
    fclose(handle);
    return read_count == sizeof(*out_value);
}

static uint64_t beanie_sweep_splitmix64_next(uint64_t* state) {
    uint64_t z;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* Generate one 32-byte BEANIE key (K || T, big-endian) from a splitmix64 state. */
static void beanie_sweep_generate_random_key(uint64_t* state, uint8_t out_key[32]) {
    int i;
    for (i = 0; i < 4; ++i) {
        const uint64_t v = beanie_sweep_splitmix64_next(state);
        out_key[i * 8 + 0] = (uint8_t)(v >> 56);
        out_key[i * 8 + 1] = (uint8_t)(v >> 48);
        out_key[i * 8 + 2] = (uint8_t)(v >> 40);
        out_key[i * 8 + 3] = (uint8_t)(v >> 32);
        out_key[i * 8 + 4] = (uint8_t)(v >> 24);
        out_key[i * 8 + 5] = (uint8_t)(v >> 16);
        out_key[i * 8 + 6] = (uint8_t)(v >>  8);
        out_key[i * 8 + 7] = (uint8_t)(v      );
    }
}

static int beanie_sweep_prepare_random_seed(bool key_count_is_set,
                                             bool seed_is_set,
                                             uint64_t* seed) {
    if (!key_count_is_set || seed_is_set) {
        return 1;
    }
    if (!beanie_sweep_read_os_random_u64(seed)) {
        fprintf(stderr, "Error: unable to read a random seed from /dev/urandom.\n");
        return 0;
    }
    return 1;
}

static char* beanie_sweep_default_derived_csv_output(const char* csv_output,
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

static char* beanie_sweep_temporary_output_path(const char* output_path) {
    const size_t output_length = strlen(output_path);
    const size_t temporary_length = output_length + 6u + 3u * sizeof(long);
    char* temporary_path = (char*)malloc(temporary_length);

    if (temporary_path == NULL) {
        return NULL;
    }
    snprintf(temporary_path, temporary_length, "%s.tmp.%ld", output_path, (long)getpid());
    return temporary_path;
}

static int64_t beanie_sweep_recover_walsh_numerator(double raw_value) {
    return raw_value == 0.0 ? 0 : (int64_t)llround(raw_value);
}

static void beanie_sweep_initialize_auxiliary(uint64_t* zero_survivors,
                                               uint8_t* min_walsh_v2,
                                               uint8_t* key_count_at_min_v2,
                                               size_t spectrum_length) {
    const size_t zero_word_count = (spectrum_length + 63u) / 64u;

    memset(zero_survivors, 0xff, zero_word_count * sizeof(*zero_survivors));
    memset(min_walsh_v2, DISCOVERY_V2_UNSEEN, spectrum_length * sizeof(*min_walsh_v2));
    memset(key_count_at_min_v2, 0, spectrum_length * sizeof(*key_count_at_min_v2));
}

static void beanie_sweep_update_auxiliary(uint64_t* zero_survivors,
                                           uint8_t* min_walsh_v2,
                                           uint8_t* key_count_at_min_v2,
                                           const double* raw_spectrum,
                                           size_t spectrum_length) {
    const size_t zero_word_count = (spectrum_length + 63u) / 64u;
    long long word_index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (zero_word_count >= (size_t)(1u << 14))
#endif
    for (word_index = 0; word_index < (long long)zero_word_count; ++word_index) {
        const size_t first_mask = (size_t)word_index * 64u;
        const size_t end_mask = first_mask + 64u < spectrum_length
            ? first_mask + 64u
            : spectrum_length;
        uint64_t survivors = zero_survivors[(size_t)word_index];
        size_t mask_index;

        for (mask_index = first_mask; mask_index < end_mask; ++mask_index) {
            const int64_t walsh_numerator =
                beanie_sweep_recover_walsh_numerator(raw_spectrum[mask_index]);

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

/* Reads an explicit selector list (masks for linear sweeps, input
 * differences for DL sweeps) from a text file: one 0x-prefixed hex or
 * decimal uint32_t value per line, blank lines and '#' comment lines
 * ignored. Returns a malloc'd array (caller frees) and *out_count, or NULL
 * on any I/O error, malformed line, or an empty result. */
static uint32_t* beanie_sweep_read_selectors_file(const char* path, size_t* out_count) {
    FILE* handle;
    uint32_t* values = NULL;
    size_t count = 0u;
    size_t capacity = 0u;
    char line[256];

    if (path == NULL || out_count == NULL) {
        return NULL;
    }
    handle = fopen(path, "r");
    if (handle == NULL) {
        return NULL;
    }

    while (fgets(line, sizeof(line), handle) != NULL) {
        char* cursor = line;
        char* end = NULL;
        unsigned long long parsed;

        while (*cursor == ' ' || *cursor == '\t') {
            ++cursor;
        }
        if (*cursor == '\0' || *cursor == '\n' || *cursor == '\r' || *cursor == '#') {
            continue;
        }

        errno = 0;
        parsed = strtoull(cursor, &end, 0);
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') {
            ++end;
        }
        if (errno != 0 || end == cursor || *end != '\0' || parsed > UINT32_MAX) {
            fclose(handle);
            free(values);
            *out_count = 0u;
            return NULL;
        }

        if (count == capacity) {
            const size_t next_capacity = (capacity == 0u) ? 64u : capacity * 2u;
            uint32_t* next_values = (uint32_t*)realloc(values, next_capacity * sizeof(*values));

            if (next_values == NULL) {
                fclose(handle);
                free(values);
                *out_count = 0u;
                return NULL;
            }
            values = next_values;
            capacity = next_capacity;
        }
        values[count++] = (uint32_t)parsed;
    }
    fclose(handle);

    if (count == 0u) {
        free(values);
        *out_count = 0u;
        return NULL;
    }
    *out_count = count;
    return values;
}

static uint64_t beanie_sweep_detect_physical_memory_bytes(void) {
#if defined(__APPLE__)
    uint64_t memory_bytes = 0u;
    size_t size = sizeof(memory_bytes);

    if (sysctlbyname("hw.memsize", &memory_bytes, &size, NULL, 0) == 0) {
        return memory_bytes;
    }
    return 0u;
#elif defined(__linux__)
    long page_size = sysconf(_SC_PAGESIZE);
    long page_count = sysconf(_SC_PHYS_PAGES);

    if (page_size <= 0 || page_count <= 0) {
        return 0u;
    }
    return (uint64_t)page_size * (uint64_t)page_count;
#else
    return 0u;
#endif
}

static double beanie_sweep_bytes_to_gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static size_t beanie_sweep_choose_auto_chunk_size(size_t selector_count,
                                                   size_t selector_bytes,
                                                   size_t reserved_bytes,
                                                   size_t auto_cap) {
    const uint64_t physical_memory_bytes = beanie_sweep_detect_physical_memory_bytes();
    size_t chunk_size = 1u;

    if (selector_count == 0u) {
        return 0u;
    }
    if (physical_memory_bytes != 0u && selector_bytes != 0u) {
        const uint64_t available_bytes = (physical_memory_bytes > (uint64_t)reserved_bytes)
            ? (physical_memory_bytes - (uint64_t)reserved_bytes)
            : 0u;
        const uint64_t safety_bytes = available_bytes - (available_bytes / 4u);

        if (safety_bytes >= (uint64_t)selector_bytes) {
            chunk_size = (size_t)(safety_bytes / (uint64_t)selector_bytes);
        }
    }

    if (chunk_size == 0u) {
        chunk_size = 1u;
    }
    if (chunk_size > selector_count) {
        chunk_size = selector_count;
    }
    if (auto_cap != 0u && chunk_size > auto_cap) {
        chunk_size = auto_cap;
    }
    return chunk_size;
}

static void beanie_sweep_normalize_f64_contiguous(double* spectra,
                                                   size_t spectrum_length,
                                                   size_t batch_size) {
    static const double normalization = 1.0 / 4294967296.0;
    const size_t total_length = spectrum_length * batch_size;
    long long index;

    if (spectra == NULL) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (total_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)total_length; ++index) {
        spectra[(size_t)index] *= normalization;
    }
}

static fwht_status_t beanie_sweep_transform_chunk_f64_raw(fwht_context_t* ctx,
                                                           double* spectra,
                                                           size_t spectrum_length,
                                                           size_t batch_size) {
    if (spectra == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (batch_size == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    return fwht_batch_f64_contiguous(ctx, spectra, spectrum_length, (int)batch_size);
}

static fwht_status_t beanie_sweep_transform_chunk_f64(fwht_context_t* ctx,
                                                       double* spectra,
                                                       size_t spectrum_length,
                                                       size_t batch_size) {
    fwht_status_t status = beanie_sweep_transform_chunk_f64_raw(ctx,
                                                                 spectra,
                                                                 spectrum_length,
                                                                 batch_size);

    if (status != FWHT_SUCCESS) {
        return status;
    }

    beanie_sweep_normalize_f64_contiguous(spectra, spectrum_length, batch_size);
    return FWHT_SUCCESS;
}

static void beanie_sweep_format_signed_power_of_two(double value,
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

    sign = (value < 0.0) ? "-" : "+";
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) {
        exponent = 0.0;
    }
    snprintf(buffer, buffer_size, "%s2^(%.4f)", sign, exponent);
}

static void beanie_sweep_format_abs_power_of_two(double value,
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

static int beanie_sweep_insert_top_entry(beanie_sweep_top_entry_t* entries,
                                          size_t entry_count,
                                          uint32_t mask,
                                          double value) {
    size_t index;
    const double score = fabs(value);

    if (entry_count == 0u) {
        return 0;
    }
    if (score <= entries[entry_count - 1u].score) {
        return 0;
    }

    entries[entry_count - 1u].mask = mask;
    entries[entry_count - 1u].value = value;
    entries[entry_count - 1u].score = score;

    for (index = entry_count - 1u; index > 0u; --index) {
        if (entries[index].score <= entries[index - 1u].score) {
            break;
        }

        {
            beanie_sweep_top_entry_t tmp = entries[index - 1u];
            entries[index - 1u] = entries[index];
            entries[index] = tmp;
        }
    }

    return 1;
}

static void beanie_sweep_initialize_top_entries(beanie_sweep_top_entry_t* entries,
                                                 size_t entry_count) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        entries[index].mask = 0u;
        entries[index].value = 0.0;
        entries[index].score = -1.0;
        entries[index].mean_abs = 0.0;
        entries[index].stddev_abs = 0.0;
    }
}

static void beanie_sweep_accumulate_stable_abs(float* mean_abs,
                                               float* m2_abs,
                                               const double* raw_values,
                                               size_t length,
                                               size_t sample_count) {
    const double normalization = 1.0 / 4294967296.0;
    long long index;

    if (mean_abs == NULL || m2_abs == NULL || raw_values == NULL || sample_count == 0u) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        const size_t value_index = (size_t)index;
        const float scaled_abs = (float)(fabs(raw_values[value_index]) * normalization *
                                         BEANIE_SWEEP_STABLE_SCALE);
        const float previous_mean = mean_abs[value_index];
        const float delta = scaled_abs - previous_mean;
        const float next_mean = previous_mean + delta / (float)sample_count;

        mean_abs[value_index] = next_mean;
        m2_abs[value_index] += delta * (scaled_abs - next_mean);
    }
}

static double beanie_sweep_stable_score(float mean_abs,
                                       float m2_abs,
                                       size_t key_count,
                                       double* out_mean_abs,
                                       double* out_stddev_abs) {
    const double variance_scaled = (m2_abs > 0.0f && key_count > 1u)
        ? (double)m2_abs / (double)(key_count - 1u)
        : 0.0;

    *out_mean_abs = (double)mean_abs / BEANIE_SWEEP_STABLE_SCALE;
    *out_stddev_abs = sqrt(variance_scaled) / BEANIE_SWEEP_STABLE_SCALE;
    return *out_mean_abs - *out_stddev_abs;
}

static void beanie_sweep_collect_stable_top_entries(const float* mean_abs,
                                                    const float* m2_abs,
                                                    size_t value_count,
                                                    size_t first_index,
                                                    size_t key_count,
                                                    size_t top_k,
                                                    beanie_sweep_top_entry_t* entries) {
    size_t value_index;
    size_t entry_index;

    for (entry_index = 0u; entry_index < top_k; ++entry_index) {
        entries[entry_index].mask = 0u;
        entries[entry_index].value = 0.0;
        entries[entry_index].score = -INFINITY;
        entries[entry_index].mean_abs = 0.0;
        entries[entry_index].stddev_abs = 0.0;
    }
    if (mean_abs == NULL || m2_abs == NULL || key_count < 2u) {
        return;
    }

    for (value_index = first_index; value_index < value_count; ++value_index) {
        beanie_sweep_top_entry_t candidate;
        size_t insertion_index;

        candidate.mask = (uint32_t)value_index;
        candidate.score = beanie_sweep_stable_score(mean_abs[value_index],
                                                    m2_abs[value_index],
                                                    key_count,
                                                    &candidate.mean_abs,
                                                    &candidate.stddev_abs);
        candidate.value = candidate.score;
        if (candidate.score < entries[top_k - 1u].score ||
            (candidate.score == entries[top_k - 1u].score &&
             candidate.mask > entries[top_k - 1u].mask)) {
            continue;
        }

        entries[top_k - 1u] = candidate;
        insertion_index = top_k - 1u;
        while (insertion_index > 0u &&
               (entries[insertion_index].score > entries[insertion_index - 1u].score ||
                (entries[insertion_index].score == entries[insertion_index - 1u].score &&
                 entries[insertion_index].mask < entries[insertion_index - 1u].mask))) {
            const beanie_sweep_top_entry_t temporary = entries[insertion_index - 1u];

            entries[insertion_index - 1u] = entries[insertion_index];
            entries[insertion_index] = temporary;
            --insertion_index;
        }
    }
}

static void beanie_sweep_merge_top_entries(beanie_sweep_top_entry_t* dst,
                                            size_t entry_count,
                                            const beanie_sweep_top_entry_t* src) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        if (src[index].score < 0.0) {
            break;
        }
        beanie_sweep_insert_top_entry(dst, entry_count, src[index].mask, src[index].value);
    }
}

static void beanie_sweep_collect_top_entries(const double* values,
                                              size_t value_count,
                                              size_t first_index,
                                              size_t top_k,
                                              beanie_sweep_top_entry_t* entries) {
    beanie_sweep_top_entry_t* local_entries = NULL;
    size_t index;

    beanie_sweep_initialize_top_entries(entries, top_k);

#ifdef _OPENMP
    if (top_k > 0u && value_count >= (size_t)(1u << 20)) {
        const int thread_count = omp_get_max_threads();

        local_entries = (beanie_sweep_top_entry_t*)malloc(
            (size_t)thread_count * top_k * sizeof(*local_entries));
        if (local_entries != NULL) {
            for (index = 0u; index < (size_t)thread_count; ++index) {
                beanie_sweep_initialize_top_entries(local_entries + index * top_k, top_k);
            }

            #pragma omp parallel
            {
                beanie_sweep_top_entry_t* thread_entries =
                    local_entries + (size_t)omp_get_thread_num() * top_k;
                size_t value_index;

                #pragma omp for schedule(static)
                for (value_index = first_index; value_index < value_count; ++value_index) {
                    beanie_sweep_insert_top_entry(thread_entries,
                                                   top_k,
                                                   (uint32_t)value_index,
                                                   values[value_index]);
                }
            }

            for (index = 0u; index < (size_t)thread_count; ++index) {
                beanie_sweep_merge_top_entries(entries, top_k, local_entries + index * top_k);
            }
        }
    }
#endif

    if (local_entries == NULL) {
        for (index = first_index; index < value_count; ++index) {
            beanie_sweep_insert_top_entry(entries, top_k, (uint32_t)index, values[index]);
        }
    }

    free(local_entries);
}

#endif
