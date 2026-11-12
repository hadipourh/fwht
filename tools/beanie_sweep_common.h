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
#include "sweep_common.h"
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

typedef sweep_top_entry_t beanie_sweep_top_entry_t;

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

#define beanie_sweep_parse_backend sweep_parse_backend

#define beanie_sweep_parse_u64_hex sweep_parse_u64_hex

#define beanie_sweep_parse_unsigned_size sweep_parse_unsigned_size

#define beanie_sweep_parse_nonnegative_int sweep_parse_nonnegative_int

#define beanie_sweep_parse_rounds sweep_parse_rounds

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

#define beanie_sweep_read_os_random_u64 sweep_read_os_random_u64

#define beanie_sweep_splitmix64_next sweep_splitmix64_next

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

#define beanie_sweep_prepare_random_seed sweep_prepare_random_seed

#define beanie_sweep_default_derived_csv_output sweep_default_derived_csv_output

#define beanie_sweep_temporary_output_path sweep_temporary_output_path

#define beanie_sweep_recover_walsh_numerator sweep_recover_walsh_numerator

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
#define beanie_sweep_read_selectors_file sweep_read_selectors_file

#define beanie_sweep_detect_physical_memory_bytes sweep_detect_physical_memory_bytes

#define beanie_sweep_bytes_to_gib sweep_bytes_to_gib

#define beanie_sweep_choose_auto_chunk_size sweep_choose_auto_chunk_size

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

#define beanie_sweep_format_signed_power_of_two sweep_format_signed_power_of_two

#define beanie_sweep_format_abs_power_of_two sweep_format_abs_power_of_two

#define beanie_sweep_insert_top_entry sweep_insert_top_entry

#define beanie_sweep_initialize_top_entries sweep_initialize_top_entries

#define beanie_sweep_accumulate_stable_abs sweep_accumulate_stable_abs

#define beanie_sweep_stable_score sweep_stable_score

#define beanie_sweep_collect_stable_top_entries sweep_collect_stable_top_entries

#define beanie_sweep_merge_top_entries sweep_merge_top_entries

#define beanie_sweep_collect_top_entries sweep_collect_top_entries

#endif
