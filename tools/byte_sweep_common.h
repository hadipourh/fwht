#ifndef LIBFWHT_TOOLS_BYTE_SWEEP_COMMON_H
#define LIBFWHT_TOOLS_BYTE_SWEEP_COMMON_H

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

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint16_t mask;
    double value;
    double score;
} byte_sweep_top_entry_t;

#define byte_sweep_parse_backend sweep_parse_backend

#define byte_sweep_parse_u64_hex sweep_parse_u64_hex

#define byte_sweep_parse_unsigned_size sweep_parse_unsigned_size

#define byte_sweep_parse_nonnegative_int sweep_parse_nonnegative_int

#define byte_sweep_parse_rounds sweep_parse_rounds

#define byte_sweep_read_os_random_u64 sweep_read_os_random_u64

#define byte_sweep_splitmix64_next sweep_splitmix64_next

#define byte_sweep_prepare_random_seed sweep_prepare_random_seed

#define byte_sweep_detect_physical_memory_bytes sweep_detect_physical_memory_bytes

#define byte_sweep_bytes_to_gib sweep_bytes_to_gib

#define byte_sweep_choose_auto_chunk_size sweep_choose_auto_chunk_size

static void byte_sweep_normalize_f64_contiguous(double* spectra,
                                                   size_t spectrum_length,
                                                   size_t batch_size) {
    const double normalization = 1.0 / 65536.0;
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

static fwht_status_t byte_sweep_transform_chunk_f64(fwht_context_t* ctx,
                                                       double* spectra,
                                                       size_t spectrum_length,
                                                       size_t batch_size) {
    fwht_status_t status;

    if (spectra == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (batch_size == 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    status = fwht_batch_f64_contiguous(ctx, spectra, spectrum_length, (int)batch_size);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    byte_sweep_normalize_f64_contiguous(spectra, spectrum_length, batch_size);
    return FWHT_SUCCESS;
}

#define byte_sweep_format_signed_power_of_two sweep_format_signed_power_of_two

#define byte_sweep_format_abs_power_of_two sweep_format_abs_power_of_two

static int byte_sweep_insert_top_entry(byte_sweep_top_entry_t* entries,
                                          size_t entry_count,
                                          uint16_t mask,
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
            byte_sweep_top_entry_t tmp = entries[index - 1u];
            entries[index - 1u] = entries[index];
            entries[index] = tmp;
        }
    }

    return 1;
}

static void byte_sweep_initialize_top_entries(byte_sweep_top_entry_t* entries,
                                                 size_t entry_count) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        entries[index].mask = 0u;
        entries[index].value = 0.0;
        entries[index].score = -1.0;
    }
}

static void byte_sweep_merge_top_entries(byte_sweep_top_entry_t* dst,
                                            size_t entry_count,
                                            const byte_sweep_top_entry_t* src) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        if (src[index].score < 0.0) {
            break;
        }
        byte_sweep_insert_top_entry(dst, entry_count, src[index].mask, src[index].value);
    }
}

static size_t byte_sweep_hamming_weight_upto_count(unsigned int max_hw) {
    size_t count = 0u;
    uint32_t v;
    for (v = 1u; v <= 0xffffu; ++v) {
        if ((unsigned int)__builtin_popcount(v) <= max_hw) {
            ++count;
        }
    }
    return count;
}

static size_t byte_sweep_enumerate_hamming_weight_upto(unsigned int max_hw,
                                                         uint16_t* out,
                                                         size_t capacity) {
    size_t count = 0u;
    uint32_t v;
    for (v = 1u; v <= 0xffffu && count < capacity; ++v) {
        if ((unsigned int)__builtin_popcount(v) <= max_hw) {
            out[count++] = (uint16_t)v;
        }
    }
    return count;
}

static void byte_sweep_collect_top_entries(const double* values,
                                              size_t value_count,
                                              size_t top_k,
                                              byte_sweep_top_entry_t* entries) {
    byte_sweep_top_entry_t* local_entries = NULL;
    size_t index;

    byte_sweep_initialize_top_entries(entries, top_k);

#ifdef _OPENMP
    if (top_k > 0u && value_count >= (size_t)(1u << 20)) {
        const int thread_count = omp_get_max_threads();

        local_entries = (byte_sweep_top_entry_t*)malloc((size_t)thread_count * top_k * sizeof(*local_entries));
        if (local_entries != NULL) {
            for (index = 0u; index < (size_t)thread_count; ++index) {
                byte_sweep_initialize_top_entries(local_entries + index * top_k, top_k);
            }

            #pragma omp parallel
            {
                byte_sweep_top_entry_t* thread_entries = local_entries + (size_t)omp_get_thread_num() * top_k;
                size_t value_index;

                #pragma omp for schedule(static)
                for (value_index = 0u; value_index < value_count; ++value_index) {
                    byte_sweep_insert_top_entry(thread_entries,
                                                   top_k,
                                                   (uint16_t)value_index,
                                                   values[value_index]);
                }
            }

            for (index = 0u; index < (size_t)thread_count; ++index) {
                byte_sweep_merge_top_entries(entries, top_k, local_entries + index * top_k);
            }
        }
    }
#endif

    if (local_entries == NULL) {
        for (index = 0u; index < value_count; ++index) {
            byte_sweep_insert_top_entry(entries, top_k, (uint16_t)index, values[index]);
        }
    }

    free(local_entries);
}

#endif
