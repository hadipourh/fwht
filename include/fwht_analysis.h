/* Optional analysis layer built on the transform API. No CUDA headers needed. */
#ifndef FWHT_ANALYSIS_H
#define FWHT_ANALYSIS_H
#include "fwht.h"
#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * VECTORIAL BOOLEAN / S-BOX ANALYSIS
 * ============================================================================ */

typedef struct {
    size_t   m;                       /* Input width (size = 2^m) */
    size_t   n;                       /* Output width (explicit or inferred) */
    size_t   size;                    /* Convenience alias for 2^m */
    int32_t  max_walsh;               /* Max |Walsh| among Boolean components */
    double   min_nonlinearity;        /* Smallest nonlinearity across components */
    double   fwht_ms;                 /* Time spent computing component spectra (ms) */
} fwht_sbox_component_metrics_t;

typedef struct {
    fwht_backend_t backend;           /* Preferred backend (AUTO if unspecified) */
    bool           profile_timings;   /* Collect FWHT timing metrics */
    int32_t*       spectra;           /* Optional buffer (n * size entries, contiguous) */
} fwht_sbox_component_request_t;

typedef struct {
    size_t   m;                       /* Input width (size = 2^m) */
    size_t   n;                       /* Output width (explicit or inferred) */
    size_t   size;                    /* Convenience alias for 2^m */
    int32_t  lat_max;                 /* Max |LAT| entry */
    double   lat_max_bias;            /* lat_max / size */
    double   column_ms;               /* Time spent synthesizing LAT columns (ms) */
    double   fwht_ms;                 /* Time spent transforming LAT columns (ms) */
} fwht_sbox_lat_metrics_t;

typedef struct {
    fwht_backend_t backend;           /* Preferred backend (AUTO if unspecified) */
    bool           profile_timings;   /* Collect column/FWHT timing metrics */
    int32_t*       lat;               /* Optional row-major LAT buffer: size × 2^n */
} fwht_sbox_lat_request_t;

fwht_status_t fwht_sbox_analyze_components(const uint32_t* table,
                                            size_t size,
                                            const fwht_sbox_component_request_t* request,
                                            fwht_sbox_component_metrics_t* metrics);

fwht_status_t fwht_sbox_analyze_lat(const uint32_t* table,
                                     size_t size,
                                     const fwht_sbox_lat_request_t* request,
                                     fwht_sbox_lat_metrics_t* metrics);

/* Explicit codomain width for constant, non-surjective or rectangular tables.
 * output_bits: 1..32; 0 retains legacy inference (and values must be < size).
 * Every table value must fit the chosen width. Components output contains
 * output_bits * size entries; LAT output contains size * 2^output_bits entries.
 * Request and metrics structures retain their existing ABI. */
fwht_status_t fwht_sbox_analyze_components_with_output_bits(const uint32_t* table,
    size_t size, size_t output_bits, const fwht_sbox_component_request_t* request,
    fwht_sbox_component_metrics_t* metrics);
fwht_status_t fwht_sbox_analyze_lat_with_output_bits(const uint32_t* table,
    size_t size, size_t output_bits, const fwht_sbox_lat_request_t* request,
    fwht_sbox_lat_metrics_t* metrics);

/*
 * GPU helper for batched linear-mask verification work.
 *
 * Computes one signed correlation sum per mask against oracle_bits over the
 * supplied sample points, where each mask sum is:
 *   sum_i (+1 if oracle_bits[i] == <points[i], mask> else -1)
 *
 * Returns FWHT_ERROR_BACKEND_UNAVAILABLE when CUDA support is not present.
 */
fwht_status_t fwht_gpu_mask_correlation_u8(const uint8_t* points,
                                           size_t point_stride,
                                           const uint8_t* oracle_bits,
                                           const uint8_t* masks,
                                           size_t mask_stride,
                                           size_t mask_count,
                                           size_t sample_count,
                                           size_t mask_bytes,
                                           uint8_t tail_mask,
                                           int64_t* out_sums);

#ifdef __cplusplus
}
#endif
#endif /* FWHT_ANALYSIS_H */
