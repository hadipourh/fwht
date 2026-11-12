/* Optional analysis backend stubs; keep application helpers out of the core. */
#include "fwht_analysis.h"

#ifndef USE_CUDA
fwht_status_t fwht_gpu_mask_correlation_u8(const uint8_t* points,
                                           size_t point_stride,
                                           const uint8_t* oracle_bits,
                                           const uint8_t* masks,
                                           size_t mask_stride,
                                           size_t mask_count,
                                           size_t sample_count,
                                           size_t mask_bytes,
                                           uint8_t tail_mask,
                                           int64_t* out_sums) {
    (void)points;
    (void)point_stride;
    (void)oracle_bits;
    (void)masks;
    (void)mask_stride;
    (void)mask_count;
    (void)sample_count;
    (void)mask_bytes;
    (void)tail_mask;
    (void)out_sums;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}
#endif
