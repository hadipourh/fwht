#ifndef LIBFWHT_CIPHERS_RC5_RC532_EXACT_H
#define LIBFWHT_CIPHERS_RC5_RC532_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RC5 uses two w-bit words per block; this module implements RC5-16/r/b. */
#define RC532_EXACT_WORD_BITS 16u
#define RC532_EXACT_BLOCK_BITS 32u
#define RC532_EXACT_BLOCK_BYTES 4u
#define RC532_EXACT_KEY_BYTES 16u
#define RC532_EXACT_MAX_KEY_BYTES 255u
#define RC532_EXACT_MAX_ROUNDS 255u
#define RC532_EXACT_SUBKEY_COUNT (2u * (RC532_EXACT_MAX_ROUNDS + 1u))

typedef struct {
    uint16_t subkeys[RC532_EXACT_SUBKEY_COUNT];
    unsigned int total_rounds;
    unsigned int offset;
    unsigned int rounds;
    unsigned int final_half_round;
} rc532_exact_key_t;

int rc532_exact_rounds_supported(unsigned int total_rounds);
int rc532_exact_round_window_supported(unsigned int total_rounds,
                                       unsigned int offset,
                                       unsigned int rounds);
int rc532_exact_round_window_half_supported(unsigned int total_rounds,
                                            unsigned int offset,
                                            unsigned int rounds,
                                            unsigned int final_half_round);
int rc532_exact_init_key_bytes(rc532_exact_key_t* schedule,
                               const uint8_t* master_key,
                               size_t master_key_length,
                               unsigned int total_rounds);
int rc532_exact_init_key(rc532_exact_key_t* schedule,
                         const uint8_t master_key[RC532_EXACT_KEY_BYTES],
                         unsigned int total_rounds);
int rc532_exact_set_round_window(rc532_exact_key_t* schedule,
                                  unsigned int offset,
                                  unsigned int rounds);
int rc532_exact_set_round_window_half(rc532_exact_key_t* schedule,
                                       unsigned int offset,
                                       unsigned int rounds,
                                       unsigned int final_half_round);

uint32_t rc532_exact_encrypt_block(const rc532_exact_key_t* schedule,
                                   uint32_t plaintext);
uint32_t rc532_exact_decrypt_block(const rc532_exact_key_t* schedule,
                                   uint32_t ciphertext);

unsigned int rc532_exact_hamming_weight(uint32_t value);
size_t rc532_exact_analysis_domain_size(void);
size_t rc532_exact_required_codebook_bytes(void);
size_t rc532_exact_required_spectrum_bytes(void);
fwht_status_t rc532_exact_build_codebook(
    const rc532_exact_key_t* schedule,
    uint32_t* codebook,
    size_t codebook_length);
fwht_status_t rc532_exact_fill_linear_input_truth_table(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    const uint32_t* codebook,
    double* truth_table,
    size_t truth_table_length);
fwht_status_t rc532_exact_fill_linear_output_histogram(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    const uint32_t* codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t rc532_exact_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t rc532_exact_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t rc532_exact_linear_pinned_correlation(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_correlation);
fwht_status_t rc532_exact_fill_dl_output_histogram(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t rc532_exact_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t rc532_exact_dl_pinned_coefficient(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_coefficient);
fwht_status_t rc532_exact_cube_output_xor(const rc532_exact_key_t* schedule,
                                           uint32_t cube_base,
                                           uint32_t cube_mask,
                                           uint32_t* out_output_xor);
fwht_status_t rc532_exact_cube_output_histogram(const rc532_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 double* out_histogram,
                                                 size_t histogram_length);

/* GPU entry points mirror the full 32-bit-block CPU analysis API. */
fwht_status_t rc532_exact_gpu_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
fwht_status_t rc532_exact_gpu_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
fwht_status_t rc532_exact_gpu_linear_pinned_correlation(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_correlation,
    int gpu_device);
fwht_status_t rc532_exact_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);

/* Device-resident pre-FWHT DDT discovery, mirroring the CPU-side
 * ddt_zero_survivors/ddt_min_v2/ddt_key_count_at_min_v2 arrays: create one
 * state per chunk of selectors, call _update once per (key, selector) pair
 * (before the chunk's per-selector top-k collection), then _finalize once at
 * the end of the chunk to copy the accumulated arrays into the caller's own
 * (host) buffers -- same layout the CPU path already fills, so the existing
 * host-side discovery_v2_insert_top/discovery_zero_collect_top reduction is
 * unchanged. The state retains device subkeys and a uint32_t unordered-pair
 * histogram (DDT/2); an FP64 histogram is materialized only when a caller
 * also requests a spectrum. track_zero/track_v2 are independently selectable;
 * pass 0 for either one not needed. */
typedef struct rc532_gpu_ddt_state rc532_gpu_ddt_state_t;

/* Persistent device-side accumulator for all-component integral v2 analysis. */
typedef struct rc532_gpu_integral_v2_state rc532_gpu_integral_v2_state_t;

/* Persistent device-side accumulator for RMS, exact-zero, and v2 linear sweeps. */
typedef struct rc532_gpu_linear_state rc532_gpu_linear_state_t;

rc532_gpu_ddt_state_t* rc532_exact_gpu_ddt_state_create(size_t selector_count,
                                                         int track_zero,
                                                         int track_v2,
                                                         int gpu_device);
void rc532_exact_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t* state);
/* need_spectrum/out_spectrum/spectrum_length are optional (pass 0/NULL/0):
 * when set, the histogram is also transformed, normalized, and copied back
 * into out_spectrum after the DDT accumulators are updated, reusing the same
 * device histogram instead of re-encrypting for a separate ranking/zc/v2/rms
 * call. Pass 0/NULL/0 for a DDT-only selector to skip the FWHT entirely. */
fwht_status_t rc532_exact_gpu_ddt_state_update(rc532_gpu_ddt_state_t* state,
                                               const rc532_exact_key_t* schedule,
                                               uint32_t input_difference,
                                               size_t local_index,
                                               int need_spectrum,
                                               double* out_spectrum,
                                               size_t spectrum_length,
                                               int gpu_device);
fwht_status_t rc532_exact_gpu_ddt_state_finalize(rc532_gpu_ddt_state_t* state,
                                                 uint64_t* out_zero_survivors,
                                                 uint8_t* out_min_v2,
                                                 uint8_t* out_key_count_at_min_v2);

rc532_gpu_integral_v2_state_t* rc532_exact_gpu_integral_v2_state_create(int gpu_device);
void rc532_exact_gpu_integral_v2_state_destroy(rc532_gpu_integral_v2_state_t* state);
fwht_status_t rc532_exact_gpu_integral_v2_state_update(
    rc532_gpu_integral_v2_state_t* state,
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    int gpu_device);
fwht_status_t rc532_exact_gpu_integral_v2_state_finalize(
    rc532_gpu_integral_v2_state_t* state,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2);

rc532_gpu_linear_state_t* rc532_exact_gpu_linear_state_create(size_t selector_count,
                                                               int fixed_input_side,
                                                               int track_rms,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device);
void rc532_exact_gpu_linear_state_destroy(rc532_gpu_linear_state_t* state);
fwht_status_t rc532_exact_gpu_linear_state_update(rc532_gpu_linear_state_t* state,
                                                   const rc532_exact_key_t* schedule,
                                                   uint32_t selector,
                                                   size_t local_index,
                                                   int gpu_device);
fwht_status_t rc532_exact_gpu_linear_state_finalize(
    rc532_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2);

fwht_status_t rc532_exact_gpu_dl_pinned_coefficient(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_coefficient,
    int gpu_device);
fwht_status_t rc532_exact_gpu_cube_output_xor(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device);
fwht_status_t rc532_exact_gpu_cube_output_walsh(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    double* out_walsh,
    size_t walsh_length,
    int gpu_device);

/* Device-resident multi-key DL top-k discovery, mirroring speck32_exact's
 * gpu_dl_window_topk: computes the exact DL output spectrum for each of
 * key_count schedules (all sharing the same offset/rounds window), keeping
 * every intermediate buffer on device and aggregating RMS or STABLE scores
 * across keys without ever transferring a full 2^32-entry spectrum to host.
 * Only the top_k highest-scoring output masks (top_k <= 64) are copied back. */
typedef enum {
    RC532_EXACT_CORRELATION_SIGN_POSITIVE = 0,
    RC532_EXACT_CORRELATION_SIGN_NEGATIVE = 1,
    RC532_EXACT_CORRELATION_SIGN_MIXED = 2
} rc532_exact_correlation_sign_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
    uint8_t sign;
} rc532_exact_top_entry_t;

typedef enum {
    RC532_EXACT_DISCOVERY_RMS = 0,
    RC532_EXACT_DISCOVERY_STABLE = 1
} rc532_exact_discovery_mode_t;

fwht_status_t rc532_exact_gpu_dl_window_topk(
    const rc532_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    rc532_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    rc532_exact_top_entry_t* out_top_entries,
    int gpu_device);

/* The linear analogue: for one fixed nonzero mask on one side of the window, the top_k masks
 * on the other side with the largest RMS or STABLE correlation over the keys, from the exact
 * full-block spectrum of every key, kept on the device. With fixed_input_side nonzero the
 * input mask is fixed and the entries are output masks; otherwise the output mask is fixed
 * and the entries are input masks. An entry's score is a correlation, not a squared one. */
fwht_status_t rc532_exact_gpu_linear_window_topk(
    const rc532_exact_key_t* schedules,
    size_t key_count,
    uint32_t fixed_mask,
    int fixed_input_side,
    rc532_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    rc532_exact_top_entry_t* out_top_entries,
    int gpu_device);

#ifdef __cplusplus
}
#endif

#endif