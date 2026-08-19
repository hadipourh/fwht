#ifndef LIBFWHT_CIPHERS_CHILOW_CHILOW32_EXACT_H
#define LIBFWHT_CIPHERS_CHILOW_CHILOW32_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CHILOW32_EXACT_BLOCK_BITS 32u
#define CHILOW32_EXACT_KEY_BITS 128u
#define CHILOW32_EXACT_TWEAK_BITS 64u
#define CHILOW32_EXACT_MAX_ROUNDS 8u

typedef struct {
    uint32_t linear_matrix[32];
    uint32_t initial_key_xor;
    uint32_t round_injections[CHILOW32_EXACT_MAX_ROUNDS];
    unsigned int rounds;
} chilow32_exact_key_t;

typedef struct {
    uint32_t inverse_linear_matrix[32];
    uint32_t* chi_inverse_15;
    uint32_t* chi_inverse_17;
} chilow32_exact_context_t;

typedef void (*chilow32_exact_progress_callback_t)(size_t configuration_index,
                                                    size_t configuration_count,
                                                    void* user_data);

int chilow32_exact_rounds_supported(unsigned int rounds);
int chilow32_exact_context_init(chilow32_exact_context_t* context);
void chilow32_exact_context_release(chilow32_exact_context_t* context);
int chilow32_exact_init_key(chilow32_exact_key_t* schedule,
                             uint64_t key_high,
                             uint64_t key_low,
                             uint64_t tweak,
                             unsigned int rounds);
int chilow32_exact_init_key_window(chilow32_exact_key_t* schedule,
                                    uint64_t key_high,
                                    uint64_t key_low,
                                    uint64_t tweak,
                                    unsigned int start_round,
                                    unsigned int rounds);
uint32_t chilow32_exact_decrypt_block(const chilow32_exact_key_t* schedule,
                                      uint32_t ciphertext);
uint32_t chilow32_exact_encrypt_block(const chilow32_exact_context_t* context,
                                      const chilow32_exact_key_t* schedule,
                                      uint32_t plaintext);

unsigned int chilow32_exact_hamming_weight(uint32_t value);
int chilow32_exact_has_hamming_weight_one_or_two(uint32_t value);
size_t chilow32_exact_hamming_weight_one_two_count(void);
size_t chilow32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values,
                                                        size_t capacity);

size_t chilow32_exact_domain_size(void);
size_t chilow32_exact_required_codebook_bytes(void);
size_t chilow32_exact_required_spectrum_bytes(void);

fwht_status_t chilow32_exact_cube_output_xor(const chilow32_exact_key_t* schedule,
                                              uint32_t cube_base,
                                              uint32_t cube_mask,
                                              uint32_t* out_output_xor);
fwht_status_t chilow32_exact_cube_output_histogram(const chilow32_exact_key_t* schedule,
                                                    uint32_t cube_base,
                                                    uint32_t cube_mask,
                                                    double* out_histogram,
                                                    size_t histogram_length);
fwht_status_t chilow32_exact_gpu_cube_output_xor(const chilow32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device);
fwht_status_t chilow32_exact_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device);
fwht_status_t chilow32_exact_gpu_cube_divisibility_with_progress(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device,
    chilow32_exact_progress_callback_t progress_callback,
    void* progress_user_data);
fwht_status_t chilow32_exact_build_forward_codebook(const chilow32_exact_key_t* schedule,
                                                     uint32_t* codebook,
                                                     size_t codebook_length);
fwht_status_t chilow32_exact_build_inverse_codebook(const chilow32_exact_context_t* context,
                                                     const chilow32_exact_key_t* schedule,
                                                     uint32_t* codebook,
                                                     size_t codebook_length);
fwht_status_t chilow32_exact_fill_linear_input_truth_table(const chilow32_exact_key_t* schedule,
                                                            uint32_t output_mask,
                                                            const uint32_t* forward_codebook,
                                                            double* truth_table,
                                                            size_t truth_table_length);
fwht_status_t chilow32_exact_fill_linear_output_truth_table(const chilow32_exact_context_t* context,
                                                             const chilow32_exact_key_t* schedule,
                                                             uint32_t input_mask,
                                                             const uint32_t* inverse_codebook,
                                                             double* truth_table,
                                                             size_t truth_table_length);
fwht_status_t chilow32_exact_linear_input_spectrum_from_output_mask(
    const chilow32_exact_key_t* schedule,
    uint32_t output_mask,
    const uint32_t* forward_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t chilow32_exact_linear_output_spectrum_from_input_mask(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    const uint32_t* inverse_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t chilow32_exact_gpu_linear_input_spectrum_from_output_mask(
    const chilow32_exact_key_t* schedule,
    uint32_t output_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
fwht_status_t chilow32_exact_gpu_linear_output_spectrum_from_input_mask(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
fwht_status_t chilow32_exact_gpu_linear_pinned_correlation(
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_correlation,
    int gpu_device);
fwht_status_t chilow32_exact_fill_dl_output_histogram_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t chilow32_exact_fill_dl_input_histogram_from_output_difference(
    const chilow32_exact_context_t* context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t chilow32_exact_dl_output_spectrum_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t chilow32_exact_dl_input_spectrum_from_output_difference(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t chilow32_exact_gpu_dl_output_spectrum_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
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
 * unchanged. track_zero/track_v2 are independently selectable; pass 0 for
 * either one not needed. Codebooks are not supported on this path (always
 * live-encrypts on device); reject --codebook together with the ddt CSV
 * outputs at the CLI layer instead. */
typedef struct chilow32_gpu_ddt_state chilow32_gpu_ddt_state_t;

/* Persistent device-side accumulator for linear RMS, zero-correlation, and
 * Walsh-v2 discovery. One state serves a selector chunk across all sampled
 * configurations and copies its host summaries only at finalization. */
typedef struct chilow32_gpu_linear_state chilow32_gpu_linear_state_t;

chilow32_gpu_ddt_state_t* chilow32_exact_gpu_ddt_state_create(size_t selector_count,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device);
void chilow32_exact_gpu_ddt_state_destroy(chilow32_gpu_ddt_state_t* state);
/* need_spectrum/out_spectrum/spectrum_length are optional (pass 0/NULL/0):
 * when set, the histogram is also transformed, normalized, and copied back
 * into out_spectrum after the DDT accumulators are updated, reusing the same
 * device histogram instead of re-encrypting for a separate ranking/zc/v2/rms/
 * stable call. Pass 0/NULL/0 for a DDT-only selector to skip the FWHT
 * entirely. */
fwht_status_t chilow32_exact_gpu_ddt_state_update(chilow32_gpu_ddt_state_t* state,
                                                   const chilow32_exact_key_t* schedule,
                                                   uint32_t input_difference,
                                                   size_t local_index,
                                                   int need_spectrum,
                                                   double* out_spectrum,
                                                   size_t spectrum_length,
                                                   int gpu_device);
fwht_status_t chilow32_exact_gpu_ddt_state_finalize(chilow32_gpu_ddt_state_t* state,
                                                    uint64_t* out_zero_survivors,
                                                    uint8_t* out_min_v2,
                                                    uint8_t* out_key_count_at_min_v2);

chilow32_gpu_linear_state_t* chilow32_exact_gpu_linear_state_create(
    size_t selector_count,
    int fixed_input_side,
    int use_codebook,
    int track_rms,
    int track_zero,
    int track_v2,
    const chilow32_exact_context_t* inverse_context,
    int gpu_device);
void chilow32_exact_gpu_linear_state_destroy(chilow32_gpu_linear_state_t* state);
fwht_status_t chilow32_exact_gpu_linear_state_update(chilow32_gpu_linear_state_t* state,
                                                      const chilow32_exact_key_t* schedule,
                                                      uint32_t selector,
                                                      size_t local_index,
                                                      int gpu_device);
fwht_status_t chilow32_exact_gpu_linear_state_finalize(
    chilow32_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2);
fwht_status_t chilow32_exact_gpu_dl_input_spectrum_from_output_difference(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
fwht_status_t chilow32_exact_gpu_dl_pinned_coefficient(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_coefficient,
    int gpu_device);
void chilow32_exact_accumulate_squared_values(double* sum_squared,
                                              const double* values,
                                              size_t length);
void chilow32_exact_finish_rms(double* out_rms,
                               const double* sum_squared,
                               size_t length,
                               size_t key_count);

typedef enum {
    CHILOW32_EXACT_CORRELATION_SIGN_POSITIVE = 0,
    CHILOW32_EXACT_CORRELATION_SIGN_NEGATIVE = 1,
    CHILOW32_EXACT_CORRELATION_SIGN_MIXED = 2
} chilow32_exact_correlation_sign_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
    uint8_t sign;
} chilow32_exact_top_entry_t;

typedef enum {
    CHILOW32_EXACT_DISCOVERY_RMS = 0,
    CHILOW32_EXACT_DISCOVERY_STABLE = 1
} chilow32_exact_discovery_mode_t;

fwht_status_t chilow32_exact_gpu_dl_window_topk(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    chilow32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    chilow32_exact_top_entry_t* out_top_entries,
    int gpu_device);

#ifdef __cplusplus
}
#endif

#endif