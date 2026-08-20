#ifndef LIBFWHT_CIPHERS_SIMON_SIMON32_EXACT_H
#define LIBFWHT_CIPHERS_SIMON_SIMON32_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIMON32_EXACT_BLOCK_BITS 32u
#define SIMON32_EXACT_KEY_BITS 64u
#define SIMON32_EXACT_WORD_BITS 16u
#define SIMON32_EXACT_BLOCK_BYTES 4u
#define SIMON32_EXACT_KEY_BYTES 8u
#define SIMON32_EXACT_MAX_ROUNDS 32u

typedef struct {
    uint16_t round_keys[SIMON32_EXACT_MAX_ROUNDS];
    unsigned int rounds;
} simon32_exact_key_t;

int simon32_exact_rounds_supported(unsigned int rounds);
int simon32_exact_init_key(simon32_exact_key_t* schedule,
                           const uint8_t master_key[SIMON32_EXACT_KEY_BYTES],
                           unsigned int rounds);
int simon32_exact_init_key_le64(simon32_exact_key_t* schedule,
                                uint64_t master_key,
                                unsigned int rounds);
int simon32_exact_init_key_window(simon32_exact_key_t* schedule,
                                  const uint8_t master_key[SIMON32_EXACT_KEY_BYTES],
                                  unsigned int start_round,
                                  unsigned int rounds);
int simon32_exact_init_key_window_le64(simon32_exact_key_t* schedule,
                                       uint64_t master_key,
                                       unsigned int start_round,
                                       unsigned int rounds);

uint32_t simon32_exact_encrypt_block(const simon32_exact_key_t* schedule, uint32_t plaintext);
uint32_t simon32_exact_decrypt_block(const simon32_exact_key_t* schedule, uint32_t ciphertext);

fwht_status_t simon32_exact_cube_output_xor(const simon32_exact_key_t* schedule,
                                            uint32_t cube_base,
                                            uint32_t cube_mask,
                                            uint32_t* out_output_xor);
fwht_status_t simon32_exact_cube_output_histogram(const simon32_exact_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   double* out_histogram,
                                                   size_t histogram_length);
fwht_status_t simon32_exact_gpu_cube_output_xor(const simon32_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device);
fwht_status_t simon32_exact_gpu_cube_divisibility(
    const simon32_exact_key_t* schedules,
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

unsigned int simon32_exact_hamming_weight(uint32_t value);
int simon32_exact_has_hamming_weight_one_or_two(uint32_t value);
size_t simon32_exact_hamming_weight_one_two_count(void);
size_t simon32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity);

size_t simon32_exact_domain_size(void);
size_t simon32_exact_required_codebook_bytes(void);
size_t simon32_exact_required_spectrum_bytes(void);

fwht_status_t simon32_exact_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                   uint32_t* codebook,
                                                   size_t codebook_length);
fwht_status_t simon32_exact_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                   uint32_t* codebook,
                                                   size_t codebook_length);
fwht_status_t simon32_exact_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device);
fwht_status_t simon32_exact_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device);

fwht_status_t simon32_exact_fill_linear_input_truth_table(const simon32_exact_key_t* schedule,
                                                          uint32_t output_mask,
                                                          const uint32_t* forward_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length);
fwht_status_t simon32_exact_fill_linear_output_truth_table(const simon32_exact_key_t* schedule,
                                                           uint32_t input_mask,
                                                           const uint32_t* inverse_codebook,
                                                           double* truth_table,
                                                           size_t truth_table_length);
fwht_status_t simon32_exact_linear_input_spectrum_from_output_mask(const simon32_exact_key_t* schedule,
                                                                   uint32_t output_mask,
                                                                   const uint32_t* forward_codebook,
                                                                   fwht_context_t* ctx,
                                                                   double* spectrum,
                                                                   size_t spectrum_length);
fwht_status_t simon32_exact_linear_output_spectrum_from_input_mask(const simon32_exact_key_t* schedule,
                                                                   uint32_t input_mask,
                                                                   const uint32_t* inverse_codebook,
                                                                   fwht_context_t* ctx,
                                                                   double* spectrum,
                                                                   size_t spectrum_length);

fwht_status_t simon32_exact_fill_dl_output_histogram_from_input_difference(const simon32_exact_key_t* schedule,
                                                                           uint32_t input_difference,
                                                                           const uint32_t* forward_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length);
fwht_status_t simon32_exact_fill_dl_input_histogram_from_output_difference(const simon32_exact_key_t* schedule,
                                                                           uint32_t output_difference,
                                                                           const uint32_t* inverse_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length);
fwht_status_t simon32_exact_fill_boomerang_linear_error_histogram(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_difference,
    const uint32_t* forward_codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t simon32_exact_dl_output_spectrum_from_input_difference(const simon32_exact_key_t* schedule,
                                                                     uint32_t input_difference,
                                                                     const uint32_t* forward_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length);
fwht_status_t simon32_exact_dl_input_spectrum_from_output_difference(const simon32_exact_key_t* schedule,
                                                                     uint32_t output_difference,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length);
fwht_status_t simon32_exact_gpu_dl_output_spectrum_from_input_difference(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);

void simon32_exact_accumulate_squared_values(double* sum_squared,
                                             const double* values,
                                             size_t length);
void simon32_exact_finish_rms(double* out_rms,
                              const double* sum_squared,
                              size_t length,
                              size_t key_count);

typedef enum {
    SIMON32_EXACT_CORRELATION_SIGN_POSITIVE = 0,
    SIMON32_EXACT_CORRELATION_SIGN_NEGATIVE = 1,
    SIMON32_EXACT_CORRELATION_SIGN_MIXED = 2
} simon32_exact_correlation_sign_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
    uint8_t sign;
} simon32_exact_top_entry_t;

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint8_t min_walsh_v2;
    uint8_t key_count_at_min_v2;
    uint16_t reserved;
} simon32_exact_v2_entry_t;

typedef enum {
    SIMON32_EXACT_DISCOVERY_RMS = 0,
    SIMON32_EXACT_DISCOVERY_STABLE = 1,
    SIMON32_EXACT_DISCOVERY_LOWER_TAIL = 2
} simon32_exact_discovery_mode_t;

typedef enum {
    SIMON32_EXACT_GPU_DL_HISTOGRAM_AUTO = 0,
    SIMON32_EXACT_GPU_DL_HISTOGRAM_PAIR = 1,
    SIMON32_EXACT_GPU_DL_HISTOGRAM_DIRECT = 2
} simon32_exact_gpu_dl_histogram_mode_t;

fwht_status_t simon32_exact_gpu_dl_window_topk(
    const simon32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    int gpu_device);

typedef struct simon32_exact_gpu_context simon32_exact_gpu_context_t;

simon32_exact_gpu_context_t* simon32_exact_gpu_context_create(size_t spectrum_length,
                                                              size_t max_chunk_size,
                                                              size_t max_top_k,
                                                              int gpu_device);
void simon32_exact_gpu_context_destroy(simon32_exact_gpu_context_t* ctx);

fwht_status_t simon32_exact_gpu_linear_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                         unsigned int rounds,
                                                         const uint64_t* master_keys,
                                                         size_t key_count,
                                                         int fixed_input_side,
                                                         const uint32_t* fixed_masks,
                                                         size_t mask_count,
                                                         int use_codebook,
                                                         size_t top_k,
                                                         simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_dl_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                     unsigned int rounds,
                                                     const uint64_t* master_keys,
                                                     size_t key_count,
                                                     const uint32_t* input_differences,
                                                     size_t difference_count,
                                                     int use_codebook,
                                                     size_t top_k,
                                                     simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_boomerang_linear_sweep_chunk_topk(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    const uint32_t* output_differences,
    size_t pair_count,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_linear_sweep_chunk_aux(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    simon32_exact_v2_entry_t* out_v2_entries);

fwht_status_t simon32_exact_gpu_dl_sweep_chunk_aux(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    simon32_exact_v2_entry_t* out_v2_entries);

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint32_t reserved;
} simon32_exact_zero_entry_t;

/* DDT metadata is reduced on the device; only bounded candidates and counts are copied back.
 * For DDT-only calls, pass top_k == 0 and out_top_entries == NULL to skip spectrum expansion and FWHT. */
fwht_status_t simon32_exact_gpu_dl_sweep_chunk_aux_ddt(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t tail_key_count,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    simon32_exact_v2_entry_t* out_v2_entries,
    int track_ddt_v2,
    int track_ddt_zero,
    size_t ddt_top_k,
    simon32_exact_v2_entry_t* out_ddt_v2_entries,
    simon32_exact_zero_entry_t* out_ddt_zero_entries,
    uint64_t* out_ddt_zero_counts,
    simon32_exact_gpu_dl_histogram_mode_t histogram_mode);

size_t simon32_exact_gpu_auxiliary_temporary_bytes(size_t selector_count, size_t v2_top_k);

fwht_status_t simon32_exact_gpu_linear_discovery_chunk_stable(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_dl_discovery_chunk_stable(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_linear_discovery_chunk_lower_tail(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_dl_discovery_chunk_lower_tail(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);

fwht_status_t simon32_exact_gpu_linear_sweep_chunk_aux_lower_tail(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    simon32_exact_v2_entry_t* out_v2_entries);

fwht_status_t simon32_exact_gpu_dl_sweep_chunk_aux_lower_tail(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t tail_key_count,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    simon32_exact_v2_entry_t* out_v2_entries);

fwht_status_t simon32_exact_gpu_dl_pinned_coefficients(simon32_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint64_t* master_keys,
                                                        size_t key_count,
                                                        uint32_t input_difference,
                                                        uint32_t output_mask,
                                                        double* out_values,
                                                        double* out_rms,
                                                        int gpu_device);
fwht_status_t simon32_exact_gpu_linear_pinned_correlations(simon32_exact_gpu_context_t* ctx,
                                                            unsigned int rounds,
                                                            const uint64_t* master_keys,
                                                            size_t key_count,
                                                            uint32_t input_mask,
                                                            uint32_t output_mask,
                                                            double* out_values,
                                                            double* out_rms,
                                                            int gpu_device);

#ifdef __cplusplus
}
#endif

#endif
