#ifndef LIBFWHT_CIPHERS_KATAN_KATAN32_EXACT_H
#define LIBFWHT_CIPHERS_KATAN_KATAN32_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

#define KATAN32_EXACT_BLOCK_BITS 32u
#define KATAN32_EXACT_KEY_BITS 80u
#define KATAN32_EXACT_BLOCK_BYTES 4u
#define KATAN32_EXACT_KEY_BYTES 10u
#define KATAN32_EXACT_MAX_ROUNDS 254u
#define KATAN32_EXACT_ROUND_KEY_BITS (2u * KATAN32_EXACT_MAX_ROUNDS)

typedef struct {
    uint8_t round_key_bits[KATAN32_EXACT_ROUND_KEY_BITS];
    unsigned int start_round;
    unsigned int rounds;
} katan32_exact_key_t;

int katan32_exact_round_window_supported(unsigned int start_round, unsigned int rounds);
int katan32_exact_init_key(katan32_exact_key_t* schedule,
                           const uint8_t master_key[KATAN32_EXACT_KEY_BYTES],
                           unsigned int start_round,
                           unsigned int rounds);

uint32_t katan32_exact_encrypt_block(const katan32_exact_key_t* schedule, uint32_t plaintext);
uint32_t katan32_exact_decrypt_block(const katan32_exact_key_t* schedule, uint32_t ciphertext);

fwht_status_t katan32_exact_cube_output_xor(const katan32_exact_key_t* schedule,
                                            uint32_t cube_base,
                                            uint32_t cube_mask,
                                            uint32_t* out_output_xor);
fwht_status_t katan32_exact_cube_output_histogram(const katan32_exact_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   double* out_histogram,
                                                   size_t histogram_length);
fwht_status_t katan32_exact_gpu_cube_output_xor(const katan32_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 uint32_t* out_output_xor,
                                                 int gpu_device);
fwht_status_t katan32_exact_gpu_cube_divisibility(
    const katan32_exact_key_t* schedules,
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

unsigned int katan32_exact_hamming_weight(uint32_t value);
int katan32_exact_has_hamming_weight_one_or_two(uint32_t value);
size_t katan32_exact_hamming_weight_one_two_count(void);
size_t katan32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity);

size_t katan32_exact_domain_size(void);
size_t katan32_exact_required_codebook_bytes(void);
size_t katan32_exact_required_spectrum_bytes(void);

fwht_status_t katan32_exact_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                    uint32_t* codebook,
                                                    size_t codebook_length);
fwht_status_t katan32_exact_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                    uint32_t* codebook,
                                                    size_t codebook_length);
fwht_status_t katan32_exact_gpu_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device);
fwht_status_t katan32_exact_gpu_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device);

fwht_status_t katan32_exact_fill_linear_input_truth_table(const katan32_exact_key_t* schedule,
                                                           uint32_t output_mask,
                                                           const uint32_t* forward_codebook,
                                                           double* truth_table,
                                                           size_t truth_table_length);
fwht_status_t katan32_exact_fill_linear_output_truth_table(const katan32_exact_key_t* schedule,
                                                            uint32_t input_mask,
                                                            const uint32_t* inverse_codebook,
                                                            double* truth_table,
                                                            size_t truth_table_length);
fwht_status_t katan32_exact_linear_input_spectrum_from_output_mask(const katan32_exact_key_t* schedule,
                                                                    uint32_t output_mask,
                                                                    const uint32_t* forward_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length);
fwht_status_t katan32_exact_linear_output_spectrum_from_input_mask(const katan32_exact_key_t* schedule,
                                                                     uint32_t input_mask,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length);

fwht_status_t katan32_exact_fill_dl_output_histogram_from_input_difference(
    const katan32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t katan32_exact_fill_dl_input_histogram_from_output_difference(
    const katan32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    double* histogram,
    size_t histogram_length);
fwht_status_t katan32_exact_dl_output_spectrum_from_input_difference(
    const katan32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length);
fwht_status_t katan32_exact_dl_input_spectrum_from_output_difference(
    const katan32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length);

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
} katan32_exact_top_entry_t;

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint8_t min_walsh_v2;
    uint8_t keys_above_min_v2;
} katan32_exact_aux_v2_entry_t;

/* The device reduction stores a public entry plus a validity flag. */
#define KATAN32_EXACT_GPU_AUX_REDUCTION_BLOCKS 8192u
#define KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES 16u

size_t katan32_exact_gpu_auxiliary_metadata_bytes(size_t selector_count);
size_t katan32_exact_gpu_auxiliary_reduction_bytes(size_t v2_top_k);

typedef struct katan32_exact_gpu_context katan32_exact_gpu_context_t;

katan32_exact_gpu_context_t* katan32_exact_gpu_context_create(size_t spectrum_length,
                                                               size_t max_chunk_size,
                                                               size_t max_top_k,
                                                               int gpu_device);
void katan32_exact_gpu_context_destroy(katan32_exact_gpu_context_t* ctx);

fwht_status_t katan32_exact_gpu_linear_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_dl_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);

fwht_status_t katan32_exact_gpu_linear_sweep_chunk_topk_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_dl_sweep_chunk_topk_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_stable_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_stable_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_lower_tail_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_lower_tail_auxiliary(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t katan32_exact_gpu_pinned_linear_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    int gpu_device);
fwht_status_t katan32_exact_gpu_pinned_dl_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    int gpu_device);

void katan32_exact_accumulate_squared_values(double* sum_squared,
                                             const double* values,
                                             size_t length);
void katan32_exact_finish_rms(double* out_rms,
                              const double* sum_squared,
                              size_t length,
                              size_t key_count);

#ifdef __cplusplus
}
#endif

#endif
