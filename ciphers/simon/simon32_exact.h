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

uint32_t simon32_exact_encrypt_block(const simon32_exact_key_t* schedule, uint32_t plaintext);
uint32_t simon32_exact_decrypt_block(const simon32_exact_key_t* schedule, uint32_t ciphertext);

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

void simon32_exact_accumulate_squared_values(double* sum_squared,
                                             const double* values,
                                             size_t length);
void simon32_exact_finish_rms(double* out_rms,
                              const double* sum_squared,
                              size_t length,
                              size_t key_count);

typedef struct {
    uint32_t mask;
    double value;
    double score;
} simon32_exact_top_entry_t;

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

fwht_status_t simon32_exact_gpu_dl_pinned_coefficients(simon32_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint64_t* master_keys,
                                                        size_t key_count,
                                                        uint32_t input_difference,
                                                        uint32_t output_mask,
                                                        double* out_values,
                                                        double* out_rms,
                                                        int gpu_device);

#ifdef __cplusplus
}
#endif

#endif
