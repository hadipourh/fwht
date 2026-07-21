#ifndef LIBFWHT_CIPHERS_BYTE2_BYTE2_EXACT_H
#define LIBFWHT_CIPHERS_BYTE2_BYTE2_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BYTE2_EXACT_BLOCK_BITS 16u
#define BYTE2_EXACT_KEY_BITS 64u
#define BYTE2_EXACT_WORD_BITS 8u
#define BYTE2_EXACT_BLOCK_BYTES 2u
#define BYTE2_EXACT_KEY_BYTES 8u
#define BYTE2_EXACT_MAX_ROUNDS 8u

typedef struct {
    uint8_t round_keys[BYTE2_EXACT_MAX_ROUNDS];
    unsigned int rounds;
} byte2_exact_key_t;

int byte2_exact_rounds_supported(unsigned int rounds);
int byte2_exact_init_key(byte2_exact_key_t* schedule,
                         const uint8_t master_key[BYTE2_EXACT_KEY_BYTES],
                         unsigned int rounds);
int byte2_exact_init_key_le64(byte2_exact_key_t* schedule,
                              uint64_t master_key,
                              unsigned int rounds);

uint16_t byte2_exact_encrypt_block(const byte2_exact_key_t* schedule, uint16_t plaintext);
uint16_t byte2_exact_decrypt_block(const byte2_exact_key_t* schedule, uint16_t ciphertext);

unsigned int byte2_exact_hamming_weight(uint16_t value);
int byte2_exact_has_hamming_weight_one_or_two(uint16_t value);
size_t byte2_exact_hamming_weight_one_two_count(void);
size_t byte2_exact_enumerate_hamming_weight_one_two(uint16_t* out_values, size_t capacity);

size_t byte2_exact_domain_size(void);
size_t byte2_exact_required_codebook_bytes(void);
size_t byte2_exact_required_spectrum_bytes(void);

fwht_status_t byte2_exact_build_forward_codebook(const byte2_exact_key_t* schedule,
                                                  uint16_t* codebook,
                                                  size_t codebook_length);
fwht_status_t byte2_exact_build_inverse_codebook(const byte2_exact_key_t* schedule,
                                                  uint16_t* codebook,
                                                  size_t codebook_length);

fwht_status_t byte2_exact_fill_linear_input_truth_table(const byte2_exact_key_t* schedule,
                                                         uint16_t output_mask,
                                                         const uint16_t* forward_codebook,
                                                         double* truth_table,
                                                         size_t truth_table_length);
fwht_status_t byte2_exact_fill_linear_output_truth_table(const byte2_exact_key_t* schedule,
                                                          uint16_t input_mask,
                                                          const uint16_t* inverse_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length);
fwht_status_t byte2_exact_linear_input_spectrum_from_output_mask(const byte2_exact_key_t* schedule,
                                                                  uint16_t output_mask,
                                                                  const uint16_t* forward_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length);
fwht_status_t byte2_exact_linear_output_spectrum_from_input_mask(const byte2_exact_key_t* schedule,
                                                                  uint16_t input_mask,
                                                                  const uint16_t* inverse_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length);

fwht_status_t byte2_exact_fill_dl_output_histogram_from_input_difference(const byte2_exact_key_t* schedule,
                                                                           uint16_t input_difference,
                                                                           const uint16_t* forward_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length);
fwht_status_t byte2_exact_fill_dl_input_histogram_from_output_difference(const byte2_exact_key_t* schedule,
                                                                           uint16_t output_difference,
                                                                           const uint16_t* inverse_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length);
fwht_status_t byte2_exact_dl_output_spectrum_from_input_difference(const byte2_exact_key_t* schedule,
                                                                    uint16_t input_difference,
                                                                    const uint16_t* forward_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length);
fwht_status_t byte2_exact_dl_input_spectrum_from_output_difference(const byte2_exact_key_t* schedule,
                                                                    uint16_t output_difference,
                                                                    const uint16_t* inverse_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length);

void byte2_exact_accumulate_squared_values(double* sum_squared,
                                           const double* values,
                                           size_t length);
void byte2_exact_finish_rms(double* out_rms,
                            const double* sum_squared,
                            size_t length,
                            size_t key_count);

typedef struct {
    uint16_t mask;
    double value;
    double score;
} byte2_exact_top_entry_t;

typedef struct byte2_exact_gpu_context byte2_exact_gpu_context_t;

byte2_exact_gpu_context_t* byte2_exact_gpu_context_create(size_t spectrum_length,
                                                          size_t max_chunk_size,
                                                          size_t max_top_k,
                                                          int gpu_device);
void byte2_exact_gpu_context_destroy(byte2_exact_gpu_context_t* ctx);

fwht_status_t byte2_exact_gpu_linear_sweep_chunk_topk(byte2_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint64_t* master_keys,
                                                       size_t key_count,
                                                       int fixed_input_side,
                                                       const uint16_t* fixed_masks,
                                                       size_t mask_count,
                                                       int use_codebook,
                                                       size_t top_k,
                                                       byte2_exact_top_entry_t* out_top_entries);

fwht_status_t byte2_exact_gpu_dl_sweep_chunk_topk(byte2_exact_gpu_context_t* ctx,
                                                   unsigned int rounds,
                                                   const uint64_t* master_keys,
                                                   size_t key_count,
                                                   const uint16_t* input_differences,
                                                   size_t difference_count,
                                                   int use_codebook,
                                                   size_t top_k,
                                                   byte2_exact_top_entry_t* out_top_entries);

fwht_status_t byte2_exact_gpu_dl_pinned_coefficients(byte2_exact_gpu_context_t* ctx,
                                                      unsigned int rounds,
                                                      const uint64_t* master_keys,
                                                      size_t key_count,
                                                      uint16_t input_difference,
                                                      uint16_t output_mask,
                                                      double* out_values,
                                                      double* out_rms,
                                                      int gpu_device);

#ifdef __cplusplus
}
#endif

#endif
