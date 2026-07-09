#ifndef LIBFWHT_CIPHERS_BEANIE_BEANIE_EXACT_H
#define LIBFWHT_CIPHERS_BEANIE_BEANIE_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "fwht.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BEANIE_EXACT_BLOCK_BITS 32u
#define BEANIE_EXACT_KEY_BITS 256u
#define BEANIE_EXACT_WORD_BITS 32u
#define BEANIE_EXACT_BLOCK_BYTES 4u
#define BEANIE_EXACT_KEY_BYTES 32u
#define BEANIE_EXACT_TWEAKEY_HALF_BYTES 16u
/* The datapath key schedule writes round_keys[0..3] unconditionally, so at
   least 3 rounds (4 round keys) are required; the schedule XOR combinations
   are only defined up to round_keys[9], capping rounds at 9. */
#define BEANIE_EXACT_MIN_ROUNDS 3u
#define BEANIE_EXACT_MAX_ROUNDS 9u
#define BEANIE_EXACT_MAX_ROUND_KEYS (BEANIE_EXACT_MAX_ROUNDS + 1u)

typedef struct {
    uint32_t round_keys[BEANIE_EXACT_MAX_ROUND_KEYS];
    unsigned int rounds;
} beanie_exact_key_t;

int beanie_exact_rounds_supported(unsigned int rounds);
int beanie_exact_init_key(beanie_exact_key_t* schedule,
                          const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                          unsigned int rounds);
int beanie_exact_init_key_kt(beanie_exact_key_t* schedule,
                             const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             const uint8_t tweak_T[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             unsigned int rounds);

uint32_t beanie_exact_encrypt_block(const beanie_exact_key_t* schedule, uint32_t plaintext);
uint32_t beanie_exact_decrypt_block(const beanie_exact_key_t* schedule, uint32_t ciphertext);

unsigned int beanie_exact_hamming_weight(uint32_t value);
int beanie_exact_has_hamming_weight_one_or_two(uint32_t value);
size_t beanie_exact_hamming_weight_one_two_count(void);
size_t beanie_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity);

size_t beanie_exact_domain_size(void);
size_t beanie_exact_required_codebook_bytes(void);
size_t beanie_exact_required_spectrum_bytes(void);

fwht_status_t beanie_exact_build_forward_codebook(const beanie_exact_key_t* schedule,
                                                  uint32_t* codebook,
                                                  size_t codebook_length);
fwht_status_t beanie_exact_build_inverse_codebook(const beanie_exact_key_t* schedule,
                                                  uint32_t* codebook,
                                                  size_t codebook_length);

fwht_status_t beanie_exact_fill_linear_input_truth_table(const beanie_exact_key_t* schedule,
                                                         uint32_t output_mask,
                                                         const uint32_t* forward_codebook,
                                                         double* truth_table,
                                                         size_t truth_table_length);
fwht_status_t beanie_exact_fill_linear_output_truth_table(const beanie_exact_key_t* schedule,
                                                          uint32_t input_mask,
                                                          const uint32_t* inverse_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length);
fwht_status_t beanie_exact_linear_input_spectrum_from_output_mask(const beanie_exact_key_t* schedule,
                                                                  uint32_t output_mask,
                                                                  const uint32_t* forward_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length);
fwht_status_t beanie_exact_linear_output_spectrum_from_input_mask(const beanie_exact_key_t* schedule,
                                                                  uint32_t input_mask,
                                                                  const uint32_t* inverse_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length);

fwht_status_t beanie_exact_fill_dl_output_histogram_from_input_difference(const beanie_exact_key_t* schedule,
                                                                            uint32_t input_difference,
                                                                            const uint32_t* forward_codebook,
                                                                            double* histogram,
                                                                            size_t histogram_length);
fwht_status_t beanie_exact_fill_dl_input_histogram_from_output_difference(const beanie_exact_key_t* schedule,
                                                                            uint32_t output_difference,
                                                                            const uint32_t* inverse_codebook,
                                                                            double* histogram,
                                                                            size_t histogram_length);
fwht_status_t beanie_exact_dl_output_spectrum_from_input_difference(const beanie_exact_key_t* schedule,
                                                                     uint32_t input_difference,
                                                                     const uint32_t* forward_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length);
fwht_status_t beanie_exact_dl_input_spectrum_from_output_difference(const beanie_exact_key_t* schedule,
                                                                     uint32_t output_difference,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length);

void beanie_exact_accumulate_squared_values(double* sum_squared,
                                            const double* values,
                                            size_t length);
void beanie_exact_finish_rms(double* out_rms,
                             const double* sum_squared,
                             size_t length,
                             size_t key_count);

typedef struct {
    uint32_t mask;
    double value;
    double score;
} beanie_exact_top_entry_t;

typedef struct beanie_exact_gpu_context beanie_exact_gpu_context_t;

beanie_exact_gpu_context_t* beanie_exact_gpu_context_create(size_t spectrum_length,
                                                             size_t max_chunk_size,
                                                             size_t max_top_k,
                                                             int gpu_device);
void beanie_exact_gpu_context_destroy(beanie_exact_gpu_context_t* ctx);

fwht_status_t beanie_exact_gpu_linear_sweep_chunk_topk(beanie_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint8_t* master_keys,
                                                        size_t key_count,
                                                        int fixed_input_side,
                                                        const uint32_t* fixed_masks,
                                                        size_t mask_count,
                                                        int use_codebook,
                                                        size_t top_k,
                                                        beanie_exact_top_entry_t* out_top_entries);

fwht_status_t beanie_exact_gpu_dl_sweep_chunk_topk(beanie_exact_gpu_context_t* ctx,
                                                    unsigned int rounds,
                                                    const uint8_t* master_keys,
                                                    size_t key_count,
                                                    const uint32_t* input_differences,
                                                    size_t difference_count,
                                                    int use_codebook,
                                                    size_t top_k,
                                                    beanie_exact_top_entry_t* out_top_entries);

fwht_status_t beanie_exact_gpu_dl_pinned_coefficients(beanie_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint8_t* master_keys,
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
