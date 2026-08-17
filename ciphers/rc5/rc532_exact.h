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
} rc532_exact_key_t;

int rc532_exact_rounds_supported(unsigned int total_rounds);
int rc532_exact_round_window_supported(unsigned int total_rounds,
                                       unsigned int offset,
                                       unsigned int rounds);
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
fwht_status_t rc532_exact_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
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

#ifdef __cplusplus
}
#endif

#endif