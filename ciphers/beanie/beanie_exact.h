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
/* One round requires round_keys[0..1], which the expansion generates directly.
    The schedule XOR combinations are only defined up to round_keys[9], capping
    the supported reduced-round range at 9. */
#define BEANIE_EXACT_MIN_ROUNDS 1u
#define BEANIE_EXACT_MAX_ROUNDS 9u
#define BEANIE_EXACT_MAX_ROUND_KEYS (BEANIE_EXACT_MAX_ROUNDS + 1u)
#define BEANIE_EXACT_DEFAULT_TOTAL_ROUNDS 5u

typedef struct {
    uint32_t round_keys[BEANIE_EXACT_MAX_ROUND_KEYS];
    unsigned int rounds;
    int has_final_round;
} beanie_exact_key_t;

int beanie_exact_rounds_supported(unsigned int rounds);
/* Standalone variant: rounds sets BOTH the datapath and TKS depth.
   Use init_key_window[_kt] to retain a parent cipher's full schedule. */
int beanie_exact_init_key(beanie_exact_key_t* schedule,
                          const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                          unsigned int rounds);
int beanie_exact_init_key_kt(beanie_exact_key_t* schedule,
                             const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             const uint8_t tweak_T[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             unsigned int rounds);
/* Zero-based window [start_round, start_round + rounds) of a total_rounds
   cipher, with total_rounds TKS iterations. Only a window ending at
   total_rounds includes the special final round and output whitening. */
int beanie_exact_init_key_window(beanie_exact_key_t* schedule,
                                 const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                                 unsigned int total_rounds,
                                 unsigned int start_round,
                                 unsigned int rounds);
int beanie_exact_init_key_window_kt(beanie_exact_key_t* schedule,
                                    const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                    const uint8_t tweak_T[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                    unsigned int total_rounds,
                                    unsigned int start_round,
                                    unsigned int rounds);

uint32_t beanie_exact_encrypt_block(const beanie_exact_key_t* schedule, uint32_t plaintext);
uint32_t beanie_exact_decrypt_block(const beanie_exact_key_t* schedule, uint32_t ciphertext);

/* Bottom-connected U-shape window (BEANIE specification, Section 5).
   Both branches use the same secret K and the same parent length N, with
   separately supplied tweaks T1 and T2. Each TKS runs N iterations.
   U = inverse(E_{K,T2}[N-R2:N]) o E_{K,T1}[N-R1:N], where both suffixes
   include the special final round and whitening. For unequal R1/R2 this
   is an internal distinguisher window, not two full reduced ciphers.
   The API permits equal tweaks for identity tests; attack CLIs reject
   them unless explicitly enabled as a diagnostic. */
typedef struct {
    beanie_exact_key_t forward;  /* (K, T1), applied via R1 rounds of encryption */
    beanie_exact_key_t backward; /* (K, T2), applied via R2 rounds of decryption */
} beanie_exact_ushape_key_t;

/* Convenience initializer for the standard N=5 parent; 1 <= R1,R2 <= 5. */
int beanie_exact_ushape_init_key(beanie_exact_ushape_key_t* schedule,
                                 const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 const uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 unsigned int rounds_r1,
                                 unsigned int rounds_r2);

/* Explicit parent variant: 1 <= R1,R2 <= total_rounds <= 9.
   E.g. N=5, R1=2, R2=3 uses forward k3,k4,k5 and backward
   k'5,k'4,k'3,k'2 (in decryption order), not fresh 2-/3-round schedules. */
int beanie_exact_ushape_init_key_window(beanie_exact_ushape_key_t* schedule,
                                        const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        const uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        unsigned int total_rounds,
                                        unsigned int rounds_r1,
                                        unsigned int rounds_r2);

uint32_t beanie_exact_ushape_midpoint(const beanie_exact_ushape_key_t* schedule, uint32_t plaintext);
uint32_t beanie_exact_ushape_apply(const beanie_exact_ushape_key_t* schedule, uint32_t plaintext);

fwht_status_t beanie_exact_ushape_cube_output_xor(const beanie_exact_ushape_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   uint32_t* out_output_xor);
fwht_status_t beanie_exact_ushape_cube_output_histogram(const beanie_exact_ushape_key_t* schedule,
                                                         uint32_t cube_base,
                                                         uint32_t cube_mask,
                                                         double* histogram,
                                                         size_t histogram_length);
fwht_status_t beanie_exact_ushape_gpu_cube_output_xor(const beanie_exact_ushape_key_t* schedule,
                                                       uint32_t cube_base,
                                                       uint32_t cube_mask,
                                                       uint32_t* out_output_xor,
                                                       int gpu_device);
fwht_status_t beanie_exact_ushape_gpu_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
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

/* U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)) is itself a bijection; its functional
   inverse is U^{-1}(C) = D_{K,T1,R1}(E_{K,T2,R2}(C)), obtained by simply
   swapping which schedule plays the encrypt/decrypt role. `inverted` may
   alias `schedule`. */
void beanie_exact_ushape_invert(const beanie_exact_ushape_key_t* schedule,
                                beanie_exact_ushape_key_t* inverted);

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
fwht_status_t beanie_exact_ushape_build_codebook(const beanie_exact_ushape_key_t* schedule,
                                                uint32_t* codebook,
                                                size_t codebook_length);

/* Generic U-shape truth table / DDT-row fillers. Direction is selected purely
   by which schedule is passed in: pass `schedule` as-is for the forward
   direction (fixed input mask/difference -> vary output), or pass a schedule
   produced by beanie_exact_ushape_invert() for the inverse direction (fixed
   output mask/difference -> vary input), mirroring how the single-key API
   distinguishes forward/inverse purely via encrypt_block vs decrypt_block. */
fwht_status_t beanie_exact_ushape_fill_truth_table(const beanie_exact_ushape_key_t* schedule,
                                                   uint32_t mask,
                                                   const uint32_t* codebook,
                                                   double* truth_table,
                                                   size_t truth_table_length);
fwht_status_t beanie_exact_ushape_linear_spectrum(const beanie_exact_ushape_key_t* schedule,
                                                  uint32_t mask,
                                                  const uint32_t* codebook,
                                                  fwht_context_t* ctx,
                                                  double* spectrum,
                                                  size_t spectrum_length);
fwht_status_t beanie_exact_ushape_fill_dl_output_histogram(const beanie_exact_ushape_key_t* schedule,
                                                           uint32_t input_difference,
                                                           const uint32_t* codebook,
                                                           double* histogram,
                                                           size_t histogram_length);
fwht_status_t beanie_exact_ushape_dl_spectrum(const beanie_exact_ushape_key_t* schedule,
                                              uint32_t input_difference,
                                              const uint32_t* codebook,
                                              fwht_context_t* ctx,
                                              double* spectrum,
                                              size_t spectrum_length);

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
fwht_status_t beanie_exact_gpu_dl_output_spectrum_from_input_difference(
    const beanie_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);

void beanie_exact_accumulate_squared_values(double* sum_squared,
                                            const double* values,
                                            size_t length);
void beanie_exact_finish_rms(double* out_rms,
                             const double* sum_squared,
                             size_t length,
                             size_t key_count);

typedef enum {
    BEANIE_EXACT_CORRELATION_SIGN_POSITIVE = 0,
    BEANIE_EXACT_CORRELATION_SIGN_NEGATIVE = 1,
    BEANIE_EXACT_CORRELATION_SIGN_MIXED = 2
} beanie_exact_correlation_sign_t;

typedef struct {
    uint32_t mask;
    double value;
    double score;
    double mean_abs;
    double stddev_abs;
    uint8_t sign;
} beanie_exact_top_entry_t;

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint8_t min_walsh_v2;
    uint8_t keys_above_min_v2;
} beanie_exact_aux_v2_entry_t;

typedef enum {
    BEANIE_EXACT_DISCOVERY_RMS = 0,
    BEANIE_EXACT_DISCOVERY_STABLE = 1
} beanie_exact_discovery_mode_t;

fwht_status_t beanie_exact_gpu_dl_window_topk(
    const beanie_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device);

/* beanie_exact_gpu_dl_window_topk over the U-shape U(x) = D_{K,T2}(E_{K,T1}(x)) of each
   schedule. Both branches must be full suffix windows (has_final_round = 1), exactly as
   beanie_exact_ushape_init_key_window builds them: the device evaluation applies the special
   final round on both branches unconditionally. All keys must share R1 and R2. U is evaluated
   while streaming, so the device memory matches beanie_exact_gpu_dl_window_topk without a
   codebook. */
fwht_status_t beanie_exact_gpu_ushape_dl_window_topk(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device);

/* The device reduction stores a public entry plus a validity flag. */
#define BEANIE_EXACT_GPU_AUX_REDUCTION_BLOCKS 65535u
#define BEANIE_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES 16u

size_t beanie_exact_gpu_auxiliary_metadata_bytes(size_t selector_count);
size_t beanie_exact_gpu_auxiliary_reduction_bytes(size_t v2_top_k);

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

fwht_status_t beanie_exact_gpu_linear_discovery_chunk_stable(beanie_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint8_t* master_keys,
                                                              size_t key_count,
                                                              int fixed_input_side,
                                                              const uint32_t* fixed_masks,
                                                              size_t mask_count,
                                                              int use_codebook,
                                                              size_t top_k,
                                                              beanie_exact_top_entry_t* out_top_entries);

fwht_status_t beanie_exact_gpu_dl_discovery_chunk_stable(beanie_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint8_t* master_keys,
                                                          size_t key_count,
                                                          const uint32_t* input_differences,
                                                          size_t difference_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          beanie_exact_top_entry_t* out_top_entries);

/* Device-resident U-shape discovery.  The composite permutation codebook,
   spectra, FWHT, stable statistics, and auxiliary reductions remain on the
   selected GPU. */
fwht_status_t beanie_exact_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_ushape_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);

/* GPU RMS discovery for U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)). */
fwht_status_t beanie_exact_gpu_ushape_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);

fwht_status_t beanie_exact_gpu_ushape_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_ushape_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* master_keys,
    const uint8_t* tweak_T2s,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);

fwht_status_t beanie_exact_gpu_ushape_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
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

fwht_status_t beanie_exact_gpu_ushape_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device);

fwht_status_t beanie_exact_gpu_linear_sweep_chunk_topk_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_dl_sweep_chunk_topk_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);

fwht_status_t beanie_exact_gpu_dl_pinned_coefficients(beanie_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint8_t* master_keys,
                                                       size_t key_count,
                                                       uint32_t input_difference,
                                                       uint32_t output_mask,
                                                       double* out_values,
                                                       double* out_rms,
                                                       int gpu_device);
fwht_status_t beanie_exact_gpu_ushape_linear_pinned_correlations(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device);
fwht_status_t beanie_exact_gpu_ushape_dl_pinned_coefficients(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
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
