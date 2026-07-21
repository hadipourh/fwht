#include "byte4_exact.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double kByte4ExactNormalization = 1.0 / 65536.0;

static const uint8_t kSFwd[16] = {4,12,0,8,6,14,1,11,9,13,2,5,10,15,3,7};
static const int kBigR[8] = {6,5,2,7,4,1,0,3};

/* byte4: key byte lives at position 4 within each 8-byte half;
   plaintext high byte at state[4], low byte at state[12]. */
#define BYTE4_KEY_POS 4
#define BYTE4_HI_POS  4
#define BYTE4_LO_POS  12

static unsigned int byte4_exact_lowest_set_bit_index(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_ctz(value);
#else
    unsigned int index = 0u;
    while ((value & 1u) == 0u) {
        value >>= 1u;
        ++index;
    }
    return index;
#endif
}

static uint32_t byte4_exact_expand_zero_bit(uint32_t compressed_value,
                                             unsigned int zero_bit_index) {
    const uint32_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT32_C(1) << zero_bit_index) - 1u);
    const uint32_t lower = compressed_value & lower_mask;
    const uint32_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

static void byte4_exact_encrypt_round(uint8_t round_key, uint8_t state[16]) {
    uint8_t left[8], right[8], tmp[8], big_r_left[8], out_right[8];
    int i;

    for (i = 0; i < 8; i++) {
        left[i] = state[i];
        right[i] = state[i + 8];
    }

    for (i = 0; i < 8; i++) tmp[i] = right[i];
    tmp[BYTE4_KEY_POS] ^= round_key;

    for (i = 0; i < 8; i++) {
        tmp[i] = (uint8_t)((kSFwd[tmp[i] >> 4] << 4) | kSFwd[tmp[i] & 0xfu]);
    }

    for (i = 1; i < 8; i++) {
        tmp[i] = (uint8_t)(((unsigned int)tmp[i] << i | (unsigned int)tmp[i] >> (8 - i)) & 0xffu);
    }

    for (i = 0; i < 8; i++) big_r_left[i] = left[kBigR[i]];

    for (i = 0; i < 8; i++) tmp[i] ^= big_r_left[i];

    for (i = 0; i < 8; i++) out_right[i] = (uint8_t)((3u * tmp[i] + 155u) & 0xffu);

    for (i = 0; i < 8; i++) {
        state[i] = right[i];
        state[i + 8] = out_right[i];
    }
}

static void byte4_exact_decrypt_round(uint8_t round_key, uint8_t state[16]) {
    uint8_t left[8], right[8], tmp[8], bs_inv_right[8], out_left[8];
    int i;

    for (i = 0; i < 8; i++) {
        left[i] = state[i];
        right[i] = state[i + 8];
    }

    for (i = 0; i < 8; i++) tmp[i] = left[i];
    tmp[BYTE4_KEY_POS] ^= round_key;

    for (i = 0; i < 8; i++) {
        tmp[i] = (uint8_t)((kSFwd[tmp[i] >> 4] << 4) | kSFwd[tmp[i] & 0xfu]);
    }

    for (i = 1; i < 8; i++) {
        tmp[i] = (uint8_t)(((unsigned int)tmp[i] << i | (unsigned int)tmp[i] >> (8 - i)) & 0xffu);
    }

    for (i = 0; i < 8; i++) bs_inv_right[i] = (uint8_t)((171u * right[i] + 119u) & 0xffu);

    for (i = 0; i < 8; i++) tmp[i] ^= bs_inv_right[i];

    for (i = 0; i < 8; i++) out_left[i] = tmp[kBigR[i]];

    for (i = 0; i < 8; i++) {
        state[i] = out_left[i];
        state[i + 8] = left[i];
    }
}

static fwht_status_t byte4_exact_validate_schedule(const byte4_exact_key_t* schedule) {
    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!byte4_exact_rounds_supported(schedule->rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t byte4_exact_validate_full_length(size_t length) {
    const size_t domain_size = byte4_exact_domain_size();

    if (domain_size == 0u || length != domain_size) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t byte4_exact_transform_and_normalize(fwht_context_t* ctx,
                                                          double* spectrum,
                                                          size_t spectrum_length) {
    fwht_status_t status;
    long long index;

    status = (ctx != NULL)
        ? fwht_transform_f64(ctx, spectrum, spectrum_length)
        : fwht_f64(spectrum, spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= kByte4ExactNormalization;
    }
    return FWHT_SUCCESS;
}

int byte4_exact_rounds_supported(unsigned int rounds) {
    return rounds >= 1u && rounds <= BYTE4_EXACT_MAX_ROUNDS;
}

int byte4_exact_init_key(byte4_exact_key_t* schedule,
                         const uint8_t master_key[BYTE4_EXACT_KEY_BYTES],
                         unsigned int rounds) {
    unsigned int i;

    if (schedule == NULL || master_key == NULL || !byte4_exact_rounds_supported(rounds)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->rounds = rounds;
    for (i = 0; i < rounds; ++i) {
        schedule->round_keys[i] = master_key[i];
    }
    return 1;
}

int byte4_exact_init_key_le64(byte4_exact_key_t* schedule,
                               uint64_t master_key,
                               unsigned int rounds) {
    uint8_t master_key_bytes[BYTE4_EXACT_KEY_BYTES];
    unsigned int index;

    for (index = 0; index < BYTE4_EXACT_KEY_BYTES; ++index) {
        master_key_bytes[index] = (uint8_t)((master_key >> (8u * index)) & 0xFFu);
    }
    return byte4_exact_init_key(schedule, master_key_bytes, rounds);
}

uint16_t byte4_exact_encrypt_block(const byte4_exact_key_t* schedule, uint16_t plaintext) {
    uint8_t state[16];
    unsigned int round_index;

    if (schedule == NULL) {
        return 0u;
    }

    memset(state, 0, sizeof(state));
    state[BYTE4_HI_POS] = (uint8_t)(plaintext >> 8);
    state[BYTE4_LO_POS] = (uint8_t)(plaintext & 0xFFu);

    for (round_index = schedule->rounds; round_index > 0u; --round_index) {
        byte4_exact_encrypt_round(schedule->round_keys[round_index - 1u], state);
    }

    return (uint16_t)((uint16_t)state[BYTE4_HI_POS] << 8 | state[BYTE4_LO_POS]);
}

uint16_t byte4_exact_decrypt_block(const byte4_exact_key_t* schedule, uint16_t ciphertext) {
    uint8_t state[16];
    unsigned int round_index;

    if (schedule == NULL) {
        return 0u;
    }

    memset(state, 0, sizeof(state));
    state[BYTE4_HI_POS] = (uint8_t)(ciphertext >> 8);
    state[BYTE4_LO_POS] = (uint8_t)(ciphertext & 0xFFu);

    for (round_index = 0u; round_index < schedule->rounds; ++round_index) {
        byte4_exact_decrypt_round(schedule->round_keys[round_index], state);
    }

    return (uint16_t)((uint16_t)state[BYTE4_HI_POS] << 8 | state[BYTE4_LO_POS]);
}

unsigned int byte4_exact_hamming_weight(uint16_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount((unsigned int)value);
#else
    unsigned int weight = 0u;
    unsigned int v = (unsigned int)value;
    while (v != 0u) {
        v &= v - 1u;
        ++weight;
    }
    return weight;
#endif
}

int byte4_exact_has_hamming_weight_one_or_two(uint16_t value) {
    const unsigned int weight = byte4_exact_hamming_weight(value);
    return weight == 1u || weight == 2u;
}

size_t byte4_exact_hamming_weight_one_two_count(void) {
    return 16u + (16u * 15u) / 2u;
}

size_t byte4_exact_enumerate_hamming_weight_one_two(uint16_t* out_values, size_t capacity) {
    size_t index = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < BYTE4_EXACT_BLOCK_BITS; ++first_bit) {
        if (out_values != NULL && index < capacity) {
            out_values[index] = (uint16_t)(UINT16_C(1) << first_bit);
        }
        ++index;
    }

    for (first_bit = 0u; first_bit < BYTE4_EXACT_BLOCK_BITS; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < BYTE4_EXACT_BLOCK_BITS; ++second_bit) {
            if (out_values != NULL && index < capacity) {
                out_values[index] = (uint16_t)((UINT16_C(1) << first_bit) | (UINT16_C(1) << second_bit));
            }
            ++index;
        }
    }

    return index;
}

size_t byte4_exact_domain_size(void) {
    return (size_t)65536u;
}

size_t byte4_exact_required_codebook_bytes(void) {
    const size_t domain_size = byte4_exact_domain_size();

    if (domain_size > SIZE_MAX / sizeof(uint16_t)) {
        return 0u;
    }
    return domain_size * sizeof(uint16_t);
}

size_t byte4_exact_required_spectrum_bytes(void) {
    const size_t domain_size = byte4_exact_domain_size();

    if (domain_size > SIZE_MAX / sizeof(double)) {
        return 0u;
    }
    return domain_size * sizeof(double);
}

fwht_status_t byte4_exact_build_forward_codebook(const byte4_exact_key_t* schedule,
                                                  uint16_t* codebook,
                                                  size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = byte4_exact_encrypt_block(schedule, (uint16_t)(uint32_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_build_inverse_codebook(const byte4_exact_key_t* schedule,
                                                  uint16_t* codebook,
                                                  size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = byte4_exact_decrypt_block(schedule, (uint16_t)(uint32_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_fill_linear_input_truth_table(const byte4_exact_key_t* schedule,
                                                         uint16_t output_mask,
                                                         const uint16_t* forward_codebook,
                                                         double* truth_table,
                                                         size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint16_t output = (forward_codebook != NULL)
            ? forward_codebook[(size_t)value]
            : byte4_exact_encrypt_block(schedule, (uint16_t)(uint32_t)value);

        truth_table[(size_t)value] = (byte4_exact_hamming_weight((uint16_t)(output & output_mask)) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_fill_linear_output_truth_table(const byte4_exact_key_t* schedule,
                                                          uint16_t input_mask,
                                                          const uint16_t* inverse_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint16_t input = (inverse_codebook != NULL)
            ? inverse_codebook[(size_t)value]
            : byte4_exact_decrypt_block(schedule, (uint16_t)(uint32_t)value);

        truth_table[(size_t)value] = (byte4_exact_hamming_weight((uint16_t)(input & input_mask)) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_linear_input_spectrum_from_output_mask(const byte4_exact_key_t* schedule,
                                                                  uint16_t output_mask,
                                                                  const uint16_t* forward_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = byte4_exact_fill_linear_input_truth_table(schedule,
                                                                      output_mask,
                                                                      forward_codebook,
                                                                      spectrum,
                                                                      spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return byte4_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t byte4_exact_linear_output_spectrum_from_input_mask(const byte4_exact_key_t* schedule,
                                                                  uint16_t input_mask,
                                                                  const uint16_t* inverse_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = byte4_exact_fill_linear_output_truth_table(schedule,
                                                                       input_mask,
                                                                       inverse_codebook,
                                                                       spectrum,
                                                                       spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return byte4_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t byte4_exact_fill_dl_output_histogram_from_input_difference(const byte4_exact_key_t* schedule,
                                                                           uint16_t input_difference,
                                                                           const uint16_t* forward_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length) {
    fwht_status_t status;
    const size_t domain_length = histogram_length;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = byte4_exact_lowest_set_bit_index((uint32_t)input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint32_t value = byte4_exact_expand_zero_bit((uint32_t)pair_index, split_bit);
            const uint32_t paired = value ^ (uint32_t)input_difference;
            uint16_t left;
            uint16_t right;
            uint16_t derivative;

            left = (forward_codebook != NULL)
                ? forward_codebook[(size_t)value]
                : byte4_exact_encrypt_block(schedule, (uint16_t)value);
            right = (forward_codebook != NULL)
                ? forward_codebook[(size_t)paired]
                : byte4_exact_encrypt_block(schedule, (uint16_t)paired);
            derivative = (uint16_t)(left ^ right);

            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_fill_dl_input_histogram_from_output_difference(const byte4_exact_key_t* schedule,
                                                                           uint16_t output_difference,
                                                                           const uint16_t* inverse_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length) {
    fwht_status_t status;
    const size_t domain_length = histogram_length;

    status = byte4_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = byte4_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (output_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = byte4_exact_lowest_set_bit_index((uint32_t)output_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint32_t value = byte4_exact_expand_zero_bit((uint32_t)pair_index, split_bit);
            const uint32_t paired = value ^ (uint32_t)output_difference;
            uint16_t left;
            uint16_t right;
            uint16_t derivative;

            left = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)value]
                : byte4_exact_decrypt_block(schedule, (uint16_t)value);
            right = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)paired]
                : byte4_exact_decrypt_block(schedule, (uint16_t)paired);
            derivative = (uint16_t)(left ^ right);

            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t byte4_exact_dl_output_spectrum_from_input_difference(const byte4_exact_key_t* schedule,
                                                                    uint16_t input_difference,
                                                                    const uint16_t* forward_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length) {
    fwht_status_t status = byte4_exact_fill_dl_output_histogram_from_input_difference(schedule,
                                                                                       input_difference,
                                                                                       forward_codebook,
                                                                                       spectrum,
                                                                                       spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return byte4_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t byte4_exact_dl_input_spectrum_from_output_difference(const byte4_exact_key_t* schedule,
                                                                    uint16_t output_difference,
                                                                    const uint16_t* inverse_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length) {
    fwht_status_t status = byte4_exact_fill_dl_input_histogram_from_output_difference(schedule,
                                                                                       output_difference,
                                                                                       inverse_codebook,
                                                                                       spectrum,
                                                                                       spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return byte4_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

void byte4_exact_accumulate_squared_values(double* sum_squared,
                                           const double* values,
                                           size_t length) {
    long long index;

    if (sum_squared == NULL || values == NULL) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        const double value = values[(size_t)index];
        sum_squared[(size_t)index] += value * value;
    }
}

void byte4_exact_finish_rms(double* out_rms,
                            const double* sum_squared,
                            size_t length,
                            size_t key_count) {
    long long index;

    if (out_rms == NULL || sum_squared == NULL || key_count == 0u) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        out_rms[(size_t)index] = sqrt(sum_squared[(size_t)index] / (double)key_count);
    }
}

byte4_exact_gpu_context_t* byte4_exact_gpu_context_create(size_t spectrum_length,
                                                          size_t max_chunk_size,
                                                          size_t max_top_k,
                                                          int gpu_device) {
    (void)spectrum_length;
    (void)max_chunk_size;
    (void)max_top_k;
    (void)gpu_device;
    return NULL;
}

void byte4_exact_gpu_context_destroy(byte4_exact_gpu_context_t* ctx) {
    (void)ctx;
}

fwht_status_t byte4_exact_gpu_linear_sweep_chunk_topk(byte4_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint64_t* master_keys,
                                                       size_t key_count,
                                                       int fixed_input_side,
                                                       const uint16_t* fixed_masks,
                                                       size_t mask_count,
                                                       int use_codebook,
                                                       size_t top_k,
                                                       byte4_exact_top_entry_t* out_top_entries) {
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)fixed_input_side;
    (void)fixed_masks;
    (void)mask_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t byte4_exact_gpu_dl_sweep_chunk_topk(byte4_exact_gpu_context_t* ctx,
                                                   unsigned int rounds,
                                                   const uint64_t* master_keys,
                                                   size_t key_count,
                                                   const uint16_t* input_differences,
                                                   size_t difference_count,
                                                   int use_codebook,
                                                   size_t top_k,
                                                   byte4_exact_top_entry_t* out_top_entries) {
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_differences;
    (void)difference_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t byte4_exact_gpu_dl_pinned_coefficients(byte4_exact_gpu_context_t* ctx,
                                                      unsigned int rounds,
                                                      const uint64_t* master_keys,
                                                      size_t key_count,
                                                      uint16_t input_difference,
                                                      uint16_t output_mask,
                                                      double* out_values,
                                                      double* out_rms,
                                                      int gpu_device) {
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_difference;
    (void)output_mask;
    (void)out_values;
    (void)out_rms;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}
