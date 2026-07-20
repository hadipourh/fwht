#include "simon32_exact.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

enum {
    SIMON32_EXACT_KEY_WORDS = 4,
    SIMON32_EXACT_KEY_CONSTANT = 0xFFFC,
    SIMON32_EXACT_Z_SEQUENCE_INDEX = 0,
    SIMON32_EXACT_Z_PERIOD = 62
};

static const uint8_t kSimon32Z0[62] = {
    1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1,
    1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0,
    0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1
};

static const double kSimon32ExactNormalization = 1.0 / 4294967296.0;

static uint16_t simon32_exact_load_word_le(const uint8_t* src) {
    return (uint16_t)(src[0] | ((uint16_t)src[1] << 8));
}

static uint16_t simon32_exact_rotl16(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return (uint16_t)((value << amount) | (value >> (16u - amount)));
}

static uint16_t simon32_exact_rotr16(uint16_t value, unsigned int amount) {
    amount &= 15u;
    if (amount == 0u) {
        return value;
    }
    return (uint16_t)((value >> amount) | (value << (16u - amount)));
}

static unsigned int simon32_exact_lowest_set_bit_index(uint32_t value) {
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

static uint64_t simon32_exact_expand_zero_bit(uint64_t compressed_value,
                                              unsigned int zero_bit_index) {
    const uint64_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

static uint16_t simon32_exact_f(uint16_t x) {
    return (uint16_t)((simon32_exact_rotl16(x, 1u) & simon32_exact_rotl16(x, 8u))
                      ^ simon32_exact_rotl16(x, 2u));
}

static void simon32_exact_encrypt_round(uint16_t round_key, uint16_t* x, uint16_t* y) {
    uint16_t tmp = *x;
    *x = (uint16_t)(*y ^ simon32_exact_f(tmp) ^ round_key);
    *y = tmp;
}

static void simon32_exact_decrypt_round(uint16_t round_key, uint16_t* x, uint16_t* y) {
    uint16_t tmp = *x;
    *x = *y;
    *y = (uint16_t)(tmp ^ simon32_exact_f(*x) ^ round_key);
}

static fwht_status_t simon32_exact_validate_schedule(const simon32_exact_key_t* schedule) {
    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!simon32_exact_rounds_supported(schedule->rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t simon32_exact_validate_full_length(size_t length) {
    const size_t domain_size = simon32_exact_domain_size();

    if (domain_size == 0u || length != domain_size) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t simon32_exact_transform_and_normalize(fwht_context_t* ctx,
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
        spectrum[(size_t)index] *= kSimon32ExactNormalization;
    }
    return FWHT_SUCCESS;
}

int simon32_exact_rounds_supported(unsigned int rounds) {
    return rounds >= 1u && rounds <= SIMON32_EXACT_MAX_ROUNDS;
}

int simon32_exact_init_key(simon32_exact_key_t* schedule,
                           const uint8_t master_key[SIMON32_EXACT_KEY_BYTES],
                           unsigned int rounds) {
    uint16_t k[SIMON32_EXACT_MAX_ROUNDS];
    uint16_t tmp;
    unsigned int i;

    if (schedule == NULL || master_key == NULL || !simon32_exact_rounds_supported(rounds)) {
        return 0;
    }

    for (i = 0; i < (unsigned int)SIMON32_EXACT_KEY_WORDS; ++i) {
        k[i] = simon32_exact_load_word_le(master_key + 2u * i);
    }

    for (i = (unsigned int)SIMON32_EXACT_KEY_WORDS; i < rounds; ++i) {
        tmp = simon32_exact_rotr16(k[i - 1u], 3u) ^ k[i - 3u];
        tmp ^= simon32_exact_rotr16(tmp, 1u);
        k[i] = (uint16_t)(SIMON32_EXACT_KEY_CONSTANT
                          ^ kSimon32Z0[(i - (unsigned int)SIMON32_EXACT_KEY_WORDS)
                                       % (unsigned int)SIMON32_EXACT_Z_PERIOD]
                          ^ k[i - (unsigned int)SIMON32_EXACT_KEY_WORDS]
                          ^ tmp);
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->rounds = rounds;
    for (i = 0; i < rounds; ++i) {
        schedule->round_keys[i] = k[i];
    }

    return 1;
}

int simon32_exact_init_key_le64(simon32_exact_key_t* schedule,
                                uint64_t master_key,
                                unsigned int rounds) {
    uint8_t master_key_bytes[SIMON32_EXACT_KEY_BYTES];
    unsigned int index;

    for (index = 0; index < SIMON32_EXACT_KEY_BYTES; ++index) {
        master_key_bytes[index] = (uint8_t)((master_key >> (8u * index)) & 0xFFu);
    }
    return simon32_exact_init_key(schedule, master_key_bytes, rounds);
}

uint32_t simon32_exact_encrypt_block(const simon32_exact_key_t* schedule, uint32_t plaintext) {
    uint16_t y;
    uint16_t x;
    unsigned int round_index;

    if (schedule == NULL) {
        return 0u;
    }

    y = (uint16_t)(plaintext & 0xFFFFu);
    x = (uint16_t)(plaintext >> 16);
    for (round_index = 0; round_index < schedule->rounds; ++round_index) {
        simon32_exact_encrypt_round(schedule->round_keys[round_index], &x, &y);
    }
    return (uint32_t)y | ((uint32_t)x << 16);
}

uint32_t simon32_exact_decrypt_block(const simon32_exact_key_t* schedule, uint32_t ciphertext) {
    uint16_t y;
    uint16_t x;
    unsigned int round_index;

    if (schedule == NULL) {
        return 0u;
    }

    y = (uint16_t)(ciphertext & 0xFFFFu);
    x = (uint16_t)(ciphertext >> 16);
    for (round_index = schedule->rounds; round_index > 0u; --round_index) {
        simon32_exact_decrypt_round(schedule->round_keys[round_index - 1u], &x, &y);
    }
    return (uint32_t)y | ((uint32_t)x << 16);
}

unsigned int simon32_exact_hamming_weight(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount(value);
#else
    unsigned int weight = 0u;
    while (value != 0u) {
        value &= value - 1u;
        ++weight;
    }
    return weight;
#endif
}

int simon32_exact_has_hamming_weight_one_or_two(uint32_t value) {
    const unsigned int weight = simon32_exact_hamming_weight(value);
    return weight == 1u || weight == 2u;
}

size_t simon32_exact_hamming_weight_one_two_count(void) {
    return 32u + (32u * 31u) / 2u;
}

size_t simon32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity) {
    size_t index = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < SIMON32_EXACT_BLOCK_BITS; ++first_bit) {
        if (out_values != NULL && index < capacity) {
            out_values[index] = UINT32_C(1) << first_bit;
        }
        ++index;
    }

    for (first_bit = 0u; first_bit < SIMON32_EXACT_BLOCK_BITS; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < SIMON32_EXACT_BLOCK_BITS; ++second_bit) {
            if (out_values != NULL && index < capacity) {
                out_values[index] = (UINT32_C(1) << first_bit) | (UINT32_C(1) << second_bit);
            }
            ++index;
        }
    }

    return index;
}

size_t simon32_exact_domain_size(void) {
    if (sizeof(size_t) < sizeof(uint64_t)) {
        return 0u;
    }
    return ((size_t)1u) << SIMON32_EXACT_BLOCK_BITS;
}

size_t simon32_exact_required_codebook_bytes(void) {
    const size_t domain_size = simon32_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)) {
        return 0u;
    }
    return domain_size * sizeof(uint32_t);
}

size_t simon32_exact_required_spectrum_bytes(void) {
    const size_t domain_size = simon32_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)) {
        return 0u;
    }
    return domain_size * sizeof(double);
}

fwht_status_t simon32_exact_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                   uint32_t* codebook,
                                                   size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = simon32_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                   uint32_t* codebook,
                                                   size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = simon32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_fill_linear_input_truth_table(const simon32_exact_key_t* schedule,
                                                          uint32_t output_mask,
                                                          const uint32_t* forward_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = (forward_codebook != NULL)
            ? forward_codebook[(size_t)value]
            : simon32_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (simon32_exact_hamming_weight(output & output_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_fill_linear_output_truth_table(const simon32_exact_key_t* schedule,
                                                           uint32_t input_mask,
                                                           const uint32_t* inverse_codebook,
                                                           double* truth_table,
                                                           size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t input = (inverse_codebook != NULL)
            ? inverse_codebook[(size_t)value]
            : simon32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (simon32_exact_hamming_weight(input & input_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_linear_input_spectrum_from_output_mask(const simon32_exact_key_t* schedule,
                                                                   uint32_t output_mask,
                                                                   const uint32_t* forward_codebook,
                                                                   fwht_context_t* ctx,
                                                                   double* spectrum,
                                                                   size_t spectrum_length) {
    fwht_status_t status = simon32_exact_fill_linear_input_truth_table(schedule,
                                                                       output_mask,
                                                                       forward_codebook,
                                                                       spectrum,
                                                                       spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return simon32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t simon32_exact_linear_output_spectrum_from_input_mask(const simon32_exact_key_t* schedule,
                                                                   uint32_t input_mask,
                                                                   const uint32_t* inverse_codebook,
                                                                   fwht_context_t* ctx,
                                                                   double* spectrum,
                                                                   size_t spectrum_length) {
    fwht_status_t status = simon32_exact_fill_linear_output_truth_table(schedule,
                                                                        input_mask,
                                                                        inverse_codebook,
                                                                        spectrum,
                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return simon32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t simon32_exact_fill_dl_output_histogram_from_input_difference(const simon32_exact_key_t* schedule,
                                                                           uint32_t input_difference,
                                                                           const uint32_t* forward_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = simon32_exact_lowest_set_bit_index(input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = simon32_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)input_difference;
            uint32_t left;
            uint32_t right;
            uint32_t derivative;

            left = (forward_codebook != NULL)
                ? forward_codebook[(size_t)value]
                : simon32_exact_encrypt_block(schedule, (uint32_t)value);
            right = (forward_codebook != NULL)
                ? forward_codebook[(size_t)paired]
                : simon32_exact_encrypt_block(schedule, (uint32_t)paired);
            derivative = left ^ right;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_fill_dl_input_histogram_from_output_difference(const simon32_exact_key_t* schedule,
                                                                           uint32_t output_difference,
                                                                           const uint32_t* inverse_codebook,
                                                                           double* histogram,
                                                                           size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (output_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = simon32_exact_lowest_set_bit_index(output_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = simon32_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)output_difference;
            uint32_t left;
            uint32_t right;
            uint32_t derivative;

            left = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)value]
                : simon32_exact_decrypt_block(schedule, (uint32_t)value);
            right = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)paired]
                : simon32_exact_decrypt_block(schedule, (uint32_t)paired);
            derivative = left ^ right;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_dl_output_spectrum_from_input_difference(const simon32_exact_key_t* schedule,
                                                                     uint32_t input_difference,
                                                                     const uint32_t* forward_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length) {
    fwht_status_t status = simon32_exact_fill_dl_output_histogram_from_input_difference(schedule,
                                                                                        input_difference,
                                                                                        forward_codebook,
                                                                                        spectrum,
                                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return simon32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t simon32_exact_dl_input_spectrum_from_output_difference(const simon32_exact_key_t* schedule,
                                                                     uint32_t output_difference,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length) {
    fwht_status_t status = simon32_exact_fill_dl_input_histogram_from_output_difference(schedule,
                                                                                        output_difference,
                                                                                        inverse_codebook,
                                                                                        spectrum,
                                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return simon32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

void simon32_exact_accumulate_squared_values(double* sum_squared,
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

void simon32_exact_finish_rms(double* out_rms,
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

 #ifdef USE_CUDA
extern fwht_status_t fwht_simon32_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
extern fwht_status_t fwht_simon32_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
#endif

fwht_status_t simon32_exact_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device) {
#ifdef USE_CUDA
    return fwht_simon32_gpu_build_forward_codebook(schedule, codebook, codebook_length, gpu_device);
#else
    (void)schedule;
    (void)codebook;
    (void)codebook_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t simon32_exact_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device) {
#ifdef USE_CUDA
    return fwht_simon32_gpu_build_inverse_codebook(schedule, codebook, codebook_length, gpu_device);
#else
    (void)schedule;
    (void)codebook;
    (void)codebook_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
extern simon32_exact_gpu_context_t* fwht_simon32_gpu_context_create(size_t spectrum_length,
                                                                     size_t max_chunk_size,
                                                                     size_t max_top_k,
                                                                     int gpu_device);
extern void fwht_simon32_gpu_context_destroy(simon32_exact_gpu_context_t* ctx);
extern fwht_status_t fwht_simon32_gpu_linear_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                               unsigned int rounds,
                                                               const uint64_t* master_keys,
                                                               size_t key_count,
                                                               int fixed_input_side,
                                                               const uint32_t* fixed_masks,
                                                               size_t mask_count,
                                                               int use_codebook,
                                                               size_t top_k,
                                                               simon32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwht_simon32_gpu_dl_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                           unsigned int rounds,
                                                           const uint64_t* master_keys,
                                                           size_t key_count,
                                                           const uint32_t* input_differences,
                                                           size_t difference_count,
                                                           int use_codebook,
                                                           size_t top_k,
                                                           simon32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwht_simon32_gpu_dl_pinned_coefficients(simon32_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint64_t* master_keys,
                                                              size_t key_count,
                                                              uint32_t input_difference,
                                                              uint32_t output_mask,
                                                              double* out_values,
                                                              double* out_rms,
                                                              int gpu_device);
#endif

simon32_exact_gpu_context_t* simon32_exact_gpu_context_create(size_t spectrum_length,
                                                              size_t max_chunk_size,
                                                              size_t max_top_k,
                                                              int gpu_device) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwht_simon32_gpu_context_create(spectrum_length,
                                           max_chunk_size,
                                           max_top_k,
                                           gpu_device);
#else
    (void)spectrum_length;
    (void)max_chunk_size;
    (void)max_top_k;
    (void)gpu_device;
    return NULL;
#endif
}

void simon32_exact_gpu_context_destroy(simon32_exact_gpu_context_t* ctx) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    fwht_simon32_gpu_context_destroy(ctx);
#else
    (void)ctx;
#endif
}

fwht_status_t simon32_exact_gpu_linear_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                         unsigned int rounds,
                                                         const uint64_t* master_keys,
                                                         size_t key_count,
                                                         int fixed_input_side,
                                                         const uint32_t* fixed_masks,
                                                         size_t mask_count,
                                                         int use_codebook,
                                                         size_t top_k,
                                                         simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwht_simon32_gpu_linear_sweep_chunk_topk(ctx,
                                                     rounds,
                                                     master_keys,
                                                     key_count,
                                                     fixed_input_side,
                                                     fixed_masks,
                                                     mask_count,
                                                     use_codebook,
                                                     top_k,
                                                     out_top_entries);
#else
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
#endif
}

fwht_status_t simon32_exact_gpu_dl_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                     unsigned int rounds,
                                                     const uint64_t* master_keys,
                                                     size_t key_count,
                                                     const uint32_t* input_differences,
                                                     size_t difference_count,
                                                     int use_codebook,
                                                     size_t top_k,
                                                     simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwht_simon32_gpu_dl_sweep_chunk_topk(ctx,
                                                 rounds,
                                                 master_keys,
                                                 key_count,
                                                 input_differences,
                                                 difference_count,
                                                 use_codebook,
                                                 top_k,
                                                 out_top_entries);
#else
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
#endif
}

fwht_status_t simon32_exact_gpu_dl_pinned_coefficients(simon32_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint64_t* master_keys,
                                                        size_t key_count,
                                                        uint32_t input_difference,
                                                        uint32_t output_mask,
                                                        double* out_values,
                                                        double* out_rms,
                                                        int gpu_device) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwht_simon32_gpu_dl_pinned_coefficients(ctx,
                                                    rounds,
                                                    master_keys,
                                                    key_count,
                                                    input_difference,
                                                    output_mask,
                                                    out_values,
                                                    out_rms,
                                                    gpu_device);
#else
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
#endif
}
