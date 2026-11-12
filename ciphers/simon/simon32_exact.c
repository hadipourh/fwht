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

int simon32_exact_init_key_window(simon32_exact_key_t* schedule,
                                  const uint8_t master_key[SIMON32_EXACT_KEY_BYTES],
                                  unsigned int start_round,
                                  unsigned int rounds) {
    simon32_exact_key_t full_schedule;

    if (schedule == NULL || master_key == NULL ||
        !simon32_exact_rounds_supported(rounds) ||
        start_round > SIMON32_EXACT_MAX_ROUNDS - rounds ||
        !simon32_exact_init_key(&full_schedule, master_key, start_round + rounds)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->rounds = rounds;
    memcpy(schedule->round_keys,
           full_schedule.round_keys + start_round,
           rounds * sizeof(schedule->round_keys[0]));
    return 1;
}

int simon32_exact_init_key_window_le64(simon32_exact_key_t* schedule,
                                       uint64_t master_key,
                                       unsigned int start_round,
                                       unsigned int rounds) {
    uint8_t master_key_bytes[SIMON32_EXACT_KEY_BYTES];
    unsigned int index;

    for (index = 0; index < SIMON32_EXACT_KEY_BYTES; ++index) {
        master_key_bytes[index] = (uint8_t)((master_key >> (8u * index)) & 0xFFu);
    }
    return simon32_exact_init_key_window(schedule, master_key_bytes, start_round, rounds);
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

fwht_status_t simon32_exact_cube_output_xor(const simon32_exact_key_t* schedule,
                                            uint32_t cube_base,
                                            uint32_t cube_mask,
                                            uint32_t* out_output_xor) {
    fwht_status_t status;
    uint32_t free_bits[SIMON32_EXACT_BLOCK_BITS];
    uint32_t remaining_mask = cube_mask;
    uint32_t output_xor = 0u;
    unsigned int cube_dimension = 0u;
    uint64_t cube_size;

    if (out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if ((cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    while (remaining_mask != 0u) {
        free_bits[cube_dimension++] = remaining_mask & (~remaining_mask + 1u);
        remaining_mask &= remaining_mask - 1u;
    }
    cube_size = UINT64_C(1) << cube_dimension;

#ifdef _OPENMP
    if (cube_size >= UINT64_C(1) << 16u) {
        #pragma omp parallel
        {
            const unsigned int thread_index = (unsigned int)omp_get_thread_num();
            const unsigned int thread_count = (unsigned int)omp_get_num_threads();
            const uint64_t start = cube_size * thread_index / thread_count;
            const uint64_t end = cube_size * (thread_index + 1u) / thread_count;
            uint64_t gray_code = start ^ (start >> 1u);
            uint32_t plaintext = cube_base;
            uint32_t partial_output_xor = 0u;

            while (gray_code != 0u) {
                const unsigned int bit_index =
                    simon32_exact_lowest_set_bit_index((uint32_t)gray_code);
                plaintext ^= free_bits[bit_index];
                gray_code &= gray_code - 1u;
            }
            for (uint64_t cube_index = start; cube_index < end; ++cube_index) {
                partial_output_xor ^= simon32_exact_encrypt_block(schedule, plaintext);
                if (cube_index + 1u < end) {
                    const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                    const unsigned int bit_index = simon32_exact_lowest_set_bit_index(
                        (uint32_t)((cube_index ^ (cube_index >> 1u)) ^ next_gray_code));
                    plaintext ^= free_bits[bit_index];
                }
            }

            #pragma omp critical
            output_xor ^= partial_output_xor;
        }
    } else
#endif
    {
        uint64_t gray_code = 0u;
        uint32_t plaintext = cube_base;
        uint64_t cube_index;

        for (cube_index = 0u; cube_index < cube_size; ++cube_index) {
            output_xor ^= simon32_exact_encrypt_block(schedule, plaintext);
            if (cube_index + 1u < cube_size) {
                const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                const unsigned int bit_index = simon32_exact_lowest_set_bit_index(
                    (uint32_t)(gray_code ^ next_gray_code));
                plaintext ^= free_bits[bit_index];
                gray_code = next_gray_code;
            }
        }
    }

    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t simon32_exact_cube_output_histogram(const simon32_exact_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   double* out_histogram,
                                                   size_t histogram_length) {
    fwht_status_t status;
    const uint64_t cube_size = UINT64_C(1) << simon32_exact_hamming_weight(cube_mask);
    long long cube_index;

    if (out_histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = simon32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = simon32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS || (cube_base & cube_mask) != 0u) {
        return status == FWHT_SUCCESS ? FWHT_ERROR_INVALID_ARGUMENT : status;
    }

    memset(out_histogram, 0, histogram_length * sizeof(*out_histogram));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= UINT64_C(1) << 16u)
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        uint64_t compressed_index = (uint64_t)cube_index;
        uint32_t remaining_mask = cube_mask;
        uint32_t plaintext = cube_base;
        uint32_t ciphertext;

        while (remaining_mask != 0u) {
            const uint32_t free_bit = remaining_mask & (~remaining_mask + 1u);

            if ((compressed_index & UINT64_C(1)) != 0u) {
                plaintext |= free_bit;
            }
            compressed_index >>= 1u;
            remaining_mask &= remaining_mask - 1u;
        }
        ciphertext = simon32_exact_encrypt_block(schedule, plaintext);
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        out_histogram[ciphertext] += 1.0;
    }
    return FWHT_SUCCESS;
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

fwht_status_t simon32_exact_fill_boomerang_linear_error_histogram(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t output_difference,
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
    if (input_difference == 0u || output_difference == 0u) {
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
            const uint64_t left_plaintext =
                simon32_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t right_plaintext = left_plaintext ^ (uint64_t)input_difference;
            const uint32_t left_ciphertext = (forward_codebook != NULL)
                ? forward_codebook[(size_t)left_plaintext]
                : simon32_exact_encrypt_block(schedule, (uint32_t)left_plaintext);
            const uint32_t right_ciphertext = (forward_codebook != NULL)
                ? forward_codebook[(size_t)right_plaintext]
                : simon32_exact_encrypt_block(schedule, (uint32_t)right_plaintext);
            const uint32_t returned_left = simon32_exact_decrypt_block(
                schedule, left_ciphertext ^ output_difference);
            const uint32_t returned_right = simon32_exact_decrypt_block(
                schedule, right_ciphertext ^ output_difference);
            const uint32_t error = returned_left ^ returned_right ^ input_difference;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)error] += 2.0;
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
extern fwht_status_t fwhtc_simon32_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_build_inverse_codebook(const simon32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_cube_output_xor(const simon32_exact_key_t* schedule,
                                                       uint32_t cube_base,
                                                       uint32_t cube_mask,
                                                       uint32_t* out_output_xor,
                                                       int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_dl_output_spectrum_from_input_difference(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_dl_window_topk(
    const simon32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_cube_divisibility(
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
#endif

fwht_status_t simon32_exact_gpu_build_forward_codebook(const simon32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_simon32_gpu_build_forward_codebook(schedule, codebook, codebook_length, gpu_device);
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
    return fwhtc_simon32_gpu_build_inverse_codebook(schedule, codebook, codebook_length, gpu_device);
#else
    (void)schedule;
    (void)codebook;
    (void)codebook_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t simon32_exact_gpu_cube_output_xor(const simon32_exact_key_t* schedule,
                                                uint32_t cube_base,
                                                uint32_t cube_mask,
                                                uint32_t* out_output_xor,
                                                int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_simon32_gpu_cube_output_xor(schedule,
                                             cube_base,
                                             cube_mask,
                                             out_output_xor,
                                             gpu_device);
#else
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)out_output_xor;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_simon32_gpu_cube_divisibility(schedules,
                                              key_count,
                                              cube_base,
                                              cube_mask,
                                              track_count_v2,
                                              track_zero_counts,
                                              out_min_count_v2,
                                              out_key_count_at_min_v2,
                                              out_zero_count_survivors,
                                              zero_count_survivor_words,
                                              out_output_xors,
                                              gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)cube_base;
    (void)cube_mask;
    (void)track_count_v2;
    (void)track_zero_counts;
    (void)out_min_count_v2;
    (void)out_key_count_at_min_v2;
    (void)out_zero_count_survivors;
    (void)zero_count_survivor_words;
    (void)out_output_xors;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t simon32_exact_gpu_dl_output_spectrum_from_input_difference(
    const simon32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_simon32_gpu_dl_output_spectrum_from_input_difference(schedule,
                                                                      input_difference,
                                                                      use_codebook,
                                                                      spectrum,
                                                                      spectrum_length,
                                                                      gpu_device);
#else
    (void)schedule;
    (void)input_difference;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t simon32_exact_gpu_dl_window_topk(
    const simon32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    simon32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_simon32_gpu_dl_window_topk(schedules,
                                           key_count,
                                           input_difference,
                                           use_codebook,
                                           discovery_mode,
                                           top_k,
                                           out_top_entries,
                                           gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)input_difference;
    (void)use_codebook;
    (void)discovery_mode;
    (void)top_k;
    (void)out_top_entries;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
extern simon32_exact_gpu_context_t* fwhtc_simon32_gpu_context_create(size_t spectrum_length,
                                                                     size_t max_chunk_size,
                                                                     size_t max_top_k,
                                                                     int gpu_device);
extern void fwhtc_simon32_gpu_context_destroy(simon32_exact_gpu_context_t* ctx);
extern fwht_status_t fwhtc_simon32_gpu_linear_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                               unsigned int rounds,
                                                               const uint64_t* master_keys,
                                                               size_t key_count,
                                                               int fixed_input_side,
                                                               const uint32_t* fixed_masks,
                                                               size_t mask_count,
                                                               int use_codebook,
                                                               size_t top_k,
                                                               simon32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_simon32_gpu_dl_sweep_chunk_topk(simon32_exact_gpu_context_t* ctx,
                                                           unsigned int rounds,
                                                           const uint64_t* master_keys,
                                                           size_t key_count,
                                                           const uint32_t* input_differences,
                                                           size_t difference_count,
                                                           int use_codebook,
                                                           size_t top_k,
                                                           simon32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_simon32_gpu_boomerang_linear_sweep_chunk_topk(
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
extern fwht_status_t fwhtc_simon32_gpu_linear_sweep_chunk_aux(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_sweep_chunk_aux(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_sweep_chunk_aux_ddt(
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
extern size_t fwhtc_simon32_gpu_auxiliary_temporary_bytes(size_t selector_count,
                                                          size_t v2_top_k);
extern fwht_status_t fwhtc_simon32_gpu_linear_discovery_chunk_stable(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_discovery_chunk_stable(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_simon32_gpu_linear_discovery_chunk_lower_tail(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_discovery_chunk_lower_tail(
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
extern fwht_status_t fwhtc_simon32_gpu_linear_sweep_chunk_aux_lower_tail(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_sweep_chunk_aux_lower_tail(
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
extern fwht_status_t fwhtc_simon32_gpu_dl_pinned_coefficients(simon32_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint64_t* master_keys,
                                                              size_t key_count,
                                                              uint32_t input_difference,
                                                              uint32_t output_mask,
                                                              double* out_values,
                                                              double* out_rms,
                                                              int gpu_device);
extern fwht_status_t fwhtc_simon32_gpu_linear_pinned_correlations(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    uint32_t input_mask,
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
    return fwhtc_simon32_gpu_context_create(spectrum_length,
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
    fwhtc_simon32_gpu_context_destroy(ctx);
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
    return fwhtc_simon32_gpu_linear_sweep_chunk_topk(ctx,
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
    return fwhtc_simon32_gpu_dl_sweep_chunk_topk(ctx,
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
    simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_boomerang_linear_sweep_chunk_topk(
        ctx, rounds, master_keys, key_count, input_differences, output_differences,
        pair_count, use_codebook, discovery_mode, top_k, out_top_entries);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_differences;
    (void)output_differences;
    (void)pair_count;
    (void)use_codebook;
    (void)discovery_mode;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_v2_entry_t* out_v2_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_linear_sweep_chunk_aux(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, discovery_mode, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count; (void)fixed_input_side;
    (void)fixed_masks; (void)mask_count; (void)use_codebook; (void)discovery_mode;
    (void)top_k; (void)out_top_entries; (void)out_zero_survivors;
    (void)zero_words_per_selector; (void)v2_top_k; (void)out_v2_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_v2_entry_t* out_v2_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_dl_sweep_chunk_aux(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, discovery_mode, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count;
    (void)input_differences; (void)difference_count; (void)use_codebook;
    (void)discovery_mode; (void)top_k; (void)out_top_entries;
    (void)out_zero_survivors; (void)zero_words_per_selector; (void)v2_top_k;
    (void)out_v2_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_gpu_dl_histogram_mode_t histogram_mode) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_dl_sweep_chunk_aux_ddt(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, discovery_mode, tail_key_count, top_k, out_top_entries,
        out_zero_survivors, zero_words_per_selector, v2_top_k, out_v2_entries,
        track_ddt_v2, track_ddt_zero, ddt_top_k, out_ddt_v2_entries,
        out_ddt_zero_entries, out_ddt_zero_counts, histogram_mode);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count; (void)input_differences;
    (void)difference_count; (void)use_codebook; (void)discovery_mode; (void)tail_key_count;
    (void)top_k; (void)out_top_entries; (void)out_zero_survivors;
    (void)zero_words_per_selector; (void)v2_top_k; (void)out_v2_entries;
    (void)track_ddt_v2; (void)track_ddt_zero; (void)ddt_top_k;
    (void)out_ddt_v2_entries; (void)out_ddt_zero_entries; (void)out_ddt_zero_counts;
    (void)histogram_mode;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

size_t simon32_exact_gpu_auxiliary_temporary_bytes(size_t selector_count, size_t v2_top_k) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_auxiliary_temporary_bytes(selector_count, v2_top_k);
#else
    (void)selector_count;
    (void)v2_top_k;
    return 0u;
#endif
}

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
    simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_linear_discovery_chunk_stable(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, top_k, out_top_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count; (void)fixed_input_side;
    (void)fixed_masks; (void)mask_count; (void)use_codebook; (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t simon32_exact_gpu_dl_discovery_chunk_stable(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_dl_discovery_chunk_stable(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, top_k, out_top_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count;
    (void)input_differences; (void)difference_count; (void)use_codebook;
    (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_linear_discovery_chunk_lower_tail(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, tail_key_count, top_k, out_top_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count; (void)fixed_input_side;
    (void)fixed_masks; (void)mask_count; (void)use_codebook; (void)tail_key_count;
    (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_top_entry_t* out_top_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_dl_discovery_chunk_lower_tail(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, tail_key_count, top_k, out_top_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count;
    (void)input_differences; (void)difference_count; (void)use_codebook;
    (void)tail_key_count; (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_v2_entry_t* out_v2_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_linear_sweep_chunk_aux_lower_tail(
        ctx, rounds, master_keys, key_count, fixed_input_side, fixed_masks, mask_count,
        use_codebook, tail_key_count, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count; (void)fixed_input_side;
    (void)fixed_masks; (void)mask_count; (void)use_codebook; (void)tail_key_count;
    (void)top_k; (void)out_top_entries; (void)out_zero_survivors;
    (void)zero_words_per_selector; (void)v2_top_k; (void)out_v2_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    simon32_exact_v2_entry_t* out_v2_entries) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_dl_sweep_chunk_aux_lower_tail(
        ctx, rounds, master_keys, key_count, input_differences, difference_count,
        use_codebook, tail_key_count, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries);
#else
    (void)ctx; (void)rounds; (void)master_keys; (void)key_count;
    (void)input_differences; (void)difference_count; (void)use_codebook;
    (void)tail_key_count; (void)top_k; (void)out_top_entries;
    (void)out_zero_survivors; (void)zero_words_per_selector; (void)v2_top_k;
    (void)out_v2_entries;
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
    return fwhtc_simon32_gpu_dl_pinned_coefficients(ctx,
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

fwht_status_t simon32_exact_gpu_linear_pinned_correlations(
    simon32_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint64_t* master_keys,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device) {
#if defined(USE_CUDA) && defined(FWHT_SIMON32_GPU_IMPLEMENTATION)
    return fwhtc_simon32_gpu_linear_pinned_correlations(
        ctx, rounds, master_keys, key_count, input_mask, output_mask,
        out_values, out_rms, gpu_device);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_mask;
    (void)output_mask;
    (void)out_values;
    (void)out_rms;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}
