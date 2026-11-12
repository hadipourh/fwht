#include "katan32_exact.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const uint8_t kKatan32ExactIr[KATAN32_EXACT_MAX_ROUNDS] = {
    1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0,
    0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1,
    0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1,
    1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1,
    1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0,
    0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0,
    0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 1, 0,
};

static const double kKatan32ExactNormalization = 1.0 / 4294967296.0;

static uint32_t katan32_exact_mask_bits(unsigned int bit_count) {
    return bit_count == 32u ? UINT32_MAX : ((UINT32_C(1) << bit_count) - 1u);
}

static unsigned int katan32_exact_lowest_set_bit_index(uint32_t value) {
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

static uint64_t katan32_exact_expand_zero_bit(uint64_t compressed_value,
                                               unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

static uint32_t katan32_exact_bit(uint32_t value, unsigned int bit_index) {
    return (value >> bit_index) & 1u;
}

static void katan32_exact_encrypt_round(const katan32_exact_key_t* schedule,
                                        unsigned int round_index,
                                        uint32_t* l1,
                                        uint32_t* l2) {
    const uint32_t fa = katan32_exact_bit(*l1, 12u) ^
                        katan32_exact_bit(*l1, 7u) ^
                        (katan32_exact_bit(*l1, 8u) & katan32_exact_bit(*l1, 5u)) ^
                        (katan32_exact_bit(*l1, 3u) & kKatan32ExactIr[round_index]) ^
                        schedule->round_key_bits[2u * round_index];
    const uint32_t fb = katan32_exact_bit(*l2, 18u) ^
                        katan32_exact_bit(*l2, 7u) ^
                        (katan32_exact_bit(*l2, 12u) & katan32_exact_bit(*l2, 10u)) ^
                        (katan32_exact_bit(*l2, 8u) & katan32_exact_bit(*l2, 3u)) ^
                        schedule->round_key_bits[2u * round_index + 1u];

    *l1 = ((*l1 << 1u) & katan32_exact_mask_bits(13u)) | fb;
    *l2 = ((*l2 << 1u) & katan32_exact_mask_bits(19u)) | fa;
}

static void katan32_exact_decrypt_round(const katan32_exact_key_t* schedule,
                                        unsigned int round_index,
                                        uint32_t* l1,
                                        uint32_t* l2) {
    const uint32_t next_l1 = *l1 & katan32_exact_mask_bits(13u);
    const uint32_t next_l2 = *l2 & katan32_exact_mask_bits(19u);
    const uint32_t prev_l1 = next_l1 >> 1u;
    const uint32_t prev_l2 = next_l2 >> 1u;
    const uint32_t prev_l1_high = (next_l2 & 1u) ^
                                  katan32_exact_bit(prev_l1, 7u) ^
                                  (katan32_exact_bit(prev_l1, 8u) & katan32_exact_bit(prev_l1, 5u)) ^
                                  (katan32_exact_bit(prev_l1, 3u) & kKatan32ExactIr[round_index]) ^
                                  schedule->round_key_bits[2u * round_index];
    const uint32_t prev_l2_high = (next_l1 & 1u) ^
                                  katan32_exact_bit(prev_l2, 7u) ^
                                  (katan32_exact_bit(prev_l2, 12u) & katan32_exact_bit(prev_l2, 10u)) ^
                                  (katan32_exact_bit(prev_l2, 8u) & katan32_exact_bit(prev_l2, 3u)) ^
                                  schedule->round_key_bits[2u * round_index + 1u];

    *l1 = prev_l1 | (prev_l1_high << 12u);
    *l2 = prev_l2 | (prev_l2_high << 18u);
}

static fwht_status_t katan32_exact_validate_schedule(const katan32_exact_key_t* schedule) {
    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!katan32_exact_round_window_supported(schedule->start_round, schedule->rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_exact_validate_full_length(size_t length) {
    const size_t domain_size = katan32_exact_domain_size();

    if (domain_size == 0u || length != domain_size) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t katan32_exact_transform_and_normalize(fwht_context_t* ctx,
                                                            double* spectrum,
                                                            size_t spectrum_length) {
    fwht_status_t status;
    long long index;

    status = ctx != NULL
        ? fwht_transform_f64(ctx, spectrum, spectrum_length)
        : fwht_f64(spectrum, spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= kKatan32ExactNormalization;
    }
    return FWHT_SUCCESS;
}

int katan32_exact_round_window_supported(unsigned int start_round, unsigned int rounds) {
    return rounds >= 1u && start_round < KATAN32_EXACT_MAX_ROUNDS &&
           rounds <= KATAN32_EXACT_MAX_ROUNDS - start_round;
}

int katan32_exact_init_key(katan32_exact_key_t* schedule,
                           const uint8_t master_key[KATAN32_EXACT_KEY_BYTES],
                           unsigned int start_round,
                           unsigned int rounds) {
    unsigned int index;

    if (schedule == NULL || master_key == NULL ||
        !katan32_exact_round_window_supported(start_round, rounds)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->start_round = start_round;
    schedule->rounds = rounds;
    for (index = 0u; index < KATAN32_EXACT_KEY_BITS; ++index) {
        schedule->round_key_bits[index] = (uint8_t)((master_key[index >> 3u] >> (index & 7u)) & 1u);
    }
    for (index = KATAN32_EXACT_KEY_BITS; index < KATAN32_EXACT_ROUND_KEY_BITS; ++index) {
        schedule->round_key_bits[index] = (uint8_t)(
            schedule->round_key_bits[index - 80u] ^
            schedule->round_key_bits[index - 61u] ^
            schedule->round_key_bits[index - 50u] ^
            schedule->round_key_bits[index - 13u]);
    }

    return 1;
}

uint32_t katan32_exact_encrypt_block(const katan32_exact_key_t* schedule, uint32_t plaintext) {
    uint32_t l1;
    uint32_t l2;
    unsigned int round_offset;

    if (katan32_exact_validate_schedule(schedule) != FWHT_SUCCESS) {
        return 0u;
    }

    l1 = plaintext >> 19u;
    l2 = plaintext & katan32_exact_mask_bits(19u);
    for (round_offset = 0u; round_offset < schedule->rounds; ++round_offset) {
        katan32_exact_encrypt_round(schedule, schedule->start_round + round_offset, &l1, &l2);
    }
    return (l1 << 19u) | l2;
}

uint32_t katan32_exact_decrypt_block(const katan32_exact_key_t* schedule, uint32_t ciphertext) {
    uint32_t l1;
    uint32_t l2;
    unsigned int round_offset;

    if (katan32_exact_validate_schedule(schedule) != FWHT_SUCCESS) {
        return 0u;
    }

    l1 = ciphertext >> 19u;
    l2 = ciphertext & katan32_exact_mask_bits(19u);
    for (round_offset = schedule->rounds; round_offset > 0u; --round_offset) {
        katan32_exact_decrypt_round(schedule,
                                    schedule->start_round + round_offset - 1u,
                                    &l1,
                                    &l2);
    }
    return (l1 << 19u) | l2;
}

fwht_status_t katan32_exact_cube_output_xor(const katan32_exact_key_t* schedule,
                                            uint32_t cube_base,
                                            uint32_t cube_mask,
                                            uint32_t* out_output_xor) {
    fwht_status_t status;
    uint32_t free_bits[KATAN32_EXACT_BLOCK_BITS];
    uint32_t remaining_mask = cube_mask;
    uint32_t output_xor = 0u;
    unsigned int cube_dimension = 0u;
    uint64_t cube_size;

    if (out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_schedule(schedule);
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
                    katan32_exact_lowest_set_bit_index((uint32_t)gray_code);
                plaintext ^= free_bits[bit_index];
                gray_code &= gray_code - 1u;
            }
            for (uint64_t cube_index = start; cube_index < end; ++cube_index) {
                partial_output_xor ^= katan32_exact_encrypt_block(schedule, plaintext);
                if (cube_index + 1u < end) {
                    const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                    const unsigned int bit_index = katan32_exact_lowest_set_bit_index(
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
            output_xor ^= katan32_exact_encrypt_block(schedule, plaintext);
            if (cube_index + 1u < cube_size) {
                const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                const unsigned int bit_index = katan32_exact_lowest_set_bit_index(
                    (uint32_t)(gray_code ^ next_gray_code));
                plaintext ^= free_bits[bit_index];
                gray_code = next_gray_code;
            }
        }
    }

    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_cube_output_histogram(const katan32_exact_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   double* out_histogram,
                                                   size_t histogram_length) {
    fwht_status_t status;
    const uint64_t cube_size = UINT64_C(1) << katan32_exact_hamming_weight(cube_mask);
    long long cube_index;

    if (out_histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = katan32_exact_validate_full_length(histogram_length);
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
        ciphertext = katan32_exact_encrypt_block(schedule, plaintext);
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        out_histogram[ciphertext] += 1.0;
    }
    return FWHT_SUCCESS;
}

unsigned int katan32_exact_hamming_weight(uint32_t value) {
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

int katan32_exact_has_hamming_weight_one_or_two(uint32_t value) {
    const unsigned int weight = katan32_exact_hamming_weight(value);

    return weight == 1u || weight == 2u;
}

size_t katan32_exact_hamming_weight_one_two_count(void) {
    return 32u + (32u * 31u) / 2u;
}

size_t katan32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity) {
    size_t index = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < KATAN32_EXACT_BLOCK_BITS; ++first_bit) {
        if (out_values != NULL && index < capacity) {
            out_values[index] = UINT32_C(1) << first_bit;
        }
        ++index;
    }

    for (first_bit = 0u; first_bit < KATAN32_EXACT_BLOCK_BITS; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < KATAN32_EXACT_BLOCK_BITS; ++second_bit) {
            if (out_values != NULL && index < capacity) {
                out_values[index] = (UINT32_C(1) << first_bit) | (UINT32_C(1) << second_bit);
            }
            ++index;
        }
    }

    return index;
}

size_t katan32_exact_domain_size(void) {
    if (sizeof(size_t) < sizeof(uint64_t)) {
        return 0u;
    }
    return ((size_t)1u) << KATAN32_EXACT_BLOCK_BITS;
}

size_t katan32_exact_required_codebook_bytes(void) {
    const size_t domain_size = katan32_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)) {
        return 0u;
    }
    return domain_size * sizeof(uint32_t);
}

size_t katan32_exact_required_spectrum_bytes(void) {
    const size_t domain_size = katan32_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)) {
        return 0u;
    }
    return domain_size * sizeof(double);
}

size_t katan32_exact_gpu_auxiliary_metadata_bytes(size_t selector_count) {
    const size_t domain_size = katan32_exact_domain_size();
    const size_t zero_words = (domain_size + 63u) / 64u;
    const size_t bytes_per_selector = 2u * domain_size + zero_words * sizeof(uint64_t);

    if (domain_size == 0u || selector_count > SIZE_MAX / bytes_per_selector) {
        return 0u;
    }
    return selector_count * bytes_per_selector;
}

size_t katan32_exact_gpu_auxiliary_reduction_bytes(size_t v2_top_k) {
    const size_t candidates_per_rank = (size_t)KATAN32_EXACT_GPU_AUX_REDUCTION_BLOCKS + 1u;
    size_t candidate_count;
    size_t candidate_bytes;

    if (v2_top_k == 0u || v2_top_k > SIZE_MAX / candidates_per_rank) {
        return 0u;
    }
    candidate_count = v2_top_k * candidates_per_rank;
    if (candidate_count > SIZE_MAX / KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES ||
        v2_top_k > (SIZE_MAX - candidate_count *
            KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES) / sizeof(uint32_t)) {
        return 0u;
    }
    candidate_bytes = candidate_count * KATAN32_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES;
    return candidate_bytes + v2_top_k * sizeof(uint32_t);
}

fwht_status_t katan32_exact_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                    uint32_t* codebook,
                                                    size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = katan32_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                    uint32_t* codebook,
                                                    size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = katan32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_fill_linear_input_truth_table(const katan32_exact_key_t* schedule,
                                                           uint32_t output_mask,
                                                           const uint32_t* forward_codebook,
                                                           double* truth_table,
                                                           size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = forward_codebook != NULL
            ? forward_codebook[(size_t)value]
            : katan32_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (katan32_exact_hamming_weight(output & output_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_fill_linear_output_truth_table(const katan32_exact_key_t* schedule,
                                                            uint32_t input_mask,
                                                            const uint32_t* inverse_codebook,
                                                            double* truth_table,
                                                            size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t input = inverse_codebook != NULL
            ? inverse_codebook[(size_t)value]
            : katan32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (katan32_exact_hamming_weight(input & input_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_linear_input_spectrum_from_output_mask(const katan32_exact_key_t* schedule,
                                                                    uint32_t output_mask,
                                                                    const uint32_t* forward_codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length) {
    fwht_status_t status = katan32_exact_fill_linear_input_truth_table(schedule,
                                                                        output_mask,
                                                                        forward_codebook,
                                                                        spectrum,
                                                                        spectrum_length);

    if (status != FWHT_SUCCESS) {
        return status;
    }
    return katan32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t katan32_exact_linear_output_spectrum_from_input_mask(const katan32_exact_key_t* schedule,
                                                                     uint32_t input_mask,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length) {
    fwht_status_t status = katan32_exact_fill_linear_output_truth_table(schedule,
                                                                         input_mask,
                                                                         inverse_codebook,
                                                                         spectrum,
                                                                         spectrum_length);

    if (status != FWHT_SUCCESS) {
        return status;
    }
    return katan32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t katan32_exact_fill_dl_output_histogram_from_input_difference(
    const katan32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = katan32_exact_lowest_set_bit_index(input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = katan32_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)input_difference;
            const uint32_t left = forward_codebook != NULL
                ? forward_codebook[(size_t)value]
                : katan32_exact_encrypt_block(schedule, (uint32_t)value);
            const uint32_t right = forward_codebook != NULL
                ? forward_codebook[(size_t)paired]
                : katan32_exact_encrypt_block(schedule, (uint32_t)paired);

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)(left ^ right)] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_fill_dl_input_histogram_from_output_difference(
    const katan32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = katan32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = katan32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (output_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = katan32_exact_lowest_set_bit_index(output_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = katan32_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)output_difference;
            const uint32_t left = inverse_codebook != NULL
                ? inverse_codebook[(size_t)value]
                : katan32_exact_decrypt_block(schedule, (uint32_t)value);
            const uint32_t right = inverse_codebook != NULL
                ? inverse_codebook[(size_t)paired]
                : katan32_exact_decrypt_block(schedule, (uint32_t)paired);

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)(left ^ right)] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t katan32_exact_dl_output_spectrum_from_input_difference(
    const katan32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = katan32_exact_fill_dl_output_histogram_from_input_difference(
        schedule, input_difference, forward_codebook, spectrum, spectrum_length);

    if (status != FWHT_SUCCESS) {
        return status;
    }
    return katan32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t katan32_exact_dl_input_spectrum_from_output_difference(
    const katan32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = katan32_exact_fill_dl_input_histogram_from_output_difference(
        schedule, output_difference, inverse_codebook, spectrum, spectrum_length);

    if (status != FWHT_SUCCESS) {
        return status;
    }
    return katan32_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

void katan32_exact_accumulate_squared_values(double* sum_squared,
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

void katan32_exact_finish_rms(double* out_rms,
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
extern fwht_status_t fwhtc_katan32_gpu_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
extern fwht_status_t fwhtc_katan32_gpu_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                              uint32_t* codebook,
                                                              size_t codebook_length,
                                                              int gpu_device);
extern fwht_status_t fwhtc_katan32_gpu_cube_output_xor(const katan32_exact_key_t* schedule,
                                                       uint32_t cube_base,
                                                       uint32_t cube_mask,
                                                       uint32_t* out_output_xor,
                                                       int gpu_device);
extern fwht_status_t fwhtc_katan32_gpu_cube_divisibility(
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
extern katan32_exact_gpu_context_t* fwhtc_katan32_gpu_context_create(size_t spectrum_length,
                                                                     size_t max_chunk_size,
                                                                     size_t max_top_k,
                                                                     int gpu_device);
extern void fwhtc_katan32_gpu_context_destroy(katan32_exact_gpu_context_t* ctx);
extern fwht_status_t fwhtc_katan32_gpu_linear_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_dl_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_linear_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_dl_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_linear_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_dl_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_katan32_gpu_auxiliary_chunk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    size_t tail_key_count,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);
extern fwht_status_t fwhtc_katan32_gpu_pinned_linear_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    int gpu_device);
extern fwht_status_t fwhtc_katan32_gpu_pinned_dl_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    int gpu_device);
#endif

fwht_status_t katan32_exact_gpu_build_forward_codebook(const katan32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_build_forward_codebook(schedule, codebook, codebook_length, gpu_device);
#else
    (void)schedule;
    (void)codebook;
    (void)codebook_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_build_inverse_codebook(const katan32_exact_key_t* schedule,
                                                        uint32_t* codebook,
                                                        size_t codebook_length,
                                                        int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_build_inverse_codebook(schedule, codebook, codebook_length, gpu_device);
#else
    (void)schedule;
    (void)codebook;
    (void)codebook_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_cube_output_xor(const katan32_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 uint32_t* out_output_xor,
                                                 int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_cube_output_xor(schedule,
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
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_cube_divisibility(schedules,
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

katan32_exact_gpu_context_t* katan32_exact_gpu_context_create(size_t spectrum_length,
                                                               size_t max_chunk_size,
                                                               size_t max_top_k,
                                                               int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_context_create(spectrum_length,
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

void katan32_exact_gpu_context_destroy(katan32_exact_gpu_context_t* ctx) {
#ifdef USE_CUDA
    fwhtc_katan32_gpu_context_destroy(ctx);
#else
    (void)ctx;
#endif
}

fwht_status_t katan32_exact_gpu_linear_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_linear_sweep_chunk_topk(ctx,
                                                     schedules,
                                                     key_count,
                                                     fixed_input_side,
                                                     fixed_masks,
                                                     mask_count,
                                                     top_k,
                                                     out_top_entries);
#else
    (void)ctx;
    (void)schedules;
    (void)key_count;
    (void)fixed_input_side;
    (void)fixed_masks;
    (void)mask_count;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_dl_sweep_chunk_topk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_dl_sweep_chunk_topk(ctx,
                                                 schedules,
                                                 key_count,
                                                 input_differences,
                                                 difference_count,
                                                 top_k,
                                                 out_top_entries);
#else
    (void)ctx;
    (void)schedules;
    (void)key_count;
    (void)input_differences;
    (void)difference_count;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_linear_discovery_chunk_stable(ctx,
                                                           schedules,
                                                           key_count,
                                                           fixed_input_side,
                                                           fixed_masks,
                                                           mask_count,
                                                           top_k,
                                                           out_top_entries);
#else
    (void)ctx;
    (void)schedules;
    (void)key_count;
    (void)fixed_input_side;
    (void)fixed_masks;
    (void)mask_count;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_stable(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_dl_discovery_chunk_stable(ctx,
                                                       schedules,
                                                       key_count,
                                                       input_differences,
                                                       difference_count,
                                                       top_k,
                                                       out_top_entries);
#else
    (void)ctx;
    (void)schedules;
    (void)key_count;
    (void)input_differences;
    (void)difference_count;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_linear_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_linear_discovery_chunk_lower_tail(
        ctx, schedules, key_count, fixed_input_side, fixed_masks, mask_count,
        tail_key_count, top_k, out_top_entries);
#else
    (void)ctx; (void)schedules; (void)key_count; (void)fixed_input_side;
    (void)fixed_masks; (void)mask_count; (void)tail_key_count; (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_dl_discovery_chunk_lower_tail(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    size_t tail_key_count,
    size_t top_k,
    katan32_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_dl_discovery_chunk_lower_tail(
        ctx, schedules, key_count, input_differences, difference_count,
        tail_key_count, top_k, out_top_entries);
#else
    (void)ctx; (void)schedules; (void)key_count; (void)input_differences;
    (void)difference_count; (void)tail_key_count; (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

static fwht_status_t katan32_exact_gpu_auxiliary_chunk(
    katan32_exact_gpu_context_t* ctx,
    const katan32_exact_key_t* schedules,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    size_t tail_key_count,
    katan32_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    katan32_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_auxiliary_chunk(ctx,
                                             schedules,
                                             key_count,
                                             fixed_input_side,
                                             selectors,
                                             selector_count,
                                             top_k,
                                             differential_linear,
                                             primary_mode,
                                             tail_key_count,
                                             out_top_entries,
                                             out_zero_survivors,
                                             zero_words_per_selector,
                                             v2_top_k,
                                             out_v2_entries,
                                             out_v2_counts);
#else
    (void)ctx;
    (void)schedules;
    (void)key_count;
    (void)fixed_input_side;
    (void)selectors;
    (void)selector_count;
    (void)top_k;
    (void)differential_linear;
    (void)primary_mode;
    (void)tail_key_count;
    (void)out_top_entries;
    (void)out_zero_survivors;
    (void)zero_words_per_selector;
    (void)v2_top_k;
    (void)out_v2_entries;
    (void)out_v2_counts;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, fixed_input_side,
                                              fixed_masks, mask_count, top_k, 0, 0, 0u,
                                              out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, 0,
                                              input_differences, difference_count, top_k, 1, 0, 0u,
                                              out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, fixed_input_side,
                                              fixed_masks, mask_count, top_k, 0, 1, 0u,
                                              out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, 0,
                                              input_differences, difference_count, top_k, 1, 1, 0u,
                                              out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, fixed_input_side,
                                              fixed_masks, mask_count, top_k, 0, 2, tail_key_count,
                                              out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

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
    size_t* out_v2_counts) {
    return katan32_exact_gpu_auxiliary_chunk(ctx, schedules, key_count, 0,
                                              input_differences, difference_count, top_k, 1, 2,
                                              tail_key_count, out_top_entries, out_zero_survivors,
                                              zero_words_per_selector, v2_top_k,
                                              out_v2_entries, out_v2_counts);
}

fwht_status_t katan32_exact_gpu_pinned_linear_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_pinned_linear_coefficients(schedules,
                                                        key_count,
                                                        input_mask,
                                                        output_mask,
                                                        out_values,
                                                        gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)input_mask;
    (void)output_mask;
    (void)out_values;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t katan32_exact_gpu_pinned_dl_coefficients(
    const katan32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_katan32_gpu_pinned_dl_coefficients(schedules,
                                                    key_count,
                                                    input_difference,
                                                    output_mask,
                                                    out_values,
                                                    gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)input_difference;
    (void)output_mask;
    (void)out_values;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}
