#include "rc532_exact.h"

#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define RC532_EXACT_P16 UINT16_C(0xb7e1)
#define RC532_EXACT_Q16 UINT16_C(0x9e37)

enum {
    RC532_EXACT_MAX_KEY_WORDS =
        (RC532_EXACT_MAX_KEY_BYTES + sizeof(uint16_t) - 1u) / sizeof(uint16_t)
};

static uint16_t rotl16(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u ? value : (uint16_t)((value << amount) | (value >> (16u - amount)));
}

static uint16_t rotr16(uint16_t value, unsigned int amount) {
    amount &= 15u;
    return amount == 0u ? value : (uint16_t)((value >> amount) | (value << (16u - amount)));
}

static int schedule_valid(const rc532_exact_key_t* schedule) {
    return schedule != NULL && rc532_exact_round_window_half_supported(schedule->total_rounds,
                                                                         schedule->offset,
                                                                         schedule->rounds,
                                                                         schedule->final_half_round);
}

static fwht_status_t validate_analysis(const rc532_exact_key_t* schedule, size_t length) {
    if (!schedule_valid(schedule)) return FWHT_ERROR_INVALID_ARGUMENT;
    return length == rc532_exact_analysis_domain_size() ? FWHT_SUCCESS : FWHT_ERROR_INVALID_SIZE;
}

static unsigned int lowest_set_bit(uint32_t value) {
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

static uint64_t expand_zero_bit(uint64_t compressed, unsigned int zero_bit) {
    const uint64_t lower_mask = zero_bit == 0u ? 0u : (UINT64_C(1) << zero_bit) - 1u;
    return (compressed & lower_mask) | ((compressed & ~lower_mask) << 1u);
}

static uint32_t cube_input(uint64_t cube_index, uint32_t cube_base, uint32_t cube_mask) {
    uint32_t input = cube_base;
    while (cube_mask != 0u) {
        const uint32_t free_bit = cube_mask & (~cube_mask + 1u);
        if ((cube_index & UINT64_C(1)) != 0u) input |= free_bit;
        cube_index >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return input;
}

static fwht_status_t transform_normalize(fwht_context_t* ctx, double* spectrum, size_t length) {
    fwht_status_t status = ctx == NULL ? fwht_f64(spectrum, length)
                                       : fwht_transform_f64(ctx, spectrum, length);
    long long index;
    if (status != FWHT_SUCCESS) return status;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        spectrum[(size_t)index] *= 1.0 / 4294967296.0;
    }
    return FWHT_SUCCESS;
}

int rc532_exact_rounds_supported(unsigned int total_rounds) {
    return total_rounds >= 1u && total_rounds <= RC532_EXACT_MAX_ROUNDS;
}

int rc532_exact_round_window_supported(unsigned int total_rounds,
                                       unsigned int offset,
                                       unsigned int rounds) {
    return rc532_exact_round_window_half_supported(total_rounds, offset, rounds, 0u);
}

int rc532_exact_round_window_half_supported(unsigned int total_rounds,
                                            unsigned int offset,
                                            unsigned int rounds,
                                            unsigned int final_half_round) {
    if (!rc532_exact_rounds_supported(total_rounds) || rounds == 0u) return 0;
    if (final_half_round > 1u) return 0;
    if (offset == 0u) {
        return rounds <= total_rounds && (!final_half_round || rounds < total_rounds);
    }
    return offset <= total_rounds && rounds <= total_rounds - offset + 1u &&
           (!final_half_round || rounds < total_rounds - offset + 1u);
}

int rc532_exact_init_key_bytes(rc532_exact_key_t* schedule,
                               const uint8_t* master_key,
                               size_t master_key_length,
                               unsigned int total_rounds) {
    uint16_t key_words[RC532_EXACT_MAX_KEY_WORDS] = {0};
    const unsigned int subkey_count = 2u * (total_rounds + 1u);
    const unsigned int key_word_count = master_key_length == 0u ? 1u :
        (unsigned int)((master_key_length + sizeof(uint16_t) - 1u) / sizeof(uint16_t));
    const unsigned int mix_count = 3u * (subkey_count > key_word_count ? subkey_count : key_word_count);
    unsigned int index;
    unsigned int key_index = 0u;
    uint16_t a = 0u;
    uint16_t b = 0u;

    if (schedule == NULL || master_key_length > RC532_EXACT_MAX_KEY_BYTES ||
        (master_key_length != 0u && master_key == NULL) ||
        !rc532_exact_rounds_supported(total_rounds)) return 0;
    for (index = 0u; index < master_key_length; ++index) {
        key_words[index / sizeof(uint16_t)] |=
            (uint16_t)master_key[index] << (8u * (index % sizeof(uint16_t)));
    }
    memset(schedule, 0, sizeof(*schedule));
    schedule->subkeys[0] = RC532_EXACT_P16;
    for (index = 1u; index < subkey_count; ++index) {
        schedule->subkeys[index] = (uint16_t)(schedule->subkeys[index - 1u] + RC532_EXACT_Q16);
    }
    for (index = 0u; index < mix_count; ++index) {
        const unsigned int subkey_index = index % subkey_count;
        a = schedule->subkeys[subkey_index] = rotl16(
            (uint16_t)(schedule->subkeys[subkey_index] + a + b), 3u);
        b = key_words[key_index] = rotl16((uint16_t)(key_words[key_index] + a + b),
                                           (unsigned int)a + b);
        key_index = (key_index + 1u) % key_word_count;
    }
    schedule->total_rounds = total_rounds;
    schedule->rounds = total_rounds;
    return 1;
}

int rc532_exact_init_key(rc532_exact_key_t* schedule,
                         const uint8_t master_key[RC532_EXACT_KEY_BYTES],
                         unsigned int total_rounds) {
    return rc532_exact_init_key_bytes(schedule, master_key, RC532_EXACT_KEY_BYTES, total_rounds);
}

int rc532_exact_set_round_window(rc532_exact_key_t* schedule,
                                  unsigned int offset,
                                  unsigned int rounds) {
    return rc532_exact_set_round_window_half(schedule, offset, rounds, 0u);
}

int rc532_exact_set_round_window_half(rc532_exact_key_t* schedule,
                                       unsigned int offset,
                                       unsigned int rounds,
                                       unsigned int final_half_round) {
    if (schedule == NULL || !rc532_exact_round_window_half_supported(
            schedule->total_rounds, offset, rounds, final_half_round)) {
        return 0;
    }
    schedule->offset = offset;
    schedule->rounds = rounds;
    schedule->final_half_round = final_half_round;
    return 1;
}

uint32_t rc532_exact_encrypt_block(const rc532_exact_key_t* schedule, uint32_t plaintext) {
    uint16_t a;
    uint16_t b;
    unsigned int round_index;
    const unsigned int round_end = schedule == NULL || schedule->offset == 0u
        ? 0u : schedule->offset + schedule->rounds;
    if (!schedule_valid(schedule)) return 0u;
    a = (uint16_t)plaintext;
    b = (uint16_t)(plaintext >> RC532_EXACT_WORD_BITS);
    round_index = schedule->offset;
    if (round_index == 0u) {
        a = (uint16_t)(a + schedule->subkeys[0]);
        b = (uint16_t)(b + schedule->subkeys[1]);
        round_index = 1u;
    }
    for (; round_index < (schedule->offset == 0u ? schedule->rounds + 1u : round_end);
         ++round_index) {
        a = (uint16_t)(rotl16((uint16_t)(a ^ b), b) + schedule->subkeys[2u * round_index]);
        b = (uint16_t)(rotl16((uint16_t)(b ^ a), a) + schedule->subkeys[2u * round_index + 1u]);
    }
    if (schedule->final_half_round != 0u) {
        a = (uint16_t)(rotl16((uint16_t)(a ^ b), b) + schedule->subkeys[2u * round_index]);
    }
    return (uint32_t)a | ((uint32_t)b << RC532_EXACT_WORD_BITS);
}

uint32_t rc532_exact_decrypt_block(const rc532_exact_key_t* schedule, uint32_t ciphertext) {
    uint16_t a;
    uint16_t b;
    unsigned int round_index;
    if (!schedule_valid(schedule)) return 0u;
    a = (uint16_t)ciphertext;
    b = (uint16_t)(ciphertext >> RC532_EXACT_WORD_BITS);
    round_index = schedule->offset == 0u ? schedule->rounds + 1u
                                         : schedule->offset + schedule->rounds;
    if (schedule->final_half_round != 0u) {
        a = (uint16_t)(rotr16((uint16_t)(a - schedule->subkeys[2u * round_index]), b) ^ b);
    }
    while (round_index > (schedule->offset == 0u ? 1u : schedule->offset)) {
        --round_index;
        b = (uint16_t)(rotr16((uint16_t)(b - schedule->subkeys[2u * round_index + 1u]), a) ^ a);
        a = (uint16_t)(rotr16((uint16_t)(a - schedule->subkeys[2u * round_index]), b) ^ b);
    }
    if (schedule->offset == 0u) {
        b = (uint16_t)(b - schedule->subkeys[1]);
        a = (uint16_t)(a - schedule->subkeys[0]);
    }
    return (uint32_t)a | ((uint32_t)b << RC532_EXACT_WORD_BITS);
}

unsigned int rc532_exact_hamming_weight(uint32_t value) {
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

size_t rc532_exact_analysis_domain_size(void) {
    return sizeof(size_t) < sizeof(uint64_t) ? 0u : ((size_t)1u << RC532_EXACT_BLOCK_BITS);
}

size_t rc532_exact_required_codebook_bytes(void) {
    const size_t domain_size = rc532_exact_analysis_domain_size();
    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)
        ? 0u : domain_size * sizeof(uint32_t);
}

size_t rc532_exact_required_spectrum_bytes(void) {
    const size_t domain_size = rc532_exact_analysis_domain_size();
    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)
        ? 0u : domain_size * sizeof(double);
}

fwht_status_t rc532_exact_build_codebook(const rc532_exact_key_t* schedule,
                                         uint32_t* codebook,
                                         size_t codebook_length) {
    fwht_status_t status;
    long long value;
    if (codebook == NULL) return FWHT_ERROR_NULL_POINTER;
    status = validate_analysis(schedule, codebook_length);
    if (status != FWHT_SUCCESS) return status;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = rc532_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_fill_linear_input_truth_table(const rc532_exact_key_t* schedule,
                                                         uint32_t output_mask,
                                                         const uint32_t* codebook,
                                                         double* truth_table,
                                                         size_t truth_table_length) {
    fwht_status_t status;
    long long value;
    if (truth_table == NULL) return FWHT_ERROR_NULL_POINTER;
    status = validate_analysis(schedule, truth_table_length);
    if (status != FWHT_SUCCESS) return status;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = codebook == NULL ?
            rc532_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value) : codebook[(size_t)value];
        truth_table[(size_t)value] = (rc532_exact_hamming_weight(output & output_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_fill_linear_output_histogram(const rc532_exact_key_t* schedule,
                                                        uint32_t input_mask,
                                                        const uint32_t* codebook,
                                                        double* histogram,
                                                        size_t histogram_length) {
    fwht_status_t status;
    long long value;
    if (histogram == NULL) return FWHT_ERROR_NULL_POINTER;
    status = validate_analysis(schedule, histogram_length);
    if (status != FWHT_SUCCESS) return status;
    memset(histogram, 0, histogram_length * sizeof(*histogram));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (histogram_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)histogram_length; ++value) {
        const uint32_t input = (uint32_t)(uint64_t)value;
        const uint32_t output = codebook == NULL ? rc532_exact_encrypt_block(schedule, input)
                                                  : codebook[(size_t)value];
        const double sign = (rc532_exact_hamming_weight(input & input_mask) & 1u) ? -1.0 : 1.0;
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        histogram[output] += sign;
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_linear_input_spectrum_from_output_mask(const rc532_exact_key_t* schedule,
                                                                  uint32_t output_mask,
                                                                  const uint32_t* codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_linear_input_truth_table(schedule, output_mask, codebook,
                                                                      spectrum, spectrum_length);
    return status == FWHT_SUCCESS ? transform_normalize(ctx, spectrum, spectrum_length) : status;
}

fwht_status_t rc532_exact_linear_output_spectrum_from_input_mask(const rc532_exact_key_t* schedule,
                                                                  uint32_t input_mask,
                                                                  const uint32_t* codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_linear_output_histogram(schedule, input_mask, codebook,
                                                                     spectrum, spectrum_length);
    return status == FWHT_SUCCESS ? transform_normalize(ctx, spectrum, spectrum_length) : status;
}

fwht_status_t rc532_exact_linear_pinned_correlation(const rc532_exact_key_t* schedule,
                                                     uint32_t input_mask,
                                                     uint32_t output_mask,
                                                     double* out_correlation) {
    const long long domain_size = INT64_C(4294967296);
    long long input;
    long long accumulation = 0;

    if (out_correlation == NULL) return FWHT_ERROR_NULL_POINTER;
    if (!schedule_valid(schedule)) return FWHT_ERROR_INVALID_ARGUMENT;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:accumulation) schedule(static)
#endif
    for (input = 0; input < domain_size; ++input) {
        const uint32_t input32 = (uint32_t)(uint64_t)input;
        const uint32_t output = rc532_exact_encrypt_block(schedule, input32);
        const uint32_t parity = rc532_exact_hamming_weight(input32 & input_mask) ^
            rc532_exact_hamming_weight(output & output_mask);

        accumulation += (parity & 1u) != 0u ? -1LL : 1LL;
    }
    *out_correlation = (double)accumulation / (double)domain_size;
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_fill_dl_output_histogram(const rc532_exact_key_t* schedule,
                                                    uint32_t input_difference,
                                                    const uint32_t* codebook,
                                                    double* histogram,
                                                    size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_size = (uint64_t)histogram_length;
    long long pair_index;
    if (histogram == NULL) return FWHT_ERROR_NULL_POINTER;
    status = validate_analysis(schedule, histogram_length);
    if (status != FWHT_SUCCESS) return status;
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_size;
        return FWHT_SUCCESS;
    }
    {
        const unsigned int split_bit = lowest_set_bit(input_difference);
        const long long pair_count = (long long)(domain_size >> 1u);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t input = expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = input ^ input_difference;
            const uint32_t left = codebook == NULL ? rc532_exact_encrypt_block(schedule, (uint32_t)input)
                                                    : codebook[(size_t)input];
            const uint32_t right = codebook == NULL ? rc532_exact_encrypt_block(schedule, (uint32_t)paired)
                                                     : codebook[(size_t)paired];
#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[left ^ right] += 2.0;
        }
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_dl_output_spectrum_from_input_difference(const rc532_exact_key_t* schedule,
                                                                    uint32_t input_difference,
                                                                    const uint32_t* codebook,
                                                                    fwht_context_t* ctx,
                                                                    double* spectrum,
                                                                    size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_dl_output_histogram(schedule, input_difference, codebook,
                                                                 spectrum, spectrum_length);
    return status == FWHT_SUCCESS ? transform_normalize(ctx, spectrum, spectrum_length) : status;
}

fwht_status_t rc532_exact_dl_pinned_coefficient(const rc532_exact_key_t* schedule,
                                                 uint32_t input_difference,
                                                 uint32_t output_mask,
                                                 double* out_coefficient) {
    const long long pair_count = INT64_C(2147483648);
    long long pair_index;
    long long accumulation = 0;
    unsigned int split_bit;

    if (out_coefficient == NULL) return FWHT_ERROR_NULL_POINTER;
    if (!schedule_valid(schedule)) return FWHT_ERROR_INVALID_ARGUMENT;
    if (input_difference == 0u) {
        *out_coefficient = 1.0;
        return FWHT_SUCCESS;
    }

    split_bit = lowest_set_bit(input_difference);
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:accumulation) schedule(static)
#endif
    for (pair_index = 0; pair_index < pair_count; ++pair_index) {
        const uint64_t input = expand_zero_bit((uint64_t)pair_index, split_bit);
        const uint32_t left = rc532_exact_encrypt_block(schedule, (uint32_t)input);
        const uint32_t right = rc532_exact_encrypt_block(
            schedule, (uint32_t)(input ^ input_difference));
        const uint32_t derivative = left ^ right;

        accumulation += (rc532_exact_hamming_weight(derivative & output_mask) & 1u) != 0u
            ? -1LL : 1LL;
    }
    *out_coefficient = (double)accumulation / (double)pair_count;
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_cube_output_xor(const rc532_exact_key_t* schedule,
                                           uint32_t cube_base,
                                           uint32_t cube_mask,
                                           uint32_t* out_output_xor) {
    const uint64_t cube_size = UINT64_C(1) << rc532_exact_hamming_weight(cube_mask);
    uint32_t output_xor = 0u;
    long long cube_index;
    if (out_output_xor == NULL) return FWHT_ERROR_NULL_POINTER;
    if (!schedule_valid(schedule) || (cube_base & cube_mask) != 0u) return FWHT_ERROR_INVALID_ARGUMENT;
#ifdef _OPENMP
    #pragma omp parallel for reduction(^:output_xor) schedule(static) if (cube_size >= (UINT64_C(1) << 16u))
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        output_xor ^= rc532_exact_encrypt_block(schedule,
                                                 cube_input((uint64_t)cube_index, cube_base, cube_mask));
    }
    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_cube_output_histogram(const rc532_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 double* out_histogram,
                                                 size_t histogram_length) {
    const uint64_t cube_size = UINT64_C(1) << rc532_exact_hamming_weight(cube_mask);
    fwht_status_t status;
    long long cube_index;
    if (out_histogram == NULL) return FWHT_ERROR_NULL_POINTER;
    status = validate_analysis(schedule, histogram_length);
    if (status != FWHT_SUCCESS) return status;
    if ((cube_base & cube_mask) != 0u) return FWHT_ERROR_INVALID_ARGUMENT;
    memset(out_histogram, 0, histogram_length * sizeof(*out_histogram));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= (UINT64_C(1) << 16u))
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        const uint32_t output = rc532_exact_encrypt_block(
            schedule, cube_input((uint64_t)cube_index, cube_base, cube_mask));
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        out_histogram[output] += 1.0;
    }
    return FWHT_SUCCESS;
}

#ifndef USE_CUDA
fwht_status_t rc532_exact_gpu_linear_input_spectrum_from_output_mask(const rc532_exact_key_t* schedule,
                                                                      uint32_t output_mask,
                                                                      double* spectrum,
                                                                      size_t spectrum_length,
                                                                      int gpu_device) {
    (void)schedule; (void)output_mask; (void)spectrum; (void)spectrum_length; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_linear_output_spectrum_from_input_mask(const rc532_exact_key_t* schedule,
                                                                      uint32_t input_mask,
                                                                      double* spectrum,
                                                                      size_t spectrum_length,
                                                                      int gpu_device) {
    (void)schedule; (void)input_mask; (void)spectrum; (void)spectrum_length; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_linear_pinned_correlation(const rc532_exact_key_t* schedule,
                                                         uint32_t input_mask,
                                                         uint32_t output_mask,
                                                         double* out_correlation,
                                                         int gpu_device) {
    (void)schedule; (void)input_mask; (void)output_mask; (void)out_correlation; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_dl_output_spectrum_from_input_difference(const rc532_exact_key_t* schedule,
                                                                        uint32_t input_difference,
                                                                        double* spectrum,
                                                                        size_t spectrum_length,
                                                                        int gpu_device) {
    (void)schedule; (void)input_difference; (void)spectrum; (void)spectrum_length; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_dl_window_topk(const rc532_exact_key_t* schedules,
                                             size_t key_count,
                                             uint32_t input_difference,
                                             rc532_exact_discovery_mode_t discovery_mode,
                                             size_t top_k,
                                             rc532_exact_top_entry_t* out_top_entries,
                                             int gpu_device) {
    (void)schedules; (void)key_count; (void)input_difference; (void)discovery_mode;
    (void)top_k; (void)out_top_entries; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_linear_window_topk(const rc532_exact_key_t* schedules,
                                                 size_t key_count,
                                                 uint32_t fixed_mask,
                                                 int fixed_input_side,
                                                 rc532_exact_discovery_mode_t discovery_mode,
                                                 size_t top_k,
                                                 rc532_exact_top_entry_t* out_top_entries,
                                                 int gpu_device) {
    (void)schedules; (void)key_count; (void)fixed_mask; (void)fixed_input_side; (void)discovery_mode;
    (void)top_k; (void)out_top_entries; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

rc532_gpu_ddt_state_t* rc532_exact_gpu_ddt_state_create(size_t selector_count,
                                                         int track_zero,
                                                         int track_v2,
                                                         int gpu_device) {
    (void)selector_count; (void)track_zero; (void)track_v2; (void)gpu_device;
    return NULL;
}

void rc532_exact_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t* state) {
    (void)state;
}

fwht_status_t rc532_exact_gpu_ddt_state_update(rc532_gpu_ddt_state_t* state,
                                               const rc532_exact_key_t* schedule,
                                               uint32_t input_difference,
                                               size_t local_index,
                                               int need_spectrum,
                                               double* out_spectrum,
                                               size_t spectrum_length,
                                               int gpu_device) {
    (void)state; (void)schedule; (void)input_difference; (void)local_index;
    (void)need_spectrum; (void)out_spectrum; (void)spectrum_length; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_ddt_state_finalize(rc532_gpu_ddt_state_t* state,
                                                 uint64_t* out_zero_survivors,
                                                 uint8_t* out_min_v2,
                                                 uint8_t* out_key_count_at_min_v2) {
    (void)state; (void)out_zero_survivors; (void)out_min_v2; (void)out_key_count_at_min_v2;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_dl_pinned_coefficient(const rc532_exact_key_t* schedule,
                                                     uint32_t input_difference,
                                                     uint32_t output_mask,
                                                     double* out_coefficient,
                                                     int gpu_device) {
    (void)schedule; (void)input_difference; (void)output_mask; (void)out_coefficient; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_cube_output_xor(const rc532_exact_key_t* schedule,
                                               uint32_t cube_base,
                                               uint32_t cube_mask,
                                               uint32_t* out_output_xor,
                                               int gpu_device) {
    (void)schedule; (void)cube_base; (void)cube_mask; (void)out_output_xor; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_cube_output_walsh(const rc532_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 double* out_walsh,
                                                 size_t walsh_length,
                                                 int gpu_device) {
    (void)schedule; (void)cube_base; (void)cube_mask; (void)out_walsh; (void)walsh_length; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

rc532_gpu_integral_v2_state_t* rc532_exact_gpu_integral_v2_state_create(int gpu_device) {
    (void)gpu_device;
    return NULL;
}

void rc532_exact_gpu_integral_v2_state_destroy(rc532_gpu_integral_v2_state_t* state) {
    (void)state;
}

fwht_status_t rc532_exact_gpu_integral_v2_state_update(rc532_gpu_integral_v2_state_t* state,
                                                        const rc532_exact_key_t* schedule,
                                                        uint32_t cube_base,
                                                        uint32_t cube_mask,
                                                        int gpu_device) {
    (void)state; (void)schedule; (void)cube_base; (void)cube_mask; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_integral_v2_state_finalize(
    rc532_gpu_integral_v2_state_t* state,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    (void)state; (void)out_min_v2; (void)out_key_count_at_min_v2;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

rc532_gpu_linear_state_t* rc532_exact_gpu_linear_state_create(size_t selector_count,
                                                               int fixed_input_side,
                                                               int track_rms,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device) {
    (void)selector_count; (void)fixed_input_side; (void)track_rms;
    (void)track_zero; (void)track_v2; (void)gpu_device;
    return NULL;
}

void rc532_exact_gpu_linear_state_destroy(rc532_gpu_linear_state_t* state) {
    (void)state;
}

fwht_status_t rc532_exact_gpu_linear_state_update(rc532_gpu_linear_state_t* state,
                                                   const rc532_exact_key_t* schedule,
                                                   uint32_t selector,
                                                   size_t local_index,
                                                   int gpu_device) {
    (void)state; (void)schedule; (void)selector; (void)local_index; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t rc532_exact_gpu_linear_state_finalize(
    rc532_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    (void)state; (void)key_count; (void)out_rms_spectra; (void)out_zero_survivors;
    (void)out_min_v2; (void)out_key_count_at_min_v2;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}
#else
extern fwht_status_t fwhtc_rc532_gpu_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t*, uint32_t, double*, size_t, int);
extern fwht_status_t fwhtc_rc532_gpu_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t*, uint32_t, double*, size_t, int);
extern fwht_status_t fwhtc_rc532_gpu_linear_pinned_correlation(
    const rc532_exact_key_t*, uint32_t, uint32_t, double*, int);
extern fwht_status_t fwhtc_rc532_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t*, uint32_t, double*, size_t, int);
extern fwht_status_t fwhtc_rc532_gpu_dl_window_topk(
    const rc532_exact_key_t*, size_t, uint32_t, rc532_exact_discovery_mode_t, size_t,
    rc532_exact_top_entry_t*, int);
extern fwht_status_t fwhtc_rc532_gpu_linear_window_topk(
    const rc532_exact_key_t*, size_t, uint32_t, int, rc532_exact_discovery_mode_t, size_t,
    rc532_exact_top_entry_t*, int);
extern rc532_gpu_ddt_state_t* fwhtc_rc532_gpu_ddt_state_create(size_t, int, int, int);
extern void fwhtc_rc532_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t*);
extern fwht_status_t fwhtc_rc532_gpu_ddt_state_update(
    rc532_gpu_ddt_state_t*, const rc532_exact_key_t*, uint32_t, size_t, int, double*, size_t, int);
extern fwht_status_t fwhtc_rc532_gpu_ddt_state_finalize(
    rc532_gpu_ddt_state_t*, uint64_t*, uint8_t*, uint8_t*);
extern fwht_status_t fwhtc_rc532_gpu_dl_pinned_coefficient(
    const rc532_exact_key_t*, uint32_t, uint32_t, double*, int);
extern fwht_status_t fwhtc_rc532_gpu_cube_output_xor(
    const rc532_exact_key_t*, uint32_t, uint32_t, uint32_t*, int);
extern fwht_status_t fwhtc_rc532_gpu_cube_output_walsh(
    const rc532_exact_key_t*, uint32_t, uint32_t, double*, size_t, int);
extern rc532_gpu_integral_v2_state_t* fwhtc_rc532_gpu_integral_v2_state_create(int);
extern void fwhtc_rc532_gpu_integral_v2_state_destroy(rc532_gpu_integral_v2_state_t*);
extern fwht_status_t fwhtc_rc532_gpu_integral_v2_state_update(
    rc532_gpu_integral_v2_state_t*, const rc532_exact_key_t*, uint32_t, uint32_t, int);
extern fwht_status_t fwhtc_rc532_gpu_integral_v2_state_finalize(
    rc532_gpu_integral_v2_state_t*, uint8_t*, uint8_t*);
extern rc532_gpu_linear_state_t* fwhtc_rc532_gpu_linear_state_create(size_t, int, int, int, int, int);
extern void fwhtc_rc532_gpu_linear_state_destroy(rc532_gpu_linear_state_t*);
extern fwht_status_t fwhtc_rc532_gpu_linear_state_update(
    rc532_gpu_linear_state_t*, const rc532_exact_key_t*, uint32_t, size_t, int);
extern fwht_status_t fwhtc_rc532_gpu_linear_state_finalize(
    rc532_gpu_linear_state_t*, size_t, double*, uint64_t*, uint8_t*, uint8_t*);

fwht_status_t rc532_exact_gpu_linear_input_spectrum_from_output_mask(const rc532_exact_key_t* schedule,
                                                                      uint32_t output_mask,
                                                                      double* spectrum,
                                                                      size_t spectrum_length,
                                                                      int gpu_device) {
    return fwhtc_rc532_gpu_linear_input_spectrum_from_output_mask(schedule, output_mask, spectrum,
                                                                  spectrum_length, gpu_device);
}

fwht_status_t rc532_exact_gpu_linear_output_spectrum_from_input_mask(const rc532_exact_key_t* schedule,
                                                                      uint32_t input_mask,
                                                                      double* spectrum,
                                                                      size_t spectrum_length,
                                                                      int gpu_device) {
    return fwhtc_rc532_gpu_linear_output_spectrum_from_input_mask(schedule, input_mask, spectrum,
                                                                  spectrum_length, gpu_device);
}

fwht_status_t rc532_exact_gpu_linear_pinned_correlation(const rc532_exact_key_t* schedule,
                                                         uint32_t input_mask,
                                                         uint32_t output_mask,
                                                         double* out_correlation,
                                                         int gpu_device) {
    return fwhtc_rc532_gpu_linear_pinned_correlation(schedule, input_mask, output_mask,
                                                     out_correlation, gpu_device);
}

fwht_status_t rc532_exact_gpu_dl_output_spectrum_from_input_difference(const rc532_exact_key_t* schedule,
                                                                        uint32_t input_difference,
                                                                        double* spectrum,
                                                                        size_t spectrum_length,
                                                                        int gpu_device) {
    return fwhtc_rc532_gpu_dl_output_spectrum_from_input_difference(schedule, input_difference, spectrum,
                                                                    spectrum_length, gpu_device);
}

fwht_status_t rc532_exact_gpu_dl_window_topk(const rc532_exact_key_t* schedules,
                                             size_t key_count,
                                             uint32_t input_difference,
                                             rc532_exact_discovery_mode_t discovery_mode,
                                             size_t top_k,
                                             rc532_exact_top_entry_t* out_top_entries,
                                             int gpu_device) {
    return fwhtc_rc532_gpu_dl_window_topk(schedules, key_count, input_difference, discovery_mode,
                                         top_k, out_top_entries, gpu_device);
}

fwht_status_t rc532_exact_gpu_linear_window_topk(const rc532_exact_key_t* schedules,
                                                 size_t key_count,
                                                 uint32_t fixed_mask,
                                                 int fixed_input_side,
                                                 rc532_exact_discovery_mode_t discovery_mode,
                                                 size_t top_k,
                                                 rc532_exact_top_entry_t* out_top_entries,
                                                 int gpu_device) {
    return fwhtc_rc532_gpu_linear_window_topk(schedules, key_count, fixed_mask, fixed_input_side,
                                             discovery_mode, top_k, out_top_entries, gpu_device);
}

rc532_gpu_ddt_state_t* rc532_exact_gpu_ddt_state_create(size_t selector_count,
                                                         int track_zero,
                                                         int track_v2,
                                                         int gpu_device) {
    return fwhtc_rc532_gpu_ddt_state_create(selector_count, track_zero, track_v2, gpu_device);
}

void rc532_exact_gpu_ddt_state_destroy(rc532_gpu_ddt_state_t* state) {
    fwhtc_rc532_gpu_ddt_state_destroy(state);
}

fwht_status_t rc532_exact_gpu_ddt_state_update(rc532_gpu_ddt_state_t* state,
                                               const rc532_exact_key_t* schedule,
                                               uint32_t input_difference,
                                               size_t local_index,
                                               int need_spectrum,
                                               double* out_spectrum,
                                               size_t spectrum_length,
                                               int gpu_device) {
    return fwhtc_rc532_gpu_ddt_state_update(state, schedule, input_difference, local_index,
                                           need_spectrum, out_spectrum, spectrum_length, gpu_device);
}

fwht_status_t rc532_exact_gpu_ddt_state_finalize(rc532_gpu_ddt_state_t* state,
                                                 uint64_t* out_zero_survivors,
                                                 uint8_t* out_min_v2,
                                                 uint8_t* out_key_count_at_min_v2) {
    return fwhtc_rc532_gpu_ddt_state_finalize(state, out_zero_survivors, out_min_v2, out_key_count_at_min_v2);
}

fwht_status_t rc532_exact_gpu_dl_pinned_coefficient(const rc532_exact_key_t* schedule,
                                                     uint32_t input_difference,
                                                     uint32_t output_mask,
                                                     double* out_coefficient,
                                                     int gpu_device) {
    return fwhtc_rc532_gpu_dl_pinned_coefficient(schedule, input_difference, output_mask,
                                                 out_coefficient, gpu_device);
}

fwht_status_t rc532_exact_gpu_cube_output_xor(const rc532_exact_key_t* schedule,
                                               uint32_t cube_base,
                                               uint32_t cube_mask,
                                               uint32_t* out_output_xor,
                                               int gpu_device) {
    return fwhtc_rc532_gpu_cube_output_xor(schedule, cube_base, cube_mask, out_output_xor, gpu_device);
}

fwht_status_t rc532_exact_gpu_cube_output_walsh(const rc532_exact_key_t* schedule,
                                                 uint32_t cube_base,
                                                 uint32_t cube_mask,
                                                 double* out_walsh,
                                                 size_t walsh_length,
                                                 int gpu_device) {
    return fwhtc_rc532_gpu_cube_output_walsh(schedule, cube_base, cube_mask, out_walsh,
                                             walsh_length, gpu_device);
}

rc532_gpu_integral_v2_state_t* rc532_exact_gpu_integral_v2_state_create(int gpu_device) {
    return fwhtc_rc532_gpu_integral_v2_state_create(gpu_device);
}

void rc532_exact_gpu_integral_v2_state_destroy(rc532_gpu_integral_v2_state_t* state) {
    fwhtc_rc532_gpu_integral_v2_state_destroy(state);
}

fwht_status_t rc532_exact_gpu_integral_v2_state_update(rc532_gpu_integral_v2_state_t* state,
                                                        const rc532_exact_key_t* schedule,
                                                        uint32_t cube_base,
                                                        uint32_t cube_mask,
                                                        int gpu_device) {
    return fwhtc_rc532_gpu_integral_v2_state_update(state, schedule, cube_base, cube_mask,
                                                    gpu_device);
}

fwht_status_t rc532_exact_gpu_integral_v2_state_finalize(
    rc532_gpu_integral_v2_state_t* state,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    return fwhtc_rc532_gpu_integral_v2_state_finalize(state, out_min_v2,
                                                      out_key_count_at_min_v2);
}

rc532_gpu_linear_state_t* rc532_exact_gpu_linear_state_create(size_t selector_count,
                                                               int fixed_input_side,
                                                               int track_rms,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device) {
    return fwhtc_rc532_gpu_linear_state_create(selector_count, fixed_input_side, track_rms,
                                               track_zero, track_v2, gpu_device);
}

void rc532_exact_gpu_linear_state_destroy(rc532_gpu_linear_state_t* state) {
    fwhtc_rc532_gpu_linear_state_destroy(state);
}

fwht_status_t rc532_exact_gpu_linear_state_update(rc532_gpu_linear_state_t* state,
                                                   const rc532_exact_key_t* schedule,
                                                   uint32_t selector,
                                                   size_t local_index,
                                                   int gpu_device) {
    return fwhtc_rc532_gpu_linear_state_update(state, schedule, selector, local_index, gpu_device);
}

fwht_status_t rc532_exact_gpu_linear_state_finalize(
    rc532_gpu_linear_state_t* state,
    size_t key_count,
    double* out_rms_spectra,
    uint64_t* out_zero_survivors,
    uint8_t* out_min_v2,
    uint8_t* out_key_count_at_min_v2) {
    return fwhtc_rc532_gpu_linear_state_finalize(state, key_count, out_rms_spectra,
                                                 out_zero_survivors, out_min_v2,
                                                 out_key_count_at_min_v2);
}
#endif