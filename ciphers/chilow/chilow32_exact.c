#include "chilow32_exact.h"

#include "blackbox/src/chilow_core.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double kChilow32ExactNormalization = 1.0 / 4294967296.0;

static fwht_status_t chilow32_exact_validate_schedule(const chilow32_exact_key_t* schedule) {
    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    return chilow32_exact_rounds_supported(schedule->rounds)
        ? FWHT_SUCCESS
        : FWHT_ERROR_INVALID_ARGUMENT;
}

static fwht_status_t chilow32_exact_validate_full_length(size_t length) {
    return length == chilow32_exact_domain_size()
        ? FWHT_SUCCESS
        : FWHT_ERROR_INVALID_SIZE;
}

static uint32_t chilow32_exact_expand_zero_bit(uint64_t compressed_value,
                                                unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    return (uint32_t)((compressed_value & lower_mask) |
                      ((compressed_value & ~lower_mask) << 1u));
}

static unsigned int chilow32_exact_lowest_set_bit_index(uint32_t value) {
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

static fwht_status_t chilow32_exact_transform_and_normalize(fwht_context_t* context,
                                                            double* spectrum,
                                                            size_t spectrum_length) {
    fwht_status_t status = context != NULL
        ? fwht_transform_f64(context, spectrum, spectrum_length)
        : fwht_f64(spectrum, spectrum_length);
    long long index;

    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= kChilow32ExactNormalization;
    }
    return FWHT_SUCCESS;
}

int chilow32_exact_rounds_supported(unsigned int rounds) {
    return rounds >= 1u && rounds <= CHILOW32_EXACT_MAX_ROUNDS;
}

int chilow32_exact_context_init(chilow32_exact_context_t* context) {
    ChilowDataEnvironment environment;

    if (context == NULL) {
        return 0;
    }
    memset(context, 0, sizeof(*context));
    if (!chilow_data_environment_init(&environment)) {
        return 0;
    }
    memcpy(context->inverse_linear_matrix,
           environment.inverse_linear32,
           sizeof(context->inverse_linear_matrix));
    context->chi_inverse_15 = environment.inverse_tables.chi_inverse_15;
    context->chi_inverse_17 = environment.inverse_tables.chi_inverse_17;
    environment.inverse_tables.chi_inverse_15 = NULL;
    environment.inverse_tables.chi_inverse_17 = NULL;
    chilow_data_environment_release(&environment);
    return 1;
}

void chilow32_exact_context_release(chilow32_exact_context_t* context) {
    ChilowInverseTables inverse_tables;

    if (context == NULL) {
        return;
    }
    inverse_tables.chi_inverse_15 = context->chi_inverse_15;
    inverse_tables.chi_inverse_17 = context->chi_inverse_17;
    inverse_tables.chi_inverse_19 = NULL;
    inverse_tables.chi_inverse_21 = NULL;
    chilow_release_inverse_tables(&inverse_tables);
    memset(context, 0, sizeof(*context));
}

int chilow32_exact_init_key(chilow32_exact_key_t* schedule,
                             uint64_t key_high,
                             uint64_t key_low,
                             uint64_t tweak,
                             unsigned int rounds) {
    ChilowDataEnvironment environment;
    ChilowDataPlan plan;

    if (schedule == NULL || !chilow32_exact_rounds_supported(rounds)) {
        return 0;
    }

    memset(&environment, 0, sizeof(environment));
    chilow_init_tables(&environment.tables);
    if (!chilow_data_plan_init(&environment,
                               &plan,
                               32,
                               chilow_make_key(key_high, key_low),
                               tweak)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    memcpy(schedule->linear_matrix,
           environment.tables.matrix32_state,
           sizeof(schedule->linear_matrix));
    schedule->initial_key_xor = (uint32_t)plan.initial_key_xor;
    for (unsigned int round = 0u; round < CHILOW32_EXACT_MAX_ROUNDS; ++round) {
        schedule->round_injections[round] = (uint32_t)plan.round_injections[round];
    }
    schedule->rounds = rounds;
    return 1;
}

int chilow32_exact_init_key_window(chilow32_exact_key_t* schedule,
                                    uint64_t key_high,
                                    uint64_t key_low,
                                    uint64_t tweak,
                                    unsigned int start_round,
                                    unsigned int rounds) {
    chilow32_exact_key_t full_schedule;

    if (schedule == NULL || !chilow32_exact_rounds_supported(rounds) ||
        start_round > CHILOW32_EXACT_MAX_ROUNDS - rounds ||
        !chilow32_exact_init_key(&full_schedule,
                                 key_high,
                                 key_low,
                                 tweak,
                                 start_round + rounds)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    memcpy(schedule->linear_matrix, full_schedule.linear_matrix, sizeof(schedule->linear_matrix));
    memcpy(schedule->round_injections,
           full_schedule.round_injections + start_round,
           rounds * sizeof(schedule->round_injections[0]));
    schedule->rounds = rounds;
    return 1;
}

uint32_t chilow32_exact_decrypt_block(const chilow32_exact_key_t* schedule,
                                      uint32_t ciphertext) {
    uint32_t state;
    unsigned int round;

    if (schedule == NULL || !chilow32_exact_rounds_supported(schedule->rounds)) {
        return 0u;
    }

    state = ciphertext ^ schedule->initial_key_xor;
    for (round = 0u; round < schedule->rounds; ++round) {
        state = (uint32_t)chilow_chichi(state, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        state = chilow_apply_linear32(state, schedule->linear_matrix);
        state ^= schedule->round_injections[round];
    }
    return state;
}

uint32_t chilow32_exact_encrypt_block(const chilow32_exact_context_t* context,
                                      const chilow32_exact_key_t* schedule,
                                      uint32_t plaintext) {
    ChilowInverseTables inverse_tables;
    uint32_t state;
    unsigned int round;

    if (context == NULL || schedule == NULL || context->chi_inverse_15 == NULL ||
        context->chi_inverse_17 == NULL || !chilow32_exact_rounds_supported(schedule->rounds)) {
        return 0u;
    }

    inverse_tables.chi_inverse_15 = context->chi_inverse_15;
    inverse_tables.chi_inverse_17 = context->chi_inverse_17;
    inverse_tables.chi_inverse_19 = NULL;
    inverse_tables.chi_inverse_21 = NULL;
    state = plaintext;
    for (round = schedule->rounds; round > 0u; --round) {
        state = chilow_apply_linear32(state ^ schedule->round_injections[round - 1u],
                                      context->inverse_linear_matrix);
        state = (uint32_t)chilow_chichi_inverse(&inverse_tables, state, 16u);
    }
    return state ^ schedule->initial_key_xor;
}

unsigned int chilow32_exact_hamming_weight(uint32_t value) {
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

int chilow32_exact_has_hamming_weight_one_or_two(uint32_t value) {
    const unsigned int weight = chilow32_exact_hamming_weight(value);
    return weight == 1u || weight == 2u;
}

size_t chilow32_exact_hamming_weight_one_two_count(void) {
    return 32u + (32u * 31u) / 2u;
}

size_t chilow32_exact_enumerate_hamming_weight_one_two(uint32_t* out_values,
                                                        size_t capacity) {
    size_t index = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < 32u; ++first_bit) {
        if (out_values != NULL && index < capacity) {
            out_values[index] = UINT32_C(1) << first_bit;
        }
        ++index;
    }
    for (first_bit = 0u; first_bit < 32u; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < 32u; ++second_bit) {
            if (out_values != NULL && index < capacity) {
                out_values[index] = (UINT32_C(1) << first_bit) | (UINT32_C(1) << second_bit);
            }
            ++index;
        }
    }
    return index;
}

size_t chilow32_exact_domain_size(void) {
    return sizeof(size_t) < sizeof(uint64_t) ? 0u : ((size_t)1u << 32u);
}

size_t chilow32_exact_required_codebook_bytes(void) {
    const size_t domain_size = chilow32_exact_domain_size();
    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)
        ? 0u
        : domain_size * sizeof(uint32_t);
}

size_t chilow32_exact_required_spectrum_bytes(void) {
    const size_t domain_size = chilow32_exact_domain_size();
    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)
        ? 0u
        : domain_size * sizeof(double);
}

fwht_status_t chilow32_exact_cube_output_xor(const chilow32_exact_key_t* schedule,
                                              uint32_t cube_base,
                                              uint32_t cube_mask,
                                              uint32_t* out_output_xor) {
    uint32_t free_bits[32];
    uint32_t remaining_mask = cube_mask;
    unsigned int cube_dimension = 0u;
    uint64_t cube_size;
    uint32_t output_xor = 0u;
    uint64_t cube_index;
    fwht_status_t status;

    if (out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS || (cube_base & cube_mask) != 0u) {
        return status == FWHT_SUCCESS ? FWHT_ERROR_INVALID_ARGUMENT : status;
    }
    while (remaining_mask != 0u) {
        free_bits[cube_dimension++] = remaining_mask & (~remaining_mask + 1u);
        remaining_mask &= remaining_mask - 1u;
    }
    cube_size = UINT64_C(1) << cube_dimension;
    for (cube_index = 0u; cube_index < cube_size; ++cube_index) {
        uint64_t compressed = cube_index;
        uint32_t state = cube_base;
        unsigned int bit_index = 0u;

        while (compressed != 0u) {
            if ((compressed & 1u) != 0u) {
                state |= free_bits[bit_index];
            }
            compressed >>= 1u;
            ++bit_index;
        }
        output_xor ^= chilow32_exact_decrypt_block(schedule, state);
    }
    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_cube_output_histogram(const chilow32_exact_key_t* schedule,
                                                    uint32_t cube_base,
                                                    uint32_t cube_mask,
                                                    double* out_histogram,
                                                    size_t histogram_length) {
    fwht_status_t status;
    const uint64_t cube_size = UINT64_C(1) << chilow32_exact_hamming_weight(cube_mask);
    long long cube_index;

    if (out_histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = chilow32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS || (cube_base & cube_mask) != 0u) {
        return status == FWHT_SUCCESS ? FWHT_ERROR_INVALID_ARGUMENT : status;
    }
    memset(out_histogram, 0, histogram_length * sizeof(*out_histogram));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= (UINT64_C(1) << 16u))
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        uint64_t compressed = (uint64_t)cube_index;
        uint32_t remaining_mask = cube_mask;
        uint32_t state = cube_base;

        while (remaining_mask != 0u) {
            const uint32_t free_bit = remaining_mask & (~remaining_mask + 1u);
            if ((compressed & 1u) != 0u) {
                state |= free_bit;
            }
            compressed >>= 1u;
            remaining_mask &= remaining_mask - 1u;
        }
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        out_histogram[chilow32_exact_decrypt_block(schedule, state)] += 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_build_forward_codebook(const chilow32_exact_key_t* schedule,
                                                     uint32_t* codebook,
                                                     size_t codebook_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    long long value;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = chilow32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_build_inverse_codebook(const chilow32_exact_context_t* context,
                                                     const chilow32_exact_key_t* schedule,
                                                     uint32_t* codebook,
                                                     size_t codebook_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    long long value;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (context == NULL || codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = chilow32_exact_encrypt_block(context, schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_fill_linear_input_truth_table(const chilow32_exact_key_t* schedule,
                                                            uint32_t output_mask,
                                                            const uint32_t* forward_codebook,
                                                            double* truth_table,
                                                            size_t truth_table_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    long long value;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = forward_codebook != NULL
            ? forward_codebook[(size_t)value]
            : chilow32_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);
        truth_table[(size_t)value] = (chilow32_exact_hamming_weight(output & output_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_fill_linear_output_truth_table(const chilow32_exact_context_t* context,
                                                             const chilow32_exact_key_t* schedule,
                                                             uint32_t input_mask,
                                                             const uint32_t* inverse_codebook,
                                                             double* truth_table,
                                                             size_t truth_table_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    long long value;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (context == NULL || truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t input = inverse_codebook != NULL
            ? inverse_codebook[(size_t)value]
            : chilow32_exact_encrypt_block(context, schedule, (uint32_t)(uint64_t)value);
        truth_table[(size_t)value] = (chilow32_exact_hamming_weight(input & input_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_linear_input_spectrum_from_output_mask(
    const chilow32_exact_key_t* schedule,
    uint32_t output_mask,
    const uint32_t* forward_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = chilow32_exact_fill_linear_input_truth_table(schedule,
                                                                         output_mask,
                                                                         forward_codebook,
                                                                         spectrum,
                                                                         spectrum_length);
    return status == FWHT_SUCCESS
        ? chilow32_exact_transform_and_normalize(context, spectrum, spectrum_length)
        : status;
}

fwht_status_t chilow32_exact_linear_output_spectrum_from_input_mask(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    const uint32_t* inverse_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = chilow32_exact_fill_linear_output_truth_table(inverse_context,
                                                                          schedule,
                                                                          input_mask,
                                                                          inverse_codebook,
                                                                          spectrum,
                                                                          spectrum_length);
    return status == FWHT_SUCCESS
        ? chilow32_exact_transform_and_normalize(context, spectrum, spectrum_length)
        : status;
}

fwht_status_t chilow32_exact_fill_dl_output_histogram_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    const uint64_t domain_length = (uint64_t)histogram_length;
    long long pair_index;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (domain_length >= (UINT64_C(1) << 21u))
#endif
    for (pair_index = 0; pair_index < (long long)(domain_length >> 1u); ++pair_index) {
        const uint32_t left_point = chilow32_exact_expand_zero_bit((uint64_t)pair_index,
            chilow32_exact_lowest_set_bit_index(input_difference));
        const uint32_t right_point = left_point ^ input_difference;
        const uint32_t derivative = (forward_codebook != NULL
            ? forward_codebook[left_point]
            : chilow32_exact_decrypt_block(schedule, left_point)) ^
            (forward_codebook != NULL
                ? forward_codebook[right_point]
                : chilow32_exact_decrypt_block(schedule, right_point));
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        histogram[derivative] += 2.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_fill_dl_input_histogram_from_output_difference(
    const chilow32_exact_context_t* context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status = chilow32_exact_validate_schedule(schedule);
    const uint64_t domain_length = (uint64_t)histogram_length;
    long long pair_index;

    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (context == NULL || histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = chilow32_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (output_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (domain_length >= (UINT64_C(1) << 21u))
#endif
    for (pair_index = 0; pair_index < (long long)(domain_length >> 1u); ++pair_index) {
        const uint32_t left_point = chilow32_exact_expand_zero_bit((uint64_t)pair_index,
            chilow32_exact_lowest_set_bit_index(output_difference));
        const uint32_t right_point = left_point ^ output_difference;
        const uint32_t derivative = (inverse_codebook != NULL
            ? inverse_codebook[left_point]
            : chilow32_exact_encrypt_block(context, schedule, left_point)) ^
            (inverse_codebook != NULL
                ? inverse_codebook[right_point]
                : chilow32_exact_encrypt_block(context, schedule, right_point));
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        histogram[derivative] += 2.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t chilow32_exact_dl_output_spectrum_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    const uint32_t* forward_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = chilow32_exact_fill_dl_output_histogram_from_input_difference(schedule,
                                                                                           input_difference,
                                                                                           forward_codebook,
                                                                                           spectrum,
                                                                                           spectrum_length);
    return status == FWHT_SUCCESS
        ? chilow32_exact_transform_and_normalize(context, spectrum, spectrum_length)
        : status;
}

fwht_status_t chilow32_exact_dl_input_spectrum_from_output_difference(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    const uint32_t* inverse_codebook,
    fwht_context_t* context,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = chilow32_exact_fill_dl_input_histogram_from_output_difference(inverse_context,
                                                                                          schedule,
                                                                                          output_difference,
                                                                                          inverse_codebook,
                                                                                          spectrum,
                                                                                          spectrum_length);
    return status == FWHT_SUCCESS
        ? chilow32_exact_transform_and_normalize(context, spectrum, spectrum_length)
        : status;
}

void chilow32_exact_accumulate_squared_values(double* sum_squared,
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
        sum_squared[(size_t)index] += values[(size_t)index] * values[(size_t)index];
    }
}

void chilow32_exact_finish_rms(double* out_rms,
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

#ifndef USE_CUDA
fwht_status_t chilow32_exact_gpu_cube_output_xor(const chilow32_exact_key_t* schedule,
                                                  uint32_t cube_base,
                                                  uint32_t cube_mask,
                                                  uint32_t* out_output_xor,
                                                  int gpu_device) {
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)out_output_xor;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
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
    return chilow32_exact_gpu_cube_divisibility_with_progress(
        schedules,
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
        gpu_device,
        NULL,
        NULL);
}

fwht_status_t chilow32_exact_gpu_cube_divisibility_with_progress(
    const chilow32_exact_key_t* schedules,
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
    int gpu_device,
    chilow32_exact_progress_callback_t progress_callback,
    void* progress_user_data) {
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
    (void)progress_callback;
    (void)progress_user_data;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_linear_input_spectrum_from_output_mask(
    const chilow32_exact_key_t* schedule,
    uint32_t output_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    (void)schedule;
    (void)output_mask;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_linear_output_spectrum_from_input_mask(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    (void)inverse_context;
    (void)schedule;
    (void)input_mask;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_linear_pinned_correlation(
    const chilow32_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_correlation,
    int gpu_device) {
    (void)schedule;
    (void)input_mask;
    (void)output_mask;
    (void)out_correlation;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_dl_output_spectrum_from_input_difference(
    const chilow32_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    (void)schedule;
    (void)input_difference;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

chilow32_gpu_ddt_state_t* chilow32_exact_gpu_ddt_state_create(size_t selector_count,
                                                               int track_zero,
                                                               int track_v2,
                                                               int gpu_device) {
    (void)selector_count;
    (void)track_zero;
    (void)track_v2;
    (void)gpu_device;
    return NULL;
}

void chilow32_exact_gpu_ddt_state_destroy(chilow32_gpu_ddt_state_t* state) {
    (void)state;
}

fwht_status_t chilow32_exact_gpu_ddt_state_update(chilow32_gpu_ddt_state_t* state,
                                                   const chilow32_exact_key_t* schedule,
                                                   uint32_t input_difference,
                                                   size_t local_index,
                                                   int need_spectrum,
                                                   double* out_spectrum,
                                                   size_t spectrum_length,
                                                   int gpu_device) {
    (void)state;
    (void)schedule;
    (void)input_difference;
    (void)local_index;
    (void)need_spectrum;
    (void)out_spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_ddt_state_finalize(chilow32_gpu_ddt_state_t* state,
                                                    uint64_t* out_zero_survivors,
                                                    uint8_t* out_min_v2,
                                                    uint8_t* out_key_count_at_min_v2) {
    (void)state;
    (void)out_zero_survivors;
    (void)out_min_v2;
    (void)out_key_count_at_min_v2;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

chilow32_gpu_linear_state_t* chilow32_exact_gpu_linear_state_create(
    size_t selector_count, int fixed_input_side, int use_codebook, int track_rms,
    int track_zero, int track_v2, const chilow32_exact_context_t* inverse_context,
    int gpu_device) {
    (void)selector_count; (void)fixed_input_side; (void)use_codebook; (void)track_rms;
    (void)track_zero; (void)track_v2; (void)inverse_context; (void)gpu_device;
    return NULL;
}

void chilow32_exact_gpu_linear_state_destroy(chilow32_gpu_linear_state_t* state) {
    (void)state;
}

fwht_status_t chilow32_exact_gpu_linear_state_update(chilow32_gpu_linear_state_t* state,
                                                      const chilow32_exact_key_t* schedule,
                                                      uint32_t selector,
                                                      size_t local_index,
                                                      int gpu_device) {
    (void)state; (void)schedule; (void)selector; (void)local_index; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_linear_state_finalize(
    chilow32_gpu_linear_state_t* state, size_t key_count, double* out_rms_spectra,
    uint64_t* out_zero_survivors, uint8_t* out_min_v2, uint8_t* out_key_count_at_min_v2) {
    (void)state; (void)key_count; (void)out_rms_spectra; (void)out_zero_survivors;
    (void)out_min_v2; (void)out_key_count_at_min_v2;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_dl_input_spectrum_from_output_difference(
    const chilow32_exact_context_t* inverse_context,
    const chilow32_exact_key_t* schedule,
    uint32_t output_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
    (void)inverse_context;
    (void)schedule;
    (void)output_difference;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_dl_pinned_coefficient(const chilow32_exact_key_t* schedule,
                                                        uint32_t input_difference,
                                                        uint32_t output_mask,
                                                        double* out_coefficient,
                                                        int gpu_device) {
    (void)schedule;
    (void)input_difference;
    (void)output_mask;
    (void)out_coefficient;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

fwht_status_t chilow32_exact_gpu_dl_window_topk(
    const chilow32_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    chilow32_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    chilow32_exact_top_entry_t* out_top_entries,
    int gpu_device) {
    (void)schedules;
    (void)key_count;
    (void)input_difference;
    (void)use_codebook;
    (void)discovery_mode;
    (void)top_k;
    (void)out_top_entries;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}
#endif