#include "rc532_exact.h"

#include <stddef.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

enum {
    RC532_EXACT_KEY_WORDS = RC532_EXACT_KEY_BYTES / sizeof(uint32_t)
};

static uint32_t rc532_exact_rotl32(uint32_t value, unsigned int amount) {
    amount &= 31u;
    return amount == 0u ? value : ((value << amount) | (value >> (32u - amount)));
}

static uint32_t rc532_exact_rotr32(uint32_t value, unsigned int amount) {
    amount &= 31u;
    return amount == 0u ? value : ((value >> amount) | (value << (32u - amount)));
}

static uint32_t rc532_exact_load_word_le(const uint8_t* bytes) {
    return (uint32_t)bytes[0] |
           ((uint32_t)bytes[1] << 8u) |
           ((uint32_t)bytes[2] << 16u) |
           ((uint32_t)bytes[3] << 24u);
}

static int rc532_exact_schedule_valid(const rc532_exact_key_t* schedule) {
    return schedule != NULL && rc532_exact_round_window_supported(schedule->total_rounds,
                                                                    schedule->offset,
                                                                    schedule->rounds);
}

static fwht_status_t rc532_exact_validate_analysis_request(
    const rc532_exact_key_t* schedule,
    unsigned int active_input_word,
    unsigned int output_word,
    size_t length) {
    if (!rc532_exact_schedule_valid(schedule) ||
        !rc532_exact_word_index_supported(active_input_word) ||
        !rc532_exact_word_index_supported(output_word)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return length == rc532_exact_analysis_domain_size()
        ? FWHT_SUCCESS
        : FWHT_ERROR_INVALID_SIZE;
}

static unsigned int rc532_exact_lowest_set_bit_index(uint32_t value) {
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

static uint64_t rc532_exact_expand_zero_bit(uint64_t compressed_value,
                                             unsigned int zero_bit_index) {
    const uint64_t lower_mask = zero_bit_index == 0u
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

static fwht_status_t rc532_exact_transform_and_normalize(fwht_context_t* ctx,
                                                          double* spectrum,
                                                          size_t spectrum_length) {
    fwht_status_t status = ctx != NULL
        ? fwht_transform_f64(ctx, spectrum, spectrum_length)
        : fwht_f64(spectrum, spectrum_length);
    long long index;

    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= 1.0 / 4294967296.0;
    }
    return FWHT_SUCCESS;
}

static uint64_t rc532_exact_make_slice_plaintext(uint32_t active_input,
                                                  uint32_t fixed_input,
                                                  unsigned int active_input_word) {
    return active_input_word == 0u
        ? (uint64_t)active_input | ((uint64_t)fixed_input << RC532_EXACT_WORD_BITS)
        : (uint64_t)fixed_input | ((uint64_t)active_input << RC532_EXACT_WORD_BITS);
}

int rc532_exact_rounds_supported(unsigned int total_rounds) {
    return total_rounds >= 1u && total_rounds <= RC532_EXACT_MAX_ROUNDS;
}

int rc532_exact_round_window_supported(unsigned int total_rounds,
                                       unsigned int offset,
                                       unsigned int rounds) {
    if (!rc532_exact_rounds_supported(total_rounds) || rounds == 0u) {
        return 0;
    }
    if (offset == 0u) {
        return rounds <= total_rounds;
    }
    return offset <= total_rounds && rounds <= total_rounds - offset + 1u;
}

int rc532_exact_init_key(rc532_exact_key_t* schedule,
                         const uint8_t master_key[RC532_EXACT_KEY_BYTES],
                         unsigned int total_rounds) {
    uint32_t key_words[RC532_EXACT_KEY_WORDS];
    const unsigned int subkey_count = 2u * (total_rounds + 1u);
    unsigned int index;
    unsigned int key_index = 0u;
    uint32_t a = 0u;
    uint32_t b = 0u;

    if (schedule == NULL || master_key == NULL || !rc532_exact_rounds_supported(total_rounds)) {
        return 0;
    }

    for (index = 0u; index < RC532_EXACT_KEY_WORDS; ++index) {
        key_words[index] = rc532_exact_load_word_le(master_key + index * sizeof(uint32_t));
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->subkeys[0] = UINT32_C(0xb7e15163);
    for (index = 1u; index < subkey_count; ++index) {
        schedule->subkeys[index] = schedule->subkeys[index - 1u] + UINT32_C(0x9e3779b9);
    }
    for (index = 0u; index < 3u * subkey_count; ++index) {
        a = schedule->subkeys[index % subkey_count] = rc532_exact_rotl32(
            schedule->subkeys[index % subkey_count] + a + b, 3u);
        b = key_words[key_index] = rc532_exact_rotl32(key_words[key_index] + a + b, a + b);
        key_index = (key_index + 1u) % RC532_EXACT_KEY_WORDS;
    }

    schedule->total_rounds = total_rounds;
    schedule->offset = 0u;
    schedule->rounds = total_rounds;
    return 1;
}

int rc532_exact_set_round_window(rc532_exact_key_t* schedule,
                                  unsigned int offset,
                                  unsigned int rounds) {
    if (schedule == NULL ||
        !rc532_exact_round_window_supported(schedule->total_rounds, offset, rounds)) {
        return 0;
    }
    schedule->offset = offset;
    schedule->rounds = rounds;
    return 1;
}

uint64_t rc532_exact_encrypt_block(const rc532_exact_key_t* schedule,
                                   uint64_t plaintext) {
    uint32_t a;
    uint32_t b;
    unsigned int round_index;

    if (!rc532_exact_schedule_valid(schedule)) {
        return 0u;
    }

    a = (uint32_t)plaintext;
    b = (uint32_t)(plaintext >> RC532_EXACT_WORD_BITS);
    round_index = schedule->offset;
    if (round_index == 0u) {
        a += schedule->subkeys[0];
        b += schedule->subkeys[1];
        round_index = 1u;
    }
    for (; round_index < (schedule->offset == 0u
                               ? schedule->rounds + 1u
                               : schedule->offset + schedule->rounds);
         ++round_index) {
        a = rc532_exact_rotl32(a ^ b, b) + schedule->subkeys[2u * round_index];
        b = rc532_exact_rotl32(b ^ a, a) + schedule->subkeys[2u * round_index + 1u];
    }
    return (uint64_t)a | ((uint64_t)b << RC532_EXACT_WORD_BITS);
}

uint64_t rc532_exact_decrypt_block(const rc532_exact_key_t* schedule,
                                   uint64_t ciphertext) {
    uint32_t a;
    uint32_t b;
    unsigned int round_index;

    if (!rc532_exact_schedule_valid(schedule)) {
        return 0u;
    }

    a = (uint32_t)ciphertext;
    b = (uint32_t)(ciphertext >> RC532_EXACT_WORD_BITS);
    round_index = schedule->offset == 0u
        ? schedule->rounds + 1u
        : schedule->offset + schedule->rounds;
    while (round_index > (schedule->offset == 0u ? 1u : schedule->offset)) {
        --round_index;
        b = rc532_exact_rotr32(b - schedule->subkeys[2u * round_index + 1u], a) ^ a;
        a = rc532_exact_rotr32(a - schedule->subkeys[2u * round_index], b) ^ b;
    }
    if (schedule->offset == 0u) {
        b -= schedule->subkeys[1];
        a -= schedule->subkeys[0];
    }
    return (uint64_t)a | ((uint64_t)b << RC532_EXACT_WORD_BITS);
}

int rc532_exact_word_index_supported(unsigned int word_index) {
    return word_index < 2u;
}

uint32_t rc532_exact_encrypt_word_slice(const rc532_exact_key_t* schedule,
                                        uint32_t active_input,
                                        uint32_t fixed_input,
                                        unsigned int active_input_word,
                                        unsigned int output_word) {
    const uint64_t ciphertext = rc532_exact_encrypt_block(
        schedule,
        rc532_exact_make_slice_plaintext(active_input, fixed_input, active_input_word));

    if (!rc532_exact_word_index_supported(active_input_word) ||
        !rc532_exact_word_index_supported(output_word)) {
        return 0u;
    }
    return output_word == 0u ? (uint32_t)ciphertext :
        (uint32_t)(ciphertext >> RC532_EXACT_WORD_BITS);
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
    return sizeof(size_t) < sizeof(uint64_t) ? 0u : ((size_t)1u << RC532_EXACT_WORD_BITS);
}

size_t rc532_exact_required_codebook_bytes(void) {
    const size_t domain_size = rc532_exact_analysis_domain_size();

    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)
        ? 0u
        : domain_size * sizeof(uint32_t);
}

size_t rc532_exact_required_spectrum_bytes(void) {
    const size_t domain_size = rc532_exact_analysis_domain_size();

    return domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)
        ? 0u
        : domain_size * sizeof(double);
}

fwht_status_t rc532_exact_build_word_slice_codebook(
    const rc532_exact_key_t* schedule,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    uint32_t* codebook,
    size_t codebook_length) {
    fwht_status_t status;
    long long value;

    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = rc532_exact_validate_analysis_request(schedule,
                                                    active_input_word,
                                                    output_word,
                                                    codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = rc532_exact_encrypt_word_slice(schedule,
                                                                  (uint32_t)(uint64_t)value,
                                                                  fixed_input,
                                                                  active_input_word,
                                                                  output_word);
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_fill_linear_input_truth_table(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    double* truth_table,
    size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = rc532_exact_validate_analysis_request(schedule,
                                                    active_input_word,
                                                    output_word,
                                                    truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = codebook != NULL
            ? codebook[(size_t)value]
            : rc532_exact_encrypt_word_slice(schedule,
                                              (uint32_t)(uint64_t)value,
                                              fixed_input,
                                              active_input_word,
                                              output_word);

        truth_table[(size_t)value] = (rc532_exact_hamming_weight(output & output_mask) & 1u)
            ? -1.0
            : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_fill_linear_output_histogram(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status;
    long long value;

    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = rc532_exact_validate_analysis_request(schedule,
                                                    active_input_word,
                                                    output_word,
                                                    histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (histogram_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)histogram_length; ++value) {
        const uint32_t input = (uint32_t)(uint64_t)value;
        const uint32_t output = codebook != NULL
            ? codebook[(size_t)value]
            : rc532_exact_encrypt_word_slice(schedule,
                                              input,
                                              fixed_input,
                                              active_input_word,
                                              output_word);
        const double sign = (rc532_exact_hamming_weight(input & input_mask) & 1u)
            ? -1.0
            : 1.0;

#ifdef _OPENMP
        #pragma omp atomic update
#endif
        histogram[output] += sign;
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_linear_input_truth_table(schedule,
                                                                      output_mask,
                                                                      fixed_input,
                                                                      active_input_word,
                                                                      output_word,
                                                                      codebook,
                                                                      spectrum,
                                                                      spectrum_length);

    return status == FWHT_SUCCESS
        ? rc532_exact_transform_and_normalize(ctx, spectrum, spectrum_length)
        : status;
}

fwht_status_t rc532_exact_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_linear_output_histogram(schedule,
                                                                     input_mask,
                                                                     fixed_input,
                                                                     active_input_word,
                                                                     output_word,
                                                                     codebook,
                                                                     spectrum,
                                                                     spectrum_length);

    return status == FWHT_SUCCESS
        ? rc532_exact_transform_and_normalize(ctx, spectrum, spectrum_length)
        : status;
}

fwht_status_t rc532_exact_fill_dl_output_histogram(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    double* histogram,
    size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = rc532_exact_validate_analysis_request(schedule,
                                                    active_input_word,
                                                    output_word,
                                                    histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = rc532_exact_lowest_set_bit_index(input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t input = rc532_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired_input = input ^ (uint64_t)input_difference;
            const uint32_t left = codebook != NULL
                ? codebook[(size_t)input]
                : rc532_exact_encrypt_word_slice(schedule,
                                                  (uint32_t)input,
                                                  fixed_input,
                                                  active_input_word,
                                                  output_word);
            const uint32_t right = codebook != NULL
                ? codebook[(size_t)paired_input]
                : rc532_exact_encrypt_word_slice(schedule,
                                                  (uint32_t)paired_input,
                                                  fixed_input,
                                                  active_input_word,
                                                  output_word);

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[left ^ right] += 2.0;
        }
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    const uint32_t* codebook,
    fwht_context_t* ctx,
    double* spectrum,
    size_t spectrum_length) {
    fwht_status_t status = rc532_exact_fill_dl_output_histogram(schedule,
                                                                 input_difference,
                                                                 fixed_input,
                                                                 active_input_word,
                                                                 output_word,
                                                                 codebook,
                                                                 spectrum,
                                                                 spectrum_length);

    return status == FWHT_SUCCESS
        ? rc532_exact_transform_and_normalize(ctx, spectrum, spectrum_length)
        : status;
}

#ifdef USE_CUDA
extern fwht_status_t fwht_rc532_gpu_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
extern fwht_status_t fwht_rc532_gpu_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
extern fwht_status_t fwht_rc532_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
extern fwht_status_t fwht_rc532_gpu_word_slice_cube_output_xor(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    uint32_t* out_output_xor,
    int gpu_device);
extern fwht_status_t fwht_rc532_gpu_word_slice_cube_output_walsh(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* out_walsh,
    size_t walsh_length,
    int gpu_device);
#endif

fwht_status_t rc532_exact_gpu_linear_input_spectrum_from_output_mask(
    const rc532_exact_key_t* schedule,
    uint32_t output_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_rc532_gpu_linear_input_spectrum_from_output_mask(schedule,
                                                                  output_mask,
                                                                  fixed_input,
                                                                  active_input_word,
                                                                  output_word,
                                                                  spectrum,
                                                                  spectrum_length,
                                                                  gpu_device);
#else
    (void)schedule;
    (void)output_mask;
    (void)fixed_input;
    (void)active_input_word;
    (void)output_word;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t rc532_exact_gpu_linear_output_spectrum_from_input_mask(
    const rc532_exact_key_t* schedule,
    uint32_t input_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_rc532_gpu_linear_output_spectrum_from_input_mask(schedule,
                                                                  input_mask,
                                                                  fixed_input,
                                                                  active_input_word,
                                                                  output_word,
                                                                  spectrum,
                                                                  spectrum_length,
                                                                  gpu_device);
#else
    (void)schedule;
    (void)input_mask;
    (void)fixed_input;
    (void)active_input_word;
    (void)output_word;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t rc532_exact_gpu_dl_output_spectrum_from_input_difference(
    const rc532_exact_key_t* schedule,
    uint32_t input_difference,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_rc532_gpu_dl_output_spectrum_from_input_difference(schedule,
                                                                    input_difference,
                                                                    fixed_input,
                                                                    active_input_word,
                                                                    output_word,
                                                                    spectrum,
                                                                    spectrum_length,
                                                                    gpu_device);
#else
    (void)schedule;
    (void)input_difference;
    (void)fixed_input;
    (void)active_input_word;
    (void)output_word;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t rc532_exact_word_slice_cube_output_xor(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    uint32_t* out_output_xor) {
    const unsigned int cube_dimension = rc532_exact_hamming_weight(cube_mask);
    const uint64_t cube_size = UINT64_C(1) << cube_dimension;
    uint32_t output_xor = 0u;
    long long cube_index;

    if (out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!rc532_exact_schedule_valid(schedule) ||
        !rc532_exact_word_index_supported(active_input_word) ||
        !rc532_exact_word_index_supported(output_word) ||
        (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

#ifdef _OPENMP
    #pragma omp parallel for reduction(^:output_xor) schedule(static) if (cube_size >= (UINT64_C(1) << 16u))
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        uint64_t compressed_index = (uint64_t)cube_index;
        uint32_t remaining_mask = cube_mask;
        uint32_t active_input = cube_base;

        while (remaining_mask != 0u) {
            const uint32_t free_bit = remaining_mask & (~remaining_mask + 1u);

            if ((compressed_index & UINT64_C(1)) != 0u) {
                active_input |= free_bit;
            }
            compressed_index >>= 1u;
            remaining_mask &= remaining_mask - 1u;
        }
        output_xor ^= rc532_exact_encrypt_word_slice(schedule,
                                                      active_input,
                                                      fixed_input,
                                                      active_input_word,
                                                      output_word);
    }

    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_word_slice_cube_output_histogram(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* out_histogram,
    size_t histogram_length) {
    const unsigned int cube_dimension = rc532_exact_hamming_weight(cube_mask);
    const uint64_t cube_size = UINT64_C(1) << cube_dimension;
    fwht_status_t status;
    long long cube_index;

    if (out_histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = rc532_exact_validate_analysis_request(schedule,
                                                    active_input_word,
                                                    output_word,
                                                    histogram_length);
    if (status != FWHT_SUCCESS || (cube_base & cube_mask) != 0u) {
        return status == FWHT_SUCCESS ? FWHT_ERROR_INVALID_ARGUMENT : status;
    }
    memset(out_histogram, 0, histogram_length * sizeof(*out_histogram));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= (UINT64_C(1) << 16u))
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        uint64_t compressed_index = (uint64_t)cube_index;
        uint32_t remaining_mask = cube_mask;
        uint32_t active_input = cube_base;
        uint32_t output;

        while (remaining_mask != 0u) {
            const uint32_t free_bit = remaining_mask & (~remaining_mask + 1u);

            if ((compressed_index & UINT64_C(1)) != 0u) {
                active_input |= free_bit;
            }
            compressed_index >>= 1u;
            remaining_mask &= remaining_mask - 1u;
        }
        output = rc532_exact_encrypt_word_slice(schedule,
                                                 active_input,
                                                 fixed_input,
                                                 active_input_word,
                                                 output_word);
#ifdef _OPENMP
        #pragma omp atomic update
#endif
        out_histogram[output] += 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t rc532_exact_gpu_word_slice_cube_output_xor(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    uint32_t* out_output_xor,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_rc532_gpu_word_slice_cube_output_xor(schedule,
                                                      cube_base,
                                                      cube_mask,
                                                      fixed_input,
                                                      active_input_word,
                                                      output_word,
                                                      out_output_xor,
                                                      gpu_device);
#else
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)fixed_input;
    (void)active_input_word;
    (void)output_word;
    (void)out_output_xor;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t rc532_exact_gpu_word_slice_cube_output_walsh(
    const rc532_exact_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t fixed_input,
    unsigned int active_input_word,
    unsigned int output_word,
    double* out_walsh,
    size_t walsh_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_rc532_gpu_word_slice_cube_output_walsh(schedule,
                                                        cube_base,
                                                        cube_mask,
                                                        fixed_input,
                                                        active_input_word,
                                                        output_word,
                                                        out_walsh,
                                                        walsh_length,
                                                        gpu_device);
#else
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)fixed_input;
    (void)active_input_word;
    (void)output_word;
    (void)out_walsh;
    (void)walsh_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}