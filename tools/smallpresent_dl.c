#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "smallpresent.h"

typedef enum {
    SMALLPRESENT_DL_FIXED_INPUT,
    SMALLPRESENT_DL_FIXED_OUTPUT
} smallpresent_dl_fixed_side_t;

typedef struct {
    unsigned int ns;
    unsigned int rounds;
    uint32_t fixed_difference;
    uint32_t free_mask;
    size_t key_count;
    uint64_t seed;
    int threads;
    smallpresent_dl_fixed_side_t fixed_side;
    const char* csv_output;
} smallpresent_dl_options_t;

static int smallpresent_dl_parse_u64(const char* text, uint64_t* value) {
    char* end = NULL;
    unsigned long long parsed;

    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *value = (uint64_t)parsed;
    return 1;
}

static uint64_t smallpresent_dl_next_random_u64(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void smallpresent_dl_random_key(uint64_t* state,
                                       uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    uint64_t low = smallpresent_dl_next_random_u64(state);
    const uint64_t high = smallpresent_dl_next_random_u64(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        key[SMALLPRESENT_KEY_BYTES - 1u - index] = (uint8_t)low;
        low >>= 8u;
    }
    key[1] = (uint8_t)(high >> 8u);
    key[0] = (uint8_t)high;
}

static unsigned int smallpresent_dl_parity(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_parity(value);
#else
    unsigned int result = 0u;

    while (value != 0u) {
        result ^= value & 1u;
        value >>= 1u;
    }
    return result;
#endif
}

static void smallpresent_dl_format_key(const uint8_t key[SMALLPRESENT_KEY_BYTES],
                                       char text[2u * SMALLPRESENT_KEY_BYTES + 3u]) {
    size_t index;

    text[0] = '0';
    text[1] = 'x';
    for (index = 0u; index < SMALLPRESENT_KEY_BYTES; ++index) {
        snprintf(text + 2u + 2u * index, 3u, "%02x", key[index]);
    }
}

static double smallpresent_dl_evaluate(const smallpresent_schedule_t* schedule,
                                       smallpresent_dl_fixed_side_t fixed_side,
                                       uint32_t fixed_difference,
                                       uint32_t free_mask,
                                       size_t domain_size) {
    int64_t sum = 0;
    uint64_t point;

#ifdef _OPENMP
#pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (point = 0u; point < (uint64_t)domain_size; ++point) {
        uint32_t derivative;

        if (fixed_side == SMALLPRESENT_DL_FIXED_INPUT) {
            derivative = (uint32_t)(smallpresent_encrypt_block(schedule, point) ^
                                    smallpresent_encrypt_block(schedule, point ^ fixed_difference));
        } else {
            derivative = (uint32_t)(smallpresent_decrypt_block(schedule, point) ^
                                    smallpresent_decrypt_block(schedule, point ^ fixed_difference));
        }
        sum += smallpresent_dl_parity(derivative & free_mask) == 0u ? 1 : -1;
    }
    return (double)sum / (double)domain_size;
}

static void smallpresent_dl_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --ns N --rounds R (--input-difference HEX --output-mask HEX | --output-difference HEX --input-mask HEX) --num-keys K --seed U64 --csv-output PATH [--threads N]\n\n"
            "Evaluates one exact SmallPRESENT differential-linear correlation over independently generated keys.\n"
            "R means R complete AddRoundKey/S-box/pLayer rounds followed by whitening.\n",
            program);
}

static int smallpresent_dl_parse(int argc,
                                 char** argv,
                                 smallpresent_dl_options_t* options) {
    int index;
    int input_difference_set = 0;
    int output_difference_set = 0;
    int input_mask_set = 0;
    int output_mask_set = 0;

    memset(options, 0, sizeof(*options));
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        uint64_t value;

        if (strcmp(argument, "--help") == 0) {
            return 1;
        }
        if (++index >= argc) {
            return -1;
        }
        if (strcmp(argument, "--ns") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->ns = (unsigned int)value;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->rounds = (unsigned int)value;
        } else if (strcmp(argument, "--input-difference") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->fixed_difference = (uint32_t)value;
            input_difference_set = 1;
        } else if (strcmp(argument, "--output-difference") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->fixed_difference = (uint32_t)value;
            output_difference_set = 1;
        } else if (strcmp(argument, "--input-mask") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->free_mask = (uint32_t)value;
            input_mask_set = 1;
        } else if (strcmp(argument, "--output-mask") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->free_mask = (uint32_t)value;
            output_mask_set = 1;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->key_count = (size_t)value;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &options->seed)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!smallpresent_dl_parse_u64(argv[index], &value) || value > INT_MAX) return -1;
            options->threads = (int)value;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output = argv[index];
        } else {
            return -1;
        }
    }
    if (input_difference_set && output_mask_set && !output_difference_set && !input_mask_set) {
        options->fixed_side = SMALLPRESENT_DL_FIXED_INPUT;
    } else if (output_difference_set && input_mask_set && !input_difference_set && !output_mask_set) {
        options->fixed_side = SMALLPRESENT_DL_FIXED_OUTPUT;
    } else {
        return -1;
    }
    return options->ns >= 1u && options->ns <= SMALLPRESENT_MAX_EXACT_NS &&
        options->rounds >= 1u && options->rounds <= SMALLPRESENT_MAX_ROUNDS &&
        options->fixed_difference != 0u && options->free_mask != 0u &&
        options->key_count >= 1u && options->csv_output != NULL ? 0 : -1;
}

int main(int argc, char** argv) {
    smallpresent_dl_options_t options;
    const int parse_status = smallpresent_dl_parse(argc, argv, &options);
    uint32_t block_mask;
    size_t domain_size;
    FILE* output;
    uint64_t random_state;
    double sum_abs = 0.0;
    double sum_squares = 0.0;
    size_t key_index;

    if (parse_status != 0) {
        smallpresent_dl_usage(argv[0]);
        return parse_status > 0 ? 0 : 1;
    }
    block_mask = (uint32_t)smallpresent_block_mask(options.ns);
    domain_size = smallpresent_domain_size(options.ns);
    if ((options.fixed_difference & ~block_mask) != 0u ||
        (options.free_mask & ~block_mask) != 0u) {
        fputs("Difference and mask must fit the SmallPRESENT block size.\n", stderr);
        return 1;
    }
    if (options.threads > 0) {
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(options.threads);
#else
        fputs("This build does not support --threads because OpenMP is unavailable.\n", stderr);
        return 1;
#endif
    }
    output = fopen(options.csv_output, "w");
    if (output == NULL) {
        perror(options.csv_output);
        return 1;
    }
    fprintf(output,
            "# type=DifferentialLinear ns=%u block_bits=%u rounds=%u fixed_side=%s fixed_difference=0x%08" PRIx32
            " free_mask=0x%08" PRIx32 " num_keys=%zu seed=0x%016" PRIx64 "\n",
            options.ns,
            4u * options.ns,
            options.rounds,
            options.fixed_side == SMALLPRESENT_DL_FIXED_INPUT ? "input" : "output",
            options.fixed_difference,
            options.free_mask,
            options.key_count,
            options.seed);
    fputs("key_index,key_hex,value\n", output);
    printf("SmallPRESENT-%u exact pinned differential-linear evaluation: %zu keys, 2^%u inputs per key\n",
           options.ns,
           options.key_count,
           4u * options.ns);
    random_state = options.seed;
    for (key_index = 0u; key_index < options.key_count; ++key_index) {
        smallpresent_schedule_t schedule;
        uint8_t key[SMALLPRESENT_KEY_BYTES];
        char key_text[2u * SMALLPRESENT_KEY_BYTES + 3u];
        double value;

        smallpresent_dl_random_key(&random_state, key);
        if (!smallpresent_init_schedule(&schedule, key, options.ns, options.rounds)) {
            fputs("Unable to initialize SmallPRESENT schedule.\n", stderr);
            fclose(output);
            return 1;
        }
        value = smallpresent_dl_evaluate(&schedule,
                                         options.fixed_side,
                                         options.fixed_difference,
                                         options.free_mask,
                                         domain_size);
        smallpresent_dl_format_key(key, key_text);
        fprintf(output, "%zu,%s,%.17g\n", key_index, key_text, value);
        sum_abs += fabs(value);
        sum_squares += value * value;
        fprintf(stderr, "[%zu/%zu] coefficient=%+.8g\n", key_index + 1u, options.key_count, value);
    }
    fclose(output);
    printf("mean_abs=%.17g rms=%.17g\n",
           sum_abs / (double)options.key_count,
           sqrt(sum_squares / (double)options.key_count));
    return 0;
}