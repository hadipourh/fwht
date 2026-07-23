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

typedef struct {
    unsigned int ns;
    unsigned int rounds;
    uint32_t input_mask;
    uint32_t output_mask;
    size_t key_count;
    uint64_t seed;
    int threads;
    const char* csv_output;
} smallpresent_linear_options_t;

static int smallpresent_linear_parse_u64(const char* text, uint64_t* value) {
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

static uint64_t smallpresent_linear_next_random_u64(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void smallpresent_linear_random_key(uint64_t* state,
                                           uint8_t key[SMALLPRESENT_KEY_BYTES]) {
    uint64_t low = smallpresent_linear_next_random_u64(state);
    const uint64_t high = smallpresent_linear_next_random_u64(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        key[SMALLPRESENT_KEY_BYTES - 1u - index] = (uint8_t)low;
        low >>= 8u;
    }
    key[1] = (uint8_t)(high >> 8u);
    key[0] = (uint8_t)high;
}

static unsigned int smallpresent_linear_parity(uint32_t value) {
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

static void smallpresent_linear_format_key(const uint8_t key[SMALLPRESENT_KEY_BYTES],
                                           char text[2u * SMALLPRESENT_KEY_BYTES + 3u]) {
    size_t index;

    text[0] = '0';
    text[1] = 'x';
    for (index = 0u; index < SMALLPRESENT_KEY_BYTES; ++index) {
        snprintf(text + 2u + 2u * index, 3u, "%02x", key[index]);
    }
}

static double smallpresent_linear_evaluate(const smallpresent_schedule_t* schedule,
                                           uint32_t input_mask,
                                           uint32_t output_mask,
                                           size_t domain_size) {
    int64_t sum = 0;
    uint64_t plaintext;

#ifdef _OPENMP
#pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (plaintext = 0u; plaintext < (uint64_t)domain_size; ++plaintext) {
        const uint32_t ciphertext = (uint32_t)smallpresent_encrypt_block(schedule, plaintext);
        const unsigned int parity = smallpresent_linear_parity(((uint32_t)plaintext & input_mask) ^
                                                                (ciphertext & output_mask));

        sum += parity == 0u ? 1 : -1;
    }
    return (double)sum / (double)domain_size;
}

static void smallpresent_linear_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --ns N --rounds R --input-mask HEX --output-mask HEX --num-keys K --seed U64 --csv-output PATH [--threads N]\n\n"
            "Evaluates one exact SmallPRESENT linear correlation over independently generated keys.\n"
            "R means R complete AddRoundKey/S-box/pLayer rounds followed by whitening.\n",
            program);
}

static int smallpresent_linear_parse(int argc,
                                     char** argv,
                                     smallpresent_linear_options_t* options) {
    int index;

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
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->ns = (unsigned int)value;
        } else if (strcmp(argument, "--rounds") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > UINT_MAX) return -1;
            options->rounds = (unsigned int)value;
        } else if (strcmp(argument, "--input-mask") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->input_mask = (uint32_t)value;
        } else if (strcmp(argument, "--output-mask") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->output_mask = (uint32_t)value;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > SIZE_MAX) return -1;
            options->key_count = (size_t)value;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &options->seed)) return -1;
        } else if (strcmp(argument, "--threads") == 0) {
            if (!smallpresent_linear_parse_u64(argv[index], &value) || value > INT_MAX) return -1;
            options->threads = (int)value;
        } else if (strcmp(argument, "--csv-output") == 0) {
            options->csv_output = argv[index];
        } else {
            return -1;
        }
    }
    return options->ns >= 1u && options->ns <= SMALLPRESENT_MAX_EXACT_NS &&
        options->rounds >= 1u && options->rounds <= SMALLPRESENT_MAX_ROUNDS &&
        options->input_mask != 0u && options->output_mask != 0u &&
        options->key_count >= 1u && options->csv_output != NULL ? 0 : -1;
}

int main(int argc, char** argv) {
    smallpresent_linear_options_t options;
    const int parse_status = smallpresent_linear_parse(argc, argv, &options);
    uint32_t block_mask;
    size_t domain_size;
    FILE* output;
    uint64_t random_state;
    double sum_abs = 0.0;
    double sum_squares = 0.0;
    size_t key_index;

    if (parse_status != 0) {
        smallpresent_linear_usage(argv[0]);
        return parse_status > 0 ? 0 : 1;
    }
    block_mask = (uint32_t)smallpresent_block_mask(options.ns);
    domain_size = smallpresent_domain_size(options.ns);
    if ((options.input_mask & ~block_mask) != 0u || (options.output_mask & ~block_mask) != 0u) {
        fputs("Input and output masks must fit the SmallPRESENT block size.\n", stderr);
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
            "# type=Linear ns=%u block_bits=%u rounds=%u input_mask=0x%08" PRIx32
            " output_mask=0x%08" PRIx32 " num_keys=%zu seed=0x%016" PRIx64 "\n",
            options.ns,
            4u * options.ns,
            options.rounds,
            options.input_mask,
            options.output_mask,
            options.key_count,
            options.seed);
    fputs("key_index,key_hex,value\n", output);
    printf("SmallPRESENT-%u exact pinned linear evaluation: %zu keys, 2^%u inputs per key\n",
           options.ns,
           options.key_count,
           4u * options.ns);
    random_state = options.seed;
    for (key_index = 0u; key_index < options.key_count; ++key_index) {
        smallpresent_schedule_t schedule;
        uint8_t key[SMALLPRESENT_KEY_BYTES];
        char key_text[2u * SMALLPRESENT_KEY_BYTES + 3u];
        double value;

        smallpresent_linear_random_key(&random_state, key);
        if (!smallpresent_init_schedule(&schedule, key, options.ns, options.rounds)) {
            fputs("Unable to initialize SmallPRESENT schedule.\n", stderr);
            fclose(output);
            return 1;
        }
        value = smallpresent_linear_evaluate(&schedule,
                                             options.input_mask,
                                             options.output_mask,
                                             domain_size);
        smallpresent_linear_format_key(key, key_text);
        fprintf(output, "%zu,%s,%.17g\n", key_index, key_text, value);
        sum_abs += fabs(value);
        sum_squares += value * value;
        fprintf(stderr, "[%zu/%zu] correlation=%+.8g\n", key_index + 1u, options.key_count, value);
    }
    fclose(output);
    printf("mean_abs=%.17g rms=%.17g\n",
           sum_abs / (double)options.key_count,
           sqrt(sum_squares / (double)options.key_count));
    return 0;
}