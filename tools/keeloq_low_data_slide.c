/*
 * Low-data KeeLoq slide-structure measurement harness.
 *
 * This is an oracle-ground-truth experiment: it uses the sampled secret key to
 * evaluate F=E_64 and labels real slid pairs.  It measures whether a public
 * plaintext structure changes the signal/noise ratio; it is not itself a key
 * recovery attack.
 */
#include "../ciphers/keeloq/keeloq_exact.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef enum {
    STRUCTURE_RANDOM,
    STRUCTURE_COUNTER,
    STRUCTURE_CUBE_LOW,
    STRUCTURE_CUBE_HIGH,
    STRUCTURE_CUBE_SPREAD,
    STRUCTURE_SESSIONS,
    STRUCTURE_RESPONSE_CHAIN,
    STRUCTURE_ORACLE_ORBIT
} structure_t;

typedef struct {
    size_t data_size;
    size_t trials;
    uint64_t seed;
    unsigned int macro_steps;
    uint32_t match_mask;
    uint32_t distinguished_mask;
    structure_t structure;
    const char* structure_name;
    const char* output_path;
    int append;
} options_t;

typedef struct {
    uint64_t exact;
    uint64_t partial_plain;
    uint64_t partial_joint;
    uint64_t distinguished_sources;
    uint64_t distinguished_exact;
} counts_t;

static uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31u);
}

static unsigned int popcount32(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount(value);
#else
    unsigned int count = 0u;
    while (value != 0u) { value &= value - 1u; ++count; }
    return count;
#endif
}

static uint32_t compress_mask(uint32_t value, uint32_t mask) {
    uint32_t compressed = 0u;
    unsigned int output_bit = 0u;
    while (mask != 0u) {
        const uint32_t bit = mask & (~mask + 1u);
        if ((value & bit) != 0u) compressed |= UINT32_C(1) << output_bit;
        mask &= mask - 1u;
        ++output_bit;
    }
    return compressed;
}

static uint32_t deposit_bits(uint32_t value, uint32_t mask) {
    uint32_t result = 0u;
    unsigned int input_bit = 0u;
    while (mask != 0u) {
        const uint32_t bit = mask & (~mask + 1u);
        if ((value & (UINT32_C(1) << input_bit)) != 0u) result |= bit;
        mask &= mask - 1u;
        ++input_bit;
    }
    return result;
}

static int compare_u32(const void* left, const void* right) {
    const uint32_t a = *(const uint32_t*)left;
    const uint32_t b = *(const uint32_t*)right;
    return (a > b) - (a < b);
}

static int compare_u64(const void* left, const void* right) {
    const uint64_t a = *(const uint64_t*)left;
    const uint64_t b = *(const uint64_t*)right;
    return (a > b) - (a < b);
}

static size_t equal_u32(const uint32_t* sorted, size_t count, uint32_t value) {
    const uint32_t* hit = bsearch(&value, sorted, count, sizeof(*sorted), compare_u32);
    if (hit == NULL) return 0u;
    const uint32_t* lo = hit;
    const uint32_t* hi = hit + 1;
    while (lo > sorted && lo[-1] == value) --lo;
    while (hi < sorted + count && *hi == value) ++hi;
    return (size_t)(hi - lo);
}

static size_t equal_u64(const uint64_t* sorted, size_t count, uint64_t value) {
    const uint64_t* hit = bsearch(&value, sorted, count, sizeof(*sorted), compare_u64);
    if (hit == NULL) return 0u;
    const uint64_t* lo = hit;
    const uint64_t* hi = hit + 1;
    while (lo > sorted && lo[-1] == value) --lo;
    while (hi < sorted + count && *hi == value) ++hi;
    return (size_t)(hi - lo);
}

static uint32_t cube_mask_for(structure_t structure, unsigned int dimension) {
    uint32_t mask = 0u;
    unsigned int index;
    if (structure == STRUCTURE_CUBE_LOW)
        return dimension == 32u ? UINT32_MAX : ((UINT32_C(1) << dimension) - 1u);
    if (structure == STRUCTURE_CUBE_HIGH)
        return dimension == 32u ? UINT32_MAX : ~((UINT32_C(1) << (32u - dimension)) - 1u);
    for (index = 0u; index < dimension; ++index)
        mask |= UINT32_C(1) << ((index * 13u) & 31u);
    return mask;
}

static unsigned int ceil_log2_size(size_t value) {
    unsigned int result = 0u;
    size_t power = 1u;
    while (power < value && result < 32u) { power <<= 1u; ++result; }
    return result;
}

static void make_plaintexts(const options_t* options,
                            uint64_t* rng,
                            const keeloq_exact_key_t* full,
                            const keeloq_exact_key_t* macro,
                            uint32_t* plaintexts) {
    const uint32_t offset = (uint32_t)splitmix64(rng);
    const uint32_t multiplier = (uint32_t)splitmix64(rng) | 1u;
    const unsigned int dimension = ceil_log2_size(options->data_size);
    const uint32_t cube_mask = cube_mask_for(options->structure, dimension);
    const uint32_t cube_base = offset & ~cube_mask;
    size_t index;

    for (index = 0u; index < options->data_size; ++index) {
        switch (options->structure) {
            case STRUCTURE_RANDOM:
                plaintexts[index] = offset + multiplier * (uint32_t)index;
                break;
            case STRUCTURE_COUNTER:
                plaintexts[index] = offset + (uint32_t)index;
                break;
            case STRUCTURE_CUBE_LOW:
            case STRUCTURE_CUBE_HIGH:
            case STRUCTURE_CUBE_SPREAD:
                plaintexts[index] = cube_base ^ deposit_bits((uint32_t)index, cube_mask);
                break;
            case STRUCTURE_SESSIONS: {
                const uint32_t session = (uint32_t)(index & 15u);
                const uint32_t counter = (uint32_t)(index >> 4u);
                plaintexts[index] = (offset & UINT32_C(0xffff0000)) ^
                    (session << 12u) ^ counter;
                break;
            }
            case STRUCTURE_RESPONSE_CHAIN:
                plaintexts[index] = index == 0u ? offset :
                    keeloq_exact_encrypt_block(full, plaintexts[index - 1u]);
                break;
            case STRUCTURE_ORACLE_ORBIT:
                plaintexts[index] = index == 0u ? offset :
                    keeloq_exact_encrypt_block(macro, plaintexts[index - 1u]);
                break;
        }
    }
}

static uint32_t apply_macro(const keeloq_exact_key_t* macro,
                            uint32_t value,
                            unsigned int steps) {
    unsigned int step;
    for (step = 0u; step < steps; ++step)
        value = keeloq_exact_encrypt_block(macro, value);
    return value;
}

static int run_trial(const options_t* options, uint64_t* rng, counts_t* counts) {
    const size_t n = options->data_size;
    uint32_t* plaintexts = malloc(n * sizeof(*plaintexts));
    uint32_t* peeled = malloc(n * sizeof(*peeled));
    uint32_t* sorted_plaintexts = malloc(n * sizeof(*sorted_plaintexts));
    uint32_t* plain_signatures = malloc(n * sizeof(*plain_signatures));
    uint64_t* joint_signatures = malloc(n * sizeof(*joint_signatures));
    keeloq_exact_key_t full;
    keeloq_exact_key_t final16;
    keeloq_exact_key_t macro;
    const uint64_t key = splitmix64(rng);
    size_t index;

    if (plaintexts == NULL || peeled == NULL || sorted_plaintexts == NULL ||
        plain_signatures == NULL || joint_signatures == NULL) {
        free(plaintexts); free(peeled); free(sorted_plaintexts);
        free(plain_signatures); free(joint_signatures);
        return 0;
    }
    keeloq_exact_init_key_le64(&full, key, 528u);
    keeloq_exact_init_key_le64(&final16, key, 16u);
    keeloq_exact_init_key_le64(&macro, key, 64u);
    make_plaintexts(options, rng, &full, &macro, plaintexts);

    for (index = 0u; index < n; ++index) {
        const uint32_t ciphertext = keeloq_exact_encrypt_block(&full, plaintexts[index]);
        peeled[index] = keeloq_exact_decrypt_block(&final16, ciphertext);
        sorted_plaintexts[index] = plaintexts[index];
        plain_signatures[index] = compress_mask(plaintexts[index], options->match_mask);
        joint_signatures[index] = ((uint64_t)plain_signatures[index] << 32u) |
            compress_mask(peeled[index], options->match_mask);
    }
    qsort(sorted_plaintexts, n, sizeof(*sorted_plaintexts), compare_u32);
    qsort(plain_signatures, n, sizeof(*plain_signatures), compare_u32);
    qsort(joint_signatures, n, sizeof(*joint_signatures), compare_u64);

    for (index = 0u; index < n; ++index) {
        const uint32_t target_plain = apply_macro(&macro, plaintexts[index], options->macro_steps);
        const uint32_t target_peeled = apply_macro(&macro, peeled[index], options->macro_steps);
        const uint32_t plain_signature = compress_mask(target_plain, options->match_mask);
        const uint64_t joint_signature = ((uint64_t)plain_signature << 32u) |
            compress_mask(target_peeled, options->match_mask);
        size_t exact = equal_u32(sorted_plaintexts, n, target_plain);
        size_t partial_plain = equal_u32(plain_signatures, n, plain_signature);
        size_t partial_joint = equal_u64(joint_signatures, n, joint_signature);

        /* The slide birthday model counts ordered pairs with distinct records. */
        if (target_plain == plaintexts[index] && exact != 0u) --exact;
        if (plain_signature == compress_mask(plaintexts[index], options->match_mask) &&
            partial_plain != 0u) --partial_plain;
        if (joint_signature ==
                (((uint64_t)compress_mask(plaintexts[index], options->match_mask) << 32u) |
                 compress_mask(peeled[index], options->match_mask)) &&
            partial_joint != 0u) --partial_joint;

        counts->exact += exact;
        counts->partial_plain += partial_plain;
        counts->partial_joint += partial_joint;
        if ((target_plain & options->distinguished_mask) == 0u) {
            ++counts->distinguished_sources;
            counts->distinguished_exact += exact;
        }
    }

    free(plaintexts); free(peeled); free(sorted_plaintexts);
    free(plain_signatures); free(joint_signatures);
    return 1;
}

static void usage(const char* program) {
    fprintf(stderr,
        "Usage: %s --data-size N --structure NAME --match-mask HEX [options]\n\n"
        "Structures: random, counter, cube-low, cube-high, cube-spread, sessions,\n"
        "            response-chain, oracle-orbit\n"
        "Options:\n"
        "  --trials N                 Independent keys/datasets (default: 32)\n"
        "  --seed U64                 Reproducible seed (default: 0x20260802)\n"
        "  --macro-steps N            Slide distance in 64-round units: 1..3\n"
        "  --distinguished-mask HEX   Target bits required to be zero\n"
        "  --csv-output PATH          Write one aggregate CSV row\n"
        "  --append                   Append and omit the CSV header\n",
        program);
}

static int parse_u64(const char* text, uint64_t* output) {
    char* end = NULL;
    unsigned long long value;
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return 0;
    *output = (uint64_t)value;
    return 1;
}

static int parse_options(int argc, char** argv, options_t* options) {
    int index;
    memset(options, 0, sizeof(*options));
    options->trials = 32u;
    options->seed = UINT64_C(0x20260802);
    options->macro_steps = 1u;
    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];
        uint64_t value;
        if (strcmp(arg, "--help") == 0) { usage(argv[0]); return 1; }
        if (strcmp(arg, "--append") == 0) { options->append = 1; continue; }
        if (++index >= argc) { fprintf(stderr, "Missing value after %s\n", arg); return -1; }
        if (strcmp(arg, "--data-size") == 0) {
            if (!parse_u64(argv[index], &value) || value < 2u || value >= 65536u)
                return fprintf(stderr, "--data-size must be in [2, 65535]\n"), -1;
            options->data_size = (size_t)value;
        } else if (strcmp(arg, "--trials") == 0) {
            if (!parse_u64(argv[index], &value) || value == 0u || value > 100000u)
                return fprintf(stderr, "invalid --trials\n"), -1;
            options->trials = (size_t)value;
        } else if (strcmp(arg, "--seed") == 0) {
            if (!parse_u64(argv[index], &options->seed)) return -1;
        } else if (strcmp(arg, "--macro-steps") == 0) {
            if (!parse_u64(argv[index], &value) || value < 1u || value > 3u) return -1;
            options->macro_steps = (unsigned int)value;
        } else if (strcmp(arg, "--match-mask") == 0) {
            if (!parse_u64(argv[index], &value) || value > UINT32_MAX || value == 0u) return -1;
            options->match_mask = (uint32_t)value;
        } else if (strcmp(arg, "--distinguished-mask") == 0) {
            if (!parse_u64(argv[index], &value) || value > UINT32_MAX) return -1;
            options->distinguished_mask = (uint32_t)value;
        } else if (strcmp(arg, "--csv-output") == 0) {
            options->output_path = argv[index];
        } else if (strcmp(arg, "--structure") == 0) {
            options->structure_name = argv[index];
            if (strcmp(argv[index], "random") == 0) options->structure = STRUCTURE_RANDOM;
            else if (strcmp(argv[index], "counter") == 0) options->structure = STRUCTURE_COUNTER;
            else if (strcmp(argv[index], "cube-low") == 0) options->structure = STRUCTURE_CUBE_LOW;
            else if (strcmp(argv[index], "cube-high") == 0) options->structure = STRUCTURE_CUBE_HIGH;
            else if (strcmp(argv[index], "cube-spread") == 0) options->structure = STRUCTURE_CUBE_SPREAD;
            else if (strcmp(argv[index], "sessions") == 0) options->structure = STRUCTURE_SESSIONS;
            else if (strcmp(argv[index], "response-chain") == 0) options->structure = STRUCTURE_RESPONSE_CHAIN;
            else if (strcmp(argv[index], "oracle-orbit") == 0) options->structure = STRUCTURE_ORACLE_ORBIT;
            else return fprintf(stderr, "unknown structure: %s\n", argv[index]), -1;
        } else return fprintf(stderr, "unknown option: %s\n", arg), -1;
    }
    if (options->data_size == 0u || options->match_mask == 0u ||
        options->structure_name == NULL || options->output_path == NULL) {
        usage(argv[0]); return -1;
    }
    return 0;
}

int main(int argc, char** argv) {
    options_t options;
    counts_t counts = {0u, 0u, 0u, 0u, 0u};
    uint64_t rng;
    FILE* output;
    size_t trial;
    struct timespec start, finish;
    const int parsed = parse_options(argc, argv, &options);
    if (parsed != 0) return parsed > 0 ? 0 : 2;
    rng = options.seed;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (trial = 0u; trial < options.trials; ++trial) {
        if (!run_trial(&options, &rng, &counts)) {
            fputs("allocation failure\n", stderr); return 1;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &finish);
    output = fopen(options.output_path, options.append ? "a" : "w");
    if (output == NULL) { perror(options.output_path); return 1; }
    if (!options.append)
        fputs("structure,data_size,trials,macro_steps,match_mask,match_bits,distinguished_mask,exact_hits,partial_plain_candidates,partial_joint_candidates,distinguished_sources,distinguished_exact_hits,expected_random_hits,success_probability,elapsed_seconds\n", output);
    {
        const double expected = (double)options.trials * (double)options.data_size *
            (double)(options.data_size - 1u) / 4294967296.0;
        const double success = 1.0 - exp(-(double)options.data_size *
            (double)(options.data_size - 1u) / 4294967296.0);
        const double elapsed = (double)(finish.tv_sec - start.tv_sec) +
            1e-9 * (double)(finish.tv_nsec - start.tv_nsec);
        fprintf(output, "%s,%zu,%zu,%u,0x%08" PRIx32 ",%u,0x%08" PRIx32
            ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
            ",%" PRIu64 ",%.9g,%.9g,%.6f\n",
            options.structure_name, options.data_size, options.trials,
            options.macro_steps, options.match_mask, popcount32(options.match_mask),
            options.distinguished_mask, counts.exact, counts.partial_plain,
            counts.partial_joint, counts.distinguished_sources,
            counts.distinguished_exact, expected, success, elapsed);
    }
    fclose(output);
    return 0;
}
