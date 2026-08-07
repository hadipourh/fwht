#ifndef SIMON32_INTEGRAL_CIPHER_HEADER
#include "../ciphers/simon/simon32_exact.h"
#else
#include SIMON32_INTEGRAL_CIPHER_HEADER
#endif

#ifndef SIMON32_INTEGRAL_CIPHER_NAME
#define SIMON32_INTEGRAL_CIPHER_NAME "Simon32"
#endif

#ifndef SIMON32_INTEGRAL_ROUNDS_RANGE
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 32]"
#endif

#ifndef SIMON32_INTEGRAL_CSV_EXTRA_HEADER
#define SIMON32_INTEGRAL_CSV_EXTRA_HEADER ""
#endif

#ifndef SIMON32_INTEGRAL_CSV_EXTRA_FIELDS
#define SIMON32_INTEGRAL_CSV_EXTRA_FIELDS(output, options) ((void)(output), (void)(options))
#endif

#ifndef SIMON32_INTEGRAL_REPORT_EXTRA
#define SIMON32_INTEGRAL_REPORT_EXTRA(output) ((void)(output))
#endif

#ifndef SIMON32_INTEGRAL_OPTIONS_EXTRA_FIELDS
#define SIMON32_INTEGRAL_OPTIONS_EXTRA_FIELDS
#endif

#ifndef SIMON32_INTEGRAL_PARSE_KEY
#define SIMON32_INTEGRAL_PARSE_KEY(text, options) \
    simon32_integral_parse_u64((text), &(options)->key)
#endif

#ifndef SIMON32_INTEGRAL_KEY_USAGE
#define SIMON32_INTEGRAL_KEY_USAGE \
    "  --key <hex64>         One 64-bit master key in hexadecimal.\n"
#endif

#ifndef SIMON32_INTEGRAL_PARSE_EXTRA_OPTION
#define SIMON32_INTEGRAL_PARSE_EXTRA_OPTION(argument, argc, argv, index, options) \
    ((void)(argument), (void)(argc), (void)(argv), (void)(index), (void)(options), 0)
#endif

#ifndef SIMON32_INTEGRAL_VALIDATE_EXTRA_OPTIONS
#define SIMON32_INTEGRAL_VALIDATE_EXTRA_OPTIONS(options) ((void)(options), 1)
#endif

#ifndef SIMON32_INTEGRAL_SINGLE_KEY_EXAMPLE
#define SIMON32_INTEGRAL_SINGLE_KEY_EXAMPLE "--key 0x1918111009080100"
#endif

#ifndef SIMON32_INTEGRAL_KEY_SYNOPSIS
#define SIMON32_INTEGRAL_KEY_SYNOPSIS "--key <hex64>"
#endif

#ifndef SIMON32_INTEGRAL_WRITE_SINGLE_KEY
#define SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options) \
    fprintf((output), "0x%016" PRIx64, (options)->key)
#endif

#ifndef SIMON32_INTEGRAL_WRITE_RANDOM_KEY
#define SIMON32_INTEGRAL_WRITE_RANDOM_KEY(output, options) \
    ((void)(options), fputc(',', (output)))
#endif

#ifndef SIMON32_INTEGRAL_INIT_SCHEDULE
#define SIMON32_INTEGRAL_INIT_SCHEDULE(schedule, options, random_state) \
    simon32_exact_init_key_le64((schedule), \
                                (options)->key_is_set ? (options)->key : \
                                    simon32_integral_splitmix64_next((random_state)), \
                                (options)->rounds)
#endif

#ifndef SIMON32_INTEGRAL_CSV_SAMPLE_HEADER
#define SIMON32_INTEGRAL_CSV_SAMPLE_HEADER "key_mode,key_hex,num_keys"
#endif

#ifndef SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE
#define SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE "single_key"
#endif

#ifndef SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE
#define SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE(options) ((void)(options), "random_keys")
#endif

#ifndef SIMON32_INTEGRAL_SAMPLE_SINGULAR
#define SIMON32_INTEGRAL_SAMPLE_SINGULAR "key"
#endif

#ifndef SIMON32_INTEGRAL_SAMPLE_PLURAL
#define SIMON32_INTEGRAL_SAMPLE_PLURAL "keys"
#endif

#ifndef SIMON32_INTEGRAL_PROGRESS_LABEL
#define SIMON32_INTEGRAL_PROGRESS_LABEL "key"
#endif

#ifndef SIMON32_INTEGRAL_PRINT_SAMPLE_PLAN_EXTRA
#define SIMON32_INTEGRAL_PRINT_SAMPLE_PLAN_EXTRA(output, options) \
    ((void)(output), (void)(options))
#endif

#ifndef SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP
#define SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(options) ((void)(options), 0)
#endif

#ifndef SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_BITS
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_BITS(options) ((void)(options), 0u)
#endif

#ifndef SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_SYNOPSIS
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_SYNOPSIS ""
#endif

#ifndef SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_USAGE
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_USAGE ""
#endif

#ifndef SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_DETAILS
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_DETAILS ""
#endif

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define SIMON32_INTEGRAL_V2_UNSEEN UINT8_C(0xfe)

typedef struct {
    unsigned int rounds;
    uint64_t key;
    uint64_t seed;
    uint32_t cube_base;
    uint32_t cube_mask;
    const char* v2_csv_output_path;
    const char* zero_csv_output_path;
    const char* report_output_path;
    size_t key_count;
    size_t v2_top_k;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool cube_mask_is_set;
    bool cube_mask_sweep;
    bool v2_top_is_set;
    bool force;
    bool dry_run;
    SIMON32_INTEGRAL_OPTIONS_EXTRA_FIELDS
} simon32_integral_options_t;

typedef struct {
    uint32_t output_mask;
    uint8_t min_count_v2;
    uint8_t keys_above_min_v2;
} simon32_integral_v2_entry_t;

typedef struct {
    uint32_t expected_output_xor;
    uint32_t first_different_output_xor;
    size_t first_different_key_index;
    uint32_t difference_pivots[SIMON32_EXACT_BLOCK_BITS];
    size_t difference_rank;
    bool has_expected_output_xor;
    bool is_constant;
} simon32_integral_constant_sum_t;

static void simon32_integral_print_usage(const char* program) {
    fprintf(stderr,
                "Usage: %s --rounds <n> (" SIMON32_INTEGRAL_KEY_SYNOPSIS " | --num-keys <n> --seed <hex64>) \\\n"
                "            (--cube-mask <hex32> | --cube-mask-sweep" SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_SYNOPSIS ") [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>          Number of " SIMON32_INTEGRAL_CIPHER_NAME
            " rounds " SIMON32_INTEGRAL_ROUNDS_RANGE ".\n"
            SIMON32_INTEGRAL_KEY_USAGE
            "  --num-keys <n>        Evaluate n deterministic sampled master keys.\n"
            "  --seed <u64>          SplitMix64 seed required with --num-keys.\n"
            "  --cube-mask <hex32>   Free input coordinates of one cube.\n"
            "  --cube-mask-sweep     Evaluate 32 cubes with exactly one inactive input bit.\n"
            "  --cube-base <hex32>   Fixed input coordinates (default: 0).\n"
            SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_USAGE
            "  --v2-csv-output <path>  Write top component-count divisibility candidates.\n"
            "  --v2-top <n>          Candidates to retain in the divisibility CSV (default: 256).\n"
            "  --zero-csv-output <path>  Write components with zero ones for every tested key.\n"
            "  --report-output <path>  Write the constant-parity kernel-basis report.\n"
            "  --backend <name>      auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>         OpenMP thread count for CPU/OpenMP (default: runtime).\n"
            "  --gpu-device <n>      CUDA device index (default: 0).\n"
            "  --dry-run             Print the exact cube plan without evaluating it.\n"
            "  --force               Required for cubes with 2^27 points and all-output divisibility.\n"
            "  --help                Show this message.\n"
            "\n"
            "The cube is { cube_base XOR subset(cube_mask) }. A direct --cube-mask base must not\n"
            "set a free bit.\n"
            "--cube-mask-sweep fixes cube_base to zero and evaluates UINT32_MAX with each\n"
            "input bit cleared in turn; optional output paths gain .inactive-bit-00 through\n"
            ".inactive-bit-31 suffixes. Each sweep cube has 2^31 points and requires --force.\n"
            SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_DETAILS
            "Without an auxiliary output, this tool checks constant XOR sums of encrypted cube\n"
            "outputs and reports masks whose component sums are constant over tested keys.\n"
            "Divisibility computes every output component count through one output histogram\n"
            "and FWHT per key; v2(count) is finite only for nonzero component counts.\n"
            "No Markov, wrong-key, or independence assumption is used.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 8 " SIMON32_INTEGRAL_SINGLE_KEY_EXAMPLE " --cube-mask 0x0000ffff\n"
            "  %s --rounds 8 --num-keys 64 --seed 0x1234 --cube-mask 0x0000ffff --backend gpu\n",
            program,
            program,
            program);
}

static int simon32_integral_parse_u64(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *out_value = (uint64_t)parsed;
    return 1;
}

static int simon32_integral_parse_u32(const char* text, uint32_t* out_value) {
    uint64_t value;

    if (!simon32_integral_parse_u64(text, &value) || value > UINT32_MAX) {
        return 0;
    }
    *out_value = (uint32_t)value;
    return 1;
}

static int simon32_integral_parse_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed > SIZE_MAX) {
        return 0;
    }
    *out_value = (size_t)parsed;
    return 1;
}

static int simon32_integral_allocation_fits(size_t count, size_t element_size) {
    return element_size == 0u || count <= SIZE_MAX / element_size;
}

static int simon32_integral_parse_nonnegative_int(const char* text, int* out_value) {
    size_t value;

    if (!simon32_integral_parse_size(text, &value) || value > (size_t)INT_MAX) {
        return 0;
    }
    *out_value = (int)value;
    return 1;
}

static int simon32_integral_parse_backend(const char* text, fwht_backend_t* out_backend) {
    if (text == NULL || out_backend == NULL) {
        return 0;
    }
    if (strcmp(text, "auto") == 0) {
        *out_backend = FWHT_BACKEND_AUTO;
    } else if (strcmp(text, "cpu") == 0) {
        *out_backend = FWHT_BACKEND_CPU;
    } else if (strcmp(text, "openmp") == 0) {
        *out_backend = FWHT_BACKEND_OPENMP;
    } else if (strcmp(text, "gpu") == 0) {
        *out_backend = FWHT_BACKEND_GPU;
    } else {
        return 0;
    }
    return 1;
}

static int simon32_integral_parse_options(int argc,
                                          char** argv,
                                          simon32_integral_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->backend = FWHT_BACKEND_AUTO;
    options->v2_top_k = 256u;

    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];

        if (strcmp(argument, "--help") == 0) {
            simon32_integral_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(argument, "--rounds") == 0) {
            size_t rounds;
            if (++index >= argc || !simon32_integral_parse_size(argv[index], &rounds) ||
                rounds > UINT_MAX) {
                    fputs("Error: --rounds expects an integer in "
                        SIMON32_INTEGRAL_ROUNDS_RANGE ".\n", stderr);
                return -1;
            }
            options->rounds = (unsigned int)rounds;
            continue;
        }
        if (strcmp(argument, "--key") == 0) {
            if (++index >= argc || !SIMON32_INTEGRAL_PARSE_KEY(argv[index], options)) {
                fputs("Error: --key expects a valid hexadecimal key value.\n", stderr);
                return -1;
            }
            options->key_is_set = true;
            continue;
        }
        if (strcmp(argument, "--num-keys") == 0) {
            if (++index >= argc || !simon32_integral_parse_size(argv[index], &options->key_count) ||
                options->key_count == 0u) {
                fputs("Error: --num-keys expects a positive integer.\n", stderr);
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(argument, "--seed") == 0) {
            if (++index >= argc || !simon32_integral_parse_u64(argv[index], &options->seed)) {
                fputs("Error: --seed expects a 64-bit hexadecimal or decimal value.\n", stderr);
                return -1;
            }
            options->seed_is_set = true;
            continue;
        }
        if (strcmp(argument, "--cube-mask") == 0) {
            if (++index >= argc || !simon32_integral_parse_u32(argv[index], &options->cube_mask)) {
                fputs("Error: --cube-mask expects a 32-bit hexadecimal value.\n", stderr);
                return -1;
            }
            options->cube_mask_is_set = true;
            continue;
        }
        if (strcmp(argument, "--cube-mask-sweep") == 0) {
            options->cube_mask_sweep = true;
            continue;
        }
        if (strcmp(argument, "--cube-base") == 0) {
            if (++index >= argc || !simon32_integral_parse_u32(argv[index], &options->cube_base)) {
                fputs("Error: --cube-base expects a 32-bit hexadecimal value.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--v2-csv-output") == 0) {
            if (++index >= argc) {
                fputs("Error: --v2-csv-output expects a path.\n", stderr);
                return -1;
            }
            options->v2_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(argument, "--v2-top") == 0) {
            if (++index >= argc || !simon32_integral_parse_size(argv[index], &options->v2_top_k) ||
                options->v2_top_k == 0u) {
                fputs("Error: --v2-top expects a positive integer.\n", stderr);
                return -1;
            }
            options->v2_top_is_set = true;
            continue;
        }
        if (strcmp(argument, "--zero-csv-output") == 0) {
            if (++index >= argc) {
                fputs("Error: --zero-csv-output expects a path.\n", stderr);
                return -1;
            }
            options->zero_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(argument, "--report-output") == 0) {
            if (++index >= argc) {
                fputs("Error: --report-output expects a path.\n", stderr);
                return -1;
            }
            options->report_output_path = argv[index];
            continue;
        }
        if (strcmp(argument, "--backend") == 0) {
            if (++index >= argc || !simon32_integral_parse_backend(argv[index], &options->backend)) {
                fputs("Error: --backend expects auto, cpu, openmp, or gpu.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--threads") == 0) {
            if (++index >= argc || !simon32_integral_parse_nonnegative_int(argv[index], &options->num_threads)) {
                fputs("Error: --threads expects a non-negative integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--gpu-device") == 0) {
            if (++index >= argc || !simon32_integral_parse_nonnegative_int(argv[index], &options->gpu_device)) {
                fputs("Error: --gpu-device expects a non-negative integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = true;
            continue;
        }
        {
            const int extra_option_status = SIMON32_INTEGRAL_PARSE_EXTRA_OPTION(
                argument, argc, argv, &index, options);

            if (extra_option_status < 0) {
                fputs("Error: invalid cipher-specific key option.\n", stderr);
                return -1;
            }
            if (extra_option_status > 0) {
                continue;
            }
        }
        fprintf(stderr, "Error: unknown option '%s'.\n", argument);
        return -1;
    }

    if (!simon32_exact_rounds_supported(options->rounds)) {
        fputs("Error: --rounds must be in " SIMON32_INTEGRAL_ROUNDS_RANGE ".\n", stderr);
        return -1;
    }
    if (options->key_is_set == options->key_count_is_set) {
        fputs("Error: choose exactly one of --key or --num-keys.\n", stderr);
        return -1;
    }
    if (!SIMON32_INTEGRAL_VALIDATE_EXTRA_OPTIONS(options)) {
        fputs("Error: a single-key configuration is incomplete.\n", stderr);
        return -1;
    }
    if (options->key_count_is_set != options->seed_is_set) {
        fputs("Error: --num-keys requires --seed, and --seed is only valid with --num-keys.\n", stderr);
        return -1;
    }
    if ((options->cube_mask_is_set ? 1 : 0) + (options->cube_mask_sweep ? 1 : 0) +
        (SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(options) ? 1 : 0) != 1) {
        fputs("Error: choose exactly one cube-mask selection mode.\n", stderr);
        return -1;
    }
    if (options->cube_mask_sweep && options->cube_base != 0u) {
        fputs("Error: --cube-mask-sweep requires --cube-base 0.\n", stderr);
        return -1;
    }
    if (!options->cube_mask_sweep && !SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(options) &&
        (options->cube_base & options->cube_mask) != 0u) {
        fputs("Error: --cube-base must not set a bit selected by --cube-mask.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        fputs("Error: --backend openmp requested but the OpenMP backend is unavailable.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fputs("Error: --backend gpu requested but the GPU backend is unavailable.\n", stderr);
        return -1;
    }
    if (options->v2_top_is_set && options->v2_csv_output_path == NULL) {
        fputs("Error: --v2-top requires --v2-csv-output.\n", stderr);
        return -1;
    }
    if (options->v2_csv_output_path != NULL && options->key_count_is_set && options->key_count > 255u) {
        fputs("Error: component-count v2 tracking supports at most 255 sampled keys.\n", stderr);
        return -1;
    }
    if (options->v2_csv_output_path != NULL && options->zero_csv_output_path != NULL &&
        strcmp(options->v2_csv_output_path, options->zero_csv_output_path) == 0) {
        fputs("Error: --v2-csv-output and --zero-csv-output must name distinct files.\n", stderr);
        return -1;
    }
    if (options->report_output_path != NULL &&
        ((options->v2_csv_output_path != NULL &&
          strcmp(options->report_output_path, options->v2_csv_output_path) == 0) ||
         (options->zero_csv_output_path != NULL &&
          strcmp(options->report_output_path, options->zero_csv_output_path) == 0))) {
        fputs("Error: --report-output must name a file distinct from CSV outputs.\n", stderr);
        return -1;
    }
    if ((options->v2_csv_output_path != NULL || options->zero_csv_output_path != NULL) &&
        !simon32_integral_allocation_fits(options->key_is_set ? 1u : options->key_count,
                                           sizeof(uint32_t))) {
        fputs("Error: --num-keys is too large for divisibility output storage.\n", stderr);
        return -1;
    }
    if (options->v2_csv_output_path != NULL &&
        !simon32_integral_allocation_fits(options->v2_top_k,
                                           sizeof(simon32_integral_v2_entry_t))) {
        fputs("Error: --v2-top is too large.\n", stderr);
        return -1;
    }
    return 0;
}

static uint64_t simon32_integral_splitmix64_next(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static unsigned int simon32_integral_parity(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_parity(value);
#else
    unsigned int parity = 0u;

    while (value != 0u) {
        parity ^= 1u;
        value &= value - 1u;
    }
    return parity;
#endif
}

static void simon32_integral_insert_row(uint32_t pivots[SIMON32_EXACT_BLOCK_BITS],
                                        size_t* rank,
                                        uint32_t row) {
    unsigned int column;

    for (column = SIMON32_EXACT_BLOCK_BITS; column > 0u && row != 0u; --column) {
        const unsigned int pivot_column = column - 1u;

        if ((row & (UINT32_C(1) << pivot_column)) == 0u) {
            continue;
        }
        if (pivots[pivot_column] != 0u) {
            row ^= pivots[pivot_column];
        } else {
            pivots[pivot_column] = row;
            ++*rank;
            return;
        }
    }
}

static size_t simon32_integral_kernel_basis(const uint32_t pivots[SIMON32_EXACT_BLOCK_BITS],
                                             uint32_t basis[SIMON32_EXACT_BLOCK_BITS]) {
    size_t basis_count = 0u;
    unsigned int column;

    for (column = 0u; column < SIMON32_EXACT_BLOCK_BITS; ++column) {
        uint32_t vector;
        unsigned int pivot_column;

        if (pivots[column] != 0u) {
            continue;
        }
        vector = UINT32_C(1) << column;
        for (pivot_column = 0u; pivot_column < SIMON32_EXACT_BLOCK_BITS; ++pivot_column) {
            if (pivots[pivot_column] != 0u &&
                simon32_integral_parity(pivots[pivot_column] & vector) != 0u) {
                vector |= UINT32_C(1) << pivot_column;
            }
        }
        basis[basis_count++] = vector;
    }
    return basis_count;
}

static void simon32_integral_initialize_constant_sum(
    simon32_integral_constant_sum_t* constant_sum) {
    memset(constant_sum, 0, sizeof(*constant_sum));
    constant_sum->is_constant = true;
}

static void simon32_integral_update_constant_sum(
    simon32_integral_constant_sum_t* constant_sum,
    uint32_t output_xor,
    size_t key_index) {
    if (!constant_sum->has_expected_output_xor) {
        constant_sum->expected_output_xor = output_xor;
        constant_sum->has_expected_output_xor = true;
    } else {
        const uint32_t difference = output_xor ^ constant_sum->expected_output_xor;

        simon32_integral_insert_row(constant_sum->difference_pivots,
                                    &constant_sum->difference_rank,
                                    difference);
        if (constant_sum->is_constant && difference != 0u) {
            constant_sum->is_constant = false;
            constant_sum->first_different_output_xor = output_xor;
            constant_sum->first_different_key_index = key_index;
        }
    }
}

static int simon32_integral_use_divisibility(const simon32_integral_options_t* options) {
    return options->v2_csv_output_path != NULL || options->zero_csv_output_path != NULL;
}

static uint8_t simon32_integral_nonzero_u64_v2(uint64_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint8_t)__builtin_ctzll(value);
#else
    uint8_t valuation = 0u;

    while ((value & UINT64_C(1)) == 0u) {
        ++valuation;
        value >>= 1u;
    }
    return valuation;
#endif
}

static uint64_t simon32_integral_count_from_walsh(double raw_walsh,
                                                   uint64_t cube_size) {
    const int64_t walsh = (int64_t)llround(raw_walsh);

    return (uint64_t)(((int64_t)cube_size - walsh) / 2);
}

static void simon32_integral_update_count_v2(uint8_t* min_count_v2,
                                              uint8_t* key_count_at_min_v2,
                                              uint64_t one_count) {
    uint8_t valuation;

    if (min_count_v2 == NULL || key_count_at_min_v2 == NULL || one_count == 0u) {
        return;
    }
    valuation = simon32_integral_nonzero_u64_v2(one_count);
    if (*min_count_v2 == SIMON32_INTEGRAL_V2_UNSEEN || valuation < *min_count_v2) {
        *min_count_v2 = valuation;
        *key_count_at_min_v2 = 1u;
    } else if (valuation == *min_count_v2) {
        ++*key_count_at_min_v2;
    }
}

static void simon32_integral_initialize_divisibility(uint8_t* min_count_v2,
                                                      uint8_t* key_count_at_min_v2,
                                                      uint64_t* zero_count_survivors,
                                                      size_t spectrum_length) {
    const size_t zero_word_count = (spectrum_length + 63u) / 64u;

    if (min_count_v2 != NULL && key_count_at_min_v2 != NULL) {
        memset(min_count_v2, SIMON32_INTEGRAL_V2_UNSEEN, spectrum_length);
        memset(key_count_at_min_v2, 0, spectrum_length);
    }
    if (zero_count_survivors != NULL) {
        memset(zero_count_survivors, 0xff, zero_word_count * sizeof(*zero_count_survivors));
        zero_count_survivors[0] &= ~UINT64_C(1);
    }
}

static void simon32_integral_update_divisibility(const double* raw_walsh,
                                                  size_t spectrum_length,
                                                  uint64_t cube_size,
                                                  uint8_t* min_count_v2,
                                                  uint8_t* key_count_at_min_v2,
                                                  uint64_t* zero_count_survivors,
                                                  uint32_t* out_output_xor) {
    const size_t zero_word_count = (spectrum_length + 63u) / 64u;
    long long word_index;
    uint32_t output_xor = 0u;
    unsigned int bit_index;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (zero_word_count >= (size_t)(1u << 14))
#endif
    for (word_index = 0; word_index < (long long)zero_word_count; ++word_index) {
        const size_t first_mask = (size_t)word_index * 64u;
        const size_t end_mask = first_mask + 64u < spectrum_length
            ? first_mask + 64u
            : spectrum_length;
        uint64_t survivors = zero_count_survivors != NULL
            ? zero_count_survivors[(size_t)word_index]
            : 0u;
        size_t output_mask;

        for (output_mask = first_mask; output_mask < end_mask; ++output_mask) {
            const uint64_t one_count = simon32_integral_count_from_walsh(
                raw_walsh[output_mask], cube_size);

            if (output_mask == 0u) {
                continue;
            }
            if (one_count != 0u && min_count_v2 != NULL && key_count_at_min_v2 != NULL) {
                simon32_integral_update_count_v2(min_count_v2 + output_mask,
                                                  key_count_at_min_v2 + output_mask,
                                                  one_count);
            }
            if (one_count != 0u) {
                survivors &= ~(UINT64_C(1) << (output_mask & 63u));
            }
        }
        if (zero_count_survivors != NULL) {
            zero_count_survivors[(size_t)word_index] = survivors;
        }
    }

    for (bit_index = 0u; bit_index < SIMON32_EXACT_BLOCK_BITS; ++bit_index) {
        const uint64_t one_count = simon32_integral_count_from_walsh(
            raw_walsh[(size_t)UINT32_C(1) << bit_index], cube_size);

        if ((one_count & UINT64_C(1)) != 0u) {
            output_xor |= UINT32_C(1) << bit_index;
        }
    }
    *out_output_xor = output_xor;
}

static int simon32_integral_v2_entry_better(const simon32_integral_v2_entry_t* left,
                                             const simon32_integral_v2_entry_t* right) {
    if (left->min_count_v2 != right->min_count_v2) {
        return left->min_count_v2 > right->min_count_v2;
    }
    if (left->keys_above_min_v2 != right->keys_above_min_v2) {
        return left->keys_above_min_v2 > right->keys_above_min_v2;
    }
    return left->output_mask < right->output_mask;
}

static void simon32_integral_insert_v2_entry(simon32_integral_v2_entry_t* entries,
                                              size_t* entry_count,
                                              size_t entry_capacity,
                                              simon32_integral_v2_entry_t candidate) {
    size_t insertion;

    if (entry_capacity == 0u) {
        return;
    }
    if (*entry_count < entry_capacity) {
        entries[*entry_count] = candidate;
        insertion = *entry_count;
        ++*entry_count;
    } else {
        if (!simon32_integral_v2_entry_better(&candidate, &entries[entry_capacity - 1u])) {
            return;
        }
        entries[entry_capacity - 1u] = candidate;
        insertion = entry_capacity - 1u;
    }
    while (insertion > 0u &&
           simon32_integral_v2_entry_better(&entries[insertion], &entries[insertion - 1u])) {
        const simon32_integral_v2_entry_t temporary = entries[insertion];

        entries[insertion] = entries[insertion - 1u];
        entries[insertion - 1u] = temporary;
        --insertion;
    }
}

static size_t simon32_integral_collect_v2_entries(
    const uint8_t* min_count_v2,
    const uint8_t* key_count_at_min_v2,
    size_t spectrum_length,
    size_t key_count,
    simon32_integral_v2_entry_t* entries,
    size_t entry_capacity) {
    size_t entry_count = 0u;
    size_t output_mask;

    for (output_mask = 1u; output_mask < spectrum_length; ++output_mask) {
        if (min_count_v2[output_mask] != SIMON32_INTEGRAL_V2_UNSEEN &&
            min_count_v2[output_mask] > 0u) {
            const simon32_integral_v2_entry_t candidate = {
                (uint32_t)output_mask,
                min_count_v2[output_mask],
                (uint8_t)(key_count - key_count_at_min_v2[output_mask])
            };

            simon32_integral_insert_v2_entry(entries, &entry_count, entry_capacity, candidate);
        }
    }
    return entry_count;
}

static char* simon32_integral_temporary_output_path(const char* output_path) {
    const size_t output_length = strlen(output_path);
    const size_t temporary_length = output_length + 6u + 3u * sizeof(long);
    char* temporary_path = (char*)malloc(temporary_length);

    if (temporary_path != NULL) {
        snprintf(temporary_path, temporary_length, "%s.tmp.%ld", output_path, (long)getpid());
    }
    return temporary_path;
}

static int simon32_integral_write_v2_csv(const char* output_path,
                                         const simon32_integral_options_t* options,
                                         unsigned int cube_dimension,
                                         const simon32_integral_v2_entry_t* entries,
                                         size_t entry_count) {
    char* temporary_path = simon32_integral_temporary_output_path(output_path);
    FILE* output;
    size_t entry_index;

    if (temporary_path == NULL) {
        return 0;
    }
    output = fopen(temporary_path, "w");
    if (output == NULL) {
        free(temporary_path);
        return 0;
    }
        fputs("rounds," SIMON32_INTEGRAL_CSV_EXTRA_HEADER
            SIMON32_INTEGRAL_CSV_SAMPLE_HEADER ",seed_hex,cube_base_hex,cube_mask_hex,cube_dimension,rank,output_mask_hex,min_component_count_v2,keys_above_min_v2,property\n",
          output);
    for (entry_index = 0u; entry_index < entry_count; ++entry_index) {
        const simon32_integral_v2_entry_t* entry = entries + entry_index;

        fprintf(output, "%u,", options->rounds);
        SIMON32_INTEGRAL_CSV_EXTRA_FIELDS(output, options);
        fprintf(output, "%s,", options->key_is_set ? SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE :
            SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE(options));
        if (options->key_is_set) {
            SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options);
            fputc(',', output);
        } else {
            SIMON32_INTEGRAL_WRITE_RANDOM_KEY(output, options);
        }
        if (options->key_count_is_set) {
            fprintf(output, "%zu,0x%016" PRIx64 ",", options->key_count, options->seed);
        } else {
            fputs(",,", output);
        }
        fprintf(output,
                "0x%08" PRIx32 ",0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,component_one_count_divisible_by_2_power_all_tested_keys\n",
                options->cube_base,
                options->cube_mask,
                cube_dimension,
                entry_index + 1u,
                entry->output_mask,
                entry->min_count_v2,
                entry->keys_above_min_v2);
    }
    if (fclose(output) != 0 || rename(temporary_path, output_path) != 0) {
        remove(temporary_path);
        free(temporary_path);
        return 0;
    }
    free(temporary_path);
    return 1;
}

static int simon32_integral_write_zero_csv(const char* output_path,
                                           const simon32_integral_options_t* options,
                                           unsigned int cube_dimension,
                                           const uint64_t* zero_count_survivors,
                                           size_t spectrum_length) {
    char* temporary_path = simon32_integral_temporary_output_path(output_path);
    FILE* output;
    size_t output_mask;
    size_t rank = 0u;

    if (temporary_path == NULL) {
        return 0;
    }
    output = fopen(temporary_path, "w");
    if (output == NULL) {
        free(temporary_path);
        return 0;
    }
        fputs("rounds," SIMON32_INTEGRAL_CSV_EXTRA_HEADER
            SIMON32_INTEGRAL_CSV_SAMPLE_HEADER ",seed_hex,cube_base_hex,cube_mask_hex,cube_dimension,rank,output_mask_hex,property\n",
          output);
    for (output_mask = 1u; output_mask < spectrum_length; ++output_mask) {
        if ((zero_count_survivors[output_mask >> 6u] &
             (UINT64_C(1) << (output_mask & 63u))) == 0u) {
            continue;
        }
        fprintf(output, "%u,", options->rounds);
        SIMON32_INTEGRAL_CSV_EXTRA_FIELDS(output, options);
        fprintf(output, "%s,", options->key_is_set ? SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE :
            SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE(options));
        if (options->key_is_set) {
            SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options);
            fputc(',', output);
        } else {
            SIMON32_INTEGRAL_WRITE_RANDOM_KEY(output, options);
        }
        if (options->key_count_is_set) {
            fprintf(output, "%zu,0x%016" PRIx64 ",", options->key_count, options->seed);
        } else {
            fputs(",,", output);
        }
        fprintf(output,
                "0x%08" PRIx32 ",0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",component_one_count_zero_all_tested_keys\n",
                options->cube_base,
                options->cube_mask,
                cube_dimension,
                ++rank,
                (uint32_t)output_mask);
    }
    if (fclose(output) != 0 || rename(temporary_path, output_path) != 0) {
        remove(temporary_path);
        free(temporary_path);
        return 0;
    }
    free(temporary_path);
    return 1;
}

static void simon32_integral_write_main_results(
    FILE* output,
    const uint32_t* output_xors,
    size_t key_count,
    const simon32_integral_constant_sum_t* constant_sum,
    const uint32_t constant_parity_basis[SIMON32_EXACT_BLOCK_BITS],
    size_t constant_parity_basis_count) {
    size_t key_index;

    for (key_index = 0u; key_index < key_count; ++key_index) {
        fprintf(output, "  " SIMON32_INTEGRAL_SAMPLE_SINGULAR " %zu output XOR: 0x%08" PRIx32 "\n",
                key_index + 1u, output_xors[key_index]);
    }
    if (constant_sum->is_constant) {
        fprintf(output, "  output-XOR sum is constant over all tested keys: 0x%08" PRIx32 "\n",
                constant_sum->expected_output_xor);
    } else {
        fprintf(output, "  output-XOR sum is not constant: expected 0x%08" PRIx32
                ", " SIMON32_INTEGRAL_SAMPLE_SINGULAR " %zu has 0x%08" PRIx32 "\n",
                constant_sum->expected_output_xor,
                constant_sum->first_different_key_index + 1u,
                constant_sum->first_different_output_xor);
    }
        fprintf(output, "  " SIMON32_INTEGRAL_SAMPLE_SINGULAR
            "-difference matrix rank: %zu\n", constant_sum->difference_rank);
    fprintf(output, "  constant-parity output-mask kernel dimension: %zu\n",
            constant_parity_basis_count);
    for (key_index = 0u; key_index < constant_parity_basis_count; ++key_index) {
        fprintf(output, "  kernel basis %zu: 0x%08" PRIx32 ", constant component parity: %u\n",
                key_index + 1u,
                constant_parity_basis[key_index],
                simon32_integral_parity(constant_parity_basis[key_index] &
                                        constant_sum->expected_output_xor));
    }
    if (key_count == 1u) {
          fputs("  note: one " SIMON32_INTEGRAL_SAMPLE_SINGULAR
              " leaves cross-sample constancy unconstrained.\n", output);
    } else {
          fputs("  note: the kernel is exact for this sample; independent "
              SIMON32_INTEGRAL_SAMPLE_PLURAL " can only shrink it.\n",
              output);
    }
}

static int simon32_integral_write_report(
    const char* output_path,
    const simon32_integral_options_t* options,
    unsigned int cube_dimension,
    const uint32_t* output_xors,
    size_t key_count,
    const simon32_integral_constant_sum_t* constant_sum,
    const uint32_t constant_parity_basis[SIMON32_EXACT_BLOCK_BITS],
    size_t constant_parity_basis_count) {
    char* temporary_path = simon32_integral_temporary_output_path(output_path);
    FILE* output;

    if (temporary_path == NULL) {
        return 0;
    }
    output = fopen(temporary_path, "w");
    if (output == NULL) {
        free(temporary_path);
        return 0;
    }
    fprintf(output, "%s exact cube/integral main results\n", SIMON32_INTEGRAL_CIPHER_NAME);
    fprintf(output, "rounds: %u\n", options->rounds);
    SIMON32_INTEGRAL_REPORT_EXTRA(output);
    fprintf(output, "cube base: 0x%08" PRIx32 "\n", options->cube_base);
    fprintf(output, "cube free mask: 0x%08" PRIx32 "\n", options->cube_mask);
    fprintf(output, "cube dimension: %u\n", cube_dimension);
    if (options->key_is_set) {
        fprintf(output, SIMON32_INTEGRAL_SAMPLE_SINGULAR ": ");
        SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options);
        fputc('\n', output);
    } else {
        fprintf(output, "tested " SIMON32_INTEGRAL_SAMPLE_PLURAL ": %zu\n", key_count);
        fprintf(output, "seed: 0x%016" PRIx64 "\n", options->seed);
    }
    simon32_integral_write_main_results(output,
                                        output_xors,
                                        key_count,
                                        constant_sum,
                                        constant_parity_basis,
                                        constant_parity_basis_count);
    if (fclose(output) != 0 || rename(temporary_path, output_path) != 0) {
        remove(temporary_path);
        free(temporary_path);
        return 0;
    }
    free(temporary_path);
    return 1;
}

static int simon32_integral_use_gpu(const simon32_integral_options_t* options,
                                    unsigned int cube_dimension) {
#ifdef SIMON32_INTEGRAL_FORCE_CPU_CUBE
    (void)options;
    (void)cube_dimension;
    return 0;
#else
    if (options->backend == FWHT_BACKEND_GPU) {
        return 1;
    }
    return options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu() &&
        (simon32_integral_use_divisibility(options) || cube_dimension >= 20u);
#endif
}

static void simon32_integral_print_plan(const simon32_integral_options_t* options,
                                        unsigned int cube_dimension,
                                        int use_gpu) {
    const uint64_t cube_size = UINT64_C(1) << cube_dimension;
    const int use_divisibility = simon32_integral_use_divisibility(options);
    const uint64_t spectrum_bytes = (uint64_t)simon32_exact_required_spectrum_bytes();
    const uint64_t zero_bytes = ((UINT64_C(1) << SIMON32_EXACT_BLOCK_BITS) + 63u) / 64u *
        sizeof(uint64_t);
    uint64_t metadata_bytes = 0u;

    if (options->v2_csv_output_path != NULL) {
        metadata_bytes += UINT64_C(2) << SIMON32_EXACT_BLOCK_BITS;
    }
    if (options->zero_csv_output_path != NULL) {
        metadata_bytes += zero_bytes;
    }
    printf(SIMON32_INTEGRAL_CIPHER_NAME " exact cube/integral %s\n",
           use_divisibility ? "component-count divisibility" : "parity");
    printf("  rounds: %u\n", options->rounds);
    printf("  cube base: 0x%08" PRIx32 "\n", options->cube_base);
    printf("  cube free mask: 0x%08" PRIx32 "\n", options->cube_mask);
    printf("  cube dimension: %u\n", cube_dimension);
    printf("  points per key: %" PRIu64 "\n", cube_size);
    printf("  execution backend: %s\n", use_gpu ? "gpu" :
           options->backend == FWHT_BACKEND_CPU ? "cpu" :
           fwht_has_openmp() ? "openmp" : "cpu");
    if (!use_gpu && options->num_threads > 0) {
        printf("  OpenMP threads: %d\n", options->num_threads);
    }
    if (use_gpu) {
        printf("  GPU device: %d\n", options->gpu_device);
    }
    if (options->key_is_set) {
        printf("  " SIMON32_INTEGRAL_SAMPLE_SINGULAR ": ");
        SIMON32_INTEGRAL_WRITE_SINGLE_KEY(stdout, options);
        putchar('\n');
    } else {
        printf("  tested " SIMON32_INTEGRAL_SAMPLE_PLURAL ": %zu\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        SIMON32_INTEGRAL_PRINT_SAMPLE_PLAN_EXTRA(stdout, options);
        printf("  " SIMON32_INTEGRAL_SAMPLE_SINGULAR
               "-difference rows: %zu\n", options->key_count - 1u);
        printf("  property: affine constant-parity kernel over the tested "
               SIMON32_INTEGRAL_SAMPLE_PLURAL "\n");
    }
    if (options->report_output_path != NULL) {
        printf("  main-result report: %s\n", options->report_output_path);
    }
    if (!use_divisibility) {
        printf("  working memory: O(1) host plus O(number of GPU blocks) when using CUDA\n");
        return;
    }
    if (options->v2_csv_output_path != NULL) {
        printf("  component-count v2 CSV: %s (top %zu)\n",
               options->v2_csv_output_path,
               options->v2_top_k);
    }
    if (options->zero_csv_output_path != NULL) {
        printf("  zero-count CSV: %s\n", options->zero_csv_output_path);
    }
    printf("  output histogram/WHT: %.2f GiB\n",
           (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
    if (metadata_bytes != 0u) {
        printf("  divisibility metadata: %.2f GiB\n",
               (double)metadata_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (use_gpu) {
        printf("  GPU working memory: %.2f GiB\n",
               (double)(spectrum_bytes + metadata_bytes) / (1024.0 * 1024.0 * 1024.0));
        printf("  host working memory: %.2f GiB metadata; no full spectrum copy\n",
               (double)metadata_bytes / (1024.0 * 1024.0 * 1024.0));
    } else {
        printf("  host working memory: %.2f GiB\n",
               (double)(spectrum_bytes + metadata_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
}

static void simon32_integral_print_configuration_progress(size_t key_index,
                                                           size_t key_count) {
    fprintf(stderr,
            "[%s %zu/%zu]\n",
            SIMON32_INTEGRAL_PROGRESS_LABEL,
            key_index + 1u,
            key_count);
}

static uint32_t simon32_integral_sweep_cube_mask(unsigned int inactive_bit) {
    return UINT32_MAX ^ (UINT32_C(1) << inactive_bit);
}

static uint32_t simon32_integral_active_cube_sweep_cube_mask(
    const unsigned int* active_bits,
    unsigned int active_bit_count) {
    uint32_t cube_mask = 0u;
    unsigned int active_bit_index;

    for (active_bit_index = 0u; active_bit_index < active_bit_count; ++active_bit_index) {
        cube_mask |= UINT32_C(1) << active_bits[active_bit_index];
    }
    return cube_mask;
}

static uint64_t simon32_integral_active_cube_sweep_count(unsigned int active_bit_count) {
    uint64_t count = 1u;
    unsigned int factor;

    if (active_bit_count > SIMON32_EXACT_BLOCK_BITS) {
        return 0u;
    }
    if (active_bit_count > SIMON32_EXACT_BLOCK_BITS - active_bit_count) {
        active_bit_count = SIMON32_EXACT_BLOCK_BITS - active_bit_count;
    }
    for (factor = 1u; factor <= active_bit_count; ++factor) {
        count = count * (SIMON32_EXACT_BLOCK_BITS - active_bit_count + factor) / factor;
    }
    return count;
}

static char* simon32_integral_sweep_output_path(const char* output_path,
                                                 unsigned int inactive_bit) {
    const size_t output_length = strlen(output_path);
    const size_t suffix_length = sizeof(".inactive-bit-31");
    char* suffixed_path = (char*)malloc(output_length + suffix_length);

    if (suffixed_path != NULL) {
        snprintf(suffixed_path,
                 output_length + suffix_length,
                 "%s.inactive-bit-%02u",
                 output_path,
                 inactive_bit);
    }
    return suffixed_path;
}

static char* simon32_integral_active_cube_sweep_output_path(const char* output_path,
                                                            const unsigned int* active_bits,
                                                            unsigned int active_bit_count) {
    const size_t output_length = strlen(output_path);
    const size_t suffix_length = sizeof(".active-bits") + 3u * active_bit_count;
    char* suffixed_path = (char*)malloc(output_length + suffix_length);
    size_t offset;
    unsigned int active_bit_index;

    if (suffixed_path != NULL) {
        offset = (size_t)snprintf(suffixed_path,
                                  output_length + suffix_length,
                                  "%s.active-bits",
                                  output_path);
        for (active_bit_index = 0u;
             active_bit_index < active_bit_count;
             ++active_bit_index) {
            offset += (size_t)snprintf(suffixed_path + offset,
                                       output_length + suffix_length - offset,
                                       "-%02u",
                                       active_bits[active_bit_index]);
        }
    }
    return suffixed_path;
}

static int simon32_integral_is_sweep_output_option(const char* argument) {
    return strcmp(argument, "--v2-csv-output") == 0 ||
           strcmp(argument, "--zero-csv-output") == 0 ||
           strcmp(argument, "--report-output") == 0;
}

int main(int argc, char** argv);

static int simon32_integral_run_cube_mask_sweep(int argc, char** argv) {
    unsigned int inactive_bit;

    for (inactive_bit = 0u; inactive_bit < SIMON32_EXACT_BLOCK_BITS; ++inactive_bit) {
        char cube_mask_text[11];
        char** sweep_argv = (char**)malloc(((size_t)argc + 2u) * sizeof(*sweep_argv));
        char** output_paths = (char**)calloc((size_t)argc, sizeof(*output_paths));
        int sweep_argc = 0;
        size_t output_path_count = 0u;
        int index;
        int exit_code;

        if (sweep_argv == NULL || output_paths == NULL) {
            fputs("Error: unable to allocate cube-mask sweep arguments.\n", stderr);
            free(output_paths);
            free(sweep_argv);
            return 1;
        }
        snprintf(cube_mask_text,
                 sizeof(cube_mask_text),
                 "0x%08" PRIx32,
                 simon32_integral_sweep_cube_mask(inactive_bit));
        sweep_argv[sweep_argc++] = argv[0];
        for (index = 1; index < argc; ++index) {
            if (strcmp(argv[index], "--cube-mask-sweep") == 0) {
                sweep_argv[sweep_argc++] = "--cube-mask";
                sweep_argv[sweep_argc++] = cube_mask_text;
                continue;
            }
            if (simon32_integral_is_sweep_output_option(argv[index])) {
                char* output_path;

                if (++index >= argc) {
                    fputs("Error: malformed cube-mask sweep output option.\n", stderr);
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                output_path = simon32_integral_sweep_output_path(argv[index], inactive_bit);
                if (output_path == NULL) {
                    fputs("Error: unable to allocate cube-mask sweep output path.\n", stderr);
                    while (output_path_count > 0u) {
                        free(output_paths[--output_path_count]);
                    }
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                output_paths[output_path_count++] = output_path;
                sweep_argv[sweep_argc++] = argv[index - 1];
                sweep_argv[sweep_argc++] = output_path;
                continue;
            }
            sweep_argv[sweep_argc++] = argv[index];
        }

        printf("Cube-mask sweep: inactive input bit %u, free mask %s\n",
               inactive_bit,
               cube_mask_text);
        exit_code = main(sweep_argc, sweep_argv);
        while (output_path_count > 0u) {
            free(output_paths[--output_path_count]);
        }
        free(output_paths);
        free(sweep_argv);
        if (exit_code != 0) {
            return exit_code;
        }
    }
    return 0;
}

static int simon32_integral_run_active_cube_mask_sweep(int argc,
                                                        char** argv,
                                                        uint32_t cube_base_template,
                                                        unsigned int active_bit_count) {
    unsigned int active_bits[SIMON32_EXACT_BLOCK_BITS];
    unsigned int active_bit_index;

    for (active_bit_index = 0u;
         active_bit_index < active_bit_count;
         ++active_bit_index) {
        active_bits[active_bit_index] = active_bit_index;
    }
    printf("Active-%u cube-mask sweep: evaluating %" PRIu64 " cubes\n",
           active_bit_count,
           simon32_integral_active_cube_sweep_count(active_bit_count));
    fflush(stdout);
    for (;;) {
        char cube_mask_text[11];
        char cube_base_text[11];
        char** sweep_argv = (char**)malloc(((size_t)argc + 2u) * sizeof(*sweep_argv));
        char** output_paths = (char**)calloc((size_t)argc, sizeof(*output_paths));
        const uint32_t cube_mask = simon32_integral_active_cube_sweep_cube_mask(
            active_bits, active_bit_count);
        const uint32_t cube_base = cube_base_template & ~cube_mask;
        int sweep_argc = 0;
        size_t output_path_count = 0u;
        int index;
        int exit_code;

        if (sweep_argv == NULL || output_paths == NULL) {
            fputs("Error: unable to allocate active cube-mask sweep arguments.\n", stderr);
            free(output_paths);
            free(sweep_argv);
            return 1;
        }
        snprintf(cube_mask_text, sizeof(cube_mask_text), "0x%08" PRIx32, cube_mask);
        snprintf(cube_base_text, sizeof(cube_base_text), "0x%08" PRIx32, cube_base);
        sweep_argv[sweep_argc++] = argv[0];
        for (index = 1; index < argc; ++index) {
            if (strcmp(argv[index], "--cube-mask-sweep-active") == 0) {
                if (++index >= argc) {
                    fputs("Error: malformed active cube-mask sweep option.\n", stderr);
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                sweep_argv[sweep_argc++] = "--cube-mask";
                sweep_argv[sweep_argc++] = cube_mask_text;
                continue;
            }
            if (strcmp(argv[index], "--cube-base") == 0) {
                if (++index >= argc) {
                    fputs("Error: malformed active cube-mask sweep base option.\n", stderr);
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                sweep_argv[sweep_argc++] = "--cube-base";
                sweep_argv[sweep_argc++] = cube_base_text;
                continue;
            }
            if (simon32_integral_is_sweep_output_option(argv[index])) {
                char* output_path;

                if (++index >= argc) {
                    fputs("Error: malformed active cube-mask sweep output option.\n", stderr);
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                output_path = simon32_integral_active_cube_sweep_output_path(
                    argv[index], active_bits, active_bit_count);
                if (output_path == NULL) {
                    fputs("Error: unable to allocate active cube-mask sweep output path.\n", stderr);
                    while (output_path_count > 0u) {
                        free(output_paths[--output_path_count]);
                    }
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                output_paths[output_path_count++] = output_path;
                sweep_argv[sweep_argc++] = argv[index - 1];
                sweep_argv[sweep_argc++] = output_path;
                continue;
            }
            sweep_argv[sweep_argc++] = argv[index];
        }

        printf("Active-%u cube-mask sweep: active input bits", active_bit_count);
        for (active_bit_index = 0u;
             active_bit_index < active_bit_count;
             ++active_bit_index) {
            printf("%s%u", active_bit_index == 0u ? " " : ", ", active_bits[active_bit_index]);
        }
        printf(", free mask %s, fixed base %s\n", cube_mask_text, cube_base_text);
        fflush(stdout);
        exit_code = main(sweep_argc, sweep_argv);
        while (output_path_count > 0u) {
            free(output_paths[--output_path_count]);
        }
        free(output_paths);
        free(sweep_argv);
        if (exit_code != 0) {
            return exit_code;
        }

        for (active_bit_index = active_bit_count;
             active_bit_index > 0u &&
             active_bits[active_bit_index - 1u] ==
                 SIMON32_EXACT_BLOCK_BITS - active_bit_count + active_bit_index - 1u;
             --active_bit_index) {
        }
        if (active_bit_index == 0u) {
            break;
        }
        ++active_bits[active_bit_index - 1u];
        for (; active_bit_index < active_bit_count; ++active_bit_index) {
            active_bits[active_bit_index] = active_bits[active_bit_index - 1u] + 1u;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    simon32_integral_options_t options;
    simon32_integral_constant_sum_t constant_sum;
    uint32_t constant_parity_basis[SIMON32_EXACT_BLOCK_BITS];
    double* raw_walsh = NULL;
    uint8_t* min_count_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    uint64_t* zero_count_survivors = NULL;
    uint32_t* output_xors = NULL;
    simon32_exact_key_t* schedules = NULL;
    simon32_integral_v2_entry_t* v2_entries = NULL;
    size_t key_count;
    size_t key_index;
    size_t constant_parity_basis_count;
    size_t v2_entry_count = 0u;
    size_t spectrum_length;
    size_t zero_count_survivor_words;
    unsigned int cube_dimension;
    uint64_t cube_size;
    uint64_t random_state;
    int use_divisibility;
    int use_gpu;
    int exit_code = 1;
    int parse_status = simon32_integral_parse_options(argc, argv, &options);

    if (parse_status != 0) {
        return parse_status > 0 ? 0 : 1;
    }
    if (options.cube_mask_sweep) {
        return simon32_integral_run_cube_mask_sweep(argc, argv);
    }
    if (SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(&options)) {
        return simon32_integral_run_active_cube_mask_sweep(
            argc,
            argv,
            options.cube_base,
            SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_BITS(&options));
    }

    cube_dimension = simon32_exact_hamming_weight(options.cube_mask);
    use_gpu = simon32_integral_use_gpu(&options, cube_dimension);
    key_count = options.key_is_set ? 1u : options.key_count;
    use_divisibility = simon32_integral_use_divisibility(&options);
    spectrum_length = simon32_exact_domain_size();
    zero_count_survivor_words = (spectrum_length + 63u) / 64u;
    cube_size = UINT64_C(1) << cube_dimension;
    simon32_integral_print_plan(&options, cube_dimension, use_gpu);
    if (options.dry_run) {
        return 0;
    }
    if ((cube_dimension >= 27u || use_divisibility) && !options.force) {
        fputs("Error: this analysis requires --force after reviewing the plan.\n", stderr);
        return 1;
    }

    simon32_integral_initialize_constant_sum(&constant_sum);

#ifdef _OPENMP
    if (!use_gpu) {
        omp_set_num_threads(options.backend == FWHT_BACKEND_CPU ? 1 :
                            options.num_threads > 0 ? options.num_threads : omp_get_max_threads());
    }
#endif

    output_xors = (uint32_t*)malloc(key_count * sizeof(*output_xors));
    if (output_xors == NULL) {
        fputs("Error: unable to allocate output-XOR state.\n", stderr);
        goto cleanup;
    }
    if (use_divisibility) {
        if (options.v2_csv_output_path != NULL) {
            min_count_v2 = (uint8_t*)malloc(spectrum_length * sizeof(*min_count_v2));
            key_count_at_min_v2 = (uint8_t*)malloc(spectrum_length * sizeof(*key_count_at_min_v2));
            v2_entries = (simon32_integral_v2_entry_t*)malloc(
                options.v2_top_k * sizeof(*v2_entries));
        }
        if (options.zero_csv_output_path != NULL) {
            zero_count_survivors = (uint64_t*)malloc(
                zero_count_survivor_words * sizeof(*zero_count_survivors));
        }
        if ((options.v2_csv_output_path != NULL &&
             (min_count_v2 == NULL || key_count_at_min_v2 == NULL || v2_entries == NULL)) ||
            (options.zero_csv_output_path != NULL && zero_count_survivors == NULL)) {
            fputs("Error: unable to allocate divisibility state.\n", stderr);
            goto cleanup;
        }
        simon32_integral_initialize_divisibility(min_count_v2,
                                                  key_count_at_min_v2,
                                                  zero_count_survivors,
                                                  spectrum_length);
    }

    random_state = options.seed;
    if (use_divisibility && use_gpu) {
        fwht_status_t status;

        schedules = (simon32_exact_key_t*)malloc(key_count * sizeof(*schedules));
        if (schedules == NULL) {
            fputs("Error: unable to allocate key schedules.\n", stderr);
            goto cleanup;
        }
        for (key_index = 0u; key_index < key_count; ++key_index) {
            if (!SIMON32_INTEGRAL_INIT_SCHEDULE(schedules + key_index,
                                                 &options,
                                                 &random_state)) {
                fprintf(stderr, "Error: unable to initialize the %s key schedule.\n",
                    SIMON32_INTEGRAL_CIPHER_NAME);
                goto cleanup;
            }
        }
        status = simon32_exact_gpu_cube_divisibility(schedules,
                                                      key_count,
                                                      options.cube_base,
                                                      options.cube_mask,
                                                      options.v2_csv_output_path != NULL,
                                                      options.zero_csv_output_path != NULL,
                                                      min_count_v2,
                                                      key_count_at_min_v2,
                                                      zero_count_survivors,
                                                      zero_count_survivor_words,
                                                      output_xors,
                                                      options.gpu_device);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU cube divisibility failed: %s.\n", fwht_error_string(status));
            goto cleanup;
        }
        for (key_index = 0u; key_index < key_count; ++key_index) {
            simon32_integral_update_constant_sum(&constant_sum,
                                                  output_xors[key_index],
                                                  key_index);
        }
    } else {
        if (use_divisibility) {
            raw_walsh = (double*)malloc(spectrum_length * sizeof(*raw_walsh));
            if (raw_walsh == NULL) {
                fputs("Error: unable to allocate the full output histogram/WHT buffer.\n", stderr);
                goto cleanup;
            }
        }
        for (key_index = 0u; key_index < key_count; ++key_index) {
            simon32_exact_key_t schedule;
            uint32_t output_xor;
            fwht_status_t status;

            simon32_integral_print_configuration_progress(key_index, key_count);
            if (!SIMON32_INTEGRAL_INIT_SCHEDULE(&schedule, &options, &random_state)) {
                fprintf(stderr, "Error: unable to initialize the %s key schedule.\n",
                    SIMON32_INTEGRAL_CIPHER_NAME);
                goto cleanup;
            }
            if (use_divisibility) {
                status = simon32_exact_cube_output_histogram(&schedule,
                                                              options.cube_base,
                                                              options.cube_mask,
                                                              raw_walsh,
                                                              spectrum_length);
                if (status == FWHT_SUCCESS) {
                    status = fwht_f64_backend(raw_walsh, spectrum_length, options.backend);
                }
                if (status == FWHT_SUCCESS) {
                    simon32_integral_update_divisibility(raw_walsh,
                                                         spectrum_length,
                                                         cube_size,
                                                         min_count_v2,
                                                         key_count_at_min_v2,
                                                         zero_count_survivors,
                                                         &output_xor);
                }
            } else {
                status = use_gpu
                    ? simon32_exact_gpu_cube_output_xor(&schedule,
                                                         options.cube_base,
                                                         options.cube_mask,
                                                         &output_xor,
                                                         options.gpu_device)
                    : simon32_exact_cube_output_xor(&schedule,
                                                     options.cube_base,
                                                     options.cube_mask,
                                                     &output_xor);
            }
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: cube analysis failed: %s.\n", fwht_error_string(status));
                goto cleanup;
            }
            output_xors[key_index] = output_xor;
            simon32_integral_update_constant_sum(&constant_sum, output_xor, key_index);
        }
    }

    if (options.v2_csv_output_path != NULL) {
        v2_entry_count = simon32_integral_collect_v2_entries(min_count_v2,
                                                              key_count_at_min_v2,
                                                              spectrum_length,
                                                              key_count,
                                                              v2_entries,
                                                              options.v2_top_k);
        if (!simon32_integral_write_v2_csv(options.v2_csv_output_path,
                                            &options,
                                            cube_dimension,
                                            v2_entries,
                                            v2_entry_count)) {
            fprintf(stderr, "Error: unable to write %s.\n", options.v2_csv_output_path);
            goto cleanup;
        }
    }
    if (options.zero_csv_output_path != NULL &&
        !simon32_integral_write_zero_csv(options.zero_csv_output_path,
                                         &options,
                                         cube_dimension,
                                         zero_count_survivors,
                                         spectrum_length)) {
        fprintf(stderr, "Error: unable to write %s.\n", options.zero_csv_output_path);
        goto cleanup;
    }

    constant_parity_basis_count = simon32_integral_kernel_basis(
        constant_sum.difference_pivots, constant_parity_basis);
    simon32_integral_write_main_results(stdout,
                                        output_xors,
                                        key_count,
                                        &constant_sum,
                                        constant_parity_basis,
                                        constant_parity_basis_count);
    if (options.report_output_path != NULL &&
        !simon32_integral_write_report(options.report_output_path,
                                       &options,
                                       cube_dimension,
                                       output_xors,
                                       key_count,
                                       &constant_sum,
                                       constant_parity_basis,
                                       constant_parity_basis_count)) {
        fprintf(stderr, "Error: unable to write %s.\n", options.report_output_path);
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    free(v2_entries);
    free(schedules);
    free(output_xors);
    free(zero_count_survivors);
    free(key_count_at_min_v2);
    free(min_count_v2);
    free(raw_walsh);
    return exit_code;
}