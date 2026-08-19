#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ciphers/rc5/rc532_exact.h"

typedef struct {
    uint8_t key[RC532_EXACT_KEY_BYTES];
    uint64_t seed;
    unsigned int total_rounds;
    unsigned int offset;
    unsigned int rounds;
    uint32_t cube_base;
    uint32_t cube_mask;
    size_t key_count;
    size_t v2_top_k;
    const char* v2_csv_output_path;
    const char* report_output_path;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool rounds_is_set;
    bool final_half_round;
    bool cube_mask_is_set;
    bool cube_mask_sweep;
    bool all_component_v2;
    bool force;
    bool dry_run;
} rc532_integral_options_t;

typedef struct {
    uint32_t output_mask;
    uint8_t min_v2;
    uint8_t key_count_at_min_v2;
} rc532_integral_v2_entry_t;

typedef struct {
    uint32_t expected_output_xor;
    uint32_t first_different_output_xor;
    uint32_t difference_pivots[RC532_EXACT_BLOCK_BITS];
    size_t first_different_key_index;
    size_t difference_rank;
    bool has_expected_output_xor;
    bool is_constant;
} rc532_integral_constant_sum_t;

static void print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s (--key <hex128> | --num-keys <n> --seed <u64>) \\\n"
            "            (--cube-mask <hex32> | --cube-mask-sweep) [options]\n"
            "\n"
            "Exact RC5-16/r/16 integral analysis over full 32-bit plaintext and ciphertext blocks.\n"
            "\n"
            "Options:\n"
            "  --key <hex128>              16 RC5 key bytes (32 hexadecimal digits, byte order as written).\n"
            "  --num-keys <n>              Evaluate n deterministic sampled 128-bit keys.\n"
            "  --seed <u64>                SplitMix64 seed required with --num-keys.\n"
            "  --total-rounds <n>          Expanded RC5-16 round count (default: 12).\n"
            "  --offset <n>                First conventional round; zero includes initial whitening (default: 0).\n"
            "  --rounds <n>                Window length; default is through the final expanded round.\n"
            "  --final-half-round           Apply the A update of the next conventional round.\n"
            "  --cube-mask <hex32>         Free coordinates in the 32-bit plaintext block.\n"
            "  --cube-mask-sweep           Evaluate 32 cubes with exactly one inactive input bit.\n"
            "  --cube-base <hex32>         Fixed plaintext-block coordinates (default: 0).\n"
            "  --backend <name>            auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>               OpenMP thread count (default: 0 = runtime default).\n"
            "  --gpu-device <n>            CUDA device index (default: 0).\n"
            "  --all-component-v2          Compute all component one-count v2 values with histogram + FWHT.\n"
            "  --v2-top <n>                Report this many highest minimum-v2 components (default: 64).\n"
            "  --v2-csv-output <path>      Write component minimum-v2 values across tested keys to CSV.\n"
            "  --report-output <path>      Write sampled-key XOR and constant-parity kernel results.\n"
            "  --dry-run                   Print the exact cube plan, then exit.\n"
            "  --force                     Required for cubes of dimension >= 27 and all-component v2.\n"
            "  --help                      Show this message.\n"
            "\n"
            "The basic result is XOR_{x in cube} E(x) over full 32-bit blocks. For --all-component-v2, W_a is the\n"
            "histogram Walsh coefficient and ones(a) = (|cube|-W_a)/2; zero one-counts are\n"
            "shown as v2=infinity. With sampled keys, CSV rows report each component's minimum\n"
            "v2 and how many keys lie strictly above that minimum. Multi-key mode also reports whether the output XOR is constant\n"
            "across the sampled keys. For offset > 0, the cube states enter immediately before\n"
            "conventional round offset and do not receive initial whitening. --cube-mask-sweep\n"
            "fixes cube_base to zero, clears each input bit in turn from UINT32_MAX, and adds\n"
            ".inactive-bit-00 through .inactive-bit-31 to optional output paths.\n",
            program);
}

static int parse_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long value;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || value > SIZE_MAX) {
        return 0;
    }
    *out_value = (size_t)value;
    return 1;
}

static int parse_u32(const char* text, uint32_t* out_value) {
    size_t value;

    if (!parse_size(text, &value) || value > UINT32_MAX) {
        return 0;
    }
    *out_value = (uint32_t)value;
    return 1;
}

static int parse_u64(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long value;

    if (text == NULL || out_value == NULL) {
        return 0;
    }
    errno = 0;
    value = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *out_value = (uint64_t)value;
    return 1;
}

static int parse_unsigned(const char* text, unsigned int* out_value) {
    size_t value;

    if (!parse_size(text, &value) || value > UINT_MAX) {
        return 0;
    }
    *out_value = (unsigned int)value;
    return 1;
}

static int parse_nonnegative_int(const char* text, int* out_value) {
    size_t value;

    if (!parse_size(text, &value) || value > (size_t)INT_MAX) {
        return 0;
    }
    *out_value = (int)value;
    return 1;
}

static int hex_digit_value(char digit) {
    if (digit >= '0' && digit <= '9') {
        return digit - '0';
    }
    if (digit >= 'a' && digit <= 'f') {
        return digit - 'a' + 10;
    }
    if (digit >= 'A' && digit <= 'F') {
        return digit - 'A' + 10;
    }
    return -1;
}

static int parse_key(const char* text, uint8_t out_key[RC532_EXACT_KEY_BYTES]) {
    size_t index;

    if (text == NULL || out_key == NULL) {
        return 0;
    }
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text += 2;
    }
    if (strlen(text) != 2u * RC532_EXACT_KEY_BYTES) {
        return 0;
    }
    for (index = 0u; index < RC532_EXACT_KEY_BYTES; ++index) {
        const int high = hex_digit_value(text[2u * index]);
        const int low = hex_digit_value(text[2u * index + 1u]);

        if (high < 0 || low < 0) {
            return 0;
        }
        out_key[index] = (uint8_t)((high << 4u) | low);
    }
    return 1;
}

static int parse_backend(const char* text, fwht_backend_t* out_backend) {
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

static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void sample_key(uint64_t* state, uint8_t key[RC532_EXACT_KEY_BYTES]) {
    size_t word_index;

    for (word_index = 0u; word_index < RC532_EXACT_KEY_BYTES / sizeof(uint64_t); ++word_index) {
        const uint64_t word = splitmix64_next(state);
        size_t byte_index;

        for (byte_index = 0u; byte_index < sizeof(word); ++byte_index) {
            key[word_index * sizeof(word) + byte_index] =
                (uint8_t)(word >> (8u * byte_index));
        }
    }
}

static int parse_options(int argc, char** argv, rc532_integral_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->total_rounds = 12u;
    options->v2_top_k = 64u;
    options->backend = FWHT_BACKEND_AUTO;

    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];

        if (strcmp(argument, "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        }
        if (strcmp(argument, "--key") == 0) {
            if (++index >= argc || !parse_key(argv[index], options->key)) {
                fputs("Error: --key expects exactly 16 hexadecimal key bytes.\n", stderr);
                return -1;
            }
            options->key_is_set = true;
            continue;
        }
        if (strcmp(argument, "--num-keys") == 0) {
            if (++index >= argc || !parse_size(argv[index], &options->key_count) ||
                options->key_count == 0u) {
                fputs("Error: --num-keys expects a positive integer.\n", stderr);
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(argument, "--seed") == 0) {
            if (++index >= argc || !parse_u64(argv[index], &options->seed)) {
                fputs("Error: --seed expects a 64-bit hexadecimal or decimal value.\n", stderr);
                return -1;
            }
            options->seed_is_set = true;
            continue;
        }
        if (strcmp(argument, "--total-rounds") == 0) {
            if (++index >= argc || !parse_unsigned(argv[index], &options->total_rounds)) {
                fputs("Error: --total-rounds expects an integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--offset") == 0) {
            if (++index >= argc || !parse_unsigned(argv[index], &options->offset)) {
                fputs("Error: --offset expects an integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--rounds") == 0) {
            if (++index >= argc || !parse_unsigned(argv[index], &options->rounds)) {
                fputs("Error: --rounds expects an integer.\n", stderr);
                return -1;
            }
            options->rounds_is_set = true;
            continue;
        }
        if (strcmp(argument, "--final-half-round") == 0) {
            options->final_half_round = true;
            continue;
        }
        if (strcmp(argument, "--cube-mask") == 0) {
            if (++index >= argc || !parse_u32(argv[index], &options->cube_mask)) {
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
            if (++index >= argc || !parse_u32(argv[index], &options->cube_base)) {
                fprintf(stderr, "Error: %s expects a 32-bit hexadecimal value.\n", argument);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--backend") == 0) {
            if (++index >= argc || !parse_backend(argv[index], &options->backend)) {
                fputs("Error: --backend expects auto, cpu, openmp, or gpu.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--threads") == 0) {
            if (++index >= argc || !parse_nonnegative_int(argv[index], &options->num_threads)) {
                fputs("Error: --threads expects a non-negative integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--gpu-device") == 0) {
            if (++index >= argc || !parse_nonnegative_int(argv[index], &options->gpu_device)) {
                fputs("Error: --gpu-device expects a non-negative integer.\n", stderr);
                return -1;
            }
            continue;
        }
        if (strcmp(argument, "--all-component-v2") == 0) {
            options->all_component_v2 = true;
            continue;
        }
        if (strcmp(argument, "--v2-top") == 0) {
            if (++index >= argc || !parse_size(argv[index], &options->v2_top_k) || options->v2_top_k == 0u) {
                fputs("Error: --v2-top expects a positive integer.\n", stderr);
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
        if (strcmp(argument, "--report-output") == 0) {
            if (++index >= argc) {
                fputs("Error: --report-output expects a path.\n", stderr);
                return -1;
            }
            options->report_output_path = argv[index];
            continue;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        fprintf(stderr, "Error: unknown option '%s'.\n", argument);
        return -1;
    }

    if (options->key_is_set == options->key_count_is_set ||
        options->cube_mask_is_set == options->cube_mask_sweep) {
        fputs("Error: choose exactly one of --key or --num-keys, and exactly one of --cube-mask or --cube-mask-sweep.\n",
              stderr);
        return -1;
    }
    if (options->key_count_is_set != options->seed_is_set) {
        fputs("Error: --num-keys requires --seed, and --seed is only valid with --num-keys.\n", stderr);
        return -1;
    }
    if (!rc532_exact_rounds_supported(options->total_rounds)) {
        fputs("Error: --total-rounds must be in [1, 255].\n", stderr);
        return -1;
    }
    if (!options->rounds_is_set) {
        options->rounds = options->offset == 0u
            ? options->total_rounds
            : options->total_rounds - options->offset + 1u;
    }
    if (!rc532_exact_round_window_half_supported(options->total_rounds,
                                                  options->offset,
                                                  options->rounds,
                                                  options->final_half_round ? 1u : 0u)) {
        fputs("Error: invalid --offset/--rounds window for --total-rounds.\n", stderr);
        return -1;
    }
    if (options->cube_mask_sweep && options->cube_base != 0u) {
        fputs("Error: --cube-mask-sweep requires --cube-base 0.\n", stderr);
        return -1;
    }
    if (!options->cube_mask_sweep && (options->cube_base & options->cube_mask) != 0u) {
        fputs("Error: --cube-base must not set a free bit selected by --cube-mask.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        fputs("Error: --backend openmp requested but OpenMP is unavailable.\n", stderr);
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fputs("Error: --backend gpu requested but CUDA is unavailable.\n", stderr);
        return -1;
    }
    if (options->v2_csv_output_path != NULL && !options->all_component_v2) {
        fputs("Error: --v2-csv-output requires --all-component-v2.\n", stderr);
        return -1;
    }
    if (options->report_output_path != NULL && options->v2_csv_output_path != NULL &&
        strcmp(options->report_output_path, options->v2_csv_output_path) == 0) {
        fputs("Error: --report-output and --v2-csv-output must name distinct files.\n", stderr);
        return -1;
    }
    if (options->all_component_v2 && options->key_count_is_set && options->key_count > UINT8_MAX) {
        fputs("Error: --all-component-v2 supports at most 255 sampled keys.\n", stderr);
        return -1;
    }
    return 0;
}

static unsigned int v2_u64(uint64_t value) {
    unsigned int result = 0u;

    while ((value & UINT64_C(1)) == 0u) {
        ++result;
        value >>= 1u;
    }
    return result;
}

static void print_plan(const rc532_integral_options_t* options) {
    const unsigned int cube_dimension = rc532_exact_hamming_weight(options->cube_mask);
    const uint64_t cube_size = UINT64_C(1) << cube_dimension;

    printf("RC5-16/r/16 exact 32-bit-block integral analysis\n");
    printf("  total rounds: %u\n", options->total_rounds);
    printf("  offset/window: %u/%u\n", options->offset, options->rounds);
    if (options->final_half_round) puts("  final half round: enabled");
    printf("  cube base/mask: 0x%08" PRIx32 "/0x%08" PRIx32 "\n",
           options->cube_base,
           options->cube_mask);
    printf("  cube dimension/size: %u/%" PRIu64 "\n", cube_dimension, cube_size);
    printf("  backend: %s\n", fwht_backend_name(options->backend));
    if (options->key_is_set) {
        puts("  keys: one explicit key");
    } else {
        printf("  sampled keys: %zu\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
    }
    if (options->all_component_v2) {
        printf("  all-component v2 spectrum memory: %.2f GiB\n",
               (double)rc532_exact_required_spectrum_bytes() / (1024.0 * 1024.0 * 1024.0));
        if (!options->key_is_set) {
            printf("  all-component v2 aggregation memory: %.2f GiB\n",
                   2.0 * (double)rc532_exact_analysis_domain_size() /
                   (1024.0 * 1024.0 * 1024.0));
        }
    }
}

static unsigned int parity_u32(uint32_t value) {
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

static void insert_difference_row(uint32_t pivots[RC532_EXACT_BLOCK_BITS],
                                  size_t* rank,
                                  uint32_t row) {
    unsigned int column;

    for (column = RC532_EXACT_BLOCK_BITS; column > 0u && row != 0u; --column) {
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

static size_t constant_parity_kernel_basis(
    const uint32_t pivots[RC532_EXACT_BLOCK_BITS],
    uint32_t basis[RC532_EXACT_BLOCK_BITS]) {
    size_t basis_count = 0u;
    unsigned int column;

    for (column = 0u; column < RC532_EXACT_BLOCK_BITS; ++column) {
        uint32_t vector;
        unsigned int pivot_column;

        if (pivots[column] != 0u) {
            continue;
        }
        vector = UINT32_C(1) << column;
        for (pivot_column = 0u; pivot_column < RC532_EXACT_BLOCK_BITS; ++pivot_column) {
            if (pivots[pivot_column] != 0u &&
                parity_u32(pivots[pivot_column] & vector) != 0u) {
                vector |= UINT32_C(1) << pivot_column;
            }
        }
        basis[basis_count++] = vector;
    }
    return basis_count;
}

static void initialize_constant_sum(rc532_integral_constant_sum_t* constant_sum) {
    memset(constant_sum, 0, sizeof(*constant_sum));
    constant_sum->is_constant = true;
}

static void update_constant_sum(rc532_integral_constant_sum_t* constant_sum,
                                uint32_t output_xor,
                                size_t key_index) {
    if (!constant_sum->has_expected_output_xor) {
        constant_sum->expected_output_xor = output_xor;
        constant_sum->has_expected_output_xor = true;
        return;
    }
    insert_difference_row(constant_sum->difference_pivots,
                          &constant_sum->difference_rank,
                          output_xor ^ constant_sum->expected_output_xor);
    if (constant_sum->is_constant && output_xor != constant_sum->expected_output_xor) {
        constant_sum->is_constant = false;
        constant_sum->first_different_key_index = key_index;
        constant_sum->first_different_output_xor = output_xor;
    }
}

static void write_constant_sum_results(
    FILE* output,
    const uint32_t* output_xors,
    size_t key_count,
    const rc532_integral_constant_sum_t* constant_sum,
    const uint32_t constant_parity_basis[RC532_EXACT_BLOCK_BITS],
    size_t constant_parity_basis_count) {
    size_t key_index;

    for (key_index = 0u; key_index < key_count; ++key_index) {
        fprintf(output, "Key %zu cube output XOR: 0x%08" PRIx32 "\n",
                key_index,
                output_xors[key_index]);
    }
    if (constant_sum->is_constant) {
        fprintf(output, "Cube output XOR is constant across %zu tested keys: 0x%08" PRIx32 "\n",
                key_count,
                constant_sum->expected_output_xor);
    } else {
        fprintf(output, "Cube output XOR is not constant across %zu tested keys: key 0 gives 0x%08" PRIx32
                ", key %zu gives 0x%08" PRIx32 ".\n",
                key_count,
                constant_sum->expected_output_xor,
                constant_sum->first_different_key_index,
                constant_sum->first_different_output_xor);
    }
    fprintf(output, "Key-difference matrix rank: %zu\n", constant_sum->difference_rank);
    fprintf(output, "Constant-parity output-mask kernel dimension: %zu\n",
            constant_parity_basis_count);
    for (key_index = 0u; key_index < constant_parity_basis_count; ++key_index) {
        fprintf(output, "Kernel basis %zu: 0x%08" PRIx32 ", constant component parity: %u\n",
                key_index,
                constant_parity_basis[key_index],
                parity_u32(constant_parity_basis[key_index] &
                           constant_sum->expected_output_xor));
    }
    if (key_count == 1u) {
        fputs("Note: one key leaves cross-key constancy unconstrained.\n", output);
    } else {
        fputs("Note: the kernel is exact for this key sample; independent keys can only shrink it.\n",
              output);
    }
}

static int write_report(const char* output_path,
                        const rc532_integral_options_t* options,
                        unsigned int cube_dimension,
                        const uint32_t* output_xors,
                        size_t key_count,
                        const rc532_integral_constant_sum_t* constant_sum,
                        const uint32_t constant_parity_basis[RC532_EXACT_BLOCK_BITS],
                        size_t constant_parity_basis_count) {
    FILE* output = fopen(output_path, "w");

    if (output == NULL) {
        return 0;
    }
    fputs("RC5-16/r/16 exact 32-bit-block integral results\n", output);
    fprintf(output, "total rounds: %u\n", options->total_rounds);
    fprintf(output, "offset/window: %u/%u\n", options->offset, options->rounds);
    fprintf(output, "final half round: %s\n", options->final_half_round ? "enabled" : "disabled");
    fprintf(output, "cube base/mask: 0x%08" PRIx32 "/0x%08" PRIx32 "\n",
            options->cube_base,
            options->cube_mask);
    fprintf(output, "cube dimension: %u\n", cube_dimension);
    if (options->key_is_set) {
        fputs("keys: one explicit key\n", output);
    } else {
        fprintf(output, "sampled keys/seed: %zu/0x%016" PRIx64 "\n",
                key_count,
                options->seed);
    }
    write_constant_sum_results(output,
                               output_xors,
                               key_count,
                               constant_sum,
                               constant_parity_basis,
                               constant_parity_basis_count);
    return fclose(output) == 0;
}

static int v2_entry_is_stronger(const rc532_integral_v2_entry_t* left,
                                const rc532_integral_v2_entry_t* right) {
    if (left->min_v2 != right->min_v2) {
        return left->min_v2 > right->min_v2;
    }
    return left->output_mask < right->output_mask;
}

static void insert_v2_entry(rc532_integral_v2_entry_t* entries,
                            size_t entry_count,
                            const rc532_integral_v2_entry_t* entry) {
    size_t index;

    if (!v2_entry_is_stronger(entry, &entries[entry_count - 1u])) {
        return;
    }
    entries[entry_count - 1u] = *entry;
    for (index = entry_count - 1u; index > 0u && v2_entry_is_stronger(&entries[index], &entries[index - 1u]); --index) {
        const rc532_integral_v2_entry_t saved = entries[index - 1u];
        entries[index - 1u] = entries[index];
        entries[index] = saved;
    }
}

static int component_v2_from_walsh(double walsh,
                                   uint64_t cube_size,
                                   uint8_t* out_v2) {
    const double rounded_walsh = nearbyint(walsh);
    const int64_t walsh_integer = (int64_t)rounded_walsh;
    const int64_t one_count_signed = ((int64_t)cube_size - walsh_integer) / 2;

    if (out_v2 == NULL || fabs(walsh - rounded_walsh) > 0.25 || one_count_signed < 0 ||
        (uint64_t)one_count_signed > cube_size ||
        (((int64_t)cube_size - walsh_integer) & 1) != 0) {
        return 0;
    }
    *out_v2 = one_count_signed == 0 ? UINT8_MAX : (uint8_t)v2_u64((uint64_t)one_count_signed);
    return 1;
}

static int update_component_v2(const double* walsh,
                               size_t domain_size,
                               uint64_t cube_size,
                               uint8_t* min_v2,
                               uint8_t* key_count_at_min_v2) {
    size_t index;

    if (walsh == NULL || min_v2 == NULL || key_count_at_min_v2 == NULL) {
        return 0;
    }
    for (index = 1u; index < domain_size; ++index) {
        uint8_t value_v2;

        if (!component_v2_from_walsh(walsh[index], cube_size, &value_v2)) {
            fputs("Error: non-integral Walsh result while deriving component counts.\n", stderr);
            return 0;
        }
        if (value_v2 < min_v2[index]) {
            min_v2[index] = value_v2;
            key_count_at_min_v2[index] = 1u;
        } else if (value_v2 == min_v2[index]) {
            ++key_count_at_min_v2[index];
        }
    }
    return 1;
}

static int report_component_v2(const uint8_t* min_v2,
                               const uint8_t* key_count_at_min_v2,
                               size_t domain_size,
                               size_t key_count,
                               size_t top_k,
                               const char* csv_path) {
    rc532_integral_v2_entry_t* entries;
    size_t index;
    FILE* csv = NULL;

    entries = (rc532_integral_v2_entry_t*)malloc(top_k * sizeof(*entries));
    if (entries == NULL) {
        fputs("Error: unable to allocate v2 ranking entries.\n", stderr);
        return 0;
    }
    for (index = 0u; index < top_k; ++index) {
        entries[index].min_v2 = 0u;
        entries[index].output_mask = UINT32_MAX;
        entries[index].key_count_at_min_v2 = 0u;
    }
    for (index = 1u; index < domain_size; ++index) {
        rc532_integral_v2_entry_t entry;

        entry.output_mask = (uint32_t)index;
        entry.min_v2 = min_v2[index];
        entry.key_count_at_min_v2 = key_count_at_min_v2[index];
        insert_v2_entry(entries, top_k, &entry);
    }
    puts("Strongest nonzero output-mask minimum component-count divisibility:");
    for (index = 0u; index < top_k && entries[index].output_mask != UINT32_MAX; ++index) {
        if (entries[index].min_v2 == UINT8_MAX) {
            printf("  0x%08" PRIx32 "  min_v2=infinity  keys_above_min_v2=%zu\n",
                   entries[index].output_mask,
                   key_count - entries[index].key_count_at_min_v2);
        } else {
            printf("  0x%08" PRIx32 "  min_v2=%u  keys_above_min_v2=%zu\n",
                   entries[index].output_mask,
                   entries[index].min_v2,
                   key_count - entries[index].key_count_at_min_v2);
        }
    }
    if (csv_path != NULL) {
        csv = fopen(csv_path, "w");
        if (csv == NULL) {
            fprintf(stderr, "Error: unable to open '%s' for writing.\n", csv_path);
            free(entries);
            return 0;
        }
        fputs("output_mask,min_v2,keys_above_min_v2\n", csv);
        for (index = 0u; index < top_k && entries[index].output_mask != UINT32_MAX; ++index) {
            if (entries[index].min_v2 == UINT8_MAX) {
            fprintf(csv, "0x%08" PRIx32 ",infinity,%zu\n",
                        entries[index].output_mask,
                key_count - entries[index].key_count_at_min_v2);
            } else {
            fprintf(csv, "0x%08" PRIx32 ",%u,%zu\n",
                        entries[index].output_mask,
                entries[index].min_v2,
                key_count - entries[index].key_count_at_min_v2);
            }
        }
        fclose(csv);
    }
    free(entries);
    return 1;
}

static uint32_t rc532_integral_sweep_cube_mask(unsigned int inactive_bit) {
    return UINT32_MAX ^ (UINT32_C(1) << inactive_bit);
}

static char* rc532_integral_sweep_output_path(const char* output_path,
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

#ifndef RC532_INTEGRAL_NO_ENTRYPOINT
static int rc532_integral_is_sweep_output_option(const char* argument) {
    return strcmp(argument, "--v2-csv-output") == 0 ||
           strcmp(argument, "--report-output") == 0;
}

int main(int argc, char** argv);

static int rc532_integral_run_cube_mask_sweep(int argc, char** argv) {
    unsigned int inactive_bit;

    for (inactive_bit = 0u; inactive_bit < RC532_EXACT_BLOCK_BITS; ++inactive_bit) {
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
                 rc532_integral_sweep_cube_mask(inactive_bit));
        sweep_argv[sweep_argc++] = argv[0];
        for (index = 1; index < argc; ++index) {
            if (strcmp(argv[index], "--cube-mask-sweep") == 0) {
                sweep_argv[sweep_argc++] = "--cube-mask";
                sweep_argv[sweep_argc++] = cube_mask_text;
                continue;
            }
            if (rc532_integral_is_sweep_output_option(argv[index])) {
                char* output_path;

                if (++index >= argc) {
                    fputs("Error: malformed cube-mask sweep output option.\n", stderr);
                    free(output_paths);
                    free(sweep_argv);
                    return 1;
                }
                output_path = rc532_integral_sweep_output_path(argv[index], inactive_bit);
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

int main(int argc, char** argv) {
    rc532_integral_options_t options;
    rc532_exact_key_t schedule;
    fwht_context_t* context = NULL;
    rc532_gpu_integral_v2_state_t* gpu_v2_state = NULL;
    fwht_config_t config;
    double* walsh = NULL;
    uint8_t* min_component_v2 = NULL;
    uint8_t* key_count_at_min_component_v2 = NULL;
    const size_t domain_size = rc532_exact_analysis_domain_size();
    unsigned int cube_dimension;
    uint64_t cube_size;
    uint64_t random_state;
    uint32_t output_xor;
    uint32_t* output_xors = NULL;
    uint32_t constant_parity_basis[RC532_EXACT_BLOCK_BITS];
    rc532_integral_constant_sum_t constant_sum;
    size_t key_count;
    size_t key_index;
    size_t constant_parity_basis_count;
    fwht_status_t status;
    int parse_result = parse_options(argc, argv, &options);

    if (parse_result != 0) {
        return parse_result < 0 ? EXIT_FAILURE : EXIT_SUCCESS;
    }
    if (options.cube_mask_sweep) {
        return rc532_integral_run_cube_mask_sweep(argc, argv);
    }
    cube_dimension = rc532_exact_hamming_weight(options.cube_mask);
    cube_size = UINT64_C(1) << cube_dimension;
    print_plan(&options);
    if (options.dry_run) {
        return EXIT_SUCCESS;
    }
    if ((cube_dimension >= 27u || options.all_component_v2) && !options.force) {
        fputs("Error: this exact integral analysis requires --force after the plan.\n", stderr);
        return EXIT_FAILURE;
    }
    key_count = options.key_is_set ? 1u : options.key_count;
    if (key_count > SIZE_MAX / sizeof(*output_xors)) {
        fputs("Error: --num-keys is too large for output-XOR state.\n", stderr);
        return EXIT_FAILURE;
    }
    output_xors = (uint32_t*)malloc(key_count * sizeof(*output_xors));
    if (output_xors == NULL) {
        fputs("Error: unable to allocate output-XOR state.\n", stderr);
        return EXIT_FAILURE;
    }
    if (options.all_component_v2) {
        if (options.backend == FWHT_BACKEND_GPU) {
            gpu_v2_state = rc532_exact_gpu_integral_v2_state_create(options.gpu_device);
            if (gpu_v2_state == NULL) {
                fputs("Error: unable to create GPU all-component v2 state.\n", stderr);
                free(output_xors);
                return EXIT_FAILURE;
            }
        } else {
            walsh = (double*)malloc(rc532_exact_required_spectrum_bytes());
            min_component_v2 = (uint8_t*)malloc(domain_size * sizeof(*min_component_v2));
            key_count_at_min_component_v2 = (uint8_t*)calloc(
                domain_size, sizeof(*key_count_at_min_component_v2));
            if (walsh == NULL || min_component_v2 == NULL || key_count_at_min_component_v2 == NULL) {
                fputs("Error: unable to allocate all-component v2 state.\n", stderr);
                free(key_count_at_min_component_v2);
                free(min_component_v2);
                free(walsh);
                free(output_xors);
                return EXIT_FAILURE;
            }
            memset(min_component_v2, UINT8_MAX, domain_size * sizeof(*min_component_v2));
            config = fwht_default_config();
            config.backend = options.backend;
            config.num_threads = options.num_threads;
            context = fwht_create_context(&config);
            if (context == NULL) {
                fputs("Error: unable to create the selected FWHT context.\n", stderr);
                free(key_count_at_min_component_v2);
                free(min_component_v2);
                free(walsh);
                rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
                free(output_xors);
                return EXIT_FAILURE;
            }
        }
    }
    initialize_constant_sum(&constant_sum);
    random_state = options.seed;
    for (key_index = 0u; key_index < key_count; ++key_index) {
        uint8_t sampled_key[RC532_EXACT_KEY_BYTES];
        const uint8_t* master_key = options.key_is_set ? options.key : sampled_key;

        if (!options.key_is_set) {
            sample_key(&random_state, sampled_key);
        }
        if (!rc532_exact_init_key(&schedule, master_key, options.total_rounds) ||
            !rc532_exact_set_round_window_half(&schedule,
                                                options.offset,
                                                options.rounds,
                                                options.final_half_round ? 1u : 0u)) {
            fputs("Error: unable to initialize the RC5-32 round window.\n", stderr);
            fwht_destroy_context(context);
            rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
            free(key_count_at_min_component_v2);
            free(min_component_v2);
            free(walsh);
            free(output_xors);
            return EXIT_FAILURE;
        }
        if (options.all_component_v2) {
            if (options.backend == FWHT_BACKEND_GPU) {
                status = rc532_exact_gpu_integral_v2_state_update(gpu_v2_state,
                                                                    &schedule,
                                                                    options.cube_base,
                                                                    options.cube_mask,
                                                                    options.gpu_device);
            } else {
                status = rc532_exact_cube_output_histogram(&schedule,
                                                           options.cube_base,
                                                           options.cube_mask,
                                                           walsh,
                                                           domain_size);
                if (status == FWHT_SUCCESS) {
                    status = fwht_transform_f64(context, walsh, domain_size);
                }
            }
            if (status != FWHT_SUCCESS ||
                (options.backend != FWHT_BACKEND_GPU &&
                 !update_component_v2(walsh,
                                      domain_size,
                                      cube_size,
                                      min_component_v2,
                                      key_count_at_min_component_v2))) {
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: RC5-32 all-component integral analysis failed: %s.\n",
                            fwht_error_string(status));
                }
                fwht_destroy_context(context);
                rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
                free(key_count_at_min_component_v2);
                free(min_component_v2);
                free(walsh);
                free(output_xors);
                return EXIT_FAILURE;
            }
        }
        status = options.backend == FWHT_BACKEND_GPU
            ? rc532_exact_gpu_cube_output_xor(&schedule,
                                               options.cube_base,
                                               options.cube_mask,
                                               &output_xor,
                                               options.gpu_device)
            : rc532_exact_cube_output_xor(&schedule,
                                           options.cube_base,
                                           options.cube_mask,
                                           &output_xor);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: RC5-32 cube output XOR failed: %s.\n", fwht_error_string(status));
            fwht_destroy_context(context);
            rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
            free(key_count_at_min_component_v2);
            free(min_component_v2);
            free(walsh);
            free(output_xors);
            return EXIT_FAILURE;
        }
        output_xors[key_index] = output_xor;
        update_constant_sum(&constant_sum, output_xor, key_index);
    }
    constant_parity_basis_count = constant_parity_kernel_basis(
        constant_sum.difference_pivots,
        constant_parity_basis);
    write_constant_sum_results(stdout,
                               output_xors,
                               key_count,
                               &constant_sum,
                               constant_parity_basis,
                               constant_parity_basis_count);
    if (options.report_output_path != NULL &&
        !write_report(options.report_output_path,
                      &options,
                      cube_dimension,
                      output_xors,
                      key_count,
                      &constant_sum,
                      constant_parity_basis,
                      constant_parity_basis_count)) {
        fprintf(stderr, "Error: unable to write %s.\n", options.report_output_path);
        fwht_destroy_context(context);
        rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
        free(key_count_at_min_component_v2);
        free(min_component_v2);
        free(walsh);
        free(output_xors);
        return EXIT_FAILURE;
    }
    if (!options.all_component_v2) {
        free(output_xors);
        return EXIT_SUCCESS;
    }
    if (options.backend == FWHT_BACKEND_GPU) {
        min_component_v2 = (uint8_t*)malloc(domain_size * sizeof(*min_component_v2));
        key_count_at_min_component_v2 = (uint8_t*)malloc(
            domain_size * sizeof(*key_count_at_min_component_v2));
        if (min_component_v2 == NULL || key_count_at_min_component_v2 == NULL ||
            rc532_exact_gpu_integral_v2_state_finalize(gpu_v2_state,
                                                        min_component_v2,
                                                        key_count_at_min_component_v2) != FWHT_SUCCESS) {
            fputs("Error: unable to finalize GPU all-component v2 state.\n", stderr);
            fwht_destroy_context(context);
            rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
            free(key_count_at_min_component_v2);
            free(min_component_v2);
            free(walsh);
            free(output_xors);
            return EXIT_FAILURE;
        }
    }
    if (!report_component_v2(min_component_v2,
                             key_count_at_min_component_v2,
                             domain_size,
                             key_count,
                             options.v2_top_k,
                             options.v2_csv_output_path)) {
        fwht_destroy_context(context);
        rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
        free(key_count_at_min_component_v2);
        free(min_component_v2);
        free(walsh);
        free(output_xors);
        return EXIT_FAILURE;
    }
    fwht_destroy_context(context);
    rc532_exact_gpu_integral_v2_state_destroy(gpu_v2_state);
    free(key_count_at_min_component_v2);
    free(min_component_v2);
    free(walsh);
    free(output_xors);
    return EXIT_SUCCESS;
}
#endif