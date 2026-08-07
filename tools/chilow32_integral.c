#include "chilow32_cli_common.h"
#include "../ciphers/chilow/chilow32_exact.h"

#include <string.h>

typedef struct {
    unsigned int rounds;
    uint64_t key_high;
    uint64_t key_low;
    uint64_t tweak;
    uint64_t seed;
    uint32_t cube_base;
    uint32_t cube_mask;
    size_t key_count;
    fwht_backend_t backend;
    bool rounds_set;
    bool key_high_set;
    bool key_low_set;
    bool tweak_set;
    bool seed_set;
    bool cube_mask_set;
    bool key_count_set;
    bool verbose;
    bool dry_run;
} chilow32_integral_options_t;

static void chilow32_integral_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <1-8> (--key-high <hex64> --key-low <hex64> --tweak <hex64> | --num-keys <n> [--seed <u64>]) --cube-mask <hex32> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>       Number of complete ChiLow-32 decryption rounds (1-8).\n"
            "  --key-high <hex>   High 64 bits of one 128-bit master key.\n"
            "  --key-low <hex>    Low 64 bits of one 128-bit master key.\n"
            "  --tweak <hex>      One 64-bit tweak for single-triple mode.\n"
            "  --num-keys <n>     Sample n independent key/tweak triples.\n"
            "  --seed <u64>       Reproducible seed for multi-key triple sampling.\n"
            "  --cube-base <hex>  Fixed cube coordinates (default: 0).\n"
            "  --cube-mask <hex>  Free cube coordinates.\n"
            "  --backend <name>   Evaluation backend: cpu or gpu (default: cpu).\n"
            "  --verbose          Print every sampled key/tweak triple and output XOR.\n"
            "  --dry-run          Print the planned experiment without evaluating it.\n"
            "  --help             Show this message.\n",
            program);
}

static int chilow32_integral_parse_backend(const char* text, fwht_backend_t* backend) {
    if (strcmp(text, "cpu") == 0) *backend = FWHT_BACKEND_CPU;
    else if (strcmp(text, "gpu") == 0) *backend = FWHT_BACKEND_GPU;
    else return 0;
    return 1;
}

static int chilow32_integral_parse_options(int argc,
                                            char** argv,
                                            chilow32_integral_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->backend = FWHT_BACKEND_CPU;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            chilow32_integral_usage(argv[0]);
            return -1;
        }
        if (strcmp(argument, "--verbose") == 0) {
            options->verbose = true;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (index + 1 >= argc) {
            return 0;
        }
        if (strcmp(argument, "--rounds") == 0) {
            size_t rounds;
            if (!chilow32_cli_parse_size(argv[++index], &rounds) || rounds > UINT32_MAX) return 0;
            options->rounds = (unsigned int)rounds;
            options->rounds_set = true;
        } else if (strcmp(argument, "--key-high") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->key_high)) return 0;
            options->key_high_set = true;
        } else if (strcmp(argument, "--key-low") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->key_low)) return 0;
            options->key_low_set = true;
        } else if (strcmp(argument, "--tweak") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->tweak)) return 0;
            options->tweak_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->seed)) return 0;
            options->seed_set = true;
        } else if (strcmp(argument, "--cube-base") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->cube_base = (uint32_t)value;
        } else if (strcmp(argument, "--cube-mask") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->cube_mask = (uint32_t)value;
            options->cube_mask_set = true;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!chilow32_integral_parse_backend(argv[++index], &options->backend)) return 0;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!chilow32_cli_parse_size(argv[++index], &options->key_count) || options->key_count == 0u) return 0;
            options->key_count_set = true;
        } else {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char** argv) {
    chilow32_integral_options_t options;
    const int parse_result = chilow32_integral_parse_options(argc, argv, &options);
    const bool single_triple = options.key_high_set || options.key_low_set || options.tweak_set;
    size_t key_index;

    if (parse_result < 0) return 0;
    if (parse_result == 0 || !options.rounds_set || !chilow32_exact_rounds_supported(options.rounds) ||
        !options.cube_mask_set || (options.cube_base & options.cube_mask) != 0u ||
        (single_triple && (!options.key_high_set || !options.key_low_set || !options.tweak_set)) ||
        (single_triple && options.key_count_set) || (!single_triple && !options.key_count_set)) {
        chilow32_integral_usage(argv[0]);
        return 1;
    }
    if (!single_triple && !options.seed_set && !chilow32_cli_random_u64(&options.seed)) {
        fputs("Error: unable to obtain a random seed.\n", stderr);
        return 1;
    }
    if (!single_triple && !options.seed_set) options.seed_set = true;
    if (options.backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fputs("Error: the GPU backend is unavailable in this build.\n", stderr);
        return 1;
    }

    printf("ChiLow-32 exact integral analysis\n");
    printf("  rounds: %u\n", options.rounds);
    printf("  cube base: 0x%08" PRIx32 "\n", options.cube_base);
    printf("  cube mask: 0x%08" PRIx32 "\n", options.cube_mask);
    printf("  cube dimension: %u\n", chilow32_exact_hamming_weight(options.cube_mask));
    printf("  backend: %s\n", fwht_backend_name(options.backend));
    if (single_triple) {
        const chilow32_cli_parameters_t parameters = {options.key_high, options.key_low, options.tweak};
        printf("  ");
        chilow32_cli_print_parameters(&parameters);
        printf("\n");
    } else {
        printf("  key/tweak triples: %zu independently sampled\n", options.key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options.seed);
    }
    if (options.dry_run) return 0;

    for (key_index = 0u; key_index < (single_triple ? 1u : options.key_count); ++key_index) {
        chilow32_cli_parameters_t parameters;
        chilow32_exact_key_t schedule;
        uint32_t output_xor;
        fwht_status_t status;

        if (single_triple) {
            parameters.key_high = options.key_high;
            parameters.key_low = options.key_low;
            parameters.tweak = options.tweak;
        } else {
            chilow32_cli_derive_parameters(options.seed, key_index, &parameters);
        }
        if (!chilow32_exact_init_key(&schedule,
                                     parameters.key_high,
                                     parameters.key_low,
                                     parameters.tweak,
                                     options.rounds)) {
            fputs("Error: integral evaluation failed.\n", stderr);
            return 1;
        }
        if (options.backend == FWHT_BACKEND_GPU) {
#ifdef USE_CUDA
            status = chilow32_exact_gpu_cube_output_xor(&schedule,
                                                         options.cube_base,
                                                         options.cube_mask,
                                                         &output_xor,
                                                         0);
#else
            status = FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
        } else {
            status = chilow32_exact_cube_output_xor(&schedule,
                                                     options.cube_base,
                                                     options.cube_mask,
                                                     &output_xor);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: %s\n", fwht_error_string(status));
            return 1;
        }
        if (options.verbose) {
            printf("  sample %zu: ", key_index + 1u);
            chilow32_cli_print_parameters(&parameters);
            printf(" output_xor=0x%08" PRIx32 "\n", output_xor);
        } else {
            printf("sample %zu output_xor=0x%08" PRIx32 "\n", key_index + 1u, output_xor);
        }
    }
    return 0;
}