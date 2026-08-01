#include "../ciphers/beanie/beanie_exact.h"

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int beanie_integral_rounds_r1;
static unsigned int beanie_integral_rounds_r2;

static uint64_t beanie_integral_splitmix64_next(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static void beanie_integral_store_u64_be(uint8_t bytes[8], uint64_t value) {
    size_t index;

    for (index = 0u; index < 8u; ++index) {
        bytes[7u - index] = (uint8_t)value;
        value >>= 8u;
    }
}

static void beanie_integral_random_u128(uint64_t* state, uint8_t bytes[16]) {
    beanie_integral_store_u64_be(bytes, beanie_integral_splitmix64_next(state));
    beanie_integral_store_u64_be(bytes + 8u, beanie_integral_splitmix64_next(state));
}

static int beanie_integral_init_key_le64(beanie_exact_ushape_key_t* schedule,
                                         uint64_t key_seed,
                                         unsigned int ignored_rounds) {
    uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint64_t state = key_seed;

    (void)ignored_rounds;
    beanie_integral_random_u128(&state, key_K);
    beanie_integral_random_u128(&state, tweak_T1);
    beanie_integral_random_u128(&state, tweak_T2);
    return beanie_exact_ushape_init_key(schedule,
                                        key_K,
                                        tweak_T1,
                                        tweak_T2,
                                        beanie_integral_rounds_r1,
                                        beanie_integral_rounds_r2);
}

static uint32_t beanie_integral_expand_cube_index(uint64_t index, uint32_t cube_mask) {
    uint32_t point = 0u;

    while (cube_mask != 0u) {
        const uint32_t bit = cube_mask & (UINT32_C(0) - cube_mask);

        if ((index & UINT64_C(1)) != 0u) {
            point |= bit;
        }
        index >>= 1u;
        cube_mask &= cube_mask - 1u;
    }
    return point;
}

static fwht_status_t beanie_integral_cube_output_xor(const beanie_exact_ushape_key_t* schedule,
                                                      uint32_t cube_base,
                                                      uint32_t cube_mask,
                                                      uint32_t* out_output_xor) {
    const uint64_t cube_size = UINT64_C(1) << beanie_exact_hamming_weight(cube_mask);
    uint32_t output_xor = 0u;
    long long index;

    if (schedule == NULL || out_output_xor == NULL || (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    #ifdef _OPENMP
    #pragma omp parallel for reduction(^ : output_xor) schedule(static) if (cube_size >= (UINT64_C(1) << 14u))
    #endif
    for (index = 0; index < (long long)cube_size; ++index) {
        const uint32_t plaintext = cube_base ^ beanie_integral_expand_cube_index((uint64_t)index, cube_mask);

        output_xor ^= beanie_exact_ushape_apply(schedule, plaintext);
    }
    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_integral_cube_output_histogram(const beanie_exact_ushape_key_t* schedule,
                                                            uint32_t cube_base,
                                                            uint32_t cube_mask,
                                                            double* histogram,
                                                            size_t histogram_length) {
    const uint64_t cube_size = UINT64_C(1) << beanie_exact_hamming_weight(cube_mask);
    long long index;

    if (schedule == NULL || histogram == NULL || histogram_length != beanie_exact_domain_size() ||
        (cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    memset(histogram, 0, histogram_length * sizeof(*histogram));
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= (UINT64_C(1) << 14u))
    #endif
    for (index = 0; index < (long long)cube_size; ++index) {
        const uint32_t plaintext = cube_base ^ beanie_integral_expand_cube_index((uint64_t)index, cube_mask);

        histogram[beanie_exact_ushape_apply(schedule, plaintext)] = 1.0;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_integral_gpu_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    bool track_v2,
    bool track_zero,
    uint8_t* min_count_v2,
    uint8_t* key_count_at_min_v2,
    uint64_t* zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* output_xors,
    int gpu_device) {
    (void)schedules;
    (void)key_count;
    (void)cube_base;
    (void)cube_mask;
    (void)track_v2;
    (void)track_zero;
    (void)min_count_v2;
    (void)key_count_at_min_v2;
    (void)zero_count_survivors;
    (void)zero_count_survivor_words;
    (void)output_xors;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
}

static fwht_status_t beanie_integral_gpu_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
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

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/beanie/beanie_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "BEANIE U-shape"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[2, 9]"
#define SIMON32_INTEGRAL_FORCE_CPU_CUBE
#define SIMON32_INTEGRAL_CSV_EXTRA_HEADER "rounds_r1,rounds_r2,"
#define SIMON32_INTEGRAL_CSV_EXTRA_FIELDS(output, options) \
    fprintf((output), "%u,%u,", beanie_integral_rounds_r1, beanie_integral_rounds_r2)
#define SIMON32_INTEGRAL_REPORT_EXTRA(output) \
    fprintf((output), "rounds-r1: %u\nrounds-r2: %u\n", \
            beanie_integral_rounds_r1, beanie_integral_rounds_r2)
#define SIMON32_EXACT_BLOCK_BITS BEANIE_EXACT_BLOCK_BITS
#define simon32_exact_key_t beanie_exact_ushape_key_t
#define simon32_exact_rounds_supported beanie_exact_rounds_supported
#define simon32_exact_hamming_weight beanie_exact_hamming_weight
#define simon32_exact_domain_size beanie_exact_domain_size
#define simon32_exact_required_spectrum_bytes beanie_exact_required_spectrum_bytes
#define simon32_exact_init_key_le64 beanie_integral_init_key_le64
#define simon32_exact_cube_output_xor beanie_integral_cube_output_xor
#define simon32_exact_cube_output_histogram beanie_integral_cube_output_histogram
#define simon32_exact_gpu_cube_divisibility beanie_integral_gpu_cube_divisibility
#define simon32_exact_gpu_cube_output_xor beanie_integral_gpu_cube_output_xor
#define main beanie_integral_engine_main
#include "simon32_integral.c"
#undef main

static int beanie_integral_parse_rounds(const char* text, unsigned int* out_rounds) {
    char* end = NULL;
    unsigned long value;

    errno = 0;
    value = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value > UINT_MAX) {
        return 0;
    }
    *out_rounds = (unsigned int)value;
    return beanie_exact_rounds_supported(*out_rounds);
}

static void beanie_integral_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds-r1 <n> --rounds-r2 <n> --num-keys <n> --seed <u64> \\\n"
            "            --cube-mask <hex32> [options]\n"
            "\n"
            "Evaluates U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)) over one cube per sampled\n"
            "key tuple. Constant output-XOR parity, zero component counts, and finite\n"
            "component-count v2 candidates are derived from the same cube traversal.\n"
            "\n"
            "Options:\n"
            "  --rounds-r1 <n>       U-shape forward rounds R1 (2-9).\n"
            "  --rounds-r2 <n>       U-shape backward rounds R2 (2-9).\n"
            "  --num-keys <n>        Deterministic sampled (K,T1,T2) tuples.\n"
            "  --seed <u64>          Required seed for sampled tuples.\n"
            "  --cube-mask <hex32>   Free input coordinates of the cube.\n"
            "  --cube-base <hex32>   Fixed input coordinates (default: 0).\n"
            "  --v2-csv-output <p>   Finite component-count divisibility CSV.\n"
            "  --v2-top <n>          Candidates in the divisibility CSV (default: 256).\n"
            "  --zero-csv-output <p> All-key zero-component CSV.\n"
            "  --report-output <p>   Constant-parity kernel-basis report.\n"
            "  --backend <name>      cpu or openmp (default: openmp).\n"
            "  --threads <n>         OpenMP thread count.\n"
            "  --dry-run             Print the cube plan without evaluating it.\n"
            "  --force               Required for all-output count analysis.\n",
            program);
}

int main(int argc, char** argv) {
    char** engine_argv;
    int engine_argc = 1;
    int index;
    int has_r1 = 0;
    int has_r2 = 0;
    int has_backend = 0;
    int exit_code;

    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        beanie_integral_print_usage(argv[0]);
        return 0;
    }

    engine_argv = (char**)calloc((size_t)argc + 1u, sizeof(*engine_argv));
    if (engine_argv == NULL) {
        fputs("Error: unable to allocate command arguments.\n", stderr);
        return 1;
    }
    engine_argv[0] = argv[0];
    for (index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--rounds-r1") == 0 || strcmp(argv[index], "--rounds-r2") == 0) {
            unsigned int* rounds = strcmp(argv[index], "--rounds-r1") == 0
                ? &beanie_integral_rounds_r1
                : &beanie_integral_rounds_r2;

            if (++index >= argc || !beanie_integral_parse_rounds(argv[index], rounds)) {
                fputs("Error: --rounds-r1 and --rounds-r2 expect an integer in [2, 9].\n", stderr);
                free(engine_argv);
                return 1;
            }
            if (rounds == &beanie_integral_rounds_r1) {
                has_r1 = 1;
            } else {
                has_r2 = 1;
            }
            continue;
        }
        if (strcmp(argv[index], "--rounds") == 0 || strcmp(argv[index], "--key") == 0) {
            fputs("Error: BEANIE U-shape integral analysis requires --rounds-r1/--rounds-r2 and random key samples.\n", stderr);
            free(engine_argv);
            return 1;
        }
        if (strcmp(argv[index], "--backend") == 0) {
            if (++index >= argc ||
                (strcmp(argv[index], "cpu") != 0 && strcmp(argv[index], "openmp") != 0)) {
                fputs("Error: BEANIE U-shape integral analysis supports only --backend cpu or openmp.\n", stderr);
                free(engine_argv);
                return 1;
            }
            engine_argv[engine_argc++] = "--backend";
            engine_argv[engine_argc++] = argv[index];
            has_backend = 1;
            continue;
        }
        if (strcmp(argv[index], "--gpu-device") == 0) {
            fputs("Error: BEANIE U-shape integral analysis does not support GPU cube evaluation.\n", stderr);
            free(engine_argv);
            return 1;
        }
        engine_argv[engine_argc++] = argv[index];
    }
    if (!has_r1 || !has_r2) {
        fputs("Error: BEANIE U-shape integral analysis requires both --rounds-r1 and --rounds-r2.\n", stderr);
        free(engine_argv);
        return 1;
    }
    if (!has_backend) {
        engine_argv[engine_argc++] = "--backend";
        engine_argv[engine_argc++] = "openmp";
    }
    engine_argv[engine_argc++] = "--rounds";
    engine_argv[engine_argc++] = argv[0];
    engine_argv[engine_argc - 1] = (char*)malloc(12u);
    if (engine_argv[engine_argc - 1] == NULL) {
        fputs("Error: unable to allocate round argument.\n", stderr);
        free(engine_argv);
        return 1;
    }
    snprintf(engine_argv[engine_argc - 1], 12u, "%u", beanie_integral_rounds_r1);
    printf("BEANIE U-shape integral configuration: R1=%u, R2=%u\n",
           beanie_integral_rounds_r1,
           beanie_integral_rounds_r2);
    exit_code = beanie_integral_engine_main(engine_argc, engine_argv);
    free(engine_argv[engine_argc - 1]);
    free(engine_argv);
    return exit_code;
}