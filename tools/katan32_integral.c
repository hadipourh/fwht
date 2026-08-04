#include "../ciphers/katan/katan32_exact.h"

#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int katan32_integral_start_round;

static uint64_t simon32_integral_splitmix64_next(uint64_t* state);

static int katan32_integral_hex_digit(char value) {
    if (value >= '0' && value <= '9') {
        return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
        return value - 'a' + 10;
    }
    if (value >= 'A' && value <= 'F') {
        return value - 'A' + 10;
    }
    return -1;
}

static int katan32_integral_parse_key(const char* text,
                                      uint8_t out_key[KATAN32_EXACT_KEY_BYTES]) {
    const char* digits = text;
    size_t length;
    size_t byte_index = 0u;
    unsigned int shift = 0u;

    if (text == NULL || out_key == NULL) {
        return 0;
    }
    if (digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X')) {
        digits += 2;
    }
    length = strlen(digits);
    if (length == 0u || length > 2u * KATAN32_EXACT_KEY_BYTES) {
        return 0;
    }

    memset(out_key, 0, KATAN32_EXACT_KEY_BYTES);
    while (length > 0u) {
        const int nibble = katan32_integral_hex_digit(digits[--length]);

        if (nibble < 0 || byte_index >= KATAN32_EXACT_KEY_BYTES) {
            return 0;
        }
        out_key[byte_index] |= (uint8_t)((unsigned int)nibble << shift);
        shift += 4u;
        if (shift == 8u) {
            shift = 0u;
            ++byte_index;
        }
    }
    return 1;
}

static void katan32_integral_write_key(FILE* output,
                                       const uint8_t key[KATAN32_EXACT_KEY_BYTES]) {
    size_t index;

    fputs("0x", output);
    for (index = 0u; index < KATAN32_EXACT_KEY_BYTES; ++index) {
        fprintf(output, "%02x", key[KATAN32_EXACT_KEY_BYTES - 1u - index]);
    }
}

static void katan32_integral_random_key(uint64_t* state,
                                        uint8_t out_key[KATAN32_EXACT_KEY_BYTES]) {
    uint64_t low = simon32_integral_splitmix64_next(state);
    const uint64_t high = simon32_integral_splitmix64_next(state);
    unsigned int index;

    for (index = 0u; index < 8u; ++index) {
        out_key[index] = (uint8_t)low;
        low >>= 8u;
    }
    out_key[8] = (uint8_t)high;
    out_key[9] = (uint8_t)(high >> 8u);
}

static int katan32_integral_rounds_supported(unsigned int rounds) {
    return katan32_exact_round_window_supported(katan32_integral_start_round, rounds);
}

static int katan32_integral_init_schedule(katan32_exact_key_t* schedule,
                                          bool key_is_set,
                                          const uint8_t key[KATAN32_EXACT_KEY_BYTES],
                                          uint64_t* random_state,
                                          unsigned int rounds) {
    uint8_t sampled_key[KATAN32_EXACT_KEY_BYTES];

    if (key_is_set) {
        memcpy(sampled_key, key, sizeof(sampled_key));
    } else {
        katan32_integral_random_key(random_state, sampled_key);
    }
    return katan32_exact_init_key(schedule,
                                  sampled_key,
                                  katan32_integral_start_round,
                                  rounds);
}

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/katan/katan32_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "KATAN32"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 254 - start-round]"
#define SIMON32_INTEGRAL_OPTIONS_EXTRA_FIELDS \
    uint8_t key_bytes[KATAN32_EXACT_KEY_BYTES];
#define SIMON32_INTEGRAL_PARSE_KEY(text, options) \
    katan32_integral_parse_key((text), (options)->key_bytes)
#define SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options) \
    katan32_integral_write_key((output), (options)->key_bytes)
#define SIMON32_INTEGRAL_INIT_SCHEDULE(schedule, options, random_state) \
    katan32_integral_init_schedule((schedule), \
                                   (options)->key_is_set, \
                                   (options)->key_bytes, \
                                   (random_state), \
                                   (options)->rounds)
#define SIMON32_INTEGRAL_CSV_EXTRA_HEADER "start_round,"
#define SIMON32_INTEGRAL_CSV_EXTRA_FIELDS(output, options) \
    fprintf((output), "%u,", katan32_integral_start_round)
#define SIMON32_INTEGRAL_REPORT_EXTRA(output) \
    fprintf((output), "start-round: %u\n", katan32_integral_start_round)
#define SIMON32_EXACT_BLOCK_BITS KATAN32_EXACT_BLOCK_BITS
#define simon32_exact_key_t katan32_exact_key_t
#define simon32_exact_rounds_supported katan32_integral_rounds_supported
#define simon32_exact_hamming_weight katan32_exact_hamming_weight
#define simon32_exact_domain_size katan32_exact_domain_size
#define simon32_exact_required_spectrum_bytes katan32_exact_required_spectrum_bytes
#define simon32_exact_cube_output_xor katan32_exact_cube_output_xor
#define simon32_exact_cube_output_histogram katan32_exact_cube_output_histogram
#define simon32_exact_gpu_cube_divisibility katan32_exact_gpu_cube_divisibility
#define simon32_exact_gpu_cube_output_xor katan32_exact_gpu_cube_output_xor
#define main katan32_integral_engine_main
#include "simon32_integral.c"
#undef main

static int katan32_integral_parse_start_round(const char* text, unsigned int* out_start_round) {
    char* end = NULL;
    unsigned long value;

    errno = 0;
    value = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value >= KATAN32_EXACT_MAX_ROUNDS) {
        return 0;
    }
    *out_start_round = (unsigned int)value;
    return 1;
}

static void katan32_integral_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --start-round <n> --rounds <n> \\\n"
            "            (--key <hex80> | --num-keys <n> --seed <u64>) \\\n"
            "            (--cube-mask <hex32> | --cube-mask-sweep) [options]\n"
            "\n"
            "Evaluates a KATAN32 round window [start-round, start-round + rounds) over\n"
            "one cube per key. Component parity, zero counts, and finite v2 candidates\n"
            "are derived from the same cube traversal.\n"
            "\n"
            "Options:\n"
            "  --start-round <n>    First absolute KATAN round (0-253).\n"
            "  --rounds <n>         Window length; start-round + rounds must not exceed 254.\n"
            "  --key <hex80>        One 80-bit KATAN master key in hexadecimal.\n"
            "  --num-keys <n>       Deterministic sampled 80-bit master keys.\n"
            "  --seed <u64>         Required seed for sampled keys.\n"
            "  --cube-mask <hex32>  Free input coordinates of the cube.\n"
            "  --cube-mask-sweep    Evaluate 32 cubes with exactly one inactive input bit.\n"
            "  --cube-base <hex32>  Fixed input coordinates (default: 0).\n"
            "  --v2-csv-output <p>  Finite component-count divisibility CSV.\n"
            "  --v2-top <n>         Candidates in the divisibility CSV (default: 256).\n"
            "  --zero-csv-output <p> All-key zero-component CSV.\n"
            "  --report-output <p>  Constant-parity kernel-basis report.\n"
            "  --backend <name>     auto, cpu, openmp, or gpu (default: auto).\n"
            "  --gpu-device <n>     CUDA device for --backend gpu (default: 0).\n"
            "  --threads <n>        OpenMP thread count.\n"
            "  --dry-run            Print the cube plan without evaluating it.\n"
            "  --force              Required for all-output count analysis and the 2^31-point sweep cubes.\n"
            "\n"
            "The sweep fixes cube_base to zero and adds .inactive-bit-00 through\n"
            ".inactive-bit-31 to optional output paths.\n",
            program);
}

#ifndef KATAN32_INTEGRAL_NO_ENTRYPOINT
int main(int argc, char** argv) {
    char** engine_argv;
    int engine_argc = 1;
    int index;
    int has_start_round = 0;
    int exit_code;

    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        katan32_integral_print_usage(argv[0]);
        return 0;
    }

    engine_argv = (char**)calloc((size_t)argc + 1u, sizeof(*engine_argv));
    if (engine_argv == NULL) {
        fputs("Error: unable to allocate command arguments.\n", stderr);
        return 1;
    }
    engine_argv[0] = argv[0];
    for (index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--start-round") == 0) {
            if (++index >= argc || !katan32_integral_parse_start_round(
                                    argv[index], &katan32_integral_start_round)) {
                fputs("Error: --start-round expects an integer in [0, 253].\n", stderr);
                free(engine_argv);
                return 1;
            }
            has_start_round = 1;
            continue;
        }
        engine_argv[engine_argc++] = argv[index];
    }
    if (!has_start_round) {
        fputs("Error: KATAN32 integral analysis requires --start-round.\n", stderr);
        free(engine_argv);
        return 1;
    }
    printf("KATAN32 integral configuration: start-round=%u\n", katan32_integral_start_round);
    exit_code = katan32_integral_engine_main(engine_argc, engine_argv);
    free(engine_argv);
    return exit_code;
}
#endif