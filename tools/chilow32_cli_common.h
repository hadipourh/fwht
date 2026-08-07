#ifndef LIBFWHT_TOOLS_CHILOW32_CLI_COMMON_H
#define LIBFWHT_TOOLS_CHILOW32_CLI_COMMON_H

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint64_t key_high;
    uint64_t key_low;
    uint64_t tweak;
} chilow32_cli_parameters_t;

static int chilow32_cli_parse_u64(const char* text, uint64_t* value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || value == NULL) {
        return 0;
    }
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    *value = (uint64_t)parsed;
    return 1;
}

static int chilow32_cli_parse_size(const char* text, size_t* value) {
    uint64_t parsed;

    if (!chilow32_cli_parse_u64(text, &parsed) || parsed > SIZE_MAX) {
        return 0;
    }
    *value = (size_t)parsed;
    return 1;
}

static uint64_t chilow32_cli_splitmix64_next(uint64_t* state) {
    uint64_t value;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    value = *state;
    value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31u);
}

static int chilow32_cli_random_u64(uint64_t* value) {
    FILE* random_source;
    size_t count;

    if (value == NULL) {
        return 0;
    }
    random_source = fopen("/dev/urandom", "rb");
    if (random_source == NULL) {
        return 0;
    }
    count = fread(value, 1u, sizeof(*value), random_source);
    fclose(random_source);
    return count == sizeof(*value);
}

static void chilow32_cli_derive_parameters(uint64_t seed,
                                            size_t index,
                                            chilow32_cli_parameters_t* parameters) {
    uint64_t state = seed ^ (UINT64_C(0xd1b54a32d192ed03) * (uint64_t)(index + 1u));

    parameters->key_high = chilow32_cli_splitmix64_next(&state);
    parameters->key_low = chilow32_cli_splitmix64_next(&state);
    parameters->tweak = chilow32_cli_splitmix64_next(&state);
}

static void chilow32_cli_print_parameters(const chilow32_cli_parameters_t* parameters) {
    printf("key_high=0x%016" PRIx64 " key_low=0x%016" PRIx64 " tweak=0x%016" PRIx64,
           parameters->key_high,
           parameters->key_low,
           parameters->tweak);
}

#endif