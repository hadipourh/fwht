#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define KATAN32_INTEGRAL_NO_ENTRYPOINT
#include "../tools/katan32_integral.c"

static int check_true(const char* label, int condition) {
    if (!condition) {
        fprintf(stderr, "%s failed\n", label);
        return 0;
    }
    return 1;
}

int main(void) {
    const char* key_text = "0x0f1e2d3c4b5a69782468";
    uint8_t parsed_key[KATAN32_EXACT_KEY_BYTES];
    katan32_exact_key_t first_schedule;
    katan32_exact_key_t second_schedule;
    uint64_t first_state = UINT64_C(0x1234);
    uint64_t second_state = UINT64_C(0x1234);
    unsigned int start_round;

    if (!check_true("parse start round", katan32_integral_parse_start_round("17", &start_round)) ||
        !check_true("reject invalid start round", !katan32_integral_parse_start_round("254", &start_round)) ||
        !check_true("parse 80-bit key", katan32_integral_parse_key(key_text, parsed_key)) ||
        !check_true("key least-significant byte", parsed_key[0] == UINT8_C(0x68)) ||
        !check_true("key most-significant byte", parsed_key[9] == UINT8_C(0x0f))) {
        return 1;
    }

    katan32_integral_start_round = 17u;
    if (!check_true("initialize first sampled schedule",
                    katan32_integral_init_schedule(&first_schedule,
                                                   false,
                                                   parsed_key,
                                                   &first_state,
                                                   29u)) ||
        !check_true("initialize second sampled schedule",
                    katan32_integral_init_schedule(&second_schedule,
                                                   false,
                                                   parsed_key,
                                                   &second_state,
                                                   29u)) ||
        !check_true("deterministic sampled key schedule",
                    memcmp(&first_schedule, &second_schedule, sizeof(first_schedule)) == 0) ||
        !check_true("start round reaches schedule", first_schedule.start_round == 17u) ||
        !check_true("round count reaches schedule", first_schedule.rounds == 29u) ||
        !check_true("window validation uses start round", !katan32_integral_rounds_supported(238u))) {
        return 1;
    }

    puts("katan32 integral adapter self-test passed");
    return 0;
}