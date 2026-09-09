#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define BEANIE_INTEGRAL_NO_ENTRYPOINT
#include "../tools/beanie_integral.c"

static int check_true(const char* label, int condition) {
    if (!condition) {
        fprintf(stderr, "%s failed\n", label);
        return 0;
    }
    return 1;
}

int main(void) {
    static const char kReportPath[] = "build/test_beanie_integral_report.txt";
    char* valid_argv[] = {
        "beanie_integral",
        "--rounds-r1", "2",
        "--rounds-r2", "3",
        "--num-keys", "2",
        "--seed", "0x1234",
        "--cube-mask", "0x0000000f",
        "--backend", "cpu",
        "--report-output", (char*)kReportPath
    };
    uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    beanie_exact_ushape_key_t expected_schedule;
    beanie_exact_ushape_key_t sampled_schedule;
    uint64_t tuple_state = UINT64_C(0x1234);
    FILE* report;
    char line[256];
    bool saw_r1 = false;
    bool saw_r2 = false;
    bool saw_configurations = false;
    bool saw_seed = false;
    bool saw_total = false;
    bool saw_window = false;

    if (beanie_integral_program_main((int)(sizeof(valid_argv) / sizeof(valid_argv[0])),
                                     valid_argv) != 0) {
        fputs("BEANIE U-shape integral command was rejected\n", stderr);
        return 1;
    }
    if (!check_true("recorded R1", beanie_integral_rounds_r1 == 2u) ||
        !check_true("recorded R2", beanie_integral_rounds_r2 == 3u) ||
        !check_true("default parent rounds", beanie_integral_total_rounds == 5u)) {
        remove(kReportPath);
        return 1;
    }

    beanie_integral_random_u128(&tuple_state, key_K);
    beanie_integral_random_u128(&tuple_state, tweak_T1);
    beanie_integral_random_u128(&tuple_state, tweak_T2);
    if (!check_true("initialize expected U-shape tuple",
                    beanie_exact_ushape_init_key(&expected_schedule,
                                                 key_K,
                                                 tweak_T1,
                                                 tweak_T2,
                                                 2u,
                                                 3u)) ||
        !check_true("initialize sampled U-shape tuple",
                    beanie_integral_init_key_le64(&sampled_schedule, UINT64_C(0x1234), 2u)) ||
        !check_true("deterministic K/T1/T2 tuple sampling",
                    memcmp(&expected_schedule, &sampled_schedule, sizeof(expected_schedule)) == 0)) {
        remove(kReportPath);
        return 1;
    }

    report = fopen(kReportPath, "r");
    if (!check_true("open integral report", report != NULL)) {
        return 1;
    }
    while (fgets(line, sizeof(line), report) != NULL) {
        saw_r1 |= strstr(line, "rounds-r1: 2") != NULL;
        saw_r2 |= strstr(line, "rounds-r2: 3") != NULL;
        saw_total |= strstr(line, "total-rounds: 5") != NULL;
        saw_window |= strstr(line, "round-window: bottom_suffix_v1") != NULL;
        saw_configurations |= strstr(line, "tested configurations: 2") != NULL;
        saw_seed |= strstr(line, "seed: 0x0000000000001234") != NULL;
    }
    fclose(report);
    remove(kReportPath);

    if (!check_true("report R1 metadata", saw_r1) ||
        !check_true("report R2 metadata", saw_r2) ||
        !check_true("report parent metadata", saw_total) ||
        !check_true("report window metadata", saw_window) ||
        !check_true("report configuration label", saw_configurations) ||
        !check_true("report seed", saw_seed)) {
        return 1;
    }

    beanie_integral_total_rounds = 7u;
    if (!check_true("initialize extended U-shape tuple",
                    beanie_exact_ushape_init_key_window(&expected_schedule, key_K, tweak_T1, tweak_T2,
                                                         7u, 2u, 3u)) ||
        !check_true("sample extended parent schedule",
                    beanie_integral_init_key_le64(&sampled_schedule, UINT64_C(0x1234), 2u)) ||
        !check_true("extended parent reaches schedule initializer",
                    memcmp(&expected_schedule, &sampled_schedule, sizeof(expected_schedule)) == 0)) return 1;

    puts("BEANIE U-shape integral self-test passed");
    return 0;
}
