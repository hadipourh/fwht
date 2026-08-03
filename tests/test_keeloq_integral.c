#include <stdio.h>

#define KEELOQ_INTEGRAL_NO_ENTRYPOINT
#include "../tools/keeloq_integral.c"

int main(void) {
    char* valid_argv[] = {
        "keeloq_integral",
        "--rounds", "8",
        "--num-keys", "2",
        "--seed", "0x1234",
        "--cube-mask", "0x0000000f",
        "--backend", "cpu",
        "--dry-run"
    };
    char* invalid_argv[] = {
        "keeloq_integral",
        "--rounds", "8",
        "--key", "0x1234",
        "--num-keys", "2",
        "--seed", "0x1234",
        "--cube-mask", "0x0000000f"
    };

    if (keeloq_integral_main((int)(sizeof(valid_argv) / sizeof(valid_argv[0])), valid_argv) != 0) {
        fputs("KeeLoq integral valid command was rejected\n", stderr);
        return 1;
    }
    if (keeloq_integral_main((int)(sizeof(invalid_argv) / sizeof(invalid_argv[0])),
                             invalid_argv) == 0) {
        fputs("KeeLoq integral accepted conflicting key selection\n", stderr);
        return 1;
    }

    puts("keeloq integral CLI self-test passed");
    return 0;
}