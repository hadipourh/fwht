#include "fwht.h"
#include <errno.h>
#include <stddef.h>
#include <stdio.h>

static int attempts;
/* Only the separately compiled batch object redirects its allocator here. */
int fwht_test_fail_posix_memalign(void** ptr, size_t alignment, size_t bytes) {
    (void)ptr; (void)alignment; (void)bytes;
    ++attempts;
    return ENOMEM;
}

int main(void) {
    int32_t integers[8][8];
    double doubles[8][8];
    int32_t* pi[8]; double* pd[8];
    for (int i = 0; i < 8; ++i) {
        pi[i] = integers[i]; pd[i] = doubles[i];
        for (int j = 0; j < 8; ++j) { integers[i][j] = 1; doubles[i][j] = 1; }
    }
    fwht_status_t si = fwht_i32_batch(pi, 8, 8);
    fwht_status_t sd = fwht_f64_batch(pd, 8, 8);
    if (attempts == 0) {
        puts("SIMD allocation test skipped: no inter-transform SIMD on this build");
        return 0;
    }
    if (si != FWHT_ERROR_OUT_OF_MEMORY || sd != FWHT_ERROR_OUT_OF_MEMORY ||
        integers[0][0] != 1 || doubles[0][0] != 1.0) {
        fprintf(stderr, "Allocation failure contract violated: %d, %d\n", si, sd);
        return 1;
    }
    puts("SIMD allocation failure tests passed");
    return 0;
}
