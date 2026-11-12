/* Shared preflight for GPU tests. Once accepted, execution errors are failures. */
#ifndef FWHT_GPU_TEST_AVAILABILITY_H
#define FWHT_GPU_TEST_AVAILABILITY_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fwht_test_gpu_available(void) {
    int available;
#if defined(USE_CUDA) || defined(__CUDACC__)
    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess && error != cudaErrorNoDevice &&
        error != cudaErrorInsufficientDriver) {
        fprintf(stderr, "CUDA device query failed: %s\n", cudaGetErrorString(error));
        return -1;
    }
    available = error == cudaSuccess && count > 0;
#else
    available = fwht_has_gpu();
#endif
    const char* required = getenv("FWHT_TEST_REQUIRE_GPU");
    if (!available && required && strcmp(required, "1") == 0) {
        fprintf(stderr, "GPU tests require a usable CUDA device; none is available.\n");
        return -1;
    }
    return available;
}
#endif
