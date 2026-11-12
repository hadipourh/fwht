#include "fwht.h"
#include "fwht_analysis.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; } } while (0)

static int check_context(fwht_backend_t backend) {
    fwht_config_t cfg = fwht_default_config();
    cfg.backend = backend;
    cfg.normalize = true;
    cfg.num_threads = 2;
    fwht_context_t* ctx = fwht_create_context(&cfg);
    CHECK(ctx != NULL);
    double data[8] = {1,1,1,1,1,1,1,1};
    CHECK(fwht_batch_f64_contiguous(ctx, data, 4, 2) == FWHT_SUCCESS);
    CHECK(data[0] == 2.0 && data[4] == 2.0 && data[1] == 0.0);
    CHECK(fwht_context_batch_f64_contiguous(ctx, data, 4, 2) == FWHT_SUCCESS);
    for (int i = 0; i < 8; ++i) CHECK(data[i] == 1.0);
    double left[4] = {1,1,1,1}, right[4] = {1,1,1,1};
    double* pointers[2] = {left, right};
    CHECK(fwht_batch_f64(ctx, pointers, 4, 2) == FWHT_SUCCESS);
    CHECK(left[0] == 2.0 && right[0] == 2.0);
    CHECK(fwht_context_batch_f64(ctx, pointers, 4, 2) == FWHT_SUCCESS);
    for (int i = 0; i < 4; ++i) CHECK(left[i] == 1.0 && right[i] == 1.0);
    int32_t ints[4] = {1,1,1,1};
    CHECK(fwht_transform_i32(ctx, ints, 4) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(ints[0] == 1);
    fwht_destroy_context(ctx);
    return 0;
}

static int check_sbox_width(void) {
    uint32_t constant[4] = {0,0,0,0};
    int32_t spectra[12], lat[32];
    fwht_sbox_component_request_t cr = {FWHT_BACKEND_CPU, false, spectra};
    fwht_sbox_lat_request_t lr = {FWHT_BACKEND_CPU, false, lat};
    fwht_sbox_component_metrics_t cm;
    fwht_sbox_lat_metrics_t lm;
    CHECK(fwht_sbox_analyze_components_with_output_bits(constant, 4, 3, &cr, &cm) == FWHT_SUCCESS);
    CHECK(cm.n == 3);
    for (size_t i = 0; i < 12; ++i) CHECK(spectra[i] == (i % 4 == 0 ? 4 : 0));
    CHECK(fwht_sbox_analyze_lat_with_output_bits(constant, 4, 3, &lr, &lm) == FWHT_SUCCESS);
    CHECK(lm.n == 3);
    for (size_t i = 0; i < 32; ++i) CHECK(lat[i] == (i < 8 ? 4 : 0));
    CHECK(fwht_sbox_analyze_components(constant, 4, &cr, &cm) == FWHT_SUCCESS && cm.n == 1);
    constant[0] = 8;
    spectra[0] = 123;
    CHECK(fwht_sbox_analyze_components_with_output_bits(constant, 4, 3, &cr, &cm) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(spectra[0] == 123);
    CHECK(fwht_sbox_analyze_lat_with_output_bits(constant, 4, 33, &lr, &lm) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(fwht_sbox_analyze_components_with_output_bits(constant, 4, 4, NULL, &cm) == FWHT_SUCCESS && cm.n == 4);
    return 0;
}

static int check_openmp_paths(void) {
    if (!fwht_has_openmp()) return 0;
    const size_t sizes[] = {512, 16384, 1048576};
    fwht_config_t config = fwht_default_config();
    config.backend = FWHT_BACKEND_OPENMP;
    config.num_threads = 2;
    fwht_context_t* ctx = fwht_create_context(&config);
    CHECK(ctx);
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); ++t) {
        size_t n = sizes[t];
        int32_t* integers = (int32_t*)malloc(n * sizeof(*integers));
        double* doubles = (double*)malloc(n * sizeof(*doubles));
        double* reference = (double*)malloc(n * sizeof(*reference));
        CHECK(integers && doubles && reference);
        for (size_t i = 0; i < n; ++i) reference[i] = doubles[i] = integers[i] = (int)(i % 17) - 8;
        CHECK(fwht_f64_backend(reference, n, FWHT_BACKEND_CPU) == FWHT_SUCCESS);
        CHECK(fwht_transform_i32(ctx, integers, n) == FWHT_SUCCESS);
        CHECK(fwht_transform_f64(ctx, doubles, n) == FWHT_SUCCESS);
        for (size_t i = 0; i < n; ++i) CHECK(integers[i] == reference[i] && doubles[i] == reference[i]);
        free(integers); free(doubles); free(reference);
    }
    fwht_destroy_context(ctx);
    return 0;
}

int main(void) {
    CHECK(check_openmp_paths() == 0);
    CHECK(check_sbox_width() == 0);
    CHECK(check_context(FWHT_BACKEND_CPU) == 0);
    if (fwht_has_openmp()) CHECK(check_context(FWHT_BACKEND_OPENMP) == 0);
    if (fwht_has_gpu()) CHECK(check_context(FWHT_BACKEND_GPU) == 0);
    int32_t input[4] = {1,1,1,1};
    int32_t* pointers[2] = {input, NULL};
    CHECK(fwht_i32(input, (SIZE_MAX >> 1) + 1) == FWHT_ERROR_INVALID_SIZE);
    CHECK(input[0] == 1);
    CHECK(fwht_batch_i32(NULL, pointers, 4, -1) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(fwht_i32_batch(pointers, 4, SIZE_MAX) == FWHT_ERROR_INVALID_SIZE);
    CHECK(fwht_batch_i32(NULL, pointers, 4, 2) == FWHT_ERROR_NULL_POINTER);
    CHECK(fwht_i32_batch(pointers, 4, 2) == FWHT_ERROR_NULL_POINTER);
    CHECK(input[0] == 1);
    CHECK(fwht_context_batch_i32_contiguous(NULL, input, 4, SIZE_MAX) == FWHT_ERROR_INVALID_SIZE);
    CHECK(fwht_context_batch_i32(NULL, pointers, 4, 0) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(input[0] == 1);
    CHECK(fwht_batch_i32_contiguous(NULL, input, (SIZE_MAX >> 1) + 1, 2) == FWHT_ERROR_INVALID_SIZE);
    CHECK(fwht_compute_i32_backend(input, 4, (fwht_backend_t)999) == NULL);
    if (!fwht_has_gpu()) CHECK(fwht_compute_i32_backend(input, 4, FWHT_BACKEND_GPU) == NULL);
    int32_t large[2] = {INT32_MAX, 1};
    CHECK(fwht_compute_i32_backend(large, 2, FWHT_BACKEND_CPU_SAFE) == NULL);
    CHECK(large[0] == INT32_MAX);
    int32_t* output = fwht_compute_i32_backend(input, 4, FWHT_BACKEND_CPU);
    CHECK(output && output[0] == 4);
    fwht_free(output);
    fwht_free(NULL);
    uint64_t packed = 0;
    int32_t spectrum[4] = {9,9,9,9};
    CHECK(fwht_boolean_packed_backend(&packed, spectrum, 4, (fwht_backend_t)999) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(spectrum[0] == 9);
    if (!fwht_has_openmp()) {
        CHECK(fwht_boolean_packed_backend(&packed, spectrum, 4, FWHT_BACKEND_OPENMP) == FWHT_ERROR_BACKEND_UNAVAILABLE);
        CHECK(spectrum[0] == 9);
    }
    CHECK(fwht_boolean_packed_backend(&packed, spectrum, 4, FWHT_BACKEND_CPU) == FWHT_SUCCESS);
    CHECK(spectrum[0] == 4 && spectrum[1] == 0);

    size_t old_omp, old_gpu, omp_value, gpu_value;
    fwht_get_backend_thresholds(&old_omp, &old_gpu);
    CHECK(fwht_set_backend_thresholds(64, 4096) == FWHT_SUCCESS);
    fwht_get_backend_thresholds(&omp_value, &gpu_value);
    CHECK(omp_value == 64 && gpu_value == 4096);
    CHECK(fwht_set_backend_thresholds(0, 4096) == FWHT_ERROR_INVALID_ARGUMENT);
    CHECK(fwht_set_backend_thresholds(old_omp, old_gpu) == FWHT_SUCCESS);

#ifdef _OPENMP
    fwht_config_t cfg = fwht_default_config();
    cfg.backend = FWHT_BACKEND_OPENMP;
    cfg.num_threads = 2;
    fwht_context_t* ctx = fwht_create_context(&cfg);
    CHECK(ctx);
    int levels = omp_get_max_active_levels();
    int threads = omp_get_max_threads();
    int dynamic = omp_get_dynamic();
    omp_set_max_active_levels(0);
    double rows[8] = {1,1,1,1,1,1,1,1};
    CHECK(fwht_batch_f64_contiguous(ctx, rows, 4, 2) == FWHT_SUCCESS);
    CHECK(omp_get_max_active_levels() == 0);
    CHECK(omp_get_max_threads() == threads && omp_get_dynamic() == dynamic);
    omp_set_max_active_levels(levels);
    fwht_destroy_context(ctx);
#endif
    puts("API contract tests passed");
    return 0;
}
