/* Runtime regressions for CUDA ownership, callbacks, caches and binary16. */
#include "fwht_cuda.h" /* Deliberately no consumer-side USE_CUDA definition. */
#include "fwht_analysis.h"
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>
#include "gpu_test_availability.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)
#define CHECK_FWHT(call, expected) do { \
    fwht_status_t result_ = (call); \
    if (result_ != (expected)) { \
        std::fprintf(stderr, "%s:%d: %s returned %s (%d), expected %s\n", \
                     __FILE__, __LINE__, #call, fwht_error_string(result_), \
                     static_cast<int>(result_), fwht_error_string(expected)); \
        return 1; \
    } \
} while (0)

__device__ int32_t add_i32(int32_t v, size_t, void* p) { return v + *static_cast<int32_t*>(p); }
__device__ double add_f64(double v, size_t, void* p) { return v + *static_cast<double*>(p); }
__device__ fwht_load_fn_i32 load_i32 = add_i32;
__device__ fwht_load_fn_f64 load_f64 = add_f64;

/* Exercise the shared dispatcher through host, device and persistent APIs. */
static int check_dispatch_paths() {
    const bool old_chunked = fwht_gpu_chunked_enabled();
    const bool old_shuffle = fwht_gpu_multi_shuffle_enabled();
    for (bool chunked : {false, true}) for (bool shuffle : {false, true}) {
        CHECK_FWHT(fwht_gpu_set_chunked(chunked), FWHT_SUCCESS);
        CHECK_FWHT(fwht_gpu_set_multi_shuffle(shuffle), FWHT_SUCCESS);
        for (size_t n : {size_t(1), size_t(16), size_t(64), size_t(512), size_t(1024), size_t(16384)}) {
            const size_t batch = 3, count = n * batch;
            std::vector<int32_t> seed(count);
            std::vector<double> reference(count);
            for (size_t i = 0; i < count; ++i) reference[i] = seed[i] = static_cast<int>(i % 7) - 3;
            for (size_t b = 0; b < batch; ++b)
                CHECK_FWHT(fwht_f64_backend(reference.data() + b * n, n, FWHT_BACKEND_CPU), FWHT_SUCCESS);
            auto integers = seed;
            std::vector<float> singles(seed.begin(), seed.end());
            std::vector<double> doubles(seed.begin(), seed.end());
            CHECK_FWHT(fwht_batch_i32_cuda(integers.data(), n, batch), FWHT_SUCCESS);
            CHECK_FWHT(fwht_batch_f32_cuda(singles.data(), n, batch), FWHT_SUCCESS);
            CHECK_FWHT(fwht_batch_f64_cuda(doubles.data(), n, batch), FWHT_SUCCESS);
            for (size_t i = 0; i < count; ++i)
                CHECK(integers[i] == reference[i] && singles[i] == reference[i] && doubles[i] == reference[i]);

            int32_t* di; float* df; double* dd;
            CHECK(cudaMalloc(&di, count * sizeof(*di)) == cudaSuccess);
            CHECK(cudaMalloc(&df, count * sizeof(*df)) == cudaSuccess);
            CHECK(cudaMalloc(&dd, count * sizeof(*dd)) == cudaSuccess);
            integers = seed; singles.assign(seed.begin(), seed.end()); doubles.assign(seed.begin(), seed.end());
            CHECK(cudaMemcpy(di, integers.data(), count * sizeof(*di), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(df, singles.data(), count * sizeof(*df), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(dd, doubles.data(), count * sizeof(*dd), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK_FWHT(fwht_batch_i32_cuda_device(di, n, batch), FWHT_SUCCESS);
            CHECK_FWHT(fwht_batch_f32_cuda_device(df, n, batch), FWHT_SUCCESS);
            CHECK_FWHT(fwht_batch_f64_cuda_device(dd, n, batch), FWHT_SUCCESS);
            CHECK(cudaMemcpy(integers.data(), di, count * sizeof(*di), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(singles.data(), df, count * sizeof(*df), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(doubles.data(), dd, count * sizeof(*dd), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaFree(di) == cudaSuccess && cudaFree(df) == cudaSuccess && cudaFree(dd) == cudaSuccess);
            for (size_t i = 0; i < count; ++i)
                CHECK(integers[i] == reference[i] && singles[i] == reference[i] && doubles[i] == reference[i]);

            auto ctx = fwht_gpu_context_create(n, batch);
            CHECK(ctx);
            integers = seed; doubles.assign(seed.begin(), seed.end());
            CHECK_FWHT(fwht_gpu_context_compute_i32(ctx, integers.data(), n, batch), FWHT_SUCCESS);
            CHECK_FWHT(fwht_gpu_context_compute_f64(ctx, doubles.data(), n, batch), FWHT_SUCCESS);
            fwht_gpu_context_destroy(ctx);
            for (size_t i = 0; i < count; ++i) CHECK(integers[i] == reference[i] && doubles[i] == reference[i]);
        }
    }
    CHECK_FWHT(fwht_gpu_set_chunked(old_chunked), FWHT_SUCCESS);
    CHECK_FWHT(fwht_gpu_set_multi_shuffle(old_shuffle), FWHT_SUCCESS);
    return 0;
}

int main() {
    CHECK(fwht_has_cuda_support());
    uint16_t untouched = 123;
    CHECK_FWHT(fwht_f16_cuda_device(nullptr, &untouched, 2, 1), FWHT_ERROR_NULL_POINTER);
    CHECK_FWHT(fwht_f16_cuda_device(&untouched, &untouched, 3, 1), FWHT_ERROR_INVALID_SIZE);
    CHECK_FWHT(fwht_f16_cuda_device(&untouched, &untouched, 2, 0), FWHT_ERROR_INVALID_ARGUMENT);
    CHECK_FWHT(fwht_f16_cuda_device(&untouched, &untouched, 2, SIZE_MAX), FWHT_ERROR_INVALID_SIZE);
    CHECK(untouched == 123);
    int available = fwht_test_gpu_available();
    if (available < 0) return 1;
    if (!available) { std::puts("CUDA runtime tests skipped: no device"); return 0; }
    CHECK(check_dispatch_paths() == 0);
    int original, count;
    CHECK(cudaGetDevice(&original) == cudaSuccess);
    CHECK(cudaGetDeviceCount(&count) == cudaSuccess);
    CHECK(fwht_gpu_context_create((SIZE_MAX >> 1) + 1, 2) == nullptr);
    auto ctx = fwht_gpu_context_create(2048, 2);
    CHECK(ctx);
    int32_t* pi; double* pd;
    int32_t ten = 10; double two = 2;
    CHECK(cudaMalloc(&pi, sizeof(ten)) == cudaSuccess);
    CHECK(cudaMalloc(&pd, sizeof(two)) == cudaSuccess);
    CHECK(cudaMemcpy(pi, &ten, sizeof(ten), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(pd, &two, sizeof(two), cudaMemcpyHostToDevice) == cudaSuccess);
    fwht_load_fn_i32 fi; fwht_load_fn_f64 fd;
    CHECK(cudaMemcpyFromSymbol(&fi, load_i32, sizeof(fi)) == cudaSuccess);
    CHECK(cudaMemcpyFromSymbol(&fd, load_f64, sizeof(fd)) == cudaSuccess);
#ifdef FWHT_TEST_CALLBACKS
    const fwht_status_t callback_status = FWHT_SUCCESS;
#else
    // The normal shared library must reject cross-module function pointers
    // before a kernel launch can fault and poison the CUDA context.
    const fwht_status_t callback_status = FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
    CHECK_FWHT(fwht_gpu_context_set_callbacks_i32(ctx, fi, nullptr, pi), callback_status);
    CHECK_FWHT(fwht_gpu_context_set_callbacks_f64(ctx, fd, nullptr, pd), callback_status);
    std::vector<int32_t> integers(2048, 1);
    std::vector<double> doubles(16, 1);
#ifdef FWHT_TEST_CALLBACKS
    CHECK_FWHT(fwht_gpu_context_compute_i32(ctx, integers.data(), 2048, 1), FWHT_ERROR_INVALID_ARGUMENT);
    for (auto v : integers) CHECK(v == 1);
#endif
    CHECK_FWHT(fwht_gpu_context_compute_i32(ctx, integers.data(), 8, 2), FWHT_SUCCESS);
    CHECK_FWHT(fwht_gpu_context_compute_f64(ctx, doubles.data(), 8, 2), FWHT_SUCCESS);
#ifdef FWHT_TEST_CALLBACKS
    CHECK(integers[0] == 88 && integers[8] == 88 && integers[1] == 0);
    CHECK(doubles[0] == 24 && doubles[8] == 24 && doubles[1] == 0);
#else
    CHECK(integers[0] == 8 && integers[8] == 8 && integers[1] == 0);
    CHECK(doubles[0] == 8 && doubles[8] == 8 && doubles[1] == 0);
#endif
    CHECK_FWHT(fwht_gpu_context_set_callbacks_i32(ctx, nullptr, nullptr, nullptr), FWHT_SUCCESS);
    CHECK_FWHT(fwht_gpu_context_set_callbacks_f64(ctx, nullptr, nullptr, nullptr), FWHT_SUCCESS);
    int other = count > 1 ? (original + 1) % count : original;
    CHECK(cudaSetDevice(other) == cudaSuccess);
    integers.assign(2048, 1);
    CHECK_FWHT(fwht_gpu_context_compute_i32(ctx, integers.data(), 2048, 1), FWHT_SUCCESS);
    CHECK(integers[0] == 2048 && integers[1] == 0);
    int selected;
    CHECK(cudaGetDevice(&selected) == cudaSuccess && selected == other);
    fwht_gpu_context_destroy(ctx);
    CHECK(cudaGetDevice(&selected) == cudaSuccess && selected == other);
    CHECK(cudaSetDevice(original) == cudaSuccess);
    CHECK(cudaFree(pi) == cudaSuccess && cudaFree(pd) == cudaSuccess);

    // n=2 forces conversion fallback: smallest half subnormal must survive.
    uint16_t halves[2] = {1, 0}; uint16_t* device_halves;
    CHECK(cudaMalloc(&device_halves, sizeof(halves)) == cudaSuccess);
    CHECK(cudaMemcpy(device_halves, halves, sizeof(halves), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK_FWHT(fwht_f16_cuda_device(device_halves, device_halves, 2, 1), FWHT_SUCCESS);
    CHECK(cudaMemcpy(halves, device_halves, sizeof(halves), cudaMemcpyDeviceToHost) == cudaSuccess);
    if (halves[0] != 1 || halves[1] != 1) {
        std::fprintf(stderr, "FP16 fallback: expected [0x0001, 0x0001], got [0x%04x, 0x%04x]\n",
                     static_cast<unsigned>(halves[0]), static_cast<unsigned>(halves[1]));
        return 1;
    }
    CHECK(cudaFree(device_halves) == cudaSuccess);

    std::atomic<bool> good{true};
    std::vector<std::thread> workers;
    for (int worker = 0; worker < 4; ++worker) workers.emplace_back([&, worker] {
        if (cudaSetDevice(worker % count) != cudaSuccess) { good = false; return; }
        for (int iteration = 0; iteration < 8; ++iteration) {
            uint64_t packed = 0; int32_t spectrum[8];
            if (fwht_boolean_packed_backend(&packed, spectrum, 8, FWHT_BACKEND_GPU) != FWHT_SUCCESS ||
                spectrum[0] != 8 || spectrum[1] != 0) good = false;
            // Reuse one host address while changing its contents.
            uint32_t table[4] = {0, 1, 2, 3}; int32_t lat[16];
            fwht_sbox_lat_request_t req = {}; req.backend = FWHT_BACKEND_GPU; req.lat = lat;
            fwht_sbox_lat_metrics_t metrics;
            if (fwht_sbox_analyze_lat(table, 4, &req, &metrics) != FWHT_SUCCESS || lat[5] != 4) good = false;
            for (auto& value : table) value = 0;
            if (fwht_sbox_analyze_lat(table, 4, &req, &metrics) != FWHT_SUCCESS || lat[0] != 4 || lat[1] != 4 || lat[2] != 0) good = false;
        }
    });
    for (auto& worker : workers) worker.join();
    CHECK(good.load());
    fwht_gpu_release_caches();
    fwht_gpu_release_caches();
    CHECK(cudaSetDevice(original) == cudaSuccess);
#ifdef FWHT_TEST_CALLBACKS
    std::puts("CUDA contract tests passed (callback archive)");
#else
    std::puts("CUDA contract tests passed (shared library)");
#endif
}
