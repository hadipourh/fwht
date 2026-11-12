#include "fwht.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

typedef struct { size_t threshold; int failed; } worker_t;

static void* worker(void* opaque) {
    worker_t* state = (worker_t*)opaque;
    fwht_config_t cfg = fwht_default_config();
    cfg.backend = FWHT_BACKEND_CPU;
    cfg.normalize = true;
    fwht_context_t* ctx = fwht_create_context(&cfg);
    if (!ctx) { state->failed = 1; return NULL; }
    for (int iteration = 0; iteration < 1000; ++iteration) {
        size_t omp_threshold, gpu_threshold;
        if (fwht_set_backend_thresholds(state->threshold, state->threshold * 64) != FWHT_SUCCESS)
            state->failed = 1;
        fwht_get_backend_thresholds(&omp_threshold, &gpu_threshold);
        if (gpu_threshold != omp_threshold * 64) state->failed = 1;
        double values[16];
        for (int i = 0; i < 16; ++i) values[i] = 1.0;
        if (fwht_transform_f64(ctx, values, 16) != FWHT_SUCCESS || values[0] != 4.0)
            state->failed = 1;
        for (int i = 1; i < 16; ++i) if (values[i] != 0.0) state->failed = 1;
    }
    fwht_destroy_context(ctx);
    return NULL;
}

int main(void) {
    size_t old_omp, old_gpu;
    fwht_get_backend_thresholds(&old_omp, &old_gpu);
    if (fwht_set_backend_thresholds(64, 4096) != FWHT_SUCCESS) return 1;
    pthread_t threads[4];
    worker_t states[4] = {{64, 0}, {128, 0}, {256, 0}, {512, 0}};
    for (int i = 0; i < 4; ++i) if (pthread_create(&threads[i], NULL, worker, &states[i])) return 1;
    for (int i = 0; i < 4; ++i) {
        if (pthread_join(threads[i], NULL) || states[i].failed) return 1;
    }
    if (fwht_set_backend_thresholds(old_omp, old_gpu) != FWHT_SUCCESS) return 1;
    puts("Concurrent contexts and threshold snapshots passed");
    return 0;
}
