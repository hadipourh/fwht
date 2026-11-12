/* Optional CUDA API. Include explicitly; consumers need not define USE_CUDA. */
#ifndef FWHT_CUDA_H
#define FWHT_CUDA_H
#include "fwht.h"
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <cuda_runtime_api.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FP16 TENSOR CORE IMPLEMENTATION NOTES
 *
 * FP16 Tensor Core kernels use true FP16 (mma.f16.f16.f16.f16) for optimal
 * performance and accuracy with Walsh-Hadamard transforms.
 *
 * For Boolean inputs {-1, +1} every intermediate and final value is an integer
 * of the same parity as n, bounded by n in absolute value. FP16 has an 11-bit
 * significand, so it represents every integer exactly up to 2048 and every even
 * integer up to 4096. Exactness is therefore guaranteed only for n <= 4096.
 *
 * Above that the kernels still agree with the exact result on most inputs,
 * because a random Boolean function has coefficients near sqrt(n), far inside
 * the representable range. They are not guaranteed to: at n=32768 the spacing
 * between representable values reaches 16, so a large coefficient that is not a
 * multiple of 16 is rounded, with no error reported. Do not use this path where
 * an exact spectrum is required; use int32, fp32, or fp64.
 *
 * Supported sizes: 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
 * ============================================================================ */

/*
 * Configure CUDA execution parameters for the calling host thread (optional).
 * Provide a power-of-two block size in [1, 1024] to override auto-tuning.
 * Pass 0 to revert to automatic selection based on the active GPU.
 */
fwht_status_t fwht_gpu_set_block_size(unsigned int block_size);
unsigned int  fwht_gpu_get_block_size(void);

/* Select the CUDA device used by one-shot GPU APIs in the calling thread. */
fwht_status_t fwht_gpu_select_device(int device_id);

/*
 * Profiling configuration and last metrics are local to the calling host thread.
 * Enable to collect host-to-device, kernel, and device-to-host timings.
 */
typedef struct fwht_gpu_metrics {
    double h2d_ms;
    double kernel_ms;
    double d2h_ms;
    size_t n;
    size_t batch_size;
    size_t bytes_transferred;
    int    samples;
    bool   valid;
} fwht_gpu_metrics_t;

fwht_status_t fwht_gpu_set_profiling(bool enable);
bool fwht_gpu_profiling_enabled(void);
fwht_gpu_metrics_t fwht_gpu_get_last_metrics(void);

/*
 * GPU device information queries.
 * These functions auto-initialize device state if needed.
 * Useful for understanding GPU architecture and debugging performance.
 */
unsigned int fwht_gpu_get_smem_banks(void);         /* Returns 16 or 32 */
unsigned int fwht_gpu_get_compute_capability(void);  /* e.g., 75=Turing, 80=Ampere, 89=Ada, 90=Hopper */
const char* fwht_gpu_get_device_name(void);         /* e.g., "NVIDIA A100-SXM4-40GB" */
unsigned int fwht_gpu_get_sm_count(void);           /* Number of streaming multiprocessors */

/* Control small-N multi-element warp-shuffle optimization (32 < N ≤ 512). */
fwht_status_t fwht_gpu_set_multi_shuffle(bool enable);
bool          fwht_gpu_multi_shuffle_enabled(void);

/*
 * Batch processing of multiple WHTs on GPU.
 *
 * Parameters:
 *   data       - Flat array containing batch_size WHTs of size n each
 *   n          - Size of each WHT (must be power of 2)
 *   batch_size - Number of WHTs to process
 *
 * Layout: data[0..n-1] = first WHT, data[n..2n-1] = second WHT, etc.
 */
fwht_status_t fwht_batch_i32_cuda(int32_t* data, size_t n, size_t batch_size);
fwht_status_t fwht_batch_f64_cuda(double* data, size_t n, size_t batch_size);
fwht_status_t fwht_batch_f32_cuda(float* data, size_t n, size_t batch_size);

/* Device-pointer APIs use the caller's current device (no H2D/D2H copies).
 * Async calls only enqueue work: retain buffers until the stream completes.
 * Other APIs below are synchronous unless explicitly named _async. */
fwht_status_t fwht_batch_i32_cuda_device(int32_t* d_data, size_t n, size_t batch_size);
fwht_status_t fwht_batch_f64_cuda_device(double* d_data, size_t n, size_t batch_size);
fwht_status_t fwht_batch_f32_cuda_device(float* d_data, size_t n, size_t batch_size);
fwht_status_t fwht_batch_i32_cuda_device_async(int32_t* d_data,
                                               size_t n,
                                               size_t batch_size,
                                               cudaStream_t stream);
fwht_status_t fwht_batch_f64_cuda_device_async(double* d_data,
                                               size_t n,
                                               size_t batch_size,
                                               cudaStream_t stream);

/*
 * FP16 batch transform on device buffers.
 * Uses the Tensor Core kernel on compute capability 8.0 to 9.x for
 * power-of-two n from 256 to 32768. Other GPUs and sizes fall back to
 * converting to fp32, transforming and converting back.
 * Input/output: fp16 format (uint16_t representation).
 * The preferred API returns FWHT_SUCCESS or a fwht_status_t error.
 */
/* Preferred FP16 API: library status codes and size_t dimensions. Counts that
 * exceed the current kernel limits (UINT_MAX) are rejected before any writes.
 * Input/output contain binary16 values; identical pointers are supported. */
fwht_status_t fwht_f16_cuda_device(const void* d_in, void* d_out,
                                  size_t n, size_t batch_size);

/* Compatibility entry point: 0 success; -1 null pointer; -2 invalid size/count;
 * -3 backend unavailable; -4 allocation or CUDA execution failure. */
int fwht_batch_f16_cuda_device(const void* d_in, void* d_out,
                                unsigned int n, unsigned int batch_size);

/* ============================================================================
 * PERSISTENT GPU CONTEXT API
 *
 * For applications that compute many WHTs repeatedly, creating a persistent
 * context retains typed GPU buffers to reduce repeated allocation overhead.
 * Each context belongs to the device current at creation; compute and destroy
 * temporarily select that device and restore the caller's device. Serialize
 * calls that use the same context, including callback setters and destruction.
 *
 * Usage:
 *   fwht_gpu_context_t* ctx = fwht_gpu_context_create(max_n, max_batch_size);
 *   for (many iterations) {
 *       fwht_gpu_context_compute_i32(ctx, data, n, batch_size);
 *   }
 *   fwht_gpu_context_destroy(ctx);
 * ============================================================================ */

typedef struct fwht_gpu_context fwht_gpu_context_t;
typedef struct fwht_gpu_boolean_context fwht_gpu_boolean_context_t;

/*
 * Create a persistent GPU context with bounded, lazily allocated device memory.
 *
 * Parameters:
 *   max_n          - Maximum transform size (must be power of 2)
 *   max_batch_size - Maximum batch size
 *
 * Returns: Context pointer, or NULL on error
 *
 * Each numeric buffer is allocated on first use and grows to the largest
 * request for that type. max_n and max_batch_size bound accepted requests.
 * Allocation failure is reported by compute; unused types consume no memory.
 */
fwht_gpu_context_t* fwht_gpu_context_create(size_t max_n, size_t max_batch_size);

/*
 * Destroy GPU context and free all allocated resources.
 */
void fwht_gpu_context_destroy(fwht_gpu_context_t* ctx);

/*
 * Compute WHT using persistent context (int32).
 * Must have: n <= ctx->max_n && batch_size <= ctx->max_batch_size
 */
fwht_status_t fwht_gpu_context_compute_i32(fwht_gpu_context_t* ctx,
                                            int32_t* data, size_t n, size_t batch_size);

/*
 * Compute WHT using persistent context (double).
 * Must have: n <= ctx->max_n && batch_size <= ctx->max_batch_size
 */
fwht_status_t fwht_gpu_context_compute_f64(fwht_gpu_context_t* ctx,
                                            double* data, size_t n, size_t batch_size);

/*
 * Host memory utilities for faster transfers.
 * Allocate/free page-locked (pinned) host memory when available.
 * Safe to call even if CUDA isn’t initialized; allocation will fail with
 * FWHT_ERROR_BACKEND_UNAVAILABLE in that case.
 */
fwht_status_t fwht_gpu_host_alloc(void** ptr, size_t bytes);
void          fwht_gpu_host_free(void* ptr);

/* Optional low-level device memory helpers (CUDA only). */
fwht_status_t fwht_gpu_device_alloc(void** d_ptr, size_t bytes);
void          fwht_gpu_device_free(void* d_ptr);
fwht_status_t fwht_gpu_memcpy_h2d(void* d_dst, const void* h_src, size_t bytes);
fwht_status_t fwht_gpu_memcpy_d2h(void* h_dst, const void* d_src, size_t bytes);

/* ============================================================================
 * GPU LOAD/STORE CALLBACKS (Advanced)
 *
 * For advanced users who want to fuse custom preprocessing or postprocessing
 * with the FWHT on the GPU. This eliminates redundant memory transfers and
 * separate kernel launches.
 *
 * Callbacks are device function pointers that execute on the GPU. They can:
 * - Preprocess data before transform (e.g., apply mask, convert format)
 * - Postprocess results after transform (e.g., normalize, extract features)
 *
 * Callbacks require n <= the device maximum threads per block. Larger
 * requests return FWHT_ERROR_INVALID_ARGUMENT before modifying the input.
 * Parameter pointers are stored independently for int32 and double callbacks.
 *
 * Build with `make callback-lib`, then link the application's CUDA code and
 * lib/libfwht_callbacks.a together using nvcc -rdc=true. This archive contains
 * the complete core library; do not also link -lfwht. Both the callback and
 * its calling kernel must be part of the same final CUDA device link.
 * The regular libfwht shared/static libraries reject non-NULL callbacks with
 * FWHT_ERROR_BACKEND_UNAVAILABLE. NULL callbacks remain valid in every build.
 * See `make example-gpu-callbacks` for a complete consumer build.
 *
 * Usage:
 *   // Define device function
 *   __device__ int32_t my_preprocess(int32_t val, size_t idx, void* params) {
 *       return val ^ mask;  // XOR with mask
 *   }
 *
 *   // Get function pointer
 *   __device__ fwht_load_fn_i32 d_preprocess = my_preprocess;
 *   fwht_load_fn_i32 h_preprocess;
 *   cudaMemcpyFromSymbol(&h_preprocess, d_preprocess, sizeof(void*));
 *
 *   // Use with context
 *   fwht_gpu_context_set_callbacks_i32(ctx, h_preprocess, NULL, NULL);
 *   fwht_gpu_context_compute_i32(ctx, data, n, 1);
 *
 * IMPORTANT: This is an advanced API. Callbacks must be __device__ functions.
 * Incorrect usage can cause GPU crashes. Use NULL to disable callbacks.
 * ============================================================================ */

/* Device function pointer types for load/store callbacks */
typedef int32_t (*fwht_load_fn_i32)(int32_t value, size_t index, void* user_params);
typedef void (*fwht_store_fn_i32)(int32_t* dest, int32_t value, size_t index, void* user_params);
typedef double (*fwht_load_fn_f64)(double value, size_t index, void* user_params);
typedef void (*fwht_store_fn_f64)(double* dest, double value, size_t index, void* user_params);

/*
 * Set load/store callbacks for int32 transforms.
 *
 * Parameters:
 *   ctx         - GPU context
 *   load_fn     - Device function called when loading data (NULL = no preprocessing)
 *   store_fn    - Device function called when storing results (NULL = no postprocessing)
 *   user_params - User-defined parameter pointer passed to callbacks
 *
 * Returns: FWHT_SUCCESS or error code, including FWHT_ERROR_BACKEND_UNAVAILABLE
 *          for non-NULL callbacks in a library built without callback support.
 */
fwht_status_t fwht_gpu_context_set_callbacks_i32(fwht_gpu_context_t* ctx,
                                                   fwht_load_fn_i32 load_fn,
                                                   fwht_store_fn_i32 store_fn,
                                                   void* user_params);

/*
 * Set load/store callbacks for double transforms.
 */
fwht_status_t fwht_gpu_context_set_callbacks_f64(fwht_gpu_context_t* ctx,
                                                   fwht_load_fn_f64 load_fn,
                                                   fwht_store_fn_f64 store_fn,
                                                   void* user_params);

/* =========================================================================
 * BIT-PACKED BOOLEAN GPU CONTEXT
 * ========================================================================= */

/*
 * Persistent GPU context specialized for bit-packed Boolean FWHT calls.
 * Reuses device buffers for packed bits and ±1 spectra to avoid per-call
 * cudaMalloc/cudaFree churn when invoking fwht_boolean_packed_backend(..., GPU).
 */
fwht_gpu_boolean_context_t* fwht_gpu_boolean_context_create(size_t max_n);
void fwht_gpu_boolean_context_destroy(fwht_gpu_boolean_context_t* ctx);
fwht_status_t fwht_gpu_boolean_context_compute(fwht_gpu_boolean_context_t* ctx,
                                               const uint64_t* packed_bits,
                                               int32_t* wht_out,
                                               size_t n);


/* Release reusable convenience caches. Existing user-owned contexts are unaffected.
 * May block while a cache is in use. Safe to call repeatedly. Call before CUDA
 * runtime teardown (e.g. cudaDeviceReset) when using the convenience APIs. */
void fwht_gpu_release_caches(void);
fwht_status_t fwht_gpu_set_chunked(bool enable);
bool fwht_gpu_chunked_enabled(void);

#ifdef __cplusplus
}
#endif
#endif /* FWHT_CUDA_H */
