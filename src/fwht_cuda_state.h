/* Private C++ CUDA resource guards. Public host operations are synchronous. */
#ifndef FWHT_CUDA_STATE_H
#define FWHT_CUDA_STATE_H
#include <cuda_runtime.h>

class fwht_cuda_device_guard {
    int previous_ = -1;
    bool changed_ = false;
public:
    cudaError_t error;
    explicit fwht_cuda_device_guard(int device) : error(cudaGetDevice(&previous_)) {
        if (error == cudaSuccess && previous_ != device) {
            error = cudaSetDevice(device);
            changed_ = error == cudaSuccess;
        }
    }
    ~fwht_cuda_device_guard() { if (changed_) (void)cudaSetDevice(previous_); }
    fwht_cuda_device_guard(const fwht_cuda_device_guard&) = delete;
};

/* Drain outstanding work even on an early return, before host owners disappear. */
class fwht_cuda_stream_guard {
    cudaStream_t stream_;
    bool active_ = true;
public:
    explicit fwht_cuda_stream_guard(cudaStream_t stream) : stream_(stream) {}
    ~fwht_cuda_stream_guard() { if (active_) (void)cudaStreamSynchronize(stream_); }
    void complete() { active_ = false; }
    fwht_cuda_stream_guard(const fwht_cuda_stream_guard&) = delete;
};

class fwht_cuda_events_guard {
    cudaEvent_t *a_, *b_, *c_, *d_;
public:
    fwht_cuda_events_guard(cudaEvent_t& a, cudaEvent_t& b,
                           cudaEvent_t& c, cudaEvent_t& d)
        : a_(&a), b_(&b), c_(&c), d_(&d) {}
    ~fwht_cuda_events_guard() {
        if (*a_) (void)cudaEventDestroy(*a_);
        if (*b_) (void)cudaEventDestroy(*b_);
        if (*c_) (void)cudaEventDestroy(*c_);
        if (*d_) (void)cudaEventDestroy(*d_);
    }
    fwht_cuda_events_guard(const fwht_cuda_events_guard&) = delete;
};
#endif
