/*
 * pyfwht - Python bindings for libfwht
 * 
 * This file wraps the C library API using pybind11 for seamless NumPy integration.
 * 
 * Copyright (C) 2025 Hosein Hadipour
 * License: GPL-3.0-or-later
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef USE_CUDA
#include "fwht_cuda_state.h"
#include <cuda_runtime.h>  // For cudaMalloc, cudaMemcpy, cudaFree
#include <cuda_fp16.h>  // C++ header, must be outside extern "C"
#if defined(PYFWHT_HAS_DLPACK)
#include <dlpack/dlpack.h>
#endif
#endif

extern "C" {
    #include "fwht.h"
#include "fwht_analysis.h"
}

#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

// In-place operations must never transform a temporary made by forcecast.
template <typename T>
static py::array_t<T> mutable_array(py::handle value, py::dtype expected = py::dtype::of<T>()) {
    if (!py::isinstance<py::array>(value)) {
        throw py::type_error("In-place transforms require a NumPy array");
    }
    auto array = py::reinterpret_borrow<py::array>(value);
    if (!array.dtype().equal(expected)) {
        throw py::type_error("In-place transforms require the exact native dtype");
    }
    if (!(array.flags() & py::array::c_style)) {
        throw py::value_error("In-place transforms require C-contiguous storage");
    }
    if (!array.writeable()) {
        throw py::value_error("In-place transforms require writable storage");
    }
    if (reinterpret_cast<uintptr_t>(array.data()) % alignof(T) != 0) {
        throw py::value_error("Array storage is not aligned for its dtype");
    }
    return py::reinterpret_borrow<py::array_t<T>>(array);
}

// Read-only inputs may be converted/copied; keep the returned owner alive.
template <typename T>
static py::array_t<T> input_array(py::handle value) {
    auto array = py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(value);
    if (!array) throw py::type_error("Input cannot be converted to the required dtype");
    if (reinterpret_cast<uintptr_t>(array.data()) % alignof(T) != 0) {
        std::vector<py::ssize_t> shape(array.ndim());
        for (py::ssize_t i = 0; i < array.ndim(); ++i) shape[i] = array.shape(i);
        py::array_t<T> aligned(shape);
        std::memcpy(aligned.mutable_data(), array.data(), array.nbytes());
        return aligned;
    }
    return array;
}

template <typename F>
static auto native_call(F&& operation) -> decltype(operation()) {
    py::gil_scoped_release release;
    return operation();
}

static size_t batch_elements(size_t n, size_t batch_size) {
    if (!fwht_is_power_of_2(n) || batch_size == 0 ||
        batch_size > std::numeric_limits<size_t>::max() / n) {
        throw py::value_error("Invalid or overflowing batch dimensions");
    }
    return n * batch_size;
}

template <typename T>
static void disjoint_arrays(const std::vector<T*>& pointers, size_t n) {
    if (n > SIZE_MAX / sizeof(T)) throw py::value_error("Array size overflow");
    size_t bytes = n * sizeof(T);
    std::vector<uintptr_t> starts;
    for (auto p : pointers) starts.push_back(reinterpret_cast<uintptr_t>(p));
    std::sort(starts.begin(), starts.end());
    for (size_t i = 1; i < starts.size(); ++i) {
        if (starts[i] - starts[i - 1] < bytes)
            throw py::value_error("Mutable batch arrays must not overlap");
    }
}

// Exception wrapper to convert C error codes to Python exceptions
static void check_status(fwht_status_t status, const char* operation) {
    if (status == FWHT_SUCCESS) {
        return;
    }
    
    const char* error_msg = fwht_error_string(status);
    std::string full_msg = std::string(operation) + ": " + error_msg;
    
    switch (status) {
        case FWHT_ERROR_INVALID_SIZE:
        case FWHT_ERROR_INVALID_ARGUMENT:
            throw std::invalid_argument(full_msg);
        case FWHT_ERROR_NULL_POINTER:
            throw std::runtime_error(full_msg);
        case FWHT_ERROR_BACKEND_UNAVAILABLE:
            throw std::runtime_error(full_msg);
        case FWHT_ERROR_OUT_OF_MEMORY:
            throw std::bad_alloc();
        case FWHT_ERROR_CUDA:
            throw std::runtime_error(full_msg);
        default:
            throw std::runtime_error(full_msg);
    }
}

static size_t infer_sbox_output_bits(const uint32_t* table, size_t size, size_t output_bits) {
    if (size == 0) {
        throw std::invalid_argument("S-box table must have at least one entry");
    }
    uint32_t max_value = 0;
    for (size_t i = 0; i < size; ++i) {
        if (table[i] > max_value) {
            max_value = table[i];
        }
    }
    if (output_bits > 32) throw py::value_error("output_bits must be in 0..32");
    if (output_bits) {
        if (output_bits < 32 && (max_value >> output_bits))
            throw py::value_error("S-box value exceeds output_bits");
        return output_bits;
    }
    if (max_value >= size) throw py::value_error("Specify output_bits for S-box values beyond the input range");
    if (max_value == 0) {
        return 1;  // Constant output still treated as 1-bit function
    }
    size_t bits = 0;
    uint32_t temp = max_value;
    while (temp > 0) {
        ++bits;
        temp >>= 1;
    }
    return bits;
}


// =============================================================================
// CORE TRANSFORMS - IN-PLACE
// =============================================================================

void py_fwht_i32(py::object data) {
    auto array = mutable_array<int32_t>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    int32_t* ptr = static_cast<int32_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_i32(ptr, n); });
    check_status(status, "fwht_i32");
}

void py_fwht_f64(py::object data) {
    auto array = mutable_array<double>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    double* ptr = static_cast<double*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_f64(ptr, n); });
    check_status(status, "fwht_f64");
}

void py_fwht_i8(py::object data) {
    auto array = mutable_array<int8_t>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    int8_t* ptr = static_cast<int8_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_i8(ptr, n); });
    check_status(status, "fwht_i8");
}

void py_fwht_i32_safe(py::object data) {
    auto array = mutable_array<int32_t>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    int32_t* ptr = static_cast<int32_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_i32_safe(ptr, n); });
    check_status(status, "fwht_i32_safe");
}

// =============================================================================
// VECTORIZED BATCH API - SIMD-optimized CPU batch processing
// =============================================================================

void py_fwht_i32_batch(py::list data_list, size_t n) {
    size_t batch_size = data_list.size();
    (void)batch_elements(n, batch_size);
    if (batch_size == 0) {
        throw std::invalid_argument("Empty batch");
    }
    
    // Convert Python list of arrays to array of pointers
    std::vector<int32_t*> ptrs(batch_size);
    std::vector<py::array_t<int32_t>> arrays;  // Keep references alive
    arrays.reserve(batch_size);
    
    for (size_t i = 0; i < batch_size; i++) {
        auto arr = mutable_array<int32_t>(data_list[i]);
        auto buf = arr.request();
        
        if (buf.ndim != 1) {
            throw std::invalid_argument("All arrays must be 1-dimensional");
        }
        if (static_cast<size_t>(buf.shape[0]) != n) {
            throw std::invalid_argument("All arrays must have the same size n");
        }
        
        ptrs[i] = static_cast<int32_t*>(buf.ptr);
        arrays.push_back(std::move(arr));
    }
    
    disjoint_arrays(ptrs, n);
    fwht_status_t status = native_call([&] { return fwht_i32_batch(ptrs.data(), n, batch_size); });
    check_status(status, "fwht_i32_batch");
}

void py_fwht_f64_batch(py::list data_list, size_t n) {
    size_t batch_size = data_list.size();
    (void)batch_elements(n, batch_size);
    if (batch_size == 0) {
        throw std::invalid_argument("Empty batch");
    }
    
    // Convert Python list of arrays to array of pointers
    std::vector<double*> ptrs(batch_size);
    std::vector<py::array_t<double>> arrays;  // Keep references alive
    arrays.reserve(batch_size);
    
    for (size_t i = 0; i < batch_size; i++) {
        auto arr = mutable_array<double>(data_list[i]);
        auto buf = arr.request();
        
        if (buf.ndim != 1) {
            throw std::invalid_argument("All arrays must be 1-dimensional");
        }
        if (static_cast<size_t>(buf.shape[0]) != n) {
            throw std::invalid_argument("All arrays must have the same size n");
        }
        
        ptrs[i] = static_cast<double*>(buf.ptr);
        arrays.push_back(std::move(arr));
    }
    
    disjoint_arrays(ptrs, n);
    fwht_status_t status = native_call([&] { return fwht_f64_batch(ptrs.data(), n, batch_size); });
    check_status(status, "fwht_f64_batch");
}

// =============================================================================
// BACKEND CONTROL
// =============================================================================

void py_fwht_i32_backend(py::object data, fwht_backend_t backend) {
    auto array = mutable_array<int32_t>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    int32_t* ptr = static_cast<int32_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_i32_backend(ptr, n, backend); });
    check_status(status, "fwht_i32_backend");
}

void py_fwht_f64_backend(py::object data, fwht_backend_t backend) {
    auto array = mutable_array<double>(data);
    auto buf = array.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    double* ptr = static_cast<double*>(buf.ptr);
    size_t n = buf.shape[0];
    
    fwht_status_t status = native_call([&] { return fwht_f64_backend(ptr, n, backend); });
    check_status(status, "fwht_f64_backend");
}

// =============================================================================
// OUT-OF-PLACE TRANSFORMS
// =============================================================================

py::array_t<int32_t> py_fwht_compute_i32(py::object input_value) {
    auto input = input_array<int32_t>(input_value);
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const int32_t* ptr = static_cast<const int32_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    int32_t* result = native_call([&] { return fwht_compute_i32(ptr, n); });
    if (result == nullptr) {
        throw std::runtime_error("fwht_compute_i32 failed");
    }
    
    // Create NumPy array that owns the data
    // Return C-owned storage through the library allocator
    py::capsule free_when_done(result, [](void* p) {
        fwht_free(p);
    });
    
    return py::array_t<int32_t>(
        {static_cast<py::ssize_t>(n)},
        {sizeof(int32_t)},
        result,
        free_when_done
    );
}

py::array_t<double> py_fwht_compute_f64(py::object input_value) {
    auto input = input_array<double>(input_value);
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const double* ptr = static_cast<const double*>(buf.ptr);
    size_t n = buf.shape[0];
    
    double* result = native_call([&] { return fwht_compute_f64(ptr, n); });
    if (result == nullptr) {
        throw std::runtime_error("fwht_compute_f64 failed");
    }
    
    // Create NumPy array that owns the data
    // Return C-owned storage through the library allocator
    py::capsule free_when_done(result, [](void* p) {
        fwht_free(p);
    });
    
    return py::array_t<double>(
        {static_cast<py::ssize_t>(n)},
        {sizeof(double)},
        result,
        free_when_done
    );
}

py::array_t<int32_t> py_fwht_compute_i32_backend(py::object input_value, fwht_backend_t backend) {
    auto input = input_array<int32_t>(input_value);
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const int32_t* ptr = static_cast<const int32_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    int32_t* result = native_call([&] { return fwht_compute_i32_backend(ptr, n, backend); });
    if (result == nullptr) {
        throw std::runtime_error("fwht_compute_i32_backend failed");
    }
    
    py::capsule free_when_done(result, [](void* p) {
        fwht_free(p);
    });
    
    return py::array_t<int32_t>(
        {static_cast<py::ssize_t>(n)},
        {sizeof(int32_t)},
        result,
        free_when_done
    );
}

py::array_t<double> py_fwht_compute_f64_backend(py::object input_value, fwht_backend_t backend) {
    auto input = input_array<double>(input_value);
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const double* ptr = static_cast<const double*>(buf.ptr);
    size_t n = buf.shape[0];
    
    double* result = native_call([&] { return fwht_compute_f64_backend(ptr, n, backend); });
    if (result == nullptr) {
        throw std::runtime_error("fwht_compute_f64_backend failed");
    }
    
    py::capsule free_when_done(result, [](void* p) {
        fwht_free(p);
    });
    
    return py::array_t<double>(
        {static_cast<py::ssize_t>(n)},
        {sizeof(double)},
        result,
        free_when_done
    );
}

// =============================================================================
// BOOLEAN FUNCTION API
// =============================================================================

py::array_t<int32_t> py_fwht_from_bool(py::object bool_func_value, bool signed_rep) {
    auto bool_func = input_array<uint8_t>(bool_func_value);
    auto buf = bool_func.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    // Allocate output array
    auto result = py::array_t<int32_t>(n);
    auto result_buf = result.request();
    int32_t* result_ptr = static_cast<int32_t*>(result_buf.ptr);
    
    fwht_status_t status = native_call([&] { return fwht_from_bool(ptr, result_ptr, n, signed_rep); });
    check_status(status, "fwht_from_bool");
    
    return result;
}

py::array_t<double> py_fwht_correlations(py::object bool_func_value) {
    auto bool_func = input_array<uint8_t>(bool_func_value);
    auto buf = bool_func.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
    size_t n = buf.shape[0];
    
    // Allocate output array
    auto result = py::array_t<double>(n);
    auto result_buf = result.request();
    double* result_ptr = static_cast<double*>(result_buf.ptr);
    
    fwht_status_t status = native_call([&] { return fwht_correlations(ptr, result_ptr, n); });
    check_status(status, "fwht_correlations");
    
    return result;
}

// Bit-sliced Boolean WHT (packed representation)
py::array_t<int32_t> py_fwht_boolean_packed(py::object packed_bits_value, size_t n) {
    auto packed_bits = input_array<uint64_t>(packed_bits_value);
    auto buf = packed_bits.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const uint64_t* ptr = static_cast<const uint64_t*>(buf.ptr);
    if (!fwht_is_power_of_2(n) || n > 65536) throw py::value_error("Invalid Boolean transform size");
    size_t n_words_expected = (n + 63) / 64;
    
    if (static_cast<size_t>(buf.shape[0]) < n_words_expected) {
        throw std::invalid_argument("Packed array too small for specified n");
    }
    
    // Allocate output array
    auto result = py::array_t<int32_t>(n);
    auto result_buf = result.request();
    int32_t* result_ptr = static_cast<int32_t*>(result_buf.ptr);
    
    fwht_status_t status = native_call([&] { return fwht_boolean_packed(ptr, result_ptr, n); });
    check_status(status, "fwht_boolean_packed");
    
    return result;
}

// Bit-sliced Boolean WHT with backend selection
py::array_t<int32_t> py_fwht_boolean_packed_backend(py::object packed_bits_value,
                                                      size_t n, fwht_backend_t backend) {
    auto packed_bits = input_array<uint64_t>(packed_bits_value);
    auto buf = packed_bits.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Input must be 1-dimensional array");
    }
    
    const uint64_t* ptr = static_cast<const uint64_t*>(buf.ptr);
    if (!fwht_is_power_of_2(n) || n > 65536) throw py::value_error("Invalid Boolean transform size");
    size_t n_words_expected = (n + 63) / 64;
    
    if (static_cast<size_t>(buf.shape[0]) < n_words_expected) {
        throw std::invalid_argument("Packed array too small for specified n");
    }
    
    // Allocate output array
    auto result = py::array_t<int32_t>(n);
    auto result_buf = result.request();
    int32_t* result_ptr = static_cast<int32_t*>(result_buf.ptr);
    
    fwht_status_t status = native_call([&] { return fwht_boolean_packed_backend(ptr, result_ptr, n, backend); });
    check_status(status, "fwht_boolean_packed_backend");
    
    return result;
}

// Batch bit-sliced Boolean WHT (for S-box cryptanalysis)
py::list py_fwht_boolean_batch(py::list packed_list, size_t n) {
    size_t batch_size = packed_list.size();
    (void)batch_elements(n, batch_size);
    if (n > 65536) throw py::value_error("Invalid Boolean transform size");
    if (batch_size == 0) {
        throw std::invalid_argument("Empty batch");
    }
    
    // Convert Python list to array of pointers
    std::vector<const uint64_t*> packed_ptrs(batch_size);
    std::vector<int32_t*> wht_ptrs(batch_size);
    std::vector<py::array_t<uint64_t>> packed_arrays;
    std::vector<py::array_t<int32_t>> wht_arrays;
    
    packed_arrays.reserve(batch_size);
    wht_arrays.reserve(batch_size);
    
    size_t n_words = (n + 63) / 64;
    
    for (size_t i = 0; i < batch_size; i++) {
        // Get input array
        auto arr = input_array<uint64_t>(packed_list[i]);
        auto buf = arr.request();
        
        if (buf.ndim != 1) {
            throw std::invalid_argument("All arrays must be 1-dimensional");
        }
        if (static_cast<size_t>(buf.shape[0]) < n_words) {
            throw std::invalid_argument("Packed array too small for specified n");
        }
        
        packed_ptrs[i] = static_cast<const uint64_t*>(buf.ptr);
        packed_arrays.push_back(std::move(arr));
        
        // Allocate output array
        auto wht = py::array_t<int32_t>(n);
        auto wht_buf = wht.request();
        wht_ptrs[i] = static_cast<int32_t*>(wht_buf.ptr);
        wht_arrays.push_back(std::move(wht));
    }
    
    fwht_status_t status = native_call([&] { return fwht_boolean_batch(packed_ptrs.data(), wht_ptrs.data(), n, batch_size); });
    check_status(status, "fwht_boolean_batch");
    
    // Return list of output arrays
    py::list result;
    for (auto& arr : wht_arrays) {
        result.append(arr);
    }
    
    return result;
}

// =============================================================================
// S-BOX ANALYSIS API
// =============================================================================

py::tuple py_fwht_sbox_analyze_components(py::object table_value,
                                          fwht_backend_t backend,
                                          bool profile_timings,
                                          bool return_spectra, size_t output_bits) {
    auto table = input_array<uint32_t>(table_value);
    auto buf = table.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("S-box table must be 1-dimensional");
    }

    size_t size = static_cast<size_t>(buf.shape[0]);
    if (size == 0) {
        throw std::invalid_argument("S-box table cannot be empty");
    }
    if (!fwht_is_power_of_2(size)) {
        throw std::invalid_argument("S-box size must be a power of two");
    }

    const uint32_t* table_ptr = static_cast<const uint32_t*>(buf.ptr);

    fwht_sbox_component_request_t request;
    std::memset(&request, 0, sizeof(request));
    request.backend = backend;
    request.profile_timings = profile_timings;

    py::array_t<int32_t> spectra_array;
    bool have_spectra = false;
    if (return_spectra) {
        size_t n_bits = infer_sbox_output_bits(table_ptr, size, output_bits);
        if (n_bits != 0 && size > std::numeric_limits<size_t>::max() / n_bits) {
            throw std::overflow_error("Component buffer would overflow");
        }
        py::ssize_t rows = static_cast<py::ssize_t>(n_bits);
        py::ssize_t cols = static_cast<py::ssize_t>(size);
        spectra_array = py::array_t<int32_t>({rows, cols});
        auto spectra_buf = spectra_array.request();
        request.spectra = static_cast<int32_t*>(spectra_buf.ptr);
        have_spectra = true;
    }

    fwht_sbox_component_metrics_t metrics;
    fwht_status_t status = native_call([&] { return fwht_sbox_analyze_components_with_output_bits(table_ptr, size, output_bits, &request, &metrics); });
    check_status(status, "fwht_sbox_analyze_components");

    py::dict metrics_dict;
    metrics_dict["m_bits"] = metrics.m;
    metrics_dict["n_bits"] = metrics.n;
    metrics_dict["size"] = metrics.size;
    metrics_dict["max_walsh"] = metrics.max_walsh;
    metrics_dict["min_nonlinearity"] = metrics.min_nonlinearity;
    metrics_dict["fwht_ms"] = metrics.fwht_ms;

    if (have_spectra) {
        return py::make_tuple(metrics_dict, spectra_array);
    }
    return py::make_tuple(metrics_dict, py::none());
}

py::tuple py_fwht_sbox_analyze_lat(py::object table_value,
                                   fwht_backend_t backend,
                                   bool profile_timings,
                                   bool return_lat, size_t output_bits) {
    auto table = input_array<uint32_t>(table_value);
    auto buf = table.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("S-box table must be 1-dimensional");
    }

    size_t size = static_cast<size_t>(buf.shape[0]);
    if (size == 0) {
        throw std::invalid_argument("S-box table cannot be empty");
    }
    if (!fwht_is_power_of_2(size)) {
        throw std::invalid_argument("S-box size must be a power of two");
    }

    const uint32_t* table_ptr = static_cast<const uint32_t*>(buf.ptr);

    fwht_sbox_lat_request_t request;
    std::memset(&request, 0, sizeof(request));
    request.backend = backend;
    request.profile_timings = profile_timings;

    py::array_t<int32_t> lat_array;
    bool have_lat = false;
    size_t n_bits = 0;
    if (return_lat) {
        n_bits = infer_sbox_output_bits(table_ptr, size, output_bits);
        size_t max_bits = sizeof(size_t) * CHAR_BIT;
        if (n_bits >= max_bits) {
            throw std::invalid_argument("LAT output requires n < sizeof(size_t)*CHAR_BIT");
        }
        size_t lat_cols = static_cast<size_t>(1) << n_bits;
        if (lat_cols != 0 && size > std::numeric_limits<size_t>::max() / lat_cols) {
            throw std::overflow_error("LAT buffer would overflow");
        }
        py::ssize_t rows = static_cast<py::ssize_t>(size);
        py::ssize_t cols = static_cast<py::ssize_t>(lat_cols);
        lat_array = py::array_t<int32_t>({rows, cols});
        auto lat_buf = lat_array.request();
        request.lat = static_cast<int32_t*>(lat_buf.ptr);
        have_lat = true;
    }

    fwht_sbox_lat_metrics_t metrics;
    fwht_status_t status = native_call([&] { return fwht_sbox_analyze_lat_with_output_bits(table_ptr, size, output_bits, &request, &metrics); });
    check_status(status, "fwht_sbox_analyze_lat");

    py::dict metrics_dict;
    metrics_dict["m_bits"] = metrics.m;
    metrics_dict["n_bits"] = metrics.n;
    metrics_dict["size"] = metrics.size;
    metrics_dict["lat_max"] = metrics.lat_max;
    metrics_dict["lat_max_bias"] = metrics.lat_max_bias;
    metrics_dict["column_ms"] = metrics.column_ms;
    metrics_dict["fwht_ms"] = metrics.fwht_ms;

    if (have_lat) {
        return py::make_tuple(metrics_dict, lat_array);
    }
    return py::make_tuple(metrics_dict, py::none());
}

// =============================================================================
// CONTEXT API
// =============================================================================

class PyFWHTContext {
private:
    fwht_context_t* ctx_;
    std::mutex mutex_;

public:
    PyFWHTContext(const fwht_config_t& config) {
        ctx_ = fwht_create_context(&config);
        if (ctx_ == nullptr) {
            throw std::runtime_error("Failed to create FWHT context");
        }
    }
    
    ~PyFWHTContext() {
        if (ctx_ != nullptr) {
            fwht_destroy_context(ctx_);
        }
    }
    
    // Disable copy
    PyFWHTContext(const PyFWHTContext&) = delete;
    PyFWHTContext& operator=(const PyFWHTContext&) = delete;
    
    void transform_i32(py::object data) {
        auto array = mutable_array<int32_t>(data);
        auto buf = array.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("Input must be 1-dimensional array");
        }
        
        int32_t* ptr = static_cast<int32_t*>(buf.ptr);
        size_t n = buf.shape[0];
        
        fwht_status_t status = native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ctx_) throw std::runtime_error("Context is closed");
            return fwht_transform_i32(ctx_, ptr, n); });
        check_status(status, "fwht_transform_i32");
    }
    
    void transform_f64(py::object data) {
        auto array = mutable_array<double>(data);
        auto buf = array.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("Input must be 1-dimensional array");
        }
        
        double* ptr = static_cast<double*>(buf.ptr);
        size_t n = buf.shape[0];
        
        fwht_status_t status = native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ctx_) throw std::runtime_error("Context is closed");
            return fwht_transform_f64(ctx_, ptr, n); });
        check_status(status, "fwht_transform_f64");
    }
    
    void close() {
        native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            fwht_destroy_context(ctx_);
            ctx_ = nullptr;
        });
    }
};

// =============================================================================
// GPU-SPECIFIC API
// =============================================================================

#ifdef USE_CUDA

// GPU Device Info
class PyGPUInfo {
public:
    static unsigned int get_smem_banks() {
        return fwht_gpu_get_smem_banks();
    }
    
    static unsigned int get_compute_capability() {
        return fwht_gpu_get_compute_capability();
    }
    
    static std::string get_device_name() {
        const char* name = fwht_gpu_get_device_name();
        return name ? std::string(name) : std::string("");
    }
    
    static unsigned int get_sm_count() {
        return fwht_gpu_get_sm_count();
    }
};

// GPU Profiling
class PyGPUProfiling {
public:
    static void set_profiling(bool enable) {
        fwht_status_t status = native_call([&] { return fwht_gpu_set_profiling(enable); });
        check_status(status, "fwht_gpu_set_profiling");
    }
    
    static bool profiling_enabled() {
        return fwht_gpu_profiling_enabled();
    }
    
    static py::dict get_last_metrics() {
        fwht_gpu_metrics_t metrics = fwht_gpu_get_last_metrics();
        
        py::dict result;
        if (metrics.valid) {
            result["h2d_ms"] = metrics.h2d_ms;
            result["kernel_ms"] = metrics.kernel_ms;
            result["d2h_ms"] = metrics.d2h_ms;
            result["total_ms"] = metrics.h2d_ms + metrics.kernel_ms + metrics.d2h_ms;
            result["n"] = metrics.n;
            result["batch_size"] = metrics.batch_size;
            result["bytes_transferred"] = metrics.bytes_transferred;
            result["samples"] = metrics.samples;
            result["valid"] = true;
        } else {
            result["valid"] = false;
        }
        
        return result;
    }
};

// GPU Batch Processing
void py_fwht_batch_i32_cuda(py::object data, size_t n, size_t batch_size) {
    auto array = mutable_array<int32_t>(data);
    auto buf = array.request();
    
    if (buf.ndim != 1 && buf.ndim != 2) {
        throw std::invalid_argument("Input must be 1D or 2D array");
    }
    
    size_t total_elements = buf.shape[0];
    if (buf.ndim == 2) {
        total_elements = buf.shape[0] * buf.shape[1];
    }
    
    if (total_elements != batch_elements(n, batch_size)) {
        throw std::invalid_argument("Array size must equal n * batch_size");
    }
    
    int32_t* ptr = static_cast<int32_t*>(buf.ptr);
    fwht_status_t status = native_call([&] { return fwht_batch_i32_cuda(ptr, n, batch_size); });
    check_status(status, "fwht_batch_i32_cuda");
}

void py_fwht_batch_f64_cuda(py::object data, size_t n, size_t batch_size) {
    auto array = mutable_array<double>(data);
    auto buf = array.request();
    
    if (buf.ndim != 1 && buf.ndim != 2) {
        throw std::invalid_argument("Input must be 1D or 2D array");
    }
    
    size_t total_elements = buf.shape[0];
    if (buf.ndim == 2) {
        total_elements = buf.shape[0] * buf.shape[1];
    }
    
    if (total_elements != batch_elements(n, batch_size)) {
        throw std::invalid_argument("Array size must equal n * batch_size");
    }
    
    double* ptr = static_cast<double*>(buf.ptr);
    fwht_status_t status = native_call([&] { return fwht_batch_f64_cuda(ptr, n, batch_size); });
    check_status(status, "fwht_batch_f64_cuda");
}

void py_fwht_batch_f32_cuda(py::object data, size_t n, size_t batch_size) {
    auto array = mutable_array<float>(data);
    auto buf = array.request();
    
    if (buf.ndim != 1 && buf.ndim != 2) {
        throw std::invalid_argument("Input must be 1D or 2D array");
    }
    
    size_t total_elements = buf.shape[0];
    if (buf.ndim == 2) {
        total_elements = buf.shape[0] * buf.shape[1];
    }
    
    if (total_elements != batch_elements(n, batch_size)) {
        throw std::invalid_argument("Array size must equal n * batch_size");
    }
    
    float* ptr = static_cast<float*>(buf.ptr);
    fwht_status_t status = native_call([&] { return fwht_batch_f32_cuda(ptr, n, batch_size); });
    check_status(status, "fwht_batch_f32_cuda");
}

// FP16 host memory wrapper - converts to __half, allocates GPU memory, processes, converts back
void py_fwht_batch_f16_cuda(py::object data, size_t n, size_t batch_size) {
    if (n > UINT_MAX || batch_size > UINT_MAX) throw py::value_error("FP16 dimensions exceed the C API range");
    py::dtype expected = py::dtype::of<uint16_t>();
    if (py::isinstance<py::array>(data) &&
        py::reinterpret_borrow<py::array>(data).dtype().equal(py::dtype("float16")))
        expected = py::dtype("float16");
    auto array = mutable_array<uint16_t>(data, expected);
    auto buf = array.request();
    
    if (buf.ndim != 1 && buf.ndim != 2) {
        throw std::invalid_argument("Input must be 1D or 2D array");
    }
    
    size_t total_elements = buf.shape[0];
    if (buf.ndim == 2) {
        total_elements = buf.shape[0] * buf.shape[1];
    }
    
    if (total_elements != batch_elements(n, batch_size)) {
        throw std::invalid_argument("Array size must equal n * batch_size");
    }
    
    // NumPy float16 is stored as uint16 in memory (IEEE 754 binary16)
    uint16_t* ptr = static_cast<uint16_t*>(buf.ptr);
    
    py::gil_scoped_release release;
    // Allocate device memory for input and output
    void* d_in = nullptr;
    void* d_out = nullptr;
    size_t bytes = total_elements * sizeof(uint16_t);
    
    cudaError_t err = cudaMalloc(&d_in, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMalloc for d_in failed: ") + cudaGetErrorString(err));
    }
    
    err = cudaMalloc(&d_out, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_in);
        throw std::runtime_error(std::string("cudaMalloc for d_out failed: ") + cudaGetErrorString(err));
    }
    
    // Copy host→device
    err = cudaMemcpy(d_in, ptr, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_in);
        cudaFree(d_out);
        throw std::runtime_error(std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(err));
    }
    
    // Process on device using Tensor Cores (function signature uses void*)
    fwht_status_t status = fwht_f16_cuda_device(d_in, d_out, n, batch_size);
    
    if (status == 0) {
        // Copy device→host
        err = cudaMemcpy(ptr, d_out, bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            cudaFree(d_in);
            cudaFree(d_out);
            throw std::runtime_error(std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(err));
        }
    }
    
    cudaFree(d_in);
    cudaFree(d_out);
    
    check_status(status, "fwht_f16_cuda_device");
}

// GPU Context
class PyGPUContext {
private:
    fwht_gpu_context_t* ctx_;
    std::mutex mutex_;

public:
    PyGPUContext(size_t max_n, size_t max_batch_size) {
        ctx_ = fwht_gpu_context_create(max_n, max_batch_size);
        if (ctx_ == nullptr) {
            throw std::runtime_error("Failed to create GPU context");
        }
    }
    
    ~PyGPUContext() {
        if (ctx_ != nullptr) {
            fwht_gpu_context_destroy(ctx_);
        }
    }
    
    // Disable copy
    PyGPUContext(const PyGPUContext&) = delete;
    PyGPUContext& operator=(const PyGPUContext&) = delete;
    
    void compute_i32(py::object data, size_t n, size_t batch_size) {
        auto array = mutable_array<int32_t>(data);
        auto buf = array.request();
        if ((buf.ndim != 1 && buf.ndim != 2) ||
            static_cast<size_t>(buf.size) != batch_elements(n, batch_size)) {
            throw py::value_error("Array shape does not match batch dimensions");
        }
        int32_t* ptr = static_cast<int32_t*>(buf.ptr);
        
        fwht_status_t status = native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ctx_) throw std::runtime_error("Context is closed");
            return fwht_gpu_context_compute_i32(ctx_, ptr, n, batch_size); });
        check_status(status, "fwht_gpu_context_compute_i32");
    }
    
    void compute_f64(py::object data, size_t n, size_t batch_size) {
        auto array = mutable_array<double>(data);
        auto buf = array.request();
        if ((buf.ndim != 1 && buf.ndim != 2) ||
            static_cast<size_t>(buf.size) != batch_elements(n, batch_size)) {
            throw py::value_error("Array shape does not match batch dimensions");
        }
        double* ptr = static_cast<double*>(buf.ptr);
        
        fwht_status_t status = native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ctx_) throw std::runtime_error("Context is closed");
            return fwht_gpu_context_compute_f64(ctx_, ptr, n, batch_size); });
        check_status(status, "fwht_gpu_context_compute_f64");
    }
    
    void close() {
        native_call([&] {
            std::lock_guard<std::mutex> lock(mutex_);
            fwht_gpu_context_destroy(ctx_);
            ctx_ = nullptr;
        });
    }
};

#ifdef PYFWHT_HAS_DLPACK
// Legacy DLPack capsules transfer ownership once. They do not carry a read-only
// flag or stream handshake, so the caller must grant writable access and this
// synchronous adapter waits for producer work on the declared device.
namespace {
struct dlpack_owner {
    DLManagedTensor* tensor;
    ~dlpack_owner() { if (tensor->deleter) tensor->deleter(tensor); }
};

template <typename T, typename F>
void transform_dlpack(py::capsule capsule, size_t n, size_t batch_size,
                      uint8_t code, uint8_t bits, F operation) {
    if (!PyCapsule_IsValid(capsule.ptr(), "dltensor"))
        throw py::value_error("Expected an unconsumed legacy dltensor capsule");
    auto managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
    const auto& t = managed->dl_tensor;
    const size_t count = batch_elements(n, batch_size);
    if (count > SIZE_MAX / sizeof(T)) throw py::value_error("DLPack byte size overflow");
    if (t.ndim != 2 || !t.shape || t.shape[0] <= 0 || t.shape[1] <= 0 ||
        static_cast<size_t>(t.shape[0]) != batch_size || static_cast<size_t>(t.shape[1]) != n)
        throw py::value_error("DLPack shape must be (batch_size, n)");
    if (t.dtype.code != code || t.dtype.bits != bits || t.dtype.lanes != 1)
        throw py::type_error("DLPack dtype does not match the transform");
    if (t.device.device_type != kDLCUDA || t.device.device_id < 0)
        throw py::value_error("DLPack tensor must name a CUDA device");
    if (t.strides && (t.strides[1] != 1 || t.strides[0] != static_cast<int64_t>(n)))
        throw py::value_error("DLPack tensor must be C-contiguous");
    uintptr_t address = reinterpret_cast<uintptr_t>(t.data);
    if (!address || t.byte_offset > UINTPTR_MAX - address)
        throw py::value_error("Invalid DLPack data pointer or offset");
    address += static_cast<uintptr_t>(t.byte_offset);
    if (address % alignof(T) || count * sizeof(T) > UINTPTR_MAX - address)
        throw py::value_error("Invalid DLPack alignment or address range");
    if (PyCapsule_SetName(capsule.ptr(), "used_dltensor") != 0) throw py::error_already_set();
    dlpack_owner owner{managed};
    fwht_status_t status = native_call([&] {
        fwht_cuda_device_guard device_guard(t.device.device_id);
        if (device_guard.error != cudaSuccess) return FWHT_ERROR_CUDA;
        if (cudaDeviceSynchronize() != cudaSuccess) return FWHT_ERROR_CUDA;
        auto result = operation(reinterpret_cast<T*>(address), n, batch_size);
        auto sync = cudaDeviceSynchronize();
        return result == FWHT_SUCCESS && sync != cudaSuccess ? FWHT_ERROR_CUDA : result;
    });
    check_status(status, "DLPack transform");
}
} // namespace

void py_fwht_batch_f64_dlpack(py::capsule tensor, size_t n, size_t batch) {
    transform_dlpack<double>(tensor, n, batch, kDLFloat, 64, fwht_batch_f64_cuda_device);
}
void py_fwht_batch_i32_dlpack(py::capsule tensor, size_t n, size_t batch) {
    transform_dlpack<int32_t>(tensor, n, batch, kDLInt, 32, fwht_batch_i32_cuda_device);
}
void py_fwht_batch_f32_dlpack(py::capsule tensor, size_t n, size_t batch) {
    transform_dlpack<float>(tensor, n, batch, kDLFloat, 32, fwht_batch_f32_cuda_device);
}
void py_fwht_batch_f16_dlpack(py::capsule tensor, size_t n, size_t batch) {
    if (n > UINT_MAX || batch > UINT_MAX) throw py::value_error("FP16 dimensions exceed the C API range");
    transform_dlpack<uint16_t>(tensor, n, batch, kDLFloat, 16,
        [](uint16_t* data, size_t length, size_t count) {
            return fwht_f16_cuda_device(data, data, length, count);
        });
}

#endif  // PYFWHT_HAS_DLPACK

// GPU Toggles
class PyGPUToggles {
public:
    static void set_multi_shuffle(bool enable) {
        fwht_status_t status = native_call([&] { return fwht_gpu_set_multi_shuffle(enable); });
        check_status(status, "fwht_gpu_set_multi_shuffle");
    }
    
    static bool multi_shuffle_enabled() {
        return fwht_gpu_multi_shuffle_enabled();
    }
    
    static void set_block_size(unsigned int block_size) {
        fwht_status_t status = native_call([&] { return fwht_gpu_set_block_size(block_size); });
        check_status(status, "fwht_gpu_set_block_size");
    }
    
    static unsigned int get_block_size() {
        return fwht_gpu_get_block_size();
    }
};

#endif  // USE_CUDA

// =============================================================================
// UTILITY FUNCTIONS
// =============================================================================

bool py_fwht_is_power_of_2(size_t n) {
    return fwht_is_power_of_2(n);
}

int py_fwht_log2(size_t n) {
    return fwht_log2(n);
}

// =============================================================================
// MODULE DEFINITION
// =============================================================================

PYBIND11_MODULE(_pyfwht, m) {
    m.doc() = "Python bindings for libfwht - Fast Walsh-Hadamard Transform";
    
    // Enums
    py::enum_<fwht_backend_t>(m, "Backend", "Backend selection for FWHT computation")
        .value("AUTO", FWHT_BACKEND_AUTO, "Automatic backend selection based on size")
        .value("CPU", FWHT_BACKEND_CPU, "Single-threaded CPU (SIMD-optimized)")
        .value("OPENMP", FWHT_BACKEND_OPENMP, "Multi-threaded CPU (OpenMP)")
        .value("GPU", FWHT_BACKEND_GPU, "GPU-accelerated (CUDA)")
        .export_values();
    
    // Configuration struct
    py::class_<fwht_config_t>(m, "Config", "Configuration for FWHT context")
        .def(py::init<>())
        .def_readwrite("backend", &fwht_config_t::backend)
        .def_readwrite("num_threads", &fwht_config_t::num_threads)
        .def_readwrite("gpu_device", &fwht_config_t::gpu_device)
        .def_readwrite("normalize", &fwht_config_t::normalize);
    
    m.def("has_cuda_support", &fwht_has_cuda_support, "Whether CUDA support was compiled in");
    m.def("set_backend_thresholds", [](size_t openmp, size_t gpu) {
        check_status(fwht_set_backend_thresholds(openmp, gpu), "set_backend_thresholds");
    }, py::arg("openmp_elements"), py::arg("gpu_elements"));
    m.def("get_backend_thresholds", [] {
        size_t openmp, gpu;
        fwht_get_backend_thresholds(&openmp, &gpu);
        return py::make_tuple(openmp, gpu);
    });
#ifdef USE_CUDA
    m.def("gpu_release_caches", [] { native_call([] { fwht_gpu_release_caches(); }); });
#endif
    // Default config factory
    m.def("default_config", &fwht_default_config, "Get default FWHT configuration");
    
    // Core in-place transforms
    m.def("fwht_i32", &py_fwht_i32, py::arg("data"),
          "In-place Walsh-Hadamard Transform for int32 array");
    m.def("fwht_i32_safe", &py_fwht_i32_safe, py::arg("data"),
          "In-place WHT for int32 with overflow detection");
    m.def("fwht_f64", &py_fwht_f64, py::arg("data"),
          "In-place Walsh-Hadamard Transform for float64 array");
    m.def("fwht_i8", &py_fwht_i8, py::arg("data"),
          "In-place Walsh-Hadamard Transform for int8 array (may overflow)");
    
    // Backend control
    m.def("fwht_i32_backend", &py_fwht_i32_backend, 
          py::arg("data"), py::arg("backend"),
          "In-place WHT for int32 with explicit backend selection");
    m.def("fwht_f64_backend", &py_fwht_f64_backend,
          py::arg("data"), py::arg("backend"),
          "In-place WHT for float64 with explicit backend selection");
    
    // Vectorized CPU batch processing (SIMD-optimized)
    m.def("fwht_i32_batch", &py_fwht_i32_batch,
          py::arg("data_list"), py::arg("n"),
          "Vectorized batch WHT for list of int32 arrays (3-5× faster for n≤256)");
    m.def("fwht_f64_batch", &py_fwht_f64_batch,
          py::arg("data_list"), py::arg("n"),
          "Vectorized batch WHT for list of float64 arrays (3-5× faster for n≤256)");
    
    // Out-of-place transforms
    m.def("fwht_compute_i32", &py_fwht_compute_i32, py::arg("input"),
          "Compute WHT for int32 (returns new array)");
    m.def("fwht_compute_f64", &py_fwht_compute_f64, py::arg("input"),
          "Compute WHT for float64 (returns new array)");
    m.def("fwht_compute_i32_backend", &py_fwht_compute_i32_backend,
          py::arg("input"), py::arg("backend"),
          "Compute WHT for int32 with backend selection (returns new array)");
    m.def("fwht_compute_f64_backend", &py_fwht_compute_f64_backend,
          py::arg("input"), py::arg("backend"),
          "Compute WHT for float64 with backend selection (returns new array)");
    
    // Boolean function API
    m.def("fwht_from_bool", &py_fwht_from_bool,
          py::arg("bool_func"), py::arg("signed_rep") = true,
          "Compute WHT from Boolean function (0/1 array)");
    m.def("fwht_correlations", &py_fwht_correlations, py::arg("bool_func"),
          "Compute correlations for Boolean function");
    
    // Bit-sliced Boolean WHT (packed representation)
    m.def("fwht_boolean_packed", &py_fwht_boolean_packed,
          py::arg("packed_bits"), py::arg("n"),
          "Compute WHT from bit-packed Boolean function (memory-efficient)");
    m.def("fwht_boolean_packed_backend", &py_fwht_boolean_packed_backend,
          py::arg("packed_bits"), py::arg("n"), py::arg("backend"),
          "Compute WHT from bit-packed Boolean function with backend selection");
    m.def("fwht_boolean_batch", &py_fwht_boolean_batch,
          py::arg("packed_list"), py::arg("n"),
          "Batch WHT for list of bit-packed Boolean functions (S-box cryptanalysis)");

        m.def("sbox_analyze_components", &py_fwht_sbox_analyze_components,
                    py::arg("table"),
                    py::arg("backend") = FWHT_BACKEND_AUTO,
                    py::arg("profile_timings") = false,
                    py::arg("return_spectra") = false,
                    py::arg("output_bits") = 0,
                    R"pbdoc(Analyze Boolean components of a vectorial S-box.

Returns a tuple (metrics, spectra) where metrics is a dict containing:
    m_bits, n_bits, size, max_walsh, min_nonlinearity, fwht_ms.

If return_spectra=True, spectra is a NumPy array shaped (n_bits, size)
holding the Walsh spectra of each coordinate bit; otherwise None.
output_bits=0 infers the codomain; specify 1..32 to retain unused output bits.)pbdoc");

        m.def("sbox_analyze_lat", &py_fwht_sbox_analyze_lat,
                    py::arg("table"),
                    py::arg("backend") = FWHT_BACKEND_AUTO,
                    py::arg("profile_timings") = false,
                    py::arg("return_lat") = false,
                    py::arg("output_bits") = 0,
                    R"pbdoc(Analyze the linear approximation table (LAT) of an S-box.

Returns a tuple (metrics, lat) where metrics is a dict with keys:
    m_bits, n_bits, size, lat_max, lat_max_bias, column_ms, fwht_ms.

If return_lat=True, lat is a NumPy array shaped (size, 2**n_bits)
with the entire LAT; otherwise None.
output_bits=0 infers the codomain; specify 1..32 to retain unused output bits.)pbdoc");
    
    // Context API
    py::class_<PyFWHTContext>(m, "Context", "FWHT computation context for repeated calls")
        .def(py::init<const fwht_config_t&>(), py::arg("config"))
        .def("transform_i32", &PyFWHTContext::transform_i32, py::arg("data"),
             "Transform int32 array using context")
        .def("transform_f64", &PyFWHTContext::transform_f64, py::arg("data"),
             "Transform float64 array using context")
        .def("close", &PyFWHTContext::close,
             "Close context and release resources");

    // Utility functions
    m.def("is_power_of_2", &py_fwht_is_power_of_2, py::arg("n"),
          "Check if n is a power of 2");
    m.def("log2", &py_fwht_log2, py::arg("n"),
          "Compute log2(n) for power of 2 (returns -1 if not)");
    m.def("recommend_backend", &fwht_recommend_backend, py::arg("n"),
          "Get recommended backend for given size");
    
    // Backend availability
    m.def("has_openmp", &fwht_has_openmp, "Check if OpenMP support is available");
    m.def("has_gpu", &fwht_has_gpu, "Check if GPU/CUDA support is available");
    m.def("backend_name", &fwht_backend_name, py::arg("backend"),
          "Get name string for backend");
    
    // Version info
    m.def("version", &fwht_version, "Get library version string");
    m.attr("__version__") = fwht_version();
    
#ifdef USE_CUDA
    // GPU submodule
    py::module_ gpu = m.def_submodule("gpu", "GPU-specific functions and classes");
    
    // GPU Info
    py::class_<PyGPUInfo>(gpu, "Info", "GPU device information")
        .def_static("get_smem_banks", &PyGPUInfo::get_smem_banks,
                   "Get shared memory bank count (16 or 32)")
        .def_static("get_compute_capability", &PyGPUInfo::get_compute_capability,
                   "Get compute capability (e.g., 90 for SM 9.0)")
        .def_static("get_device_name", &PyGPUInfo::get_device_name,
                   "Get GPU device name")
        .def_static("get_sm_count", &PyGPUInfo::get_sm_count,
                   "Get streaming multiprocessor count");
    
    // GPU Profiling
    py::class_<PyGPUProfiling>(gpu, "Profiling", "GPU profiling controls")
        .def_static("set_profiling", &PyGPUProfiling::set_profiling, py::arg("enable"),
                   "Enable or disable GPU profiling")
        .def_static("profiling_enabled", &PyGPUProfiling::profiling_enabled,
                   "Check if GPU profiling is enabled")
        .def_static("get_last_metrics", &PyGPUProfiling::get_last_metrics,
                   "Get last profiling metrics (H2D/Kernel/D2H times)");
    
    // GPU Batch Processing
    gpu.def("batch_i32", &py_fwht_batch_i32_cuda,
            py::arg("data"), py::arg("n"), py::arg("batch_size"),
            "Batch WHT for int32 on GPU (data must be flat array of n * batch_size)");
    gpu.def("batch_f64", &py_fwht_batch_f64_cuda,
            py::arg("data"), py::arg("n"), py::arg("batch_size"),
            "Batch WHT for float64 on GPU (data must be flat array of n * batch_size)");
    gpu.def("batch_f32", &py_fwht_batch_f32_cuda,
            py::arg("data"), py::arg("n"), py::arg("batch_size"),
            "Batch WHT for float32 on GPU (data must be flat array of n * batch_size)");
    gpu.def("batch_f16", &py_fwht_batch_f16_cuda,
            py::arg("data"), py::arg("n"), py::arg("batch_size"),
            "Batch WHT for float16 on GPU (data must be flat array of n * batch_size). "
            "Uses Tensor Cores on compute capability 8.0 to 9.x for n = 256 to 32768; "
            "otherwise it runs in float32 and converts back");
    
    #if defined(PYFWHT_HAS_DLPACK)
    // DLPack-based zero-copy batch processing
    gpu.def("batch_f64_dlpack", &py_fwht_batch_f64_dlpack,
            py::arg("dlpack_tensor"), py::arg("n"), py::arg("batch_size"),
            "Zero-copy batch WHT for float64 via DLPack (PyTorch/CuPy/JAX tensors on GPU)");
    gpu.def("batch_i32_dlpack", &py_fwht_batch_i32_dlpack,
            py::arg("dlpack_tensor"), py::arg("n"), py::arg("batch_size"),
            "Zero-copy batch WHT for int32 via DLPack (PyTorch/CuPy/JAX tensors on GPU)");
    gpu.def("batch_f32_dlpack", &py_fwht_batch_f32_dlpack,
            py::arg("dlpack_tensor"), py::arg("n"), py::arg("batch_size"),
            "Zero-copy batch WHT for float32 via DLPack (PyTorch/CuPy/JAX tensors on GPU)");
    gpu.def("batch_f16_dlpack", &py_fwht_batch_f16_dlpack,
            py::arg("dlpack_tensor"), py::arg("n"), py::arg("batch_size"),
            "Zero-copy batch WHT for float16 via DLPack (PyTorch/CuPy/JAX tensors on GPU). "
            "Uses Tensor Cores on compute capability 8.0 to 9.x for n = 256 to 32768; "
            "otherwise it runs in float32 and converts back");
    #endif
    
    // GPU Context
    py::class_<PyGPUContext>(gpu, "Context", "Persistent GPU context for repeated transforms")
        .def(py::init<size_t, size_t>(), py::arg("max_n"), py::arg("max_batch_size"),
             "Create GPU context with bounded, lazily allocated device buffers")
        .def("compute_i32", &PyGPUContext::compute_i32,
             py::arg("data"), py::arg("n"), py::arg("batch_size"),
             "Compute WHT using context (int32)")
        .def("compute_f64", &PyGPUContext::compute_f64,
             py::arg("data"), py::arg("n"), py::arg("batch_size"),
             "Compute WHT using context (float64)")
        .def("close", &PyGPUContext::close,
             "Close context and release GPU resources");
    
    // GPU Toggles
    py::class_<PyGPUToggles>(gpu, "Toggles", "GPU kernel configuration and toggles")
        .def_static("set_multi_shuffle", &PyGPUToggles::set_multi_shuffle, py::arg("enable"),
                   "Enable multi-element warp-shuffle kernel (32 < N ≤ 512, experimental)")
        .def_static("multi_shuffle_enabled", &PyGPUToggles::multi_shuffle_enabled,
                   "Check if multi-shuffle kernel is enabled")
        .def_static("set_block_size", &PyGPUToggles::set_block_size, py::arg("block_size"),
                   "Set CUDA block size (power-of-2 in [1, 1024], or 0 for auto)")
        .def_static("get_block_size", &PyGPUToggles::get_block_size,
                   "Get current CUDA block size configuration");
#endif
}
