#include "fwht.h"

// This benchmark has two independent halves: a host comparison against sboxU and
// a LibFWHT-only CUDA characterization. Building with neither leaves nothing to
// measure, so say so rather than emitting a wall of unused-function warnings.
#if !defined(WITH_SBOXU) && !defined(USE_CUDA)
#error "define WITH_SBOXU (host comparison) and/or USE_CUDA (GPU benchmark)"
#endif
// sboxU is needed only by host mode. GPU mode validates against LibFWHT's
// own forced-CPU result, so a GPU-only build does not require sboxU.
#ifdef WITH_SBOXU
#include "statistics/linear.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef SBOXU_GIT_COMMIT
#define SBOXU_GIT_COMMIT "unknown"
#endif

enum class BenchmarkMode {
    Host,
    Gpu,
};

enum class HostStrategy {
    Auto,
    Cpu,
    Openmp,
};

struct Options {
    BenchmarkMode mode = BenchmarkMode::Host;
    HostStrategy host_strategy = HostStrategy::Auto;
    unsigned int min_exp = 10;
    unsigned int max_exp = 27;
    unsigned int check_max_exp = 13;
    unsigned int check_trials = 6;
    unsigned int threads = 0;
    size_t batch_size = 0;
    size_t iterations = 0;
    unsigned int samples = 10;
    double min_sample_seconds = 0.05;
    uint64_t seed = 1234567;
    std::string csv_path;
};

struct TimingSummary {
    double median_s;
    double min_s;
    double max_s;
};

struct HostResult {
    size_t n;
    size_t iterations;
    unsigned int samples;
    unsigned int sboxu_first_samples;
    size_t batch_size;
    unsigned int threads;
    HostStrategy strategy;
    TimingSummary sboxu;
    TimingSummary libfwht;
    TimingSummary speed_ratio;
};

struct GpuResult {
    size_t n;
    size_t iterations;
    unsigned int samples;
    TimingSummary h2d;
    TimingSummary kernel;
    TimingSummary d2h;
    TimingSummary end_to_end;
};

#ifdef WITH_SBOXU
// Keeps the host comparison's return values observable so neither library's
// batch call can be optimized away. The GPU path validates its own output and
// needs no sink.
static volatile int64_t g_result_sink = 0;
#endif

[[noreturn]] static void die(const char* message) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(EXIT_FAILURE);
}

[[noreturn]] static void die_status(const char* operation, fwht_status_t status) {
    std::fprintf(stderr, "%s failed: %s\n", operation, fwht_error_string(status));
    std::exit(EXIT_FAILURE);
}

#ifdef WITH_SBOXU
static double seconds_between(std::chrono::steady_clock::time_point start,
                              std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}
#endif  // WITH_SBOXU

static TimingSummary summarize_samples(std::vector<double> values) {
    if (values.empty()) {
        die("cannot summarize an empty timing sample set");
    }

    std::sort(values.begin(), values.end());
    const size_t midpoint = values.size() / 2u;
    const double median = values.size() % 2u == 0u
                              ? (values[midpoint - 1u] + values[midpoint]) / 2.0
                              : values[midpoint];
    return TimingSummary{median, values.front(), values.back()};
}

static size_t size_from_exponent(unsigned int exponent) {
    if (exponent >= sizeof(size_t) * 8u) {
        die("size exponent does not fit in size_t");
    }
    return size_t(1) << exponent;
}

static std::vector<uint8_t> random_bool_table(size_t n, std::mt19937_64& rng) {
    std::bernoulli_distribution distribution(0.5);
    std::vector<uint8_t> table(n);
    for (size_t index = 0; index < n; ++index) {
        table[index] = distribution(rng) ? 1u : 0u;
    }
    return table;
}

#ifdef WITH_SBOXU
static cpp_S_box truth_table_to_sbox(const std::vector<uint8_t>& table,
                                     unsigned int input_bits) {
    std::vector<BinWord> lookup_table(table.size());
    for (size_t index = 0; index < table.size(); ++index) {
        lookup_table[index] = static_cast<BinWord>(table[index]);
    }
    return cpp_S_box(lookup_table, input_bits, 1);
}

#endif  // WITH_SBOXU
static std::vector<int32_t> libfwht_walsh_transform(const std::vector<uint8_t>& table) {
    std::vector<int32_t> spectrum(table.size(), 1);
    for (size_t index = 0; index < table.size(); ++index) {
        if (table[index] != 0u) {
            spectrum[index] = -1;
        }
    }

    const fwht_status_t status =
        fwht_i32_backend(spectrum.data(), spectrum.size(), FWHT_BACKEND_CPU);
    if (status != FWHT_SUCCESS) {
        die_status("fwht_i32_backend(FWHT_BACKEND_CPU)", status);
    }
    return spectrum;
}

#ifdef WITH_SBOXU
static void require_matching_spectra(const std::vector<Integer>& sboxu_spectrum,
                                     const std::vector<int32_t>& libfwht_spectrum,
                                     size_t n,
                                     unsigned int trial) {
    if (sboxu_spectrum.size() != libfwht_spectrum.size()) {
        die("output length mismatch between sboxU and LibFWHT");
    }

    for (size_t index = 0; index < n; ++index) {
        if (sboxu_spectrum[index] != static_cast<Integer>(libfwht_spectrum[index])) {
            std::fprintf(stderr,
                         "spectrum mismatch at n=%zu trial=%u index=%zu: sboxU=%lld LibFWHT=%d\n",
                         n,
                         trial,
                         index,
                         static_cast<long long>(sboxu_spectrum[index]),
                         static_cast<int>(libfwht_spectrum[index]));
            std::exit(EXIT_FAILURE);
        }
    }
}

static void check_correctness(const Options& options, std::mt19937_64& rng) {
    const unsigned int max_exp = std::max(1u, options.check_max_exp);
    std::printf("[check] sboxU cpp_walsh_transform vs LibFWHT CPU through 2^%u (%u trials/size)\n",
                max_exp,
                options.check_trials);

    for (unsigned int exponent = 1; exponent <= max_exp; ++exponent) {
        const size_t n = size_from_exponent(exponent);
        for (unsigned int trial = 0; trial < options.check_trials; ++trial) {
            const std::vector<uint8_t> table = random_bool_table(n, rng);
            const cpp_S_box sbox = truth_table_to_sbox(table, exponent);
            const std::vector<Integer> sboxu_spectrum = cpp_walsh_transform(sbox);
            const std::vector<int32_t> libfwht_spectrum = libfwht_walsh_transform(table);
            require_matching_spectra(sboxu_spectrum, libfwht_spectrum, n, trial);
        }
    }

    std::printf("[ok] all scalar spectra match exactly.\n");
}

#endif  // WITH_SBOXU
#ifdef WITH_SBOXU
static unsigned int available_threads(void) {
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    return threads > 0 ? static_cast<unsigned int>(threads) : 1u;
#else
    return 1u;
#endif
}
#endif  // WITH_SBOXU

static bool openmp_available(void) {
    return fwht_has_openmp();
}

#ifdef WITH_SBOXU
static const char* strategy_name(HostStrategy strategy) {
    switch (strategy) {
        case HostStrategy::Cpu:
            return "cpu";
        case HostStrategy::Openmp:
            return "openmp-batch";
        case HostStrategy::Auto:
            return "auto";
        default:
            return "unknown";
    }
}
#endif  // WITH_SBOXU

#ifdef WITH_SBOXU
static HostStrategy select_host_strategy(const Options& options, size_t n) {
    if (options.host_strategy == HostStrategy::Cpu) {
        return HostStrategy::Cpu;
    }
    if (options.host_strategy == HostStrategy::Openmp) {
        if (!openmp_available()) {
            die("--host-strategy openmp requires an OpenMP-enabled LibFWHT build");
        }
        return HostStrategy::Openmp;
    }

    if (!openmp_available()) {
        return HostStrategy::Cpu;
    }

    const fwht_backend_t recommendation = fwht_recommend_backend(n);
    return recommendation == FWHT_BACKEND_CPU || recommendation == FWHT_BACKEND_CPU_SAFE
               ? HostStrategy::Cpu
               : HostStrategy::Openmp;
}
#endif  // WITH_SBOXU

static size_t calibrate_iterations(double first_pilot_s,
                                   double second_pilot_s,
                                   double min_sample_seconds) {
    const double fastest_pilot_s = std::min(first_pilot_s, second_pilot_s);
    if (!std::isfinite(fastest_pilot_s) || fastest_pilot_s <= 0.0) {
        die("invalid timing calibration");
    }

    const long double iterations = std::ceil(
        static_cast<long double>(min_sample_seconds) / static_cast<long double>(fastest_pilot_s));
    if (iterations > static_cast<long double>(std::numeric_limits<size_t>::max())) {
        die("calibrated iteration count does not fit in size_t");
    }
    return std::max<size_t>(1u, static_cast<size_t>(iterations));
}

#ifdef WITH_SBOXU
static uint64_t saturating_multiply(uint64_t left, uint64_t right) {
    if (left == 0u || right == 0u) {
        return 0u;
    }
    if (left > std::numeric_limits<uint64_t>::max() / right) {
        return std::numeric_limits<uint64_t>::max();
    }
    return left * right;
}

static double bytes_to_gib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

static void print_host_memory_estimate(size_t n, size_t batch_size) {
    const uint64_t sboxu_bytes = saturating_multiply(
        static_cast<uint64_t>(n),
        8u * static_cast<uint64_t>(batch_size + 1u));
    const uint64_t libfwht_bytes = saturating_multiply(
        static_cast<uint64_t>(n),
        4u * static_cast<uint64_t>(batch_size + 1u));

    std::printf("  estimated peak temporary memory: sboxU %.2f GiB, LibFWHT %.2f GiB\n",
                bytes_to_gib(sboxu_bytes),
                bytes_to_gib(libfwht_bytes));
}
#endif  // WITH_SBOXU

#ifdef WITH_SBOXU
static int64_t run_sboxu_batch(const cpp_S_box& sbox,
                                size_t n,
                                size_t iterations,
                                size_t batch_size,
                                unsigned int threads,
                                HostStrategy strategy) {
    int64_t checksum = 0;

    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        if (strategy == HostStrategy::Openmp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : checksum)
            for (long long lane = 0; lane < static_cast<long long>(batch_size); ++lane) {
                const std::vector<Integer> spectrum = cpp_walsh_transform(sbox);
                checksum += spectrum[(iteration + static_cast<size_t>(lane)) & (n - 1u)];
            }
#else
            die("OpenMP batch strategy requested without OpenMP support");
#endif
        } else {
            for (size_t lane = 0; lane < batch_size; ++lane) {
                const std::vector<Integer> spectrum = cpp_walsh_transform(sbox);
                checksum += spectrum[(iteration + lane) & (n - 1u)];
            }
        }
    }

    return checksum;
}

static int64_t run_libfwht_batch(const std::vector<uint8_t>& table,
                                 size_t n,
                                 size_t iterations,
                                 size_t batch_size,
                                 unsigned int threads,
                                 HostStrategy strategy) {
    std::atomic<int> error_code(FWHT_SUCCESS);
    int64_t checksum = 0;

    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        if (strategy == HostStrategy::Openmp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : checksum)
            for (long long lane = 0; lane < static_cast<long long>(batch_size); ++lane) {
                std::vector<int32_t> spectrum(n, 1);
                for (size_t index = 0; index < n; ++index) {
                    if (table[index] != 0u) {
                        spectrum[index] = -1;
                    }
                }
                const fwht_status_t status =
                    fwht_i32_backend(spectrum.data(), n, FWHT_BACKEND_CPU);
                if (status != FWHT_SUCCESS) {
                    error_code.store(static_cast<int>(status));
                } else {
                    checksum += spectrum[(iteration + static_cast<size_t>(lane)) & (n - 1u)];
                }
            }
#else
            die("OpenMP batch strategy requested without OpenMP support");
#endif
        } else {
            for (size_t lane = 0; lane < batch_size; ++lane) {
                std::vector<int32_t> spectrum(n, 1);
                for (size_t index = 0; index < n; ++index) {
                    if (table[index] != 0u) {
                        spectrum[index] = -1;
                    }
                }
                const fwht_status_t status =
                    fwht_i32_backend(spectrum.data(), n, FWHT_BACKEND_CPU);
                if (status != FWHT_SUCCESS) {
                    error_code.store(static_cast<int>(status));
                    break;
                }
                checksum += spectrum[(iteration + lane) & (n - 1u)];
            }
        }
    }

    const fwht_status_t status = static_cast<fwht_status_t>(error_code.load());
    if (status != FWHT_SUCCESS) {
        die_status("LibFWHT host batch transform", status);
    }
    return checksum;
}

static HostResult benchmark_host(size_t n,
                                 unsigned int exponent,
                                 const Options& options,
                                 std::mt19937_64& rng) {
    const HostStrategy strategy = select_host_strategy(options, n);
    const unsigned int threads = strategy == HostStrategy::Openmp
                                     ? (options.threads == 0u ? available_threads() : options.threads)
                                     : 1u;
    const size_t batch_size = options.batch_size != 0u
                                  ? options.batch_size
                                  : (strategy == HostStrategy::Openmp ? threads : 1u);
    const std::vector<uint8_t> table = random_bool_table(n, rng);
    const cpp_S_box sbox = truth_table_to_sbox(table, exponent);

    const std::vector<Integer> sboxu_reference = cpp_walsh_transform(sbox);
    const std::vector<int32_t> libfwht_reference = libfwht_walsh_transform(table);
    require_matching_spectra(sboxu_reference, libfwht_reference, n, 0u);

    g_result_sink ^= run_sboxu_batch(sbox, n, 1u, batch_size, threads, strategy);
    g_result_sink ^= run_libfwht_batch(table, n, 1u, batch_size, threads, strategy);

    const auto sboxu_pilot_start = std::chrono::steady_clock::now();
    g_result_sink ^= run_sboxu_batch(sbox, n, 1u, batch_size, threads, strategy);
    const double sboxu_pilot_s = seconds_between(sboxu_pilot_start, std::chrono::steady_clock::now());
    const auto libfwht_pilot_start = std::chrono::steady_clock::now();
    g_result_sink ^= run_libfwht_batch(table, n, 1u, batch_size, threads, strategy);
    const double libfwht_pilot_s =
        seconds_between(libfwht_pilot_start, std::chrono::steady_clock::now());
    const size_t iterations = options.iterations == 0u
                                  ? calibrate_iterations(sboxu_pilot_s,
                                                         libfwht_pilot_s,
                                                         options.min_sample_seconds)
                                  : options.iterations;

    std::printf("[host] n=%zu (2^%u), strategy=%s, threads=%u, batch=%zu, "
                "samples=%u, batches/sample=%zu\n",
                n,
                exponent,
                strategy_name(strategy),
                threads,
                batch_size,
                options.samples,
                iterations);
    print_host_memory_estimate(n, batch_size);

    std::vector<double> sboxu_samples;
    std::vector<double> libfwht_samples;
    std::vector<double> speed_ratios;
    sboxu_samples.reserve(options.samples);
    libfwht_samples.reserve(options.samples);
    speed_ratios.reserve(options.samples);

    for (unsigned int sample = 0; sample < options.samples; ++sample) {
        const bool sboxu_first = sample % 2u == 0u;
        double sboxu_seconds = 0.0;
        double libfwht_seconds = 0.0;

        if (sboxu_first) {
            const auto sboxu_start = std::chrono::steady_clock::now();
            g_result_sink ^= run_sboxu_batch(sbox, n, iterations, batch_size, threads, strategy);
            sboxu_seconds = seconds_between(sboxu_start, std::chrono::steady_clock::now());
            const auto libfwht_start = std::chrono::steady_clock::now();
            g_result_sink ^= run_libfwht_batch(table, n, iterations, batch_size, threads, strategy);
            libfwht_seconds = seconds_between(libfwht_start, std::chrono::steady_clock::now());
        } else {
            const auto libfwht_start = std::chrono::steady_clock::now();
            g_result_sink ^= run_libfwht_batch(table, n, iterations, batch_size, threads, strategy);
            libfwht_seconds = seconds_between(libfwht_start, std::chrono::steady_clock::now());
            const auto sboxu_start = std::chrono::steady_clock::now();
            g_result_sink ^= run_sboxu_batch(sbox, n, iterations, batch_size, threads, strategy);
            sboxu_seconds = seconds_between(sboxu_start, std::chrono::steady_clock::now());
        }

        sboxu_samples.push_back(sboxu_seconds);
        libfwht_samples.push_back(libfwht_seconds);
        speed_ratios.push_back(sboxu_seconds / libfwht_seconds);
    }

    return HostResult{n,
                      iterations,
                      options.samples,
                      options.samples / 2u,
                      batch_size,
                      threads,
                      strategy,
                      summarize_samples(sboxu_samples),
                      summarize_samples(libfwht_samples),
                      summarize_samples(speed_ratios)};
}

static void display_host_result(const HostResult& result) {
    const double transform_count = static_cast<double>(result.iterations * result.batch_size);
    const double sboxu_median_us = 1e6 * result.sboxu.median_s / transform_count;
    const double sboxu_min_us = 1e6 * result.sboxu.min_s / transform_count;
    const double sboxu_max_us = 1e6 * result.sboxu.max_s / transform_count;
    const double libfwht_median_us = 1e6 * result.libfwht.median_s / transform_count;
    const double libfwht_min_us = 1e6 * result.libfwht.min_s / transform_count;
    const double libfwht_max_us = 1e6 * result.libfwht.max_s / transform_count;

    std::printf("  sboxU cpp_walsh_transform median: %.3f us/transform [%.3f, %.3f]\n",
                sboxu_median_us,
                sboxu_min_us,
                sboxu_max_us);
    std::printf("  LibFWHT %s median: %.3f us/transform [%.3f, %.3f]\n",
                strategy_name(result.strategy),
                libfwht_median_us,
                libfwht_min_us,
                libfwht_max_us);
    std::printf("  LibFWHT / sboxU paired throughput median: %.2fx [%.2fx, %.2fx]\n",
                result.speed_ratio.median_s,
                result.speed_ratio.min_s,
                result.speed_ratio.max_s);
}

static void write_host_csv(const std::vector<HostResult>& results, const std::string& path) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "failed to open %s for writing\n", path.c_str());
        return;
    }

    file << std::setprecision(17);
    file << "n,log2_n,batches_per_sample,samples,sboxu_first_samples,batch_size,threads,"
            "host_strategy,timing_method,"
            "sboxu_batch_median_s,sboxu_batch_min_s,sboxu_batch_max_s,"
            "libfwht_batch_median_s,libfwht_batch_min_s,libfwht_batch_max_s,"
            "sboxu_median_us_per_transform,libfwht_median_us_per_transform,"
            "libfwht_speed_ratio_median,libfwht_speed_ratio_min,libfwht_speed_ratio_max,"
            "sboxu_commit,correctness,"
            "gpu_name,gpu_compute_capability,gpu_memory_mib,cuda_driver_version,cuda_runtime_version\n";
    for (const HostResult& result : results) {
        const double transform_count = static_cast<double>(result.iterations * result.batch_size);
        file << result.n << ','
             << __builtin_ctzl(result.n) << ','
             << result.iterations << ','
             << result.samples << ','
             << result.sboxu_first_samples << ','
             << result.batch_size << ','
             << result.threads << ','
             << strategy_name(result.strategy) << ','
             << "alternating-paired-median" << ','
             << result.sboxu.median_s << ','
             << result.sboxu.min_s << ','
             << result.sboxu.max_s << ','
             << result.libfwht.median_s << ','
             << result.libfwht.min_s << ','
             << result.libfwht.max_s << ','
             << (1e6 * result.sboxu.median_s / transform_count) << ','
             << (1e6 * result.libfwht.median_s / transform_count) << ','
             << result.speed_ratio.median_s << ','
             << result.speed_ratio.min_s << ','
             << result.speed_ratio.max_s << ','
             << SBOXU_GIT_COMMIT << ",PASS\n";
    }
}

#endif  // WITH_SBOXU

#ifdef USE_CUDA
struct GpuTimingTotals {
    double h2d_s;
    double kernel_s;
    double d2h_s;
    double end_to_end_s;
};

static double time_gpu_kernel_sample(int32_t* device_data,
                                     const std::vector<int32_t>& seed,
                                     size_t bytes,
                                     size_t n,
                                     size_t iterations) {
    double kernel_total_s = 0.0;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        fwht_status_t status = fwht_gpu_memcpy_h2d(device_data, seed.data(), bytes);
        if (status != FWHT_SUCCESS) {
            die_status("GPU input reset", status);
        }
        status = fwht_batch_i32_cuda_device(device_data, n, 1u);
        if (status != FWHT_SUCCESS) {
            die_status("fwht_batch_i32_cuda_device", status);
        }
        const fwht_gpu_metrics_t metrics = fwht_gpu_get_last_metrics();
        if (!metrics.valid || !std::isfinite(metrics.kernel_ms) || metrics.kernel_ms < 0.0) {
            die("GPU kernel timing is unavailable");
        }
        kernel_total_s += metrics.kernel_ms * 1e-3;
    }
    return kernel_total_s;
}

static GpuTimingTotals time_gpu_end_to_end_sample(fwht_gpu_context_t* context,
                                                  const std::vector<int32_t>& seed,
                                                  std::vector<int32_t>& host_work,
                                                  size_t n,
                                                  size_t iterations) {
    GpuTimingTotals totals = {0.0, 0.0, 0.0, 0.0};
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        host_work = seed;
        const fwht_status_t status =
            fwht_gpu_context_compute_i32(context, host_work.data(), n, 1u);
        if (status != FWHT_SUCCESS) {
            die_status("fwht_gpu_context_compute_i32", status);
        }

        const fwht_gpu_metrics_t metrics = fwht_gpu_get_last_metrics();
        if (!metrics.valid || !std::isfinite(metrics.h2d_ms) ||
            !std::isfinite(metrics.kernel_ms) || !std::isfinite(metrics.d2h_ms) ||
            metrics.h2d_ms < 0.0 || metrics.kernel_ms < 0.0 || metrics.d2h_ms < 0.0) {
            die("GPU transfer timing is unavailable");
        }

        const double h2d_s = metrics.h2d_ms * 1e-3;
        const double kernel_s = metrics.kernel_ms * 1e-3;
        const double d2h_s = metrics.d2h_ms * 1e-3;
        totals.h2d_s += h2d_s;
        totals.kernel_s += kernel_s;
        totals.d2h_s += d2h_s;
        totals.end_to_end_s += h2d_s + kernel_s + d2h_s;
    }
    return totals;
}
#endif

static GpuResult benchmark_gpu(size_t n,
                               const Options& options,
                               std::mt19937_64& rng) {
#ifdef USE_CUDA
    const std::vector<uint8_t> table = random_bool_table(n, rng);
    const std::vector<int32_t> seed = [&table]() {
        std::vector<int32_t> values(table.size(), 1);
        for (size_t index = 0; index < table.size(); ++index) {
            if (table[index] != 0u) {
                values[index] = -1;
            }
        }
        return values;
    }();
    const std::vector<int32_t> cpu_reference = libfwht_walsh_transform(table);
    std::vector<int32_t> host_work = seed;
    const size_t bytes = n * sizeof(int32_t);
    int32_t* device_data = NULL;

    if (fwht_gpu_device_alloc(reinterpret_cast<void**>(&device_data), bytes) != FWHT_SUCCESS) {
        die("unable to allocate the GPU benchmark buffer");
    }
    if (fwht_gpu_set_profiling(true) != FWHT_SUCCESS) {
        fwht_gpu_device_free(device_data);
        die("unable to enable GPU profiling");
    }

    fwht_gpu_context_t* end_to_end_context = fwht_gpu_context_create(n, 1u);
    if (end_to_end_context == NULL) {
        fwht_gpu_device_free(device_data);
        die("unable to create the GPU end-to-end benchmark context");
    }

    fwht_status_t status =
        fwht_gpu_context_compute_i32(end_to_end_context, host_work.data(), n, 1u);
    if (status != FWHT_SUCCESS) {
        fwht_gpu_context_destroy(end_to_end_context);
        fwht_gpu_device_free(device_data);
        die_status("GPU warmup", status);
    }
    if (host_work != cpu_reference) {
        fwht_gpu_context_destroy(end_to_end_context);
        fwht_gpu_device_free(device_data);
        die("GPU result differs from LibFWHT's forced CPU result");
    }

    status = fwht_gpu_memcpy_h2d(device_data, seed.data(), bytes);
    if (status == FWHT_SUCCESS) {
        status = fwht_batch_i32_cuda_device(device_data, n, 1u);
    }
    if (status != FWHT_SUCCESS) {
        fwht_gpu_context_destroy(end_to_end_context);
        fwht_gpu_device_free(device_data);
        die_status("GPU kernel warmup", status);
    }

    const double kernel_pilot_s = time_gpu_kernel_sample(device_data, seed, bytes, n, 1u);
    const GpuTimingTotals end_to_end_pilot =
        time_gpu_end_to_end_sample(end_to_end_context, seed, host_work, n, 1u);
    const size_t iterations = options.iterations == 0u
                                  ? calibrate_iterations(kernel_pilot_s,
                                                         end_to_end_pilot.end_to_end_s,
                                                         options.min_sample_seconds)
                                  : options.iterations;
    std::vector<double> h2d_samples;
    std::vector<double> kernel_samples;
    std::vector<double> d2h_samples;
    std::vector<double> end_to_end_samples;
    h2d_samples.reserve(options.samples);
    kernel_samples.reserve(options.samples);
    d2h_samples.reserve(options.samples);
    end_to_end_samples.reserve(options.samples);
    for (unsigned int sample = 0; sample < options.samples; ++sample) {
        double kernel_s = 0.0;
        GpuTimingTotals end_to_end = {0.0, 0.0, 0.0, 0.0};
        if (sample % 2u == 0u) {
            kernel_s = time_gpu_kernel_sample(device_data, seed, bytes, n, iterations);
            end_to_end = time_gpu_end_to_end_sample(
                end_to_end_context, seed, host_work, n, iterations);
        } else {
            end_to_end = time_gpu_end_to_end_sample(
                end_to_end_context, seed, host_work, n, iterations);
            kernel_s = time_gpu_kernel_sample(device_data, seed, bytes, n, iterations);
        }
        h2d_samples.push_back(end_to_end.h2d_s);
        kernel_samples.push_back(kernel_s);
        d2h_samples.push_back(end_to_end.d2h_s);
        end_to_end_samples.push_back(end_to_end.end_to_end_s);
    }

    fwht_gpu_context_destroy(end_to_end_context);
    fwht_gpu_device_free(device_data);
    return GpuResult{n,
                     iterations,
                     options.samples,
                     summarize_samples(h2d_samples),
                     summarize_samples(kernel_samples),
                     summarize_samples(d2h_samples),
                     summarize_samples(end_to_end_samples)};
#else
    (void)n;
    (void)options;
    (void)rng;
    die("LibFWHT was built without CUDA support");
#endif
}

static void display_gpu_result(const GpuResult& result) {
    const double h2d_median_us = 1e6 * result.h2d.median_s / result.iterations;
    const double kernel_median_us = 1e6 * result.kernel.median_s / result.iterations;
    const double d2h_median_us = 1e6 * result.d2h.median_s / result.iterations;
    const double end_to_end_median_us =
        1e6 * result.end_to_end.median_s / result.iterations;
    const double end_to_end_min_us = 1e6 * result.end_to_end.min_s / result.iterations;
    const double end_to_end_max_us = 1e6 * result.end_to_end.max_s / result.iterations;
    std::printf("[gpu] n=%zu (2^%u), samples=%u, transforms/sample=%zu\n",
                result.n,
                static_cast<unsigned int>(__builtin_ctzl(result.n)),
                result.samples,
                result.iterations);
    std::printf("  device kernel median: %.3f us/transform\n", kernel_median_us);
    std::printf("  H2D/kernel/D2H/e2e median: %.3f / %.3f / %.3f / %.3f us/transform "
                "[e2e %.3f, %.3f]\n",
                h2d_median_us,
                kernel_median_us,
                d2h_median_us,
                end_to_end_median_us,
                end_to_end_min_us,
                end_to_end_max_us);
}


#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

struct DeviceIdentity {
    std::string name = "unknown";
    std::string compute_capability = "unknown";
    std::string memory_mib = "unknown";
    std::string driver_version = "unknown";
    std::string runtime_version = "unknown";
};

// Recorded into every CSV row so a result can always be traced to the machine
// that produced it.
static DeviceIdentity probe_device_identity() {
    DeviceIdentity identity;
#ifdef USE_CUDA
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return identity;
    }
    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        identity.name = properties.name;
        identity.compute_capability =
            std::to_string(properties.major) + "." + std::to_string(properties.minor);
        identity.memory_mib = std::to_string(properties.totalGlobalMem / (1024ull * 1024ull));
    }
    int driver = 0;
    if (cudaDriverGetVersion(&driver) == cudaSuccess) {
        identity.driver_version = std::to_string(driver);
    }
    int runtime = 0;
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) {
        identity.runtime_version = std::to_string(runtime);
    }
#endif
    return identity;
}

static void write_gpu_csv(const std::vector<GpuResult>& results, const std::string& path) {
    const DeviceIdentity identity = probe_device_identity();
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "failed to open %s for writing\n", path.c_str());
        return;
    }

    file << std::setprecision(17);
        file << "n,log2_n,transforms_per_sample,samples,timing_method,"
            "libfwht_gpu_h2d_median_s,libfwht_gpu_h2d_min_s,libfwht_gpu_h2d_max_s,"
            "libfwht_gpu_kernel_median_s,libfwht_gpu_kernel_min_s,libfwht_gpu_kernel_max_s,"
            "libfwht_gpu_d2h_median_s,libfwht_gpu_d2h_min_s,libfwht_gpu_d2h_max_s,"
            "libfwht_gpu_end_to_end_median_s,libfwht_gpu_end_to_end_min_s,"
            "libfwht_gpu_end_to_end_max_s,"
            "libfwht_gpu_h2d_median_us_per_transform,"
            "libfwht_gpu_kernel_median_us_per_transform,"
            "libfwht_gpu_d2h_median_us_per_transform,"
            "libfwht_gpu_end_to_end_median_us_per_transform,"
            "sboxu_commit,correctness,"
            "gpu_name,gpu_compute_capability,gpu_memory_mib,cuda_driver_version,cuda_runtime_version\n";
    for (const GpuResult& result : results) {
        file << result.n << ','
             << __builtin_ctzl(result.n) << ','
             << result.iterations << ','
             << result.samples << ','
             << "independent-cuda-event-metrics-median" << ','
             << result.h2d.median_s << ','
             << result.h2d.min_s << ','
             << result.h2d.max_s << ','
             << result.kernel.median_s << ','
             << result.kernel.min_s << ','
             << result.kernel.max_s << ','
             << result.d2h.median_s << ','
             << result.d2h.min_s << ','
             << result.d2h.max_s << ','
             << result.end_to_end.median_s << ','
             << result.end_to_end.min_s << ','
             << result.end_to_end.max_s << ','
             << (1e6 * result.h2d.median_s / result.iterations) << ','
             << (1e6 * result.kernel.median_s / result.iterations) << ','
             << (1e6 * result.d2h.median_s / result.iterations) << ','
             << (1e6 * result.end_to_end.median_s / result.iterations) << ','
             << SBOXU_GIT_COMMIT << ",PASS,"
             << identity.name << ','
             << identity.compute_capability << ','
             << identity.memory_mib << ','
             << identity.driver_version << ','
             << identity.runtime_version << "\n";
    }
}

static unsigned int parse_unsigned(const char* value, const char* option) {
    char* end = NULL;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (value[0] == '\0' || *end != '\0' || parsed > UINT32_MAX) {
        std::fprintf(stderr, "invalid value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<unsigned int>(parsed);
}

static uint64_t parse_u64(const char* value, const char* option) {
    char* end = NULL;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (value[0] == '\0' || *end != '\0') {
        std::fprintf(stderr, "invalid value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<uint64_t>(parsed);
}

static double parse_positive_double(const char* value, const char* option) {
    char* end = NULL;
    const double parsed = std::strtod(value, &end);
    if (value[0] == '\0' || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) {
        std::fprintf(stderr, "invalid positive value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return parsed;
}

static void print_usage(const char* program) {
    std::printf("Usage: %s [options]\n", program);
    std::printf("  --mode host|gpu                  host compares sboxU and LibFWHT; gpu records LibFWHT CUDA timings\n");
    std::printf("  --host-strategy auto|cpu|openmp  host execution strategy (default: auto)\n");
    std::printf("  --threads N                      OpenMP worker count; 0 uses the runtime default\n");
    std::printf("  --batch N                        WHTs per host batch; 0 uses 1 or the worker count\n");
    std::printf("  --min-exp N                      minimum transform exponent (default: 10)\n");
    std::printf("  --max-exp N                      maximum transform exponent (default: 27)\n");
    std::printf("  --iters N                        batches/kernels per sample; 0 calibrates automatically\n");
    std::printf("  --samples N                      host paired or GPU independent timing samples (default: 10)\n");
    std::printf("  --min-sample-ms N                timing target when --iters=0 (default: 50)\n");
    std::printf("  --seed N                         random truth-table seed (default: 1234567)\n");
    std::printf("  --check-max-exp N                exact-check upper exponent (default: 13)\n");
    std::printf("  --check-trials N                 randomized checks per size (default: 6)\n");
    std::printf("  --csv PATH                       output CSV path\n");
    std::printf("  --help                           show this message\n");
}

static Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        if (argument == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        }
        if (index + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argument.c_str());
            std::exit(EXIT_FAILURE);
        }

        const char* value = argv[++index];
        if (argument == "--mode") {
            if (std::string(value) == "host") {
                options.mode = BenchmarkMode::Host;
            } else if (std::string(value) == "gpu") {
                options.mode = BenchmarkMode::Gpu;
            } else {
                die("--mode must be host or gpu");
            }
        } else if (argument == "--host-strategy") {
            if (std::string(value) == "auto") {
                options.host_strategy = HostStrategy::Auto;
            } else if (std::string(value) == "cpu") {
                options.host_strategy = HostStrategy::Cpu;
            } else if (std::string(value) == "openmp") {
                options.host_strategy = HostStrategy::Openmp;
            } else {
                die("--host-strategy must be auto, cpu, or openmp");
            }
        } else if (argument == "--min-exp") {
            options.min_exp = parse_unsigned(value, "--min-exp");
        } else if (argument == "--max-exp") {
            options.max_exp = parse_unsigned(value, "--max-exp");
        } else if (argument == "--iters") {
            options.iterations = parse_u64(value, "--iters");
        } else if (argument == "--samples") {
            options.samples = parse_unsigned(value, "--samples");
        } else if (argument == "--min-sample-ms") {
            options.min_sample_seconds = parse_positive_double(value, "--min-sample-ms") * 1e-3;
        } else if (argument == "--threads") {
            options.threads = parse_unsigned(value, "--threads");
        } else if (argument == "--batch") {
            options.batch_size = parse_u64(value, "--batch");
        } else if (argument == "--seed") {
            options.seed = parse_u64(value, "--seed");
        } else if (argument == "--check-max-exp") {
            options.check_max_exp = parse_unsigned(value, "--check-max-exp");
        } else if (argument == "--check-trials") {
            options.check_trials = parse_unsigned(value, "--check-trials");
        } else if (argument == "--csv") {
            options.csv_path = value;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argument.c_str());
            std::exit(EXIT_FAILURE);
        }
    }

    if (options.min_exp > options.max_exp) {
        die("--min-exp must not exceed --max-exp");
    }
    if (options.max_exp >= sizeof(size_t) * 8u) {
        die("--max-exp does not fit in size_t");
    }
    if (options.check_trials == 0u) {
        die("--check-trials must be positive");
    }
    if (options.samples == 0u) {
        die("--samples must be positive");
    }
    if (options.mode == BenchmarkMode::Host &&
        (options.samples < 2u || options.samples % 2u != 0u)) {
        die("host mode requires an even --samples value of at least two");
    }
    if (options.threads == 0u && options.host_strategy == HostStrategy::Openmp &&
        !openmp_available()) {
        die("--host-strategy openmp requires an OpenMP-enabled LibFWHT build");
    }
    if (options.csv_path.empty()) {
        options.csv_path = options.mode == BenchmarkMode::Host
                               ? "build/compare_sboxu_fwht_parallel_host.csv"
                               : "build/compare_sboxu_fwht_parallel_gpu.csv";
    }
    return options;
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    std::mt19937_64 rng(options.seed);

    std::printf("sboxU commit: %s\n", SBOXU_GIT_COMMIT);
    std::printf("LibFWHT version: %s\n", FWHT_VERSION);

#ifdef WITH_SBOXU
    if (options.mode == BenchmarkMode::Host) {
        std::printf("[info] Host mode measures the same batch of native Boolean WHT calls. "
                    "OpenMP, when selected, distributes independent calls across workers.\n");
        std::printf("[info] Each host result is an equal number of sboxU-first and LibFWHT-first "
                "samples; medians and ranges are reported.\n");
        std::printf("[info] LibFWHT CPU/OpenMP selection excludes the GPU backend.\n");
        check_correctness(options, rng);

        std::vector<HostResult> results;
        for (unsigned int exponent = options.min_exp; exponent <= options.max_exp; ++exponent) {
            const size_t n = size_from_exponent(exponent);
            const HostResult result = benchmark_host(n, exponent, options, rng);
            display_host_result(result);
            results.push_back(result);
        }
        write_host_csv(results, options.csv_path);
        std::printf("[info] wrote %s\n", options.csv_path.c_str());
        return EXIT_SUCCESS;
    }
#else
    if (options.mode == BenchmarkMode::Host) {
        die("host mode needs sboxU; rebuild with WITH_SBOXU defined");
    }
#endif  // WITH_SBOXU

    if (!fwht_has_gpu()) {
        die("LibFWHT GPU backend is unavailable; current upstream sboxU has no GPU backend");
    }
    std::printf("[info] GPU mode records device-kernel and H2D/kernel/D2H CUDA-event timings; "
                "it does not compare against sboxU.\n");

    std::vector<GpuResult> results;
    for (unsigned int exponent = options.min_exp; exponent <= options.max_exp; ++exponent) {
        const size_t n = size_from_exponent(exponent);
        const GpuResult result = benchmark_gpu(n, options, rng);
        display_gpu_result(result);
        results.push_back(result);
    }
    write_gpu_csv(results, options.csv_path);
    std::printf("[info] wrote %s\n", options.csv_path.c_str());
    return EXIT_SUCCESS;
}