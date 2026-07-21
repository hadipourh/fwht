#include "fwht.h"
#include "statistics/linear.hpp"

#include <algorithm>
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

#ifndef SBOXU_GIT_COMMIT
#define SBOXU_GIT_COMMIT "unknown"
#endif

enum class BenchmarkMode {
    Scalar,
    Gpu,
};

struct Options {
    BenchmarkMode mode = BenchmarkMode::Scalar;
    unsigned int min_exp = 10;
    unsigned int max_exp = 20;
    unsigned int check_max_exp = 13;
    unsigned int check_trials = 6;
    unsigned int threads = 1;
    uint64_t seed = 1234567;
    size_t iterations = 0;
    unsigned int samples = 10;
    double min_sample_seconds = 0.05;
    std::string csv_path;
};

struct TimingSummary {
    double median_s;
    double min_s;
    double max_s;
};

struct ScalarResult {
    size_t n;
    size_t iterations;
    unsigned int samples;
    unsigned int sboxu_first_samples;
    TimingSummary sboxu;
    TimingSummary libfwht;
    TimingSummary speed_ratio;
};

struct GpuResult {
    size_t n;
    size_t iterations;
    unsigned int samples;
    TimingSummary libfwht_total;
};

static volatile Integer g_result_sink = 0;

static void die(const char* message) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(EXIT_FAILURE);
}

static void die_status(const char* operation, fwht_status_t status) {
    std::fprintf(stderr, "%s failed: %s\n", operation, fwht_error_string(status));
    std::exit(EXIT_FAILURE);
}

static double seconds_between(std::chrono::steady_clock::time_point start,
                              std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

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

static std::vector<uint64_t> pack_bits(const std::vector<uint8_t>& table) {
    std::vector<uint64_t> packed((table.size() + 63u) / 64u, 0u);
    for (size_t index = 0; index < table.size(); ++index) {
        if (table[index] != 0u) {
            packed[index / 64u] |= uint64_t(1) << (index % 64u);
        }
    }
    return packed;
}

static cpp_S_box truth_table_to_sbox(const std::vector<uint8_t>& table,
                                     unsigned int input_bits) {
    std::vector<BinWord> lookup_table(table.size());
    for (size_t index = 0; index < table.size(); ++index) {
        lookup_table[index] = static_cast<BinWord>(table[index]);
    }
    return cpp_S_box(lookup_table, input_bits, 1);
}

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

static void require_matching_spectra(const std::vector<Integer>& sboxu_spectrum,
                                     const std::vector<int32_t>& libfwht_spectrum,
                                     size_t n,
                                     unsigned int trial) {
    if (sboxu_spectrum.size() != libfwht_spectrum.size()) {
        die("output length mismatch between sboxU and libfwht");
    }

    for (size_t index = 0; index < n; ++index) {
        if (sboxu_spectrum[index] != static_cast<Integer>(libfwht_spectrum[index])) {
            std::fprintf(stderr,
                         "spectrum mismatch at n=%zu trial=%u index=%zu: sboxU=%lld libfwht=%d\n",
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
    std::printf("[check] sboxU cpp_walsh_transform vs libfwht CPU through 2^%u (%u trials/size)\n",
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

static double time_sboxu_transform(const cpp_S_box& sbox,
                                   size_t n,
                                   size_t iterations,
                                   size_t iteration_offset) {
    const auto start = std::chrono::steady_clock::now();
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        const std::vector<Integer> spectrum = cpp_walsh_transform(sbox);
        g_result_sink = spectrum[(iteration_offset + iteration) & (n - 1u)];
    }
    return seconds_between(start, std::chrono::steady_clock::now());
}

static double time_libfwht_transform(const std::vector<uint8_t>& table,
                                     size_t n,
                                     size_t iterations,
                                     size_t iteration_offset) {
    const auto start = std::chrono::steady_clock::now();
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        const std::vector<int32_t> spectrum = libfwht_walsh_transform(table);
        g_result_sink = spectrum[(iteration_offset + iteration) & (n - 1u)];
    }
    return seconds_between(start, std::chrono::steady_clock::now());
}

static size_t calibrate_iterations(double sboxu_pilot_s,
                                   double libfwht_pilot_s,
                                   double min_sample_seconds) {
    const double fastest_pilot_s = std::min(sboxu_pilot_s, libfwht_pilot_s);
    if (!std::isfinite(fastest_pilot_s) || fastest_pilot_s <= 0.0) {
        die("invalid scalar timing calibration");
    }

    const long double iterations = std::ceil(
        static_cast<long double>(min_sample_seconds) / static_cast<long double>(fastest_pilot_s));
    if (iterations > static_cast<long double>(std::numeric_limits<size_t>::max())) {
        die("calibrated iteration count does not fit in size_t");
    }
    return std::max<size_t>(1u, static_cast<size_t>(iterations));
}

static ScalarResult benchmark_scalar(size_t n,
                                     unsigned int input_bits,
                                     const Options& options,
                                     std::mt19937_64& rng) {
    const std::vector<uint8_t> table = random_bool_table(n, rng);
    const cpp_S_box sbox = truth_table_to_sbox(table, input_bits);

    const std::vector<Integer> sboxu_reference = cpp_walsh_transform(sbox);
    const std::vector<int32_t> libfwht_reference = libfwht_walsh_transform(table);
    require_matching_spectra(sboxu_reference, libfwht_reference, n, 0);

    g_result_sink = sboxu_reference.front();
    g_result_sink = libfwht_reference.front();

    const double sboxu_pilot_s = time_sboxu_transform(sbox, n, 1u, 0u);
    const double libfwht_pilot_s = time_libfwht_transform(table, n, 1u, 0u);
    const size_t iterations = options.iterations == 0u
                                  ? calibrate_iterations(sboxu_pilot_s,
                                                         libfwht_pilot_s,
                                                         options.min_sample_seconds)
                                  : options.iterations;

    std::vector<double> sboxu_samples;
    std::vector<double> libfwht_samples;
    std::vector<double> speed_ratios;
    sboxu_samples.reserve(options.samples);
    libfwht_samples.reserve(options.samples);
    speed_ratios.reserve(options.samples);

    for (unsigned int sample = 0; sample < options.samples; ++sample) {
        const size_t iteration_offset = static_cast<size_t>(sample) * iterations;
        const bool sboxu_first = sample % 2u == 0u;
        double sboxu_seconds = 0.0;
        double libfwht_seconds = 0.0;

        if (sboxu_first) {
            sboxu_seconds = time_sboxu_transform(sbox, n, iterations, iteration_offset);
            libfwht_seconds = time_libfwht_transform(table, n, iterations, iteration_offset);
        } else {
            libfwht_seconds = time_libfwht_transform(table, n, iterations, iteration_offset);
            sboxu_seconds = time_sboxu_transform(sbox, n, iterations, iteration_offset);
        }

        sboxu_samples.push_back(sboxu_seconds);
        libfwht_samples.push_back(libfwht_seconds);
        speed_ratios.push_back(sboxu_seconds / libfwht_seconds);
    }

    return ScalarResult{n,
                        iterations,
                        options.samples,
                        options.samples / 2u,
                        summarize_samples(sboxu_samples),
                        summarize_samples(libfwht_samples),
                        summarize_samples(speed_ratios)};
}

static void display_scalar_result(const ScalarResult& result) {
    const double sboxu_median_us = 1e6 * result.sboxu.median_s / result.iterations;
    const double sboxu_min_us = 1e6 * result.sboxu.min_s / result.iterations;
    const double sboxu_max_us = 1e6 * result.sboxu.max_s / result.iterations;
    const double libfwht_median_us = 1e6 * result.libfwht.median_s / result.iterations;
    const double libfwht_min_us = 1e6 * result.libfwht.min_s / result.iterations;
    const double libfwht_max_us = 1e6 * result.libfwht.max_s / result.iterations;

    std::printf("[scalar] n=%zu (2^%u), samples=%u, iters/sample=%zu\n",
                result.n,
                static_cast<unsigned int>(__builtin_ctzl(result.n)),
                result.samples,
                result.iterations);
    std::printf("  sboxU cpp_walsh_transform median: %.3f us/transform [%.3f, %.3f]\n",
                sboxu_median_us,
                sboxu_min_us,
                sboxu_max_us);
    std::printf("  LibFWHT FWHT_BACKEND_CPU median: %.3f us/transform [%.3f, %.3f]\n",
                libfwht_median_us,
                libfwht_min_us,
                libfwht_max_us);
    std::printf("  LibFWHT / sboxU paired throughput median: %.2fx [%.2fx, %.2fx]\n",
                result.speed_ratio.median_s,
                result.speed_ratio.min_s,
                result.speed_ratio.max_s);
}

static void write_scalar_csv(const std::vector<ScalarResult>& results,
                             const std::string& path) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "failed to open %s for writing\n", path.c_str());
        return;
    }

    file << std::setprecision(17);
    file << "n,log2_n,iterations,samples,sboxu_first_samples,timing_method,"
            "sboxu_scalar_median_s,sboxu_scalar_min_s,sboxu_scalar_max_s,"
            "libfwht_cpu_median_s,libfwht_cpu_min_s,libfwht_cpu_max_s,"
            "sboxu_scalar_median_us_per_transform,"
            "libfwht_cpu_median_us_per_transform,"
            "libfwht_speed_ratio_median,libfwht_speed_ratio_min,"
            "libfwht_speed_ratio_max,sboxu_commit,correctness\n";
    for (const ScalarResult& result : results) {
        file << result.n << ','
             << __builtin_ctzl(result.n) << ','
             << result.iterations << ','
             << result.samples << ','
             << result.sboxu_first_samples << ','
             << "alternating-paired-median" << ','
             << result.sboxu.median_s << ','
             << result.sboxu.min_s << ','
             << result.sboxu.max_s << ','
             << result.libfwht.median_s << ','
             << result.libfwht.min_s << ','
             << result.libfwht.max_s << ','
             << (1e6 * result.sboxu.median_s / result.iterations) << ','
             << (1e6 * result.libfwht.median_s / result.iterations) << ','
             << result.speed_ratio.median_s << ','
             << result.speed_ratio.min_s << ','
             << result.speed_ratio.max_s << ','
             << SBOXU_GIT_COMMIT << ",PASS\n";
    }
}

static double time_gpu_transform(const std::vector<uint64_t>& packed,
                                 std::vector<int32_t>& gpu_spectrum,
                                 size_t n,
                                 size_t iterations) {
    const auto start = std::chrono::steady_clock::now();
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        const fwht_status_t status = fwht_boolean_packed_backend(
            packed.data(), gpu_spectrum.data(), n, FWHT_BACKEND_GPU);
        if (status != FWHT_SUCCESS) {
            die_status("fwht_boolean_packed_backend(FWHT_BACKEND_GPU)", status);
        }
        g_result_sink = gpu_spectrum[iteration & (n - 1u)];
    }
    return seconds_between(start, std::chrono::steady_clock::now());
}

static GpuResult benchmark_gpu(size_t n, const Options& options, std::mt19937_64& rng) {
    const std::vector<uint8_t> table = random_bool_table(n, rng);
    const std::vector<uint64_t> packed = pack_bits(table);
    const std::vector<int32_t> cpu_reference = libfwht_walsh_transform(table);
    std::vector<int32_t> gpu_spectrum(n, 0);

    fwht_status_t status =
        fwht_boolean_packed_backend(packed.data(), gpu_spectrum.data(), n, FWHT_BACKEND_GPU);
    if (status != FWHT_SUCCESS) {
        die_status("fwht_boolean_packed_backend(FWHT_BACKEND_GPU) warmup", status);
    }
    if (gpu_spectrum != cpu_reference) {
        die("GPU result differs from libfwht's forced CPU result");
    }

    const double pilot_s = time_gpu_transform(packed, gpu_spectrum, n, 1u);
    const size_t iterations = options.iterations == 0u
                                  ? calibrate_iterations(pilot_s,
                                                         pilot_s,
                                                         options.min_sample_seconds)
                                  : options.iterations;
    std::vector<double> samples;
    samples.reserve(options.samples);
    for (unsigned int sample = 0; sample < options.samples; ++sample) {
        samples.push_back(time_gpu_transform(packed, gpu_spectrum, n, iterations));
    }

    return GpuResult{n, iterations, options.samples, summarize_samples(samples)};
}

static void display_gpu_result(const GpuResult& result) {
    const double median_us = 1e6 * result.libfwht_total.median_s / result.iterations;
    const double min_us = 1e6 * result.libfwht_total.min_s / result.iterations;
    const double max_us = 1e6 * result.libfwht_total.max_s / result.iterations;
    std::printf("[gpu-only] n=%zu, samples=%u, transforms/sample=%zu, "
                "LibFWHT packed end-to-end median: %.3f us/transform [%.3f, %.3f]\n",
                result.n,
                result.samples,
                result.iterations,
                median_us,
                min_us,
                max_us);
}

static void write_gpu_csv(const std::vector<GpuResult>& results, const std::string& path) {
    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "failed to open %s for writing\n", path.c_str());
        return;
    }

    file << std::setprecision(17);
        file << "n,log2_n,transforms_per_sample,samples,timing_method,"
            "libfwht_gpu_packed_median_s,libfwht_gpu_packed_min_s,"
            "libfwht_gpu_packed_max_s,libfwht_gpu_packed_median_us_per_transform,"
            "sboxu_commit,correctness\n";
    for (const GpuResult& result : results) {
        file << result.n << ','
             << __builtin_ctzl(result.n) << ','
             << result.iterations << ','
             << result.samples << ','
             << "independent-end-to-end-median" << ','
             << result.libfwht_total.median_s << ','
             << result.libfwht_total.min_s << ','
             << result.libfwht_total.max_s << ','
             << (1e6 * result.libfwht_total.median_s / result.iterations) << ','
             << SBOXU_GIT_COMMIT << ",PASS\n";
    }
}

static unsigned int parse_unsigned(const char* value, const char* option) {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (value[0] == '\0' || *end != '\0' || parsed > UINT32_MAX) {
        std::fprintf(stderr, "invalid value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<unsigned int>(parsed);
}

static uint64_t parse_u64(const char* value, const char* option) {
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (value[0] == '\0' || *end != '\0') {
        std::fprintf(stderr, "invalid value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<uint64_t>(parsed);
}

static double parse_positive_double(const char* value, const char* option) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (value[0] == '\0' || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) {
        std::fprintf(stderr, "invalid positive value for %s: %s\n", option, value);
        std::exit(EXIT_FAILURE);
    }
    return parsed;
}

static void print_usage(const char* program) {
    std::printf("Usage: %s [options]\n", program);
    std::printf("  --mode scalar|gpu     scalar is a fair CPU comparison; gpu is libfwht-only\n");
    std::printf("  --min-exp N           minimum transform exponent (default: 10)\n");
    std::printf("  --max-exp N           maximum transform exponent (default: 20)\n");
    std::printf("  --iters N             transforms per library per sample; 0 calibrates automatically\n");
    std::printf("  --samples N           timing samples; scalar mode requires an even count (default: 10)\n");
    std::printf("  --min-sample-ms N     scalar timing target when --iters=0 (default: 50)\n");
    std::printf("  --seed N              random truth-table seed (default: 1234567)\n");
    std::printf("  --check-max-exp N     exact-check upper exponent (default: 13)\n");
    std::printf("  --check-trials N      randomized checks per size (default: 6)\n");
    std::printf("  --threads 1           scalar comparison is intentionally single-threaded\n");
    std::printf("  --csv PATH            output CSV path\n");
    std::printf("  --help                show this message\n");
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
            if (std::string(value) == "scalar") {
                options.mode = BenchmarkMode::Scalar;
            } else if (std::string(value) == "gpu") {
                options.mode = BenchmarkMode::Gpu;
            } else {
                die("--mode must be scalar or gpu");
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
        } else if (argument == "--seed") {
            options.seed = parse_u64(value, "--seed");
        } else if (argument == "--check-max-exp") {
            options.check_max_exp = parse_unsigned(value, "--check-max-exp");
        } else if (argument == "--check-trials") {
            options.check_trials = parse_unsigned(value, "--check-trials");
        } else if (argument == "--threads") {
            options.threads = parse_unsigned(value, "--threads");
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
    if (options.check_trials == 0u) {
        die("--check-trials must be positive");
    }
    if (options.samples == 0u) {
        die("--samples must be positive");
    }
    if (options.mode == BenchmarkMode::Scalar &&
        (options.samples < 2u || options.samples % 2u != 0u)) {
        die("--samples must be an even value of at least two");
    }
    if (options.max_exp >= sizeof(size_t) * 8u) {
        die("--max-exp does not fit in size_t");
    }
    if (options.threads != 1u) {
        die("the scalar sboxU API has no transform-level threading; use --threads 1");
    }
    if (options.mode == BenchmarkMode::Gpu && options.max_exp > 16u) {
        die("the packed GPU API supports exponents through 16");
    }
    if (options.csv_path.empty()) {
        options.csv_path = options.mode == BenchmarkMode::Scalar
                               ? "build/compare_sboxu_fwht_scalar.csv"
                               : "build/compare_sboxu_fwht_gpu.csv";
    }
    return options;
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    std::mt19937_64 rng(options.seed);

    std::printf("sboxU commit: %s\n", SBOXU_GIT_COMMIT);
    std::printf("libfwht version: %s\n", FWHT_VERSION);
    check_correctness(options, rng);

    if (options.mode == BenchmarkMode::Scalar) {
        std::printf("[info] Scalar mode alternates paired sboxU-first and LibFWHT-first samples "
                "on one CPU core. Both paths include Boolean-to-{+1,-1} conversion "
                "and per-call spectrum storage.\n");

        std::vector<ScalarResult> results;
        for (unsigned int exponent = options.min_exp; exponent <= options.max_exp; ++exponent) {
            const size_t n = size_from_exponent(exponent);
            const ScalarResult result = benchmark_scalar(n, exponent, options, rng);
            display_scalar_result(result);
            results.push_back(result);
        }
        write_scalar_csv(results, options.csv_path);
        std::printf("[info] wrote %s\n", options.csv_path.c_str());
        return EXIT_SUCCESS;
    }

    if (!fwht_has_gpu()) {
        die("libfwht GPU backend is unavailable; no sboxU GPU backend exists for comparison");
    }
    std::printf("[info] GPU mode characterizes libfwht only; it does not compare against sboxU.\n");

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
