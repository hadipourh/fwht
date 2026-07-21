#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fwht.h"

#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif

typedef struct {
    unsigned int min_exp;
    unsigned int max_exp;
    unsigned int samples;
    unsigned int threads;
    unsigned int check_max_exp;
    unsigned int check_trials;
    double min_sample_seconds;
    uint64_t seed;
    const char* csv_path;
} options_t;

typedef struct {
    unsigned int exponent;
    size_t n;
    size_t cpu_iterations;
    size_t openmp_iterations;
    unsigned int samples;
    unsigned int cpu_first_samples;
    double cpu_median_us;
    double cpu_min_us;
    double cpu_max_us;
    double openmp_median_us;
    double openmp_min_us;
    double openmp_max_us;
    double paired_speedup_median;
    double paired_speedup_min;
    double paired_speedup_max;
    const char* check;
} result_t;

static double monotonic_seconds(void) {
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return (double)timestamp.tv_sec + (double)timestamp.tv_nsec * 1e-9;
}

static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t value = (*state += UINT64_C(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static void fill_signed_bits(int32_t* data, size_t n, uint64_t seed) {
    uint64_t state = seed;
    for (size_t index = 0; index < n; ++index) {
        data[index] = (splitmix64_next(&state) & 1u) ? 1 : -1;
    }
}

static uint64_t hash_i32(const int32_t* data, size_t n) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t index = 0; index < n; ++index) {
        hash ^= (uint32_t)data[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int compare_double(const void* left, const void* right) {
    const double left_value = *(const double*)left;
    const double right_value = *(const double*)right;
    return (left_value > right_value) - (left_value < right_value);
}

static double median(double* values, unsigned int count) {
    qsort(values, count, sizeof(*values), compare_double);
    if ((count & 1u) != 0u) {
        return values[count / 2u];
    }
    return 0.5 * (values[count / 2u - 1u] + values[count / 2u]);
}

static double minimum(const double* values, unsigned int count) {
    double result = values[0];
    for (unsigned int index = 1; index < count; ++index) {
        if (values[index] < result) {
            result = values[index];
        }
    }
    return result;
}

static double maximum(const double* values, unsigned int count) {
    double result = values[0];
    for (unsigned int index = 1; index < count; ++index) {
        if (values[index] > result) {
            result = values[index];
        }
    }
    return result;
}

static void die(const char* message) {
    fprintf(stderr, "compare_fwht_cpu_openmp: %s\n", message);
    exit(EXIT_FAILURE);
}

static unsigned int parse_unsigned(const char* value, const char* option) {
    char* end = NULL;
    errno = 0;
    unsigned long parsed = strtoul(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed > UINT_MAX) {
        fprintf(stderr, "invalid value for %s: %s\n", option, value);
        exit(EXIT_FAILURE);
    }
    return (unsigned int)parsed;
}

static uint64_t parse_u64(const char* value, const char* option) {
    char* end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0') {
        fprintf(stderr, "invalid value for %s: %s\n", option, value);
        exit(EXIT_FAILURE);
    }
    return (uint64_t)parsed;
}

static double parse_positive_double(const char* value, const char* option) {
    char* end = NULL;
    errno = 0;
    double parsed = strtod(value, &end);
    if (errno != 0 || end == value || *end != '\0' || !(parsed > 0.0)) {
        fprintf(stderr, "invalid value for %s: %s\n", option, value);
        exit(EXIT_FAILURE);
    }
    return parsed;
}

static size_t size_from_exponent(unsigned int exponent) {
    if (exponent >= sizeof(size_t) * CHAR_BIT) {
        die("transform exponent does not fit in size_t");
    }
    return (size_t)1 << exponent;
}

static size_t bytes_for_elements(size_t n) {
    if (n > SIZE_MAX / sizeof(int32_t)) {
        die("transform allocation overflows size_t");
    }
    return n * sizeof(int32_t);
}

static fwht_context_t* create_context(fwht_backend_t backend, unsigned int threads) {
    fwht_config_t config = fwht_default_config();
    config.backend = backend;
    config.num_threads = (int)threads;
    fwht_context_t* context = fwht_create_context(&config);
    if (context == NULL) {
        die("could not create transform context");
    }
    return context;
}

static void transform_or_die(fwht_context_t* context, int32_t* data, size_t n) {
    fwht_status_t status = fwht_transform_i32(context, data, n);
    if (status != FWHT_SUCCESS) {
        fprintf(stderr, "transform failed for n=%zu: %s\n", n, fwht_error_string(status));
        exit(EXIT_FAILURE);
    }
}

static double time_transform(fwht_context_t* context,
                             const int32_t* input,
                             int32_t* work,
                             size_t n,
                             size_t bytes,
                             size_t iterations) {
    double elapsed_seconds = 0.0;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        memcpy(work, input, bytes);
        const double start = monotonic_seconds();
        transform_or_die(context, work, n);
        elapsed_seconds += monotonic_seconds() - start;
    }
    return elapsed_seconds / (double)iterations;
}

static size_t calibrate_iterations(fwht_context_t* context,
                                   const int32_t* input,
                                   int32_t* work,
                                   size_t n,
                                   size_t bytes,
                                   double min_sample_seconds) {
    const double sample_seconds = time_transform(context, input, work, n, bytes, 1);
    if (!(sample_seconds > 0.0)) {
        die("could not calibrate timer resolution");
    }

    const double requested = ceil(min_sample_seconds / sample_seconds);
    if (requested > (double)SIZE_MAX) {
        die("calibrated iteration count overflows size_t");
    }
    return requested < 1.0 ? 1u : (size_t)requested;
}

static void verify_exact(fwht_context_t* cpu_context,
                         fwht_context_t* openmp_context,
                         size_t n,
                         uint64_t seed) {
    const size_t bytes = bytes_for_elements(n);
    int32_t* input = (int32_t*)malloc(bytes);
    int32_t* cpu_output = (int32_t*)malloc(bytes);
    int32_t* openmp_output = (int32_t*)malloc(bytes);
    if (input == NULL || cpu_output == NULL || openmp_output == NULL) {
        free(input);
        free(cpu_output);
        free(openmp_output);
        die("exact-check allocation failed");
    }

    fill_signed_bits(input, n, seed);
    memcpy(cpu_output, input, bytes);
    memcpy(openmp_output, input, bytes);
    transform_or_die(cpu_context, cpu_output, n);
    transform_or_die(openmp_context, openmp_output, n);
    if (memcmp(cpu_output, openmp_output, bytes) != 0) {
        free(input);
        free(cpu_output);
        free(openmp_output);
        die("CPU and OpenMP outputs differ during the exact check");
    }

    free(input);
    free(cpu_output);
    free(openmp_output);
}

static void verify_hash(fwht_context_t* cpu_context,
                        fwht_context_t* openmp_context,
                        const int32_t* input,
                        int32_t* work,
                        size_t n,
                        size_t bytes) {
    memcpy(work, input, bytes);
    transform_or_die(cpu_context, work, n);
    const uint64_t cpu_hash = hash_i32(work, n);

    memcpy(work, input, bytes);
    transform_or_die(openmp_context, work, n);
    const uint64_t openmp_hash = hash_i32(work, n);
    if (cpu_hash != openmp_hash) {
        die("CPU and OpenMP output hashes differ");
    }
}

static result_t benchmark_size(fwht_context_t* cpu_context,
                               fwht_context_t* openmp_context,
                               const options_t* options,
                               unsigned int exponent) {
    const size_t n = size_from_exponent(exponent);
    const size_t bytes = bytes_for_elements(n);
    int32_t* input = (int32_t*)malloc(bytes);
    int32_t* work = (int32_t*)malloc(bytes);
    if (input == NULL || work == NULL) {
        free(input);
        free(work);
        die("benchmark allocation failed");
    }

    fill_signed_bits(input, n, options->seed + exponent);
    verify_hash(cpu_context, openmp_context, input, work, n, bytes);
    const size_t cpu_iterations = calibrate_iterations(cpu_context,
                                                        input,
                                                        work,
                                                        n,
                                                        bytes,
                                                        options->min_sample_seconds);
    const size_t openmp_iterations = calibrate_iterations(openmp_context,
                                                           input,
                                                           work,
                                                           n,
                                                           bytes,
                                                           options->min_sample_seconds);

    double* cpu_seconds = (double*)calloc(options->samples, sizeof(*cpu_seconds));
    double* openmp_seconds = (double*)calloc(options->samples, sizeof(*openmp_seconds));
    double* ratios = (double*)calloc(options->samples, sizeof(*ratios));
    double* sorted_cpu = (double*)calloc(options->samples, sizeof(*sorted_cpu));
    double* sorted_openmp = (double*)calloc(options->samples, sizeof(*sorted_openmp));
    double* sorted_ratios = (double*)calloc(options->samples, sizeof(*sorted_ratios));
    if (cpu_seconds == NULL || openmp_seconds == NULL || ratios == NULL ||
        sorted_cpu == NULL || sorted_openmp == NULL || sorted_ratios == NULL) {
        free(input);
        free(work);
        free(cpu_seconds);
        free(openmp_seconds);
        free(ratios);
        free(sorted_cpu);
        free(sorted_openmp);
        free(sorted_ratios);
        die("sample allocation failed");
    }

    unsigned int cpu_first_samples = 0;
    for (unsigned int sample = 0; sample < options->samples; ++sample) {
        const bool cpu_first = (sample & 1u) == 0u;
        if (cpu_first) {
            ++cpu_first_samples;
            cpu_seconds[sample] = time_transform(cpu_context, input, work, n, bytes, cpu_iterations);
            openmp_seconds[sample] = time_transform(openmp_context, input, work, n, bytes, openmp_iterations);
        } else {
            openmp_seconds[sample] = time_transform(openmp_context, input, work, n, bytes, openmp_iterations);
            cpu_seconds[sample] = time_transform(cpu_context, input, work, n, bytes, cpu_iterations);
        }
        ratios[sample] = cpu_seconds[sample] / openmp_seconds[sample];
    }

    memcpy(sorted_cpu, cpu_seconds, options->samples * sizeof(*sorted_cpu));
    memcpy(sorted_openmp, openmp_seconds, options->samples * sizeof(*sorted_openmp));
    memcpy(sorted_ratios, ratios, options->samples * sizeof(*sorted_ratios));
    result_t result = {
        .exponent = exponent,
        .n = n,
        .cpu_iterations = cpu_iterations,
        .openmp_iterations = openmp_iterations,
        .samples = options->samples,
        .cpu_first_samples = cpu_first_samples,
        .cpu_median_us = median(sorted_cpu, options->samples) * 1e6,
        .cpu_min_us = minimum(cpu_seconds, options->samples) * 1e6,
        .cpu_max_us = maximum(cpu_seconds, options->samples) * 1e6,
        .openmp_median_us = median(sorted_openmp, options->samples) * 1e6,
        .openmp_min_us = minimum(openmp_seconds, options->samples) * 1e6,
        .openmp_max_us = maximum(openmp_seconds, options->samples) * 1e6,
        .paired_speedup_median = median(sorted_ratios, options->samples),
        .paired_speedup_min = minimum(ratios, options->samples),
        .paired_speedup_max = maximum(ratios, options->samples),
        .check = exponent <= options->check_max_exp ? "exact-and-hash-pass" : "hash-pass"
    };

    free(input);
    free(work);
    free(cpu_seconds);
    free(openmp_seconds);
    free(ratios);
    free(sorted_cpu);
    free(sorted_openmp);
    free(sorted_ratios);
    return result;
}

static void write_csv(const result_t* results, size_t count, const options_t* options) {
    FILE* file = fopen(options->csv_path, "w");
    if (file == NULL) {
        perror(options->csv_path);
        exit(EXIT_FAILURE);
    }

    fprintf(file,
            "libfwht_version,threads,exponent,n,samples,cpu_first_samples,cpu_iterations,openmp_iterations,"
            "cpu_median_us,cpu_min_us,cpu_max_us,openmp_median_us,openmp_min_us,openmp_max_us,"
            "paired_openmp_speedup_median,paired_openmp_speedup_min,paired_openmp_speedup_max,check\n");
    for (size_t index = 0; index < count; ++index) {
        const result_t* result = &results[index];
        fprintf(file,
                "%s,%u,%u,%zu,%u,%u,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
                "%.17g,%.17g,%.17g,%s\n",
                fwht_version(),
                options->threads,
                result->exponent,
                result->n,
                result->samples,
                result->cpu_first_samples,
                result->cpu_iterations,
                result->openmp_iterations,
                result->cpu_median_us,
                result->cpu_min_us,
                result->cpu_max_us,
                result->openmp_median_us,
                result->openmp_min_us,
                result->openmp_max_us,
                result->paired_speedup_median,
                result->paired_speedup_min,
                result->paired_speedup_max,
                result->check);
    }
    fclose(file);
}

static void print_usage(const char* program) {
    printf("Usage: %s [options]\n", program);
    printf("  --min-exp N          Minimum exponent (default: 10)\n");
    printf("  --max-exp N          Maximum exponent (default: 29)\n");
    printf("  --threads N          OpenMP workers (default: OpenMP runtime maximum)\n");
    printf("  --samples N          Even paired sample count (default: 20)\n");
    printf("  --min-sample-ms N    Minimum timed duration per backend sample (default: 100)\n");
    printf("  --check-max-exp N    Exact CPU/OpenMP checks through this exponent (default: 20)\n");
    printf("  --check-trials N     Exact checks per exponent (default: 3)\n");
    printf("  --seed N             Deterministic input seed (default: 20260717)\n");
    printf("  --csv PATH           Output CSV (default: bench/fwht_cpu_openmp_paired.csv)\n");
    printf("  --help               Show this message\n");
}

static options_t parse_options(int argc, char** argv) {
    options_t options = {
        .min_exp = 10,
        .max_exp = 29,
        .samples = 20,
        .threads = 0,
        .check_max_exp = 20,
        .check_trials = 3,
        .min_sample_seconds = 0.1,
        .seed = UINT64_C(20260717),
        .csv_path = "bench/fwht_cpu_openmp_paired.csv"
    };

    for (int index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            print_usage(argv[0]);
            exit(EXIT_SUCCESS);
        }
        if (index + 1 >= argc) {
            die("missing option value");
        }
        const char* value = argv[++index];
        if (strcmp(argument, "--min-exp") == 0) {
            options.min_exp = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--max-exp") == 0) {
            options.max_exp = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--threads") == 0) {
            options.threads = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--samples") == 0) {
            options.samples = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--min-sample-ms") == 0) {
            options.min_sample_seconds = parse_positive_double(value, argument) * 1e-3;
        } else if (strcmp(argument, "--check-max-exp") == 0) {
            options.check_max_exp = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--check-trials") == 0) {
            options.check_trials = parse_unsigned(value, argument);
        } else if (strcmp(argument, "--seed") == 0) {
            options.seed = parse_u64(value, argument);
        } else if (strcmp(argument, "--csv") == 0) {
            options.csv_path = value;
        } else {
            fprintf(stderr, "unknown option: %s\n", argument);
            exit(EXIT_FAILURE);
        }
    }

    if (options.min_exp > options.max_exp) {
        die("--min-exp must not exceed --max-exp");
    }
    if (options.samples < 2u || (options.samples & 1u) != 0u) {
        die("--samples must be an even value of at least two");
    }
    if (options.check_trials == 0u) {
        die("--check-trials must be positive");
    }
    if (options.check_max_exp > options.max_exp) {
        options.check_max_exp = options.max_exp;
    }
    return options;
}

int main(int argc, char** argv) {
    options_t options = parse_options(argc, argv);
    if (!fwht_has_openmp()) {
        die("OpenMP is unavailable; rebuild without NO_OPENMP=1");
    }

    if (options.threads == 0u) {
        die("--threads must be specified explicitly for reproducible results");
    }
    if (options.threads > (unsigned int)INT_MAX) {
        die("--threads exceeds the public context configuration range");
    }

    fwht_context_t* cpu_context = create_context(FWHT_BACKEND_CPU, 1);
    fwht_context_t* openmp_context = create_context(FWHT_BACKEND_OPENMP, options.threads);

    printf("LibFWHT CPU vs OpenMP paired benchmark\n");
    printf("version: %s\n", fwht_version());
    printf("OpenMP workers: %u\n", options.threads);
    printf("sizes: 2^%u through 2^%u\n", options.min_exp, options.max_exp);
    printf("samples: %u (%u CPU-first, %u OpenMP-first)\n",
           options.samples,
           options.samples / 2u,
           options.samples / 2u);
    printf("minimum timed duration: %.0f ms per backend sample\n\n",
           options.min_sample_seconds * 1e3);

    for (unsigned int exponent = options.min_exp; exponent <= options.check_max_exp; ++exponent) {
        for (unsigned int trial = 0; trial < options.check_trials; ++trial) {
            verify_exact(cpu_context,
                         openmp_context,
                         size_from_exponent(exponent),
                         options.seed + exponent * UINT64_C(1009) + trial);
        }
    }

    const size_t result_count = (size_t)options.max_exp - options.min_exp + 1u;
    result_t* results = (result_t*)calloc(result_count, sizeof(*results));
    if (results == NULL) {
        fwht_destroy_context(cpu_context);
        fwht_destroy_context(openmp_context);
        die("result allocation failed");
    }

        printf("%6s %14s %14s %12s %12s %12s %s\n",
           "n",
           "CPU median us",
           "OpenMP median us",
           "speedup",
            "CPU iters",
            "OMP iters",
           "check");
    for (size_t index = 0; index < result_count; ++index) {
        const unsigned int exponent = options.min_exp + (unsigned int)index;
        results[index] = benchmark_size(cpu_context, openmp_context, &options, exponent);
        const result_t* result = &results[index];
         printf("2^%-4u %14.3f %14.3f %11.2fx %12zu %12zu %s\n",
               result->exponent,
               result->cpu_median_us,
               result->openmp_median_us,
               result->paired_speedup_median,
             result->cpu_iterations,
             result->openmp_iterations,
               result->check);
    }

    write_csv(results, result_count, &options);
    printf("\nWrote %s\n", options.csv_path);

    free(results);
    fwht_destroy_context(cpu_context);
    fwht_destroy_context(openmp_context);
    return EXIT_SUCCESS;
}