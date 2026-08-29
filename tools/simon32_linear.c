#if defined(__linux__)
#if !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#endif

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

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include "../ciphers/simon/simon32_exact.h"

/* Absolute path to tools/plot_pinned_distribution.py, resolved at startup. */
static char g_plot_script[4096] = "tools/plot_pinned_distribution.py";

static void resolve_plot_script(const char* argv0) {
    char buf[4096];
    char resolved[4096];
    static const char suffix[] = "/tools/plot_pinned_distribution.py";
    char* p;
    (void)argv0;
#if defined(__APPLE__)
    uint32_t n = sizeof(buf);
    if (_NSGetExecutablePath(buf, &n) != 0) return;
#elif defined(__linux__)
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return;
    buf[n] = '\0';
#else
    (void)argv0;
    return;
#endif
    if (!realpath(buf, resolved)) return;
    p = strrchr(resolved, '/');
    if (!p) return;
    *p = '\0';
    p = strrchr(resolved, '/');
    if (!p) return;
    *p = '\0';
    {
        const size_t resolved_len = strlen(resolved);
        const size_t suffix_len = sizeof(suffix) - 1u;
        if (resolved_len + suffix_len >= sizeof(g_plot_script)) return;
        memcpy(g_plot_script, resolved, resolved_len);
        memcpy(g_plot_script + resolved_len, suffix, suffix_len + 1u);
    }
}

typedef enum {
    SIMON32_LINEAR_FIXED_INPUT_MASK = 0,
    SIMON32_LINEAR_FIXED_OUTPUT_MASK = 1
} simon32_linear_mode_t;

typedef struct {
    unsigned int rounds;
    uint64_t key;
    uint64_t seed;
    uint32_t mask;
    uint32_t pinned_mask;       /* output mask for pinned-pair mode */
    size_t top_k;
    size_t key_count;
    int gpu_device;
    simon32_linear_mode_t mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool mode_is_set;
    bool pinned_mask_is_set;    /* true when both --input-mask and --output-mask are given */
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool allow_any_mask;
    bool verbose;               /* print each per-key value in RMS mode */
    const char* csv_out_path;   /* path for per-key CSV (pinned RMS mode only) */
    bool csv_out_is_set;
} simon32_linear_options_t;

typedef struct {
    uint32_t mask;
    double correlation;
    double score;
} simon32_linear_top_entry_t;

static void print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key <hex64> | --num-keys <n> [--seed <u64>]) "
            "(--input-mask <hex32> | --output-mask <hex32> | --input-mask <hex32> --output-mask <hex32>) [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>          Number of Simon32 rounds (1-32).\n"
            "  --key <hex64>        One 64-bit master key in hexadecimal, for example 0x1918111009080100.\n"
            "  --num-keys <n>       Use n uniformly random 64-bit master keys and report RMS over keys.\n"
            "  --seed <u64>         Seed for the random master-key generator in multi-key mode.\n"
            "  --input-mask <hex32> Fix one input mask and compute all output-mask correlations.\n"
            "  --output-mask <hex32> Fix one output mask and compute all input-mask correlations.\n"
            "                       When combined with --input-mask, evaluate only that single\n"
            "                       (input, output) pair directly without the FWHT.\n"
            "                       Uses O(1) memory and does not require --force.\n"
            "  --top <n>            Print the strongest n masks by absolute correlation (default: 16).\n"
            "  --codebook           Precompute the needed codebook instead of streaming. Adds about 16 GiB.\n"
            "  --gpu-device <n>     CUDA device index for automatic GPU paths (default: 0).\n"
            "  --allow-any-mask     Bypass the Hamming-weight 1 or 2 guideline check.\n"
            "  --verbose            In pinned-pair RMS mode, also print each per-key correlation.\n"
            "  --csv-out <path>     Save per-key values to a CSV file for plotting.\n"
            "  --dry-run            Print the planned analysis and memory estimate, then exit.\n"
            "  --force              Execute the exact analysis after the memory warning.\n"
            "  --unsafe-memory      Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help               Show this message.\n"
            "\n"
            "Notes:\n"
            "  Exact Simon32 linear analysis allocates a 2^32 double spectrum, about 32 GiB.\n"
            "  Multi-key RMS mode needs one more 2^32 double accumulator, so about 64 GiB before any codebook.\n"
            "  Without --force the tool only reports the plan and exits safely.\n"
            "  Pinned-pair mode (--input-mask + --output-mask) skips the spectrum and FWHT entirely.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 7 --key 0x1918111009080100 --input-mask 0x00000001 --dry-run\n"
            "  %s --rounds 7 --num-keys 256 --seed 0x1234 --output-mask 0x00010000 --top 8 --dry-run\n"
            "  %s --rounds 7 --key 0x1918111009080100 --output-mask 0x00010000 --top 8 --force\n"
            "  %s --rounds 10 --num-keys 100 --seed 0x1234 --input-mask 0x00100000 --output-mask 0x6301049d\n",
            program,
            program,
            program,
            program,
            program);
}

static int parse_u64_hex(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }

    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }

    *out_value = (uint64_t)parsed;
    return 1;
}

static int parse_u32_hex(const char* text, uint32_t* out_value) {
    uint64_t parsed;

    if (!parse_u64_hex(text, &parsed) || parsed > UINT32_MAX) {
        return 0;
    }

    *out_value = (uint32_t)parsed;
    return 1;
}

static int parse_unsigned_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;

    if (text == NULL || out_value == NULL) {
        return 0;
    }

    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }

    *out_value = (size_t)parsed;
    return 1;
}

static int parse_rounds(const char* text, unsigned int* out_rounds) {
    size_t parsed;

    if (!parse_unsigned_size(text, &parsed) || parsed > UINT32_MAX) {
        return 0;
    }

    *out_rounds = (unsigned int)parsed;
    return 1;
}

static int read_os_random_u64(uint64_t* out_value) {
    FILE* handle;
    size_t read_count;

    if (out_value == NULL) {
        return 0;
    }

    handle = fopen("/dev/urandom", "rb");
    if (handle == NULL) {
        return 0;
    }

    read_count = fread(out_value, 1u, sizeof(*out_value), handle);
    fclose(handle);
    return read_count == sizeof(*out_value);
}

static uint64_t splitmix64_next(uint64_t* state) {
    uint64_t z;

    *state += UINT64_C(0x9e3779b97f4a7c15);
    z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static int prepare_random_key_seed(simon32_linear_options_t* options) {
    if (options == NULL || !options->key_count_is_set) {
        return 1;
    }
    if (options->seed_is_set) {
        return 1;
    }
    if (!read_os_random_u64(&options->seed)) {
        fprintf(stderr, "Error: unable to read a random seed from /dev/urandom.\n");
        return 0;
    }
    options->seed_is_set = true;
    return 1;
}

static uint64_t detect_physical_memory_bytes(void) {
#if defined(__APPLE__)
    uint64_t memory_bytes = 0u;
    size_t size = sizeof(memory_bytes);

    if (sysctlbyname("hw.memsize", &memory_bytes, &size, NULL, 0) == 0) {
        return memory_bytes;
    }
    return 0u;
#elif defined(__linux__)
    long page_size = sysconf(_SC_PAGESIZE);
    long page_count = sysconf(_SC_PHYS_PAGES);

    if (page_size <= 0 || page_count <= 0) {
        return 0u;
    }
    return (uint64_t)page_size * (uint64_t)page_count;
#else
    return 0u;
#endif
}

static double bytes_to_gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static const char* mode_name(simon32_linear_mode_t mode) {
    return (mode == SIMON32_LINEAR_FIXED_INPUT_MASK)
        ? "fixed input mask -> all output masks"
        : "fixed output mask -> all input masks";
}

static const char* mask_label(simon32_linear_mode_t mode) {
    return (mode == SIMON32_LINEAR_FIXED_INPUT_MASK) ? "input mask" : "output mask";
}

static void print_plan_pinned(const simon32_linear_options_t* options) {
    printf("Simon32 exact linear analysis (pinned pair)\n");
    printf("  input mask:  0x%08" PRIx32 "\n", options->mask);
    printf("  output mask: 0x%08" PRIx32 "\n", options->pinned_mask);
    printf("  rounds: %u\n", options->rounds);
    printf("  execution backend: %s\n", fwht_has_gpu() ? "gpu" : "cpu");
    if (options->key_is_set) {
        printf("  key: 0x%016" PRIx64 "\n", options->key);
    } else {
        printf("  master keys: %zu uniformly random keys\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
        }
    }
    printf("  memory: O(1) - no spectrum buffer, no FWHT\n");
}

static void print_plan(const simon32_linear_options_t* options,
                       size_t spectrum_bytes,
                       size_t accumulator_bytes,
                       size_t codebook_bytes) {
    const uint64_t physical_memory_bytes = detect_physical_memory_bytes();
    const uint64_t total_bytes = (uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes + (uint64_t)codebook_bytes;

    printf("Simon32 exact linear analysis\n");
    printf("  mode: %s\n", mode_name(options->mode));
    printf("  rounds: %u\n", options->rounds);
    if (options->key_is_set) {
        printf("  key: 0x%016" PRIx64 "\n", options->key);
    } else {
        printf("  master keys: %zu uniformly random keys\n", options->key_count);
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
        }
    }
    printf("  %s: 0x%08" PRIx32 "\n", mask_label(options->mode), options->mask);
    printf("  spectrum memory: %.2f GiB\n", bytes_to_gib((uint64_t)spectrum_bytes));
    if (accumulator_bytes != 0u) {
        printf("  sum-squared memory: %.2f GiB\n", bytes_to_gib((uint64_t)accumulator_bytes));
    }
    if (options->use_codebook) {
        printf("  codebook memory: %.2f GiB\n", bytes_to_gib((uint64_t)codebook_bytes));
    } else {
        printf("  codebook memory: 0.00 GiB (streaming mode)\n");
    }
    printf("  minimum total memory: %.2f GiB\n", bytes_to_gib(total_bytes));
    if (physical_memory_bytes != 0u) {
        printf("  detected physical memory: %.2f GiB\n", bytes_to_gib(physical_memory_bytes));
        if (total_bytes > physical_memory_bytes) {
            printf("  feasibility: exceeds detected physical memory\n");
        }
    }
    printf("  top results to print: %zu\n", options->top_k);
}

static void format_signed_power_of_two(double value, char* buffer, size_t buffer_size) {
    const char* sign;
    double exponent;

    if (buffer == NULL || buffer_size == 0u) {
        return;
    }
    if (value == 0.0 || !isfinite(value)) {
        snprintf(buffer, buffer_size, "0");
        return;
    }

    sign = (value < 0.0) ? "-" : "+";
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) {
        exponent = 0.0;
    }
    snprintf(buffer, buffer_size, "%s2^(%.4f)", sign, exponent);
}

static void format_abs_power_of_two(double value, char* buffer, size_t buffer_size) {
    double exponent;

    if (buffer == NULL || buffer_size == 0u) {
        return;
    }
    if (value == 0.0 || !isfinite(value)) {
        snprintf(buffer, buffer_size, "0");
        return;
    }

    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) {
        exponent = 0.0;
    }
    snprintf(buffer, buffer_size, "2^(%.4f)", exponent);
}

static int64_t pinned_linear_walsh_sum(double correlation) {
    return (int64_t)llround(correlation * 4294967296.0);
}

static unsigned int pinned_linear_walsh_v2(int64_t walsh_sum) {
    uint64_t magnitude = walsh_sum < 0
        ? UINT64_C(0) - (uint64_t)walsh_sum
        : (uint64_t)walsh_sum;
    unsigned int value = 0u;

    while ((magnitude & UINT64_C(1)) == 0u) {
        magnitude >>= 1u;
        ++value;
    }
    return value;
}

/*
 * Directly compute C(alpha, beta) for a single fixed (input_mask, output_mask) pair.
 * No spectrum buffer, no FWHT.
 *
 *   C(alpha, beta) = (1/2^32) * sum_{x} (-1)^{ parity(alpha & x)  XOR  parity(beta & E_k(x)) }
 */
static double compute_pinned_linear_correlation(const simon32_exact_key_t* schedule,
                                               uint32_t input_mask,
                                               uint32_t output_mask) {
    long long accum = 0;
    long long x;

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:accum) schedule(static)
#endif
    for (x = 0; x < 4294967296LL; ++x) {
        const uint32_t pt  = (uint32_t)(unsigned long long)x;
        const uint32_t ct  = simon32_exact_encrypt_block(schedule, pt);
        const unsigned int bit = (simon32_exact_hamming_weight(pt & input_mask) & 1u)
                               ^ (simon32_exact_hamming_weight(ct & output_mask) & 1u);
        accum += bit ? -1LL : 1LL;
    }
    return (double)accum / 4294967296.0;
}

static int insert_top_entry(simon32_linear_top_entry_t* entries,
                            size_t entry_count,
                            uint32_t mask,
                            double correlation) {
    size_t index;
    const double score = fabs(correlation);

    if (entry_count == 0u) {
        return 0;
    }
    if (score <= entries[entry_count - 1u].score) {
        return 0;
    }

    entries[entry_count - 1u].mask = mask;
    entries[entry_count - 1u].correlation = correlation;
    entries[entry_count - 1u].score = score;

    for (index = entry_count - 1u; index > 0u; --index) {
        if (entries[index].score <= entries[index - 1u].score) {
            break;
        }

        {
            simon32_linear_top_entry_t tmp = entries[index - 1u];
            entries[index - 1u] = entries[index];
            entries[index] = tmp;
        }
    }

    return 1;
}

static void initialize_top_entries(simon32_linear_top_entry_t* entries, size_t entry_count) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        entries[index].mask = 0u;
        entries[index].correlation = 0.0;
        entries[index].score = -1.0;
    }
}

static void merge_top_entries(simon32_linear_top_entry_t* dst,
                              size_t entry_count,
                              const simon32_linear_top_entry_t* src) {
    size_t index;

    for (index = 0u; index < entry_count; ++index) {
        if (src[index].score < 0.0) {
            break;
        }
        insert_top_entry(dst, entry_count, src[index].mask, src[index].correlation);
    }
}

static void print_top_results(const simon32_linear_options_t* options,
                              const double* spectrum,
                              size_t spectrum_length) {
    simon32_linear_top_entry_t* entries;
    simon32_linear_top_entry_t* local_entries = NULL;
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    char signed_buffer[64];
    char abs_buffer[64];
    size_t index;

    entries = (simon32_linear_top_entry_t*)malloc(options->top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the result buffer (%s).\n", strerror(errno));
        return;
    }

    initialize_top_entries(entries, options->top_k);

#ifdef _OPENMP
    if (options->top_k > 0u && spectrum_length >= (size_t)(1u << 20)) {
        const int thread_count = omp_get_max_threads();

        local_entries = (simon32_linear_top_entry_t*)malloc((size_t)thread_count * options->top_k * sizeof(*local_entries));
        if (local_entries == NULL) {
            fprintf(stderr,
                    "Warning: unable to allocate the OpenMP result buffers (%s). Falling back to serial top-k scan.\n",
                    strerror(errno));
        } else {
            for (index = 0u; index < (size_t)thread_count; ++index) {
                initialize_top_entries(local_entries + index * options->top_k, options->top_k);
            }

            #pragma omp parallel
            {
                simon32_linear_top_entry_t* thread_entries = local_entries + (size_t)omp_get_thread_num() * options->top_k;
                size_t spectrum_index;

                #pragma omp for schedule(static)
                for (spectrum_index = 0u; spectrum_index < spectrum_length; ++spectrum_index) {
                    insert_top_entry(thread_entries,
                                     options->top_k,
                                     (uint32_t)spectrum_index,
                                     spectrum[spectrum_index]);
                }
            }

            for (index = 0u; index < (size_t)thread_count; ++index) {
                merge_top_entries(entries, options->top_k, local_entries + index * options->top_k);
            }
        }
    }
#endif

    if (local_entries == NULL) {
        for (index = 0u; index < spectrum_length; ++index) {
            insert_top_entry(entries, options->top_k, (uint32_t)index, spectrum[index]);
        }
    }

    if (use_rms) {
        printf("Top %zu RMS correlations by absolute value\n", options->top_k);
    } else {
        printf("Top %zu correlations by absolute value\n", options->top_k);
    }
    for (index = 0u; index < options->top_k; ++index) {
        if (entries[index].score < 0.0) {
            break;
        }
        format_abs_power_of_two(entries[index].correlation, abs_buffer, sizeof(abs_buffer));
        if (use_rms) {
            printf("  %2zu. mask=0x%08" PRIx32 " rms=%s\n",
                   index + 1u,
                   entries[index].mask,
                   abs_buffer);
        } else {
            format_signed_power_of_two(entries[index].correlation, signed_buffer, sizeof(signed_buffer));
            printf("  %2zu. mask=0x%08" PRIx32 " correlation=%s abs=%s\n",
                   index + 1u,
                   entries[index].mask,
                   signed_buffer,
                   abs_buffer);
        }
    }

    free(local_entries);
    free(entries);
}

static int parse_options(int argc, char** argv, simon32_linear_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->top_k = 16u;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 32].\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--key") == 0) {
            if (++index >= argc || !parse_u64_hex(argv[index], &options->key)) {
                fprintf(stderr, "Error: --key expects a 64-bit hexadecimal value.\n");
                return -1;
            }
            options->key_is_set = true;
            continue;
        }
        if (strcmp(arg, "--num-keys") == 0) {
            if (++index >= argc || !parse_unsigned_size(argv[index], &options->key_count) || options->key_count == 0u) {
                fprintf(stderr, "Error: --num-keys expects a positive integer.\n");
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(arg, "--seed") == 0) {
            if (++index >= argc || !parse_u64_hex(argv[index], &options->seed)) {
                fprintf(stderr, "Error: --seed expects a 64-bit hexadecimal or decimal value.\n");
                return -1;
            }
            options->seed_is_set = true;
            continue;
        }
        if (strcmp(arg, "--input-mask") == 0) {
            if (++index >= argc || !parse_u32_hex(argv[index], &options->mask)) {
                fprintf(stderr, "Error: --input-mask expects a 32-bit hexadecimal value.\n");
                return -1;
            }
            options->mode = SIMON32_LINEAR_FIXED_INPUT_MASK;
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--output-mask") == 0) {
            uint32_t tmp_mask;
            if (++index >= argc || !parse_u32_hex(argv[index], &tmp_mask)) {
                fprintf(stderr, "Error: --output-mask expects a 32-bit hexadecimal value.\n");
                return -1;
            }
            if (options->mode_is_set && options->mode == SIMON32_LINEAR_FIXED_INPUT_MASK) {
                /* --input-mask was already given: pin both sides, skip FWHT entirely. */
                options->pinned_mask = tmp_mask;
                options->pinned_mask_is_set = true;
            } else {
                options->mask = tmp_mask;
                options->mode = SIMON32_LINEAR_FIXED_OUTPUT_MASK;
                options->mode_is_set = true;
            }
            continue;
        }
        if (strcmp(arg, "--top") == 0) {
            if (++index >= argc || !parse_unsigned_size(argv[index], &options->top_k) || options->top_k == 0u) {
                fprintf(stderr, "Error: --top expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--gpu-device") == 0) {
            size_t gpu_device;
            if (++index >= argc || !parse_unsigned_size(argv[index], &gpu_device) || gpu_device > INT_MAX) {
                fprintf(stderr, "Error: --gpu-device expects a non-negative integer.\n");
                return -1;
            }
            options->gpu_device = (int)gpu_device;
            continue;
        }
        if (strcmp(arg, "--codebook") == 0) {
            options->use_codebook = true;
            continue;
        }
        if (strcmp(arg, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(arg, "--unsafe-memory") == 0) {
            options->unsafe_memory = true;
            continue;
        }
        if (strcmp(arg, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (strcmp(arg, "--allow-any-mask") == 0) {
            options->allow_any_mask = true;
            continue;
        }
        if (strcmp(arg, "--verbose") == 0) {
            options->verbose = true;
            continue;
        }
        if (strcmp(arg, "--csv-out") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --csv-out expects a file path.\n");
                return -1;
            }
            options->csv_out_path = argv[index];
            options->csv_out_is_set = true;
            continue;
        }

        fprintf(stderr, "Error: unknown option '%s'.\n", arg);
        return -1;
    }

    if (options->key_is_set == options->key_count_is_set) {
        fprintf(stderr, "Error: choose exactly one of --key or --num-keys.\n");
        return -1;
    }
    if (options->seed_is_set && !options->key_count_is_set) {
        fprintf(stderr, "Error: --seed is only valid together with --num-keys.\n");
        return -1;
    }
    if (!options->mode_is_set) {
        fprintf(stderr, "Error: choose exactly one of --input-mask or --output-mask.\n");
        return -1;
    }
    if (!simon32_exact_rounds_supported(options->rounds)) {
        fprintf(stderr, "Error: --rounds must be in [1, 32].\n");
        return -1;
    }
    if (!options->allow_any_mask && !simon32_exact_has_hamming_weight_one_or_two(options->mask)) {
        fprintf(stderr,
                "Error: the fixed mask must have Hamming weight 1 or 2 under the current guideline.\n"
                "Use --allow-any-mask to bypass this check.\n");
        return -1;
    }

    return 0;
}

/* -------------------------------------------------------------------------
 * Distribution summary printed at the end of a pinned-pair multi-key run.
 * Shows basic statistics and a 20-bin ASCII histogram of the signed
 * per-key correlation values.
 * ------------------------------------------------------------------------- */
#define PINNED_LINEAR_HIST_BINS 20

static void print_pinned_linear_distribution(const double* values,
                                              size_t count,
                                              double rms) {
    double vmin, vmax, vsum, vmean, sq_dev, vstd;
    size_t hist[PINNED_LINEAR_HIST_BINS];
    size_t max_count, bar_len, i, j;
    double bin_width;
    char rms_buf[64];

    if (count == 0u) {
        return;
    }

    vmin = vmax = values[0];
    vsum = 0.0;
    for (i = 0u; i < count; ++i) {
        if (values[i] < vmin) vmin = values[i];
        if (values[i] > vmax) vmax = values[i];
        vsum += values[i];
    }
    vmean = vsum / (double)count;
    sq_dev = 0.0;
    for (i = 0u; i < count; ++i) {
        const double d = values[i] - vmean;
        sq_dev += d * d;
    }
    vstd = sqrt(sq_dev / (double)count);

    format_abs_power_of_two(rms, rms_buf, sizeof(rms_buf));
    printf("\nStatistics over %zu keys:\n", count);
    printf("  min          = %+.4e\n", vmin);
    printf("  max          = %+.4e\n", vmax);
    printf("  signed mean  = %+.4e\n", vmean);
    printf("  std          =  %.4e\n", vstd);
    printf("  rms          =  %s\n",   rms_buf);
    if (rms > 0.0) {
        printf("  mean^2/rms^2 =  %.4f\n", (vmean * vmean) / (rms * rms));
    }
    printf("  note: rms is the strength metric; the signed mean is E[c] and\n");
    printf("        measures sign consistency across keys, not strength.\n");
    printf("        Figures plot mean|c|, a third and different quantity.\n");

    if (vmax - vmin < 1e-300) {
        printf("  (all values identical, no histogram)\n");
        return;
    }

    memset(hist, 0, sizeof(hist));
    bin_width = (vmax - vmin) / (double)PINNED_LINEAR_HIST_BINS;
    for (i = 0u; i < count; ++i) {
        size_t bin = (size_t)((values[i] - vmin) / bin_width);
        if (bin >= PINNED_LINEAR_HIST_BINS) bin = PINNED_LINEAR_HIST_BINS - 1u;
        hist[bin]++;
    }

    max_count = 0u;
    for (i = 0u; i < PINNED_LINEAR_HIST_BINS; ++i) {
        if (hist[i] > max_count) max_count = hist[i];
    }

    printf("\n  Histogram (signed correlation per key):\n");
    for (i = 0u; i < PINNED_LINEAR_HIST_BINS; ++i) {
        const double lo = vmin + (double)i * bin_width;
        const double hi = lo + bin_width;
        bar_len = (max_count > 0u) ? (hist[i] * 40u / max_count) : 0u;
        printf("  [%+.3e, %+.3e) |", lo, hi);
        for (j = 0u; j < bar_len; ++j) printf("#");
        for (j = bar_len; j < 40u; ++j) printf(" ");
        printf("| %3zu\n", hist[i]);
    }
}

static void write_pinned_linear_csv(const char* path,
                                     const simon32_linear_options_t* options,
                                     const uint64_t* keys,
                                     const double* values,
                                     size_t count) {
    size_t i;
    FILE* f = fopen(path, "w");
    if (f == NULL) {
        fprintf(stderr, "Warning: cannot write CSV to '%s': %s\n",
                path, strerror(errno));
        return;
    }
    fprintf(f, "# type=Linear rounds=%u input_mask=0x%08" PRIx32
               " output_mask=0x%08" PRIx32 " seed=0x%016" PRIx64 " keys=%zu\n",
            options->rounds, options->mask, options->pinned_mask,
            options->seed, count);
    fprintf(f, "key_index,key_hex,value,walsh_sum,walsh_v2\n");
    for (i = 0u; i < count; ++i) {
        const int64_t walsh_sum = pinned_linear_walsh_sum(values[i]);

        if (walsh_sum == 0) {
            fprintf(f, "%zu,0x%016" PRIx64 ",%.17g,%" PRId64 ",exact_zero\n",
                    i, keys ? keys[i] : (uint64_t)0u, values[i], walsh_sum);
        } else {
            fprintf(f, "%zu,0x%016" PRIx64 ",%.17g,%" PRId64 ",%u\n",
                    i, keys ? keys[i] : (uint64_t)0u, values[i], walsh_sum,
                    pinned_linear_walsh_v2(walsh_sum));
        }
    }
    fclose(f);
    {
        char abs_csv[4096];
        const char* display = realpath(path, abs_csv) ? abs_csv : path;
        fprintf(stderr, "  CSV saved: %s\n", display);
        fprintf(stderr, "  Plot with:\n");
        fprintf(stderr, "    python3 %s %s\n", g_plot_script, display);
    }
}

/* -------------------------------------------------------------------------
 * Pinned-pair path: both input mask and output mask are fixed.
 * ------------------------------------------------------------------------- */
static int run_pinned_linear(const simon32_linear_options_t* options) {
    const size_t effective_key_count = options->key_count_is_set ? options->key_count : 1u;
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    const bool save_csv = options->csv_out_is_set && use_rms;
    const bool use_gpu = fwht_has_gpu();
    uint64_t random_state = 0u;
    double sum_sq = 0.0;
    double* values = NULL;
    uint64_t* keys = NULL;
    size_t key_index;
    size_t exact_zero_count = 0u;
    unsigned int minimum_walsh_v2 = UINT_MAX;
    char abs_buf[64];
    char signed_buf[64];
    time_t t_start;
    time_t t_now;

    print_plan_pinned(options);
    if (options->dry_run) {
        return 0;
    }

    values = (double*)malloc(effective_key_count * sizeof(*values));
    if (values == NULL) {
        fprintf(stderr, "Error: unable to allocate per-key values buffer.\n");
        return 1;
    }
    keys = (uint64_t*)malloc(effective_key_count * sizeof(*keys));
    if (keys == NULL) {
        fprintf(stderr, "Error: unable to allocate per-key keys buffer.\n");
        free(values);
        return 1;
    }

    if (options->key_count_is_set) {
        random_state = options->seed;
    }

    for (key_index = 0u; key_index < effective_key_count; ++key_index) {
        const uint64_t master_key = options->key_is_set
            ? options->key
            : splitmix64_next(&random_state);
        keys[key_index] = master_key;
    }

    t_start = time(NULL);
    if (use_gpu) {
        const fwht_status_t status = simon32_exact_gpu_linear_pinned_correlations(
            NULL, options->rounds, keys, effective_key_count, options->mask,
            options->pinned_mask, values, NULL, options->gpu_device);
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU pinned linear analysis failed: %s.\n",
                    fwht_error_string(status));
            free(keys);
            free(values);
            return 1;
        }
    } else {
        for (key_index = 0u; key_index < effective_key_count; ++key_index) {
            simon32_exact_key_t schedule;

            if (effective_key_count > 1u) {
                fprintf(stderr, "  [key %zu/%zu]  %.0f%%\r",
                        key_index + 1u, effective_key_count,
                        100.0 * (double)key_index / (double)effective_key_count);
                fflush(stderr);
            }
            if (!simon32_exact_init_key_le64(&schedule, keys[key_index], options->rounds)) {
                fprintf(stderr, "\nError: unable to initialize the Simon32 key schedule.\n");
                free(keys);
                free(values);
                return 1;
            }
            values[key_index] = compute_pinned_linear_correlation(
                &schedule, options->mask, options->pinned_mask);
        }
    }

    for (key_index = 0u; key_index < effective_key_count; ++key_index) {
        const double corr = values[key_index];
        const int64_t walsh_sum = pinned_linear_walsh_sum(corr);

        sum_sq += corr * corr;
        if (walsh_sum == 0) {
            ++exact_zero_count;
        } else {
            const unsigned int walsh_v2 = pinned_linear_walsh_v2(walsh_sum);

            if (walsh_v2 < minimum_walsh_v2) {
                minimum_walsh_v2 = walsh_v2;
            }
        }
        if (use_rms && options->verbose) {
            format_signed_power_of_two(corr, signed_buf, sizeof(signed_buf));
            format_abs_power_of_two(corr, abs_buf, sizeof(abs_buf));
            if (walsh_sum == 0) {
                printf("  key[%zu]=0x%016" PRIx64
                       "  correlation=%s  abs=%s  walsh_v2=exact_zero\n",
                       key_index, keys[key_index], signed_buf, abs_buf);
            } else {
                printf("  key[%zu]=0x%016" PRIx64
                       "  correlation=%s  abs=%s  walsh_v2=%u\n",
                       key_index, keys[key_index], signed_buf, abs_buf,
                       pinned_linear_walsh_v2(walsh_sum));
            }
        }
        if (!use_rms) {
            format_signed_power_of_two(corr, signed_buf, sizeof(signed_buf));
            format_abs_power_of_two(corr, abs_buf, sizeof(abs_buf));
            if (walsh_sum == 0) {
                printf("  key[0]=0x%016" PRIx64
                       "  correlation=%s  abs=%s  walsh_v2=exact_zero\n",
                       keys[key_index], signed_buf, abs_buf);
            } else {
                printf("  key[0]=0x%016" PRIx64
                       "  correlation=%s  abs=%s  walsh_v2=%u\n",
                       keys[key_index], signed_buf, abs_buf,
                       pinned_linear_walsh_v2(walsh_sum));
            }
        }
    }

    if (effective_key_count > 1u) {
        t_now = time(NULL);
        fprintf(stderr, "  [key %zu/%zu]  100%%  (%.0f s elapsed)\n",
                effective_key_count, effective_key_count,
                difftime(t_now, t_start));
    }

    if (use_rms) {
        const double rms = sqrt(sum_sq / (double)effective_key_count);
        format_abs_power_of_two(rms, abs_buf, sizeof(abs_buf));
        printf("  rms=%s  (over %zu keys)\n", abs_buf, effective_key_count);
        print_pinned_linear_distribution(values, effective_key_count, rms);
    }

    if (minimum_walsh_v2 == UINT_MAX) {
        printf("  minimum Walsh v2: exact_zero (all %zu tested keys)\n",
               effective_key_count);
    } else {
        printf("  minimum Walsh v2: %u  (over %zu tested keys; %zu exact zero)\n",
               minimum_walsh_v2, effective_key_count, exact_zero_count);
    }

    if (save_csv) {
        write_pinned_linear_csv(options->csv_out_path, options,
                                keys, values, effective_key_count);
    } else if (options->csv_out_is_set && !use_rms) {
        fprintf(stderr,
                "Note: --csv-out is only written in multi-key RMS mode (--num-keys > 1).\n");
    }

    free(keys);
    free(values);
    return 0;
}

static fwht_status_t simon32_linear_build_codebook(const simon32_linear_options_t* options,
                                                    const simon32_exact_key_t* schedule,
                                                    uint32_t* codebook,
                                                    size_t codebook_length,
                                                    bool forward) {
    if (fwht_has_gpu()) {
        return forward
            ? simon32_exact_gpu_build_forward_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device)
            : simon32_exact_gpu_build_inverse_codebook(schedule, codebook, codebook_length,
                                                        options->gpu_device);
    }
    return forward
        ? simon32_exact_build_forward_codebook(schedule, codebook, codebook_length)
        : simon32_exact_build_inverse_codebook(schedule, codebook, codebook_length);
}

int main(int argc, char** argv) {
    simon32_linear_options_t options;
    simon32_exact_key_t schedule;

    resolve_plot_script(argv[0]);
    fwht_status_t status;
    size_t spectrum_length;
    size_t spectrum_bytes;
    size_t accumulator_bytes;
    size_t codebook_bytes;
    size_t effective_key_count;
    size_t key_index;
    uint64_t random_state = 0u;
    uint64_t physical_memory_bytes;
    uint64_t total_bytes;
    double* spectrum = NULL;
    double* sum_squared = NULL;
    uint32_t* codebook = NULL;
    int parse_status;
    bool use_rms;

    parse_status = parse_options(argc, argv, &options);
    if (parse_status > 0) {
        return 0;
    }
    if (parse_status < 0) {
        print_usage(argv[0]);
        return 1;
    }

#ifdef USE_CUDA
    if (fwht_has_gpu() && fwht_gpu_select_device(options.gpu_device) != FWHT_SUCCESS) {
        fprintf(stderr, "Error: unable to select CUDA device %d.\n", options.gpu_device);
        return 1;
    }
#endif

    if (!prepare_random_key_seed(&options)) {
        return 1;
    }

    /* Pinned-pair mode: both input and output mask are fixed.
     * Skip spectrum allocation and FWHT entirely. */
    if (options.pinned_mask_is_set) {
        return run_pinned_linear(&options);
    }

    use_rms = options.key_count_is_set && options.key_count > 1u;

    spectrum_length = simon32_exact_domain_size();
    spectrum_bytes = simon32_exact_required_spectrum_bytes();
    accumulator_bytes = (options.key_count_is_set && options.key_count > 1u) ? spectrum_bytes : 0u;
    codebook_bytes = options.use_codebook ? simon32_exact_required_codebook_bytes() : 0u;
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    total_bytes = (uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes + (uint64_t)codebook_bytes;
    physical_memory_bytes = detect_physical_memory_bytes();
    if (spectrum_length == 0u || spectrum_bytes == 0u) {
        fprintf(stderr, "Error: exact Simon32 analysis is unavailable on this platform.\n");
        return 1;
    }

    print_plan(&options, spectrum_bytes, accumulator_bytes, codebook_bytes);
    if (options.dry_run) {
        return 0;
    }
    if (!options.force) {
        fprintf(stderr,
                "Refusing to run without --force because exact Simon32 linear analysis needs a huge buffer.\n");
        return 2;
    }
    if (physical_memory_bytes != 0u && total_bytes > physical_memory_bytes && !options.unsafe_memory) {
        fprintf(stderr,
                "Refusing to run because the requested memory (%.2f GiB) exceeds detected physical memory (%.2f GiB).\n"
                "Use --dry-run to inspect the plan, or add --unsafe-memory if you intentionally want to oversubscribe RAM.\n",
                bytes_to_gib(total_bytes),
                bytes_to_gib(physical_memory_bytes));
        return 2;
    }

    spectrum = (double*)malloc(spectrum_bytes);
    if (spectrum == NULL) {
        fprintf(stderr,
                "Error: unable to allocate the spectrum buffer (%.2f GiB, %s).\n",
                bytes_to_gib((uint64_t)spectrum_bytes),
                strerror(errno));
        return 1;
    }

    if (options.key_count_is_set && options.key_count > 1u) {
        sum_squared = (double*)calloc(spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the RMS accumulator buffer (%.2f GiB, %s).\n",
                    bytes_to_gib((uint64_t)accumulator_bytes),
                    strerror(errno));
            free(spectrum);
            return 1;
        }
    }

    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the codebook buffer (%.2f GiB, %s).\n",
                    bytes_to_gib((uint64_t)codebook_bytes),
                    strerror(errno));
            free(sum_squared);
            free(spectrum);
            return 1;
        }
    }

    if (options.key_count_is_set) {
        random_state = options.seed;
    }

    for (key_index = 0u; key_index < effective_key_count; ++key_index) {
        const uint64_t master_key = options.key_is_set ? options.key : splitmix64_next(&random_state);

        if (!simon32_exact_init_key_le64(&schedule, master_key, options.rounds)) {
            fprintf(stderr, "Error: unable to initialize the Simon32 key schedule.\n");
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }

        if (options.use_codebook) {
            status = simon32_linear_build_codebook(&options,
                                                    &schedule,
                                                    codebook,
                                                    spectrum_length,
                                                    options.mode != SIMON32_LINEAR_FIXED_INPUT_MASK);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n", fwht_error_string(status));
                free(codebook);
                free(sum_squared);
                free(spectrum);
                return 1;
            }
        }

        if (options.mode == SIMON32_LINEAR_FIXED_INPUT_MASK) {
            status = simon32_exact_linear_output_spectrum_from_input_mask(&schedule,
                                                                          options.mask,
                                                                          codebook,
                                                                          NULL,
                                                                          spectrum,
                                                                          spectrum_length);
        } else {
            status = simon32_exact_linear_input_spectrum_from_output_mask(&schedule,
                                                                          options.mask,
                                                                          codebook,
                                                                          NULL,
                                                                          spectrum,
                                                                          spectrum_length);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: linear analysis failed: %s.\n", fwht_error_string(status));
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }

        if (options.key_count_is_set && options.key_count > 1u) {
            simon32_exact_accumulate_squared_values(sum_squared, spectrum, spectrum_length);
        }
    }

    if (use_rms) {
        simon32_exact_finish_rms(spectrum, sum_squared, spectrum_length, effective_key_count);
    }

    print_top_results(&options, spectrum, spectrum_length);

    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}
