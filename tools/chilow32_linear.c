#include "chilow32_cli_common.h"
#include "../ciphers/chilow/chilow32_exact.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint32_t mask;
    double value;
} chilow32_linear_entry_t;

typedef struct {
    unsigned int rounds;
    uint64_t key_high;
    uint64_t key_low;
    uint64_t tweak;
    uint64_t seed;
    uint32_t input_mask;
    uint32_t output_mask;
    size_t key_count;
    size_t top_k;
    int num_threads;
    int gpu_device;
    fwht_backend_t backend;
    bool rounds_set;
    bool key_high_set;
    bool key_low_set;
    bool tweak_set;
    bool seed_set;
    bool input_mask_set;
    bool output_mask_set;
    bool key_count_set;
    bool codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool allow_any_mask;
    bool verbose;
    const char* csv_out_path;
    bool csv_out_set;
} chilow32_linear_options_t;

static void chilow32_linear_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <1-8> (--key-high <hex64> --key-low <hex64> --tweak <hex64> | --num-keys <n> [--seed <u64>]) (--input-mask <hex32> | --output-mask <hex32> | --input-mask <hex32> --output-mask <hex32>) [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>       Number of complete ChiLow-32 decryption rounds (1-8).\n"
            "  --key-high <hex>   High 64 bits of one 128-bit master key.\n"
            "  --key-low <hex>    Low 64 bits of one 128-bit master key.\n"
            "  --tweak <hex>      One 64-bit tweak for single-triple mode.\n"
            "  --num-keys <n>     Sample n independent key/tweak triples and report RMS.\n"
            "  --seed <u64>       Reproducible seed for multi-key triple sampling.\n"
            "  --input-mask <hex> Fix a ciphertext-side mask and rank plaintext-side masks.\n"
            "  --output-mask <hex> Fix a plaintext-side mask and rank ciphertext-side masks.\n"
            "  --backend <name>   FWHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>      OpenMP thread count for host table generation.\n"
            "  --gpu-device <n>   Logical CUDA device index for the GPU backend (default: 0).\n"
            "  --top <n>          Number of strongest masks to print (default: 16).\n"
            "  --codebook         Materialize the relevant 16 GiB permutation codebook.\n"
            "  --allow-any-mask   Bypass the Hamming-weight 1 or 2 guideline check.\n"
            "  --verbose          Print every sampled key/tweak triple in RMS mode.\n"
            "  --csv-out <path>   Save pinned multi-configuration values to CSV.\n"
            "  --dry-run          Print the exact-memory plan without allocating it.\n"
            "  --force            Permit the full 2^32-point spectrum allocation.\n"
            "  --unsafe-memory    Permit full analysis beyond detected physical RAM.\n"
            "  --help             Show this message.\n"
            "\n"
            "The pinned-pair form (--input-mask with --output-mask) uses O(1) memory and does not require --force.\n",
            program);
}

static int chilow32_linear_parse_backend(const char* text, fwht_backend_t* backend) {
    if (strcmp(text, "auto") == 0) *backend = FWHT_BACKEND_AUTO;
    else if (strcmp(text, "cpu") == 0) *backend = FWHT_BACKEND_CPU;
    else if (strcmp(text, "openmp") == 0) *backend = FWHT_BACKEND_OPENMP;
    else if (strcmp(text, "gpu") == 0) *backend = FWHT_BACKEND_GPU;
    else return 0;
    return 1;
}

static uint64_t chilow32_linear_detect_physical_memory_bytes(void) {
#if defined(__APPLE__)
    uint64_t memory_bytes = 0u;
    size_t size = sizeof(memory_bytes);

    return sysctlbyname("hw.memsize", &memory_bytes, &size, NULL, 0) == 0
        ? memory_bytes
        : 0u;
#elif defined(__linux__)
    const long page_size = sysconf(_SC_PAGESIZE);
    const long page_count = sysconf(_SC_PHYS_PAGES);

    return page_size > 0 && page_count > 0
        ? (uint64_t)page_size * (uint64_t)page_count
        : 0u;
#else
    return 0u;
#endif
}

static int chilow32_linear_parse_options(int argc, char** argv, chilow32_linear_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->backend = FWHT_BACKEND_AUTO;
    options->top_k = 16u;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            chilow32_linear_usage(argv[0]);
            return -1;
        }
        if (strcmp(argument, "--codebook") == 0) {
            options->codebook = true;
            continue;
        }
        if (strcmp(argument, "--force") == 0) {
            options->force = true;
            continue;
        }
        if (strcmp(argument, "--unsafe-memory") == 0) {
            options->unsafe_memory = true;
            continue;
        }
        if (strcmp(argument, "--dry-run") == 0) {
            options->dry_run = true;
            continue;
        }
        if (strcmp(argument, "--allow-any-mask") == 0) {
            options->allow_any_mask = true;
            continue;
        }
        if (strcmp(argument, "--verbose") == 0) {
            options->verbose = true;
            continue;
        }
        if (index + 1 >= argc) return 0;
        if (strcmp(argument, "--rounds") == 0) {
            size_t value;
            if (!chilow32_cli_parse_size(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->rounds = (unsigned int)value;
            options->rounds_set = true;
        } else if (strcmp(argument, "--key-high") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->key_high)) return 0;
            options->key_high_set = true;
        } else if (strcmp(argument, "--key-low") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->key_low)) return 0;
            options->key_low_set = true;
        } else if (strcmp(argument, "--tweak") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->tweak)) return 0;
            options->tweak_set = true;
        } else if (strcmp(argument, "--seed") == 0) {
            if (!chilow32_cli_parse_u64(argv[++index], &options->seed)) return 0;
            options->seed_set = true;
        } else if (strcmp(argument, "--input-mask") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->input_mask = (uint32_t)value;
            options->input_mask_set = true;
        } else if (strcmp(argument, "--output-mask") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->output_mask = (uint32_t)value;
            options->output_mask_set = true;
        } else if (strcmp(argument, "--num-keys") == 0) {
            if (!chilow32_cli_parse_size(argv[++index], &options->key_count) || options->key_count == 0u) return 0;
            options->key_count_set = true;
        } else if (strcmp(argument, "--top") == 0) {
            if (!chilow32_cli_parse_size(argv[++index], &options->top_k) || options->top_k == 0u) return 0;
        } else if (strcmp(argument, "--threads") == 0) {
            size_t value;
            if (!chilow32_cli_parse_size(argv[++index], &value) || value > INT_MAX) return 0;
            options->num_threads = (int)value;
        } else if (strcmp(argument, "--gpu-device") == 0) {
            size_t value;
            if (!chilow32_cli_parse_size(argv[++index], &value) || value > INT_MAX) return 0;
            options->gpu_device = (int)value;
        } else if (strcmp(argument, "--backend") == 0) {
            if (!chilow32_linear_parse_backend(argv[++index], &options->backend)) return 0;
        } else if (strcmp(argument, "--csv-out") == 0) {
            options->csv_out_path = argv[++index];
            options->csv_out_set = true;
        } else {
            return 0;
        }
    }
    return 1;
}

static int chilow32_linear_validate_options(const chilow32_linear_options_t* options) {
    const bool single_triple = options->key_high_set || options->key_low_set || options->tweak_set;
    const uint32_t fixed_mask = options->input_mask_set ? options->input_mask : options->output_mask;

    return options->rounds_set && chilow32_exact_rounds_supported(options->rounds) &&
        (options->input_mask_set || options->output_mask_set) &&
        (!single_triple || (options->key_high_set && options->key_low_set && options->tweak_set)) &&
        !(single_triple && options->key_count_set) && (single_triple || options->key_count_set) &&
        (!options->seed_set || options->key_count_set) &&
        (options->allow_any_mask || chilow32_exact_has_hamming_weight_one_or_two(fixed_mask)) &&
        (options->backend != FWHT_BACKEND_OPENMP || fwht_has_openmp()) &&
        (options->backend != FWHT_BACKEND_GPU || fwht_has_gpu());
}

static double chilow32_linear_pinned_correlation(const chilow32_exact_key_t* schedule,
                                                  uint32_t input_mask,
                                                  uint32_t output_mask) {
    long long sum = 0;
    long long value;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (value = 0; value < 4294967296LL; ++value) {
        const uint32_t ciphertext = (uint32_t)(uint64_t)value;
        const uint32_t plaintext = chilow32_exact_decrypt_block(schedule, ciphertext);
        const unsigned int parity = (chilow32_exact_hamming_weight(ciphertext & input_mask) ^
                                     chilow32_exact_hamming_weight(plaintext & output_mask)) & 1u;
        sum += parity == 0u ? 1LL : -1LL;
    }
    return (double)sum * (1.0 / 4294967296.0);
}

static void chilow32_linear_insert_top(chilow32_linear_entry_t* entries,
                                       size_t count,
                                       uint32_t mask,
                                       double value) {
    size_t index;
    for (index = 0u; index < count; ++index) {
        if (fabs(value) > fabs(entries[index].value)) {
            size_t shift;
            for (shift = count - 1u; shift > index; --shift) entries[shift] = entries[shift - 1u];
            entries[index].mask = mask;
            entries[index].value = value;
            return;
        }
    }
}

static void chilow32_linear_print_power(double value, char* output, size_t output_length) {
    if (value == 0.0) snprintf(output, output_length, "0");
    else snprintf(output, output_length, "%c2^(%.6f)", value < 0.0 ? '-' : '+', log2(fabs(value)));
}

static void chilow32_linear_write_pinned_csv(const char* path,
                                              const chilow32_linear_options_t* options,
                                              const chilow32_cli_parameters_t* parameters,
                                              const double* values,
                                              size_t count) {
    FILE* output;
    size_t index;

    output = fopen(path, "w");
    if (output == NULL) {
        fprintf(stderr, "Warning: cannot write CSV to '%s': %s\n", path, strerror(errno));
        return;
    }
    fprintf(output,
            "# type=linear rounds=%u input_mask=0x%08" PRIx32
            " output_mask=0x%08" PRIx32 " seed=0x%016" PRIx64 " configurations=%zu\n",
            options->rounds,
            options->input_mask,
            options->output_mask,
            options->seed,
            count);
    fputs("configuration_index,key_high_hex,key_low_hex,tweak_hex,value\n", output);
    for (index = 0u; index < count; ++index) {
        fprintf(output,
                "%zu,0x%016" PRIx64 ",0x%016" PRIx64 ",0x%016" PRIx64 ",%.17g\n",
                index,
                parameters[index].key_high,
                parameters[index].key_low,
                parameters[index].tweak,
                values[index]);
    }
    fclose(output);
    fprintf(stderr, "  CSV saved: %s\n", path);
}

int main(int argc, char** argv) {
    chilow32_linear_options_t options;
    const int parse_result = chilow32_linear_parse_options(argc, argv, &options);
    const bool pinned_pair = options.input_mask_set && options.output_mask_set;
    const bool single_triple = options.key_high_set || options.key_low_set || options.tweak_set;
    const size_t spectrum_length = chilow32_exact_domain_size();
    const size_t spectrum_bytes = chilow32_exact_required_spectrum_bytes();
    const size_t codebook_bytes = chilow32_exact_required_codebook_bytes();
    uint64_t total_bytes;
    uint64_t physical_memory_bytes;
    size_t sample_count;
    size_t sample_index;
    double* spectrum = NULL;
    double* sum_squared = NULL;
    uint32_t* codebook = NULL;
    fwht_context_t* context = NULL;
    chilow32_gpu_linear_state_t* gpu_linear_state = NULL;
    chilow32_exact_context_t inverse_context;
    int inverse_context_ready = 0;
    bool use_gpu_rms_accumulator;

    if (parse_result < 0) return 0;
    if (parse_result == 0 || !chilow32_linear_validate_options(&options)) {
        chilow32_linear_usage(argv[0]);
        return 1;
    }
    if (!single_triple && !options.seed_set && !chilow32_cli_random_u64(&options.seed)) {
        fputs("Error: unable to obtain a random seed.\n", stderr);
        return 1;
    }
    if (options.backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fputs("Error: the GPU FWHT backend is unavailable in this build.\n", stderr);
        return 1;
    }
#ifdef _OPENMP
    if (options.num_threads > 0) omp_set_num_threads(options.num_threads);
#endif
    sample_count = single_triple ? 1u : options.key_count;
    use_gpu_rms_accumulator = options.backend == FWHT_BACKEND_GPU && sample_count > 1u;
    total_bytes = (uint64_t)spectrum_bytes *
        (sample_count > 1u && !use_gpu_rms_accumulator ? 2u : 1u) +
        (options.codebook ? (uint64_t)codebook_bytes : 0u);
    physical_memory_bytes = chilow32_linear_detect_physical_memory_bytes();

    printf("ChiLow-32 exact linear analysis\n");
    printf("  rounds: %u\n", options.rounds);
    printf("  backend: %s\n", fwht_backend_name(options.backend));
    if (pinned_pair) {
        printf("  input mask: 0x%08" PRIx32 "\n", options.input_mask);
        printf("  output mask: 0x%08" PRIx32 "\n", options.output_mask);
        printf("  memory: O(1) pinned-pair enumeration\n");
    } else {
        printf("  fixed %s mask: 0x%08" PRIx32 "\n",
               options.input_mask_set ? "input" : "output",
               options.input_mask_set ? options.input_mask : options.output_mask);
        printf("  spectrum memory: %.2f GiB\n", (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
        if (sample_count > 1u) {
            printf("  RMS accumulator: %.2f GiB (%s)\n",
                   (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0),
                   use_gpu_rms_accumulator ? "GPU" : "host");
        }
        if (options.codebook) printf("  codebook memory: %.2f GiB\n", (double)codebook_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (single_triple) {
        const chilow32_cli_parameters_t parameters = {options.key_high, options.key_low, options.tweak};
        printf("  ");
        chilow32_cli_print_parameters(&parameters);
        printf("\n");
    } else {
        printf("  key/tweak triples: %zu independently sampled\n", sample_count);
        printf("  seed: 0x%016" PRIx64 "\n", options.seed);
    }
    if (options.dry_run) return 0;

    if (pinned_pair) {
        double sum_squared_value = 0.0;
        double single_correlation = 0.0;
        const bool save_csv = options.csv_out_set && sample_count > 1u;
        chilow32_cli_parameters_t* sampled_parameters = NULL;
        double* sampled_values = NULL;

        if (save_csv) {
            sampled_parameters = (chilow32_cli_parameters_t*)malloc(
                sample_count * sizeof(*sampled_parameters));
            sampled_values = (double*)malloc(sample_count * sizeof(*sampled_values));
            if (sampled_parameters == NULL || sampled_values == NULL) {
                fputs("Error: could not allocate pinned CSV output buffers.\n", stderr);
                free(sampled_values);
                free(sampled_parameters);
                return 1;
            }
        }
        for (sample_index = 0u; sample_index < sample_count; ++sample_index) {
            chilow32_cli_parameters_t parameters;
            chilow32_exact_key_t schedule;
            double correlation;
            if (single_triple) {
                parameters.key_high = options.key_high;
                parameters.key_low = options.key_low;
                parameters.tweak = options.tweak;
            } else chilow32_cli_derive_parameters(options.seed, sample_index, &parameters);
            if (!chilow32_exact_init_key(&schedule, parameters.key_high, parameters.key_low,
                                         parameters.tweak, options.rounds)) {
                free(sampled_values);
                free(sampled_parameters);
                return 1;
            }
            if (options.backend == FWHT_BACKEND_GPU) {
#ifdef USE_CUDA
                const fwht_status_t status = chilow32_exact_gpu_linear_pinned_correlation(
                    &schedule, options.input_mask, options.output_mask, &correlation, options.gpu_device);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: %s\n", fwht_error_string(status));
                    return 1;
                }
#else
                free(sampled_values);
                free(sampled_parameters);
                return 1;
#endif
            } else {
                correlation = chilow32_linear_pinned_correlation(&schedule,
                                                                  options.input_mask,
                                                                  options.output_mask);
            }
            sum_squared_value += correlation * correlation;
            single_correlation = correlation;
            if (save_csv) {
                sampled_parameters[sample_index] = parameters;
                sampled_values[sample_index] = correlation;
            }
            if (options.verbose) {
                char formatted[64];
                chilow32_linear_print_power(correlation, formatted, sizeof(formatted));
                printf("  sample %zu: ", sample_index + 1u);
                chilow32_cli_print_parameters(&parameters);
                printf(" correlation=%s\n", formatted);
            }
        }
        {
            const double result = sample_count == 1u
                ? single_correlation
                : sqrt(sum_squared_value / (double)sample_count);
            char formatted[64];
            chilow32_linear_print_power(result, formatted, sizeof(formatted));
            printf("%s: %s\n", sample_count == 1u ? "correlation" : "RMS correlation", formatted);
        }
        if (save_csv) {
            chilow32_linear_write_pinned_csv(options.csv_out_path,
                                              &options,
                                              sampled_parameters,
                                              sampled_values,
                                              sample_count);
        } else if (options.csv_out_set) {
            fputs("Note: --csv-out is only written in multi-configuration RMS mode (--num-keys > 1).\n",
                  stderr);
        }
        free(sampled_values);
        free(sampled_parameters);
        return 0;
    }

    if (!options.force) {
        fputs("Error: full-spectrum analysis requires --force after reviewing the memory plan.\n", stderr);
        return 1;
    }
    if (!options.unsafe_memory && physical_memory_bytes != 0u && total_bytes > physical_memory_bytes) {
        fprintf(stderr,
                "Error: requested full-spectrum memory (%.2f GiB) exceeds detected physical memory (%.2f GiB).\n"
                "Use --unsafe-memory only when intentional.\n",
                (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)physical_memory_bytes / (1024.0 * 1024.0 * 1024.0));
        return 1;
    }
    spectrum = (double*)malloc(spectrum_bytes);
    if (spectrum == NULL) {
        fputs("Error: could not allocate the spectrum.\n", stderr);
        return 1;
    }
    if (sample_count > 1u && !use_gpu_rms_accumulator) {
        sum_squared = (double*)calloc(spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            free(spectrum);
            fputs("Error: could not allocate the RMS accumulator.\n", stderr);
            return 1;
        }
    }
    if (options.codebook && options.backend != FWHT_BACKEND_GPU) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            free(sum_squared);
            free(spectrum);
            fputs("Error: could not allocate the codebook.\n", stderr);
            return 1;
        }
    }
    if (options.input_mask_set && !chilow32_exact_context_init(&inverse_context)) {
        free(codebook);
        free(sum_squared);
        free(spectrum);
        fputs("Error: could not initialize the inverse ChiChi context.\n", stderr);
        return 1;
    }
    inverse_context_ready = options.input_mask_set;
    if (options.backend != FWHT_BACKEND_GPU) {
        fwht_config_t config = fwht_default_config();

        config.backend = options.backend;
        config.num_threads = options.num_threads;
        config.gpu_device = options.gpu_device;
        context = fwht_create_context(&config);
        if (context == NULL) {
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            fputs("Error: could not create the FWHT context.\n", stderr);
            return 1;
        }
    }
    if (use_gpu_rms_accumulator) {
        gpu_linear_state = chilow32_exact_gpu_linear_state_create(
            1u,
            options.input_mask_set ? 1 : 0,
            options.codebook ? 1 : 0,
            1,
            0,
            0,
            options.input_mask_set ? &inverse_context : NULL,
            options.gpu_device);
        if (gpu_linear_state == NULL) {
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(spectrum);
            fputs("Error: could not create the GPU RMS accumulator.\n", stderr);
            return 1;
        }
    }

    for (sample_index = 0u; sample_index < sample_count; ++sample_index) {
        chilow32_cli_parameters_t parameters;
        chilow32_exact_key_t schedule;
        fwht_status_t status;
        if (single_triple) {
            parameters.key_high = options.key_high;
            parameters.key_low = options.key_low;
            parameters.tweak = options.tweak;
        } else chilow32_cli_derive_parameters(options.seed, sample_index, &parameters);
        if (!chilow32_exact_init_key(&schedule, parameters.key_high, parameters.key_low,
                                     parameters.tweak, options.rounds)) {
            status = FWHT_ERROR_INVALID_ARGUMENT;
        } else if (gpu_linear_state != NULL) {
            status = chilow32_exact_gpu_linear_state_update(
                gpu_linear_state,
                &schedule,
                options.input_mask_set ? options.input_mask : options.output_mask,
                0u,
                options.gpu_device);
        } else if (options.backend == FWHT_BACKEND_GPU) {
#ifdef USE_CUDA
            status = options.input_mask_set
                ? chilow32_exact_gpu_linear_output_spectrum_from_input_mask(
                    &inverse_context, &schedule, options.input_mask, options.codebook,
                    spectrum, spectrum_length, options.gpu_device)
                : chilow32_exact_gpu_linear_input_spectrum_from_output_mask(
                    &schedule, options.output_mask, options.codebook, spectrum, spectrum_length, options.gpu_device);
#else
            status = FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
        } else if (options.input_mask_set) {
            status = options.codebook
                ? chilow32_exact_build_inverse_codebook(&inverse_context, &schedule, codebook, spectrum_length)
                : FWHT_SUCCESS;
            if (status == FWHT_SUCCESS) status = chilow32_exact_linear_output_spectrum_from_input_mask(
                &inverse_context, &schedule, options.input_mask, codebook, context, spectrum, spectrum_length);
        } else {
            status = options.codebook
                ? chilow32_exact_build_forward_codebook(&schedule, codebook, spectrum_length)
                : FWHT_SUCCESS;
            if (status == FWHT_SUCCESS) status = chilow32_exact_linear_input_spectrum_from_output_mask(
                &schedule, options.output_mask, codebook, context, spectrum, spectrum_length);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: %s\n", fwht_error_string(status));
            fwht_destroy_context(context);
            chilow32_exact_gpu_linear_state_destroy(gpu_linear_state);
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        if (sum_squared != NULL) {
            chilow32_exact_accumulate_squared_values(sum_squared, spectrum, spectrum_length);
        }
        if (options.verbose) {
            printf("  sample %zu: ", sample_index + 1u);
            chilow32_cli_print_parameters(&parameters);
            printf("\n");
        }
    }
    if (gpu_linear_state != NULL) {
        const fwht_status_t status = chilow32_exact_gpu_linear_state_finalize(
            gpu_linear_state, sample_count, spectrum, NULL, NULL, NULL);

        chilow32_exact_gpu_linear_state_destroy(gpu_linear_state);
        gpu_linear_state = NULL;
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: %s\n", fwht_error_string(status));
            fwht_destroy_context(context);
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
    } else if (sum_squared != NULL) {
        chilow32_exact_finish_rms(spectrum, sum_squared, spectrum_length, sample_count);
    }
    {
        chilow32_linear_entry_t* entries = (chilow32_linear_entry_t*)calloc(options.top_k, sizeof(*entries));
        size_t mask;
        if (entries == NULL) {
            fwht_destroy_context(context);
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        for (mask = 0u; mask < spectrum_length; ++mask) chilow32_linear_insert_top(entries, options.top_k, (uint32_t)mask, spectrum[mask]);
        printf("Top %zu %s masks:\n", options.top_k, options.input_mask_set ? "output" : "input");
        for (mask = 0u; mask < options.top_k; ++mask) {
            char formatted[64];
            chilow32_linear_print_power(entries[mask].value, formatted, sizeof(formatted));
            printf("  %zu. 0x%08" PRIx32 " %s\n", mask + 1u, entries[mask].mask, formatted);
        }
        free(entries);
    }
    fwht_destroy_context(context);
    chilow32_exact_gpu_linear_state_destroy(gpu_linear_state);
    if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}