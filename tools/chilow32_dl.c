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
} chilow32_dl_entry_t;

typedef struct {
    unsigned int rounds;
    uint64_t key_high;
    uint64_t key_low;
    uint64_t tweak;
    uint64_t seed;
    uint32_t input_difference;
    uint32_t output_difference;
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
    bool input_difference_set;
    bool output_difference_set;
    bool output_mask_set;
    bool key_count_set;
    bool codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool allow_any_difference;
    bool verbose;
    const char* csv_out_path;
    bool csv_out_set;
} chilow32_dl_options_t;

static void chilow32_dl_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <1-8> (--key-high <hex64> --key-low <hex64> --tweak <hex64> | --num-keys <n> [--seed <u64>]) (--input-difference <hex32> | --output-difference <hex32> | --input-difference <hex32> --output-mask <hex32>) [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>              Number of complete ChiLow-32 decryption rounds (1-8).\n"
            "  --key-high <hex>          High 64 bits of one 128-bit master key.\n"
            "  --key-low <hex>           Low 64 bits of one 128-bit master key.\n"
            "  --tweak <hex>             One 64-bit tweak for single-triple mode.\n"
            "  --num-keys <n>            Sample n independent key/tweak triples and report RMS.\n"
            "  --seed <u64>              Reproducible seed for multi-key triple sampling.\n"
            "  --input-difference <hex>  Fix a ciphertext-side difference and rank plaintext masks.\n"
            "  --output-difference <hex> Fix a plaintext-side difference and rank ciphertext masks.\n"
            "  --output-mask <hex>       With an input difference, evaluate only that one DL pair.\n"
            "  --backend <name>          FWHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>             OpenMP thread count for host histogram construction.\n"
            "  --gpu-device <n>          Logical CUDA device index for the GPU backend (default: 0).\n"
            "  --top <n>                 Number of strongest masks to print (default: 16).\n"
            "  --codebook                Materialize the relevant 16 GiB permutation codebook.\n"
            "  --allow-any-difference    Bypass the Hamming-weight 1 or 2 guideline check.\n"
            "  --verbose                 Print every sampled key/tweak triple in RMS mode.\n"
            "  --csv-out <path>          Save pinned multi-configuration values to CSV.\n"
            "  --dry-run                 Print the exact-memory plan without allocating it.\n"
            "  --force                   Permit the full 2^32-point spectrum allocation.\n"
            "  --unsafe-memory           Permit full analysis beyond detected physical RAM.\n"
            "  --help                    Show this message.\n"
            "\n"
            "The pinned-pair form (--input-difference with --output-mask) uses O(1) memory and does not require --force.\n",
            program);
}

static int chilow32_dl_parse_backend(const char* text, fwht_backend_t* backend) {
    if (strcmp(text, "auto") == 0) *backend = FWHT_BACKEND_AUTO;
    else if (strcmp(text, "cpu") == 0) *backend = FWHT_BACKEND_CPU;
    else if (strcmp(text, "openmp") == 0) *backend = FWHT_BACKEND_OPENMP;
    else if (strcmp(text, "gpu") == 0) *backend = FWHT_BACKEND_GPU;
    else return 0;
    return 1;
}

static uint64_t chilow32_dl_detect_physical_memory_bytes(void) {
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

static int chilow32_dl_parse_options(int argc, char** argv, chilow32_dl_options_t* options) {
    int index;

    memset(options, 0, sizeof(*options));
    options->backend = FWHT_BACKEND_AUTO;
    options->top_k = 16u;
    for (index = 1; index < argc; ++index) {
        const char* argument = argv[index];
        if (strcmp(argument, "--help") == 0) {
            chilow32_dl_usage(argv[0]);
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
        if (strcmp(argument, "--allow-any-difference") == 0) {
            options->allow_any_difference = true;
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
        } else if (strcmp(argument, "--input-difference") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->input_difference = (uint32_t)value;
            options->input_difference_set = true;
        } else if (strcmp(argument, "--output-difference") == 0) {
            uint64_t value;
            if (!chilow32_cli_parse_u64(argv[++index], &value) || value > UINT32_MAX) return 0;
            options->output_difference = (uint32_t)value;
            options->output_difference_set = true;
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
            if (!chilow32_dl_parse_backend(argv[++index], &options->backend)) return 0;
        } else if (strcmp(argument, "--csv-out") == 0) {
            options->csv_out_path = argv[++index];
            options->csv_out_set = true;
        } else return 0;
    }
    return 1;
}

static int chilow32_dl_validate_options(const chilow32_dl_options_t* options) {
    const bool single_triple = options->key_high_set || options->key_low_set || options->tweak_set;
    const bool pinned_pair = options->input_difference_set && options->output_mask_set;
    const bool full_spectrum = options->input_difference_set ^ options->output_difference_set;
    const uint32_t fixed_difference = options->input_difference_set
        ? options->input_difference
        : options->output_difference;

    return options->rounds_set && chilow32_exact_rounds_supported(options->rounds) &&
        (pinned_pair || full_spectrum) &&
        ((!options->output_mask_set) == (!pinned_pair)) &&
        (!single_triple || (options->key_high_set && options->key_low_set && options->tweak_set)) &&
        !(single_triple && options->key_count_set) && (single_triple || options->key_count_set) &&
        (!options->seed_set || options->key_count_set) &&
        (options->allow_any_difference ||
         chilow32_exact_has_hamming_weight_one_or_two(fixed_difference)) &&
        (options->backend != FWHT_BACKEND_OPENMP || fwht_has_openmp()) &&
        (options->backend != FWHT_BACKEND_GPU || fwht_has_gpu());
}

static double chilow32_dl_pinned_coefficient(const chilow32_exact_key_t* schedule,
                                              uint32_t input_difference,
                                              uint32_t output_mask) {
    long long sum = 0;
    long long value;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (value = 0; value < 4294967296LL; ++value) {
        const uint32_t left = (uint32_t)(uint64_t)value;
        const uint32_t derivative = chilow32_exact_decrypt_block(schedule, left) ^
            chilow32_exact_decrypt_block(schedule, left ^ input_difference);
        sum += (chilow32_exact_hamming_weight(derivative & output_mask) & 1u) == 0u ? 1LL : -1LL;
    }
    return (double)sum * (1.0 / 4294967296.0);
}

static void chilow32_dl_insert_top(chilow32_dl_entry_t* entries,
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

static void chilow32_dl_print_power(double value, char* output, size_t output_length) {
    if (value == 0.0) snprintf(output, output_length, "0");
    else snprintf(output, output_length, "%c2^(%.6f)", value < 0.0 ? '-' : '+', log2(fabs(value)));
}

static void chilow32_dl_write_pinned_csv(const char* path,
                                          const chilow32_dl_options_t* options,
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
            "# type=differential-linear rounds=%u input_difference=0x%08" PRIx32
            " output_mask=0x%08" PRIx32 " seed=0x%016" PRIx64 " configurations=%zu\n",
            options->rounds,
            options->input_difference,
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
    chilow32_dl_options_t options;
    const int parse_result = chilow32_dl_parse_options(argc, argv, &options);
    const bool pinned_pair = options.input_difference_set && options.output_mask_set;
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
    chilow32_exact_context_t inverse_context;
    int inverse_context_ready = 0;

    if (parse_result < 0) return 0;
    if (parse_result == 0 || !chilow32_dl_validate_options(&options)) {
        chilow32_dl_usage(argv[0]);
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
    total_bytes = (uint64_t)spectrum_bytes * (sample_count > 1u ? 2u : 1u) +
        (options.codebook ? (uint64_t)codebook_bytes : 0u);
    physical_memory_bytes = chilow32_dl_detect_physical_memory_bytes();

    printf("ChiLow-32 exact differential-linear analysis\n");
    printf("  rounds: %u\n", options.rounds);
    printf("  backend: %s\n", fwht_backend_name(options.backend));
    if (pinned_pair) {
        printf("  input difference: 0x%08" PRIx32 "\n", options.input_difference);
        printf("  output mask: 0x%08" PRIx32 "\n", options.output_mask);
        printf("  memory: O(1) pinned-pair enumeration\n");
    } else {
        printf("  fixed %s difference: 0x%08" PRIx32 "\n",
               options.input_difference_set ? "input" : "output",
               options.input_difference_set ? options.input_difference : options.output_difference);
        printf("  spectrum memory: %.2f GiB\n", (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
        if (sample_count > 1u) printf("  RMS accumulator: %.2f GiB\n", (double)spectrum_bytes / (1024.0 * 1024.0 * 1024.0));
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
        double single_coefficient = 0.0;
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
            double coefficient;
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
                const fwht_status_t status = chilow32_exact_gpu_dl_pinned_coefficient(
                    &schedule, options.input_difference, options.output_mask, &coefficient, options.gpu_device);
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
                coefficient = chilow32_dl_pinned_coefficient(&schedule,
                                                              options.input_difference,
                                                              options.output_mask);
            }
            sum_squared_value += coefficient * coefficient;
            single_coefficient = coefficient;
            if (save_csv) {
                sampled_parameters[sample_index] = parameters;
                sampled_values[sample_index] = coefficient;
            }
            if (options.verbose) {
                char formatted[64];
                chilow32_dl_print_power(coefficient, formatted, sizeof(formatted));
                printf("  sample %zu: ", sample_index + 1u);
                chilow32_cli_print_parameters(&parameters);
                printf(" coefficient=%s\n", formatted);
            }
        }
        {
            const double result = sample_count == 1u
                ? single_coefficient
                : sqrt(sum_squared_value / (double)sample_count);
            char formatted[64];
            chilow32_dl_print_power(result, formatted, sizeof(formatted));
            printf("%s: %s\n", sample_count == 1u ? "coefficient" : "RMS coefficient", formatted);
        }
        if (save_csv) {
            chilow32_dl_write_pinned_csv(options.csv_out_path,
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
    if (sample_count > 1u) {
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
    if (options.output_difference_set && !chilow32_exact_context_init(&inverse_context)) {
        free(codebook);
        free(sum_squared);
        free(spectrum);
        fputs("Error: could not initialize the inverse ChiChi context.\n", stderr);
        return 1;
    }
    inverse_context_ready = options.output_difference_set;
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
                                     parameters.tweak, options.rounds)) status = FWHT_ERROR_INVALID_ARGUMENT;
        else if (options.backend == FWHT_BACKEND_GPU) {
#ifdef USE_CUDA
            status = options.input_difference_set
                ? chilow32_exact_gpu_dl_output_spectrum_from_input_difference(
                    &schedule, options.input_difference, options.codebook, spectrum, spectrum_length, options.gpu_device)
                : chilow32_exact_gpu_dl_input_spectrum_from_output_difference(
                    &inverse_context, &schedule, options.output_difference, options.codebook,
                    spectrum, spectrum_length, options.gpu_device);
#else
            status = FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
        } else if (options.input_difference_set) {
            status = options.codebook
                ? chilow32_exact_build_forward_codebook(&schedule, codebook, spectrum_length)
                : FWHT_SUCCESS;
            if (status == FWHT_SUCCESS) status = chilow32_exact_dl_output_spectrum_from_input_difference(
                &schedule, options.input_difference, codebook, context, spectrum, spectrum_length);
        } else {
            status = options.codebook
                ? chilow32_exact_build_inverse_codebook(&inverse_context, &schedule, codebook, spectrum_length)
                : FWHT_SUCCESS;
            if (status == FWHT_SUCCESS) status = chilow32_exact_dl_input_spectrum_from_output_difference(
                &inverse_context, &schedule, options.output_difference, codebook, context, spectrum, spectrum_length);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: %s\n", fwht_error_string(status));
            fwht_destroy_context(context);
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        if (sum_squared != NULL) chilow32_exact_accumulate_squared_values(sum_squared, spectrum, spectrum_length);
        if (options.verbose) {
            printf("  sample %zu: ", sample_index + 1u);
            chilow32_cli_print_parameters(&parameters);
            printf("\n");
        }
    }
    if (sum_squared != NULL) chilow32_exact_finish_rms(spectrum, sum_squared, spectrum_length, sample_count);
    {
        chilow32_dl_entry_t* entries = (chilow32_dl_entry_t*)calloc(options.top_k, sizeof(*entries));
        size_t mask;
        if (entries == NULL) {
            fwht_destroy_context(context);
            if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
            free(codebook);
            free(sum_squared);
            free(spectrum);
            return 1;
        }
        for (mask = 1u; mask < spectrum_length; ++mask) chilow32_dl_insert_top(entries, options.top_k, (uint32_t)mask, spectrum[mask]);
        printf("Top %zu %s masks:\n", options.top_k, options.input_difference_set ? "output" : "input");
        for (mask = 0u; mask < options.top_k; ++mask) {
            char formatted[64];
            chilow32_dl_print_power(entries[mask].value, formatted, sizeof(formatted));
            printf("  %zu. 0x%08" PRIx32 " %s\n", mask + 1u, entries[mask].mask, formatted);
        }
        free(entries);
    }
    fwht_destroy_context(context);
    if (inverse_context_ready) chilow32_exact_context_release(&inverse_context);
    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}