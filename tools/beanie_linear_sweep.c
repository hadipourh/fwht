#include "beanie_sweep_common.h"

#include "../ciphers/beanie/beanie_exact.h"

#define BEANIE_LINEAR_SWEEP_AUTO_CHUNK_CAP 4u

typedef enum {
    BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK = 0,
    BEANIE_LINEAR_SWEEP_FIXED_OUTPUT_MASK = 1
} beanie_linear_sweep_mode_t;

typedef struct {
    unsigned int rounds;
    unsigned int total_rounds;
    bool total_rounds_is_set;
    uint8_t key_K[16];
    uint8_t key_T[16];
    uint8_t key_T2[16];
    uint64_t seed;
    const char* csv_output_path;
    const char* zc_csv_output_path;
    const char* v2_csv_output_path;
    size_t top_k;
    size_t v2_top_k;
    size_t key_count;
    const char* selectors_file_path;
    size_t requested_chunk_size;
    size_t chunk_size;
    size_t selector_limit;
    /* U-shape attacker model (beanie_cipher.pdf): U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)).
       Enabled when any of --key-T2/--rounds-r1/--rounds-r2 is given; otherwise
       this tool behaves exactly as before (plain single-schedule analysis). */
    unsigned int rounds_r1;
    unsigned int rounds_r2;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    beanie_sweep_discovery_mode_t discovery_mode;
    beanie_linear_sweep_mode_t mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool mode_is_set;
    bool v2_top_is_set;
    bool use_codebook;
    bool zc_count_only;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool allow_equal_tweaks;
    bool key_T2_is_set;
    /* --fixed-tweak: hold T1 (and T2 in U-shape mode) at the supplied values
       while only K is redrawn per sample, so the spread over samples isolates
       the master key from the tweak. */
    bool fixed_tweak;
    bool rounds_r1_is_set;
    bool rounds_r2_is_set;
    bool ushape_mode;
} beanie_linear_sweep_options_t;

/* Wraps either a plain single-key schedule or a U-shape schedule pair so the
   rest of the tool can stay agnostic to which mode is active. */
typedef struct {
    bool is_ushape;
    beanie_exact_key_t single;
    beanie_exact_ushape_key_t ushape;
} beanie_cipher_ctx_t;

/* Draws one 16-byte tweak from the same splitmix64-derived stream used for
   master keys, so U-shape random multi-key mode gets an independent,
   reproducible T2. Uses beanie_sweep's own RNG helper for the master key draw
   and mirrors its byte-unrolling style for the extra tweak draw. */
static void beanie_linear_sweep_generate_random_tweak(uint64_t* state,
                                                      uint8_t out_tweak[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    int i;
    for (i = 0; i < 2; ++i) {
        const uint64_t v = beanie_sweep_splitmix64_next(state);
        out_tweak[i * 8 + 0] = (uint8_t)(v >> 56);
        out_tweak[i * 8 + 1] = (uint8_t)(v >> 48);
        out_tweak[i * 8 + 2] = (uint8_t)(v >> 40);
        out_tweak[i * 8 + 3] = (uint8_t)(v >> 32);
        out_tweak[i * 8 + 4] = (uint8_t)(v >> 24);
        out_tweak[i * 8 + 5] = (uint8_t)(v >> 16);
        out_tweak[i * 8 + 6] = (uint8_t)(v >>  8);
        out_tweak[i * 8 + 7] = (uint8_t)(v      );
    }
}

/* Resolves T2 for one key sample: fixed-key mode uses --key-T2 (or T1 if not
   given), random mode draws an independent tweak from the RNG stream. */
static void beanie_linear_sweep_resolve_tweak_T2(const beanie_linear_sweep_options_t* options,
                                                 uint64_t* random_state,
                                                 uint8_t out_tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    if (options->key_is_set) {
        memcpy(out_tweak_T2,
               options->key_T2_is_set ? options->key_T2 : options->key_T,
               BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    } else {
        beanie_linear_sweep_generate_random_tweak(random_state, out_tweak_T2);
    }
}

static int beanie_cipher_ctx_init(beanie_cipher_ctx_t* ctx,
                                  const beanie_linear_sweep_options_t* options,
                                  const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                                  const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    if (!options->ushape_mode) {
        ctx->is_ushape = false;
        return beanie_exact_init_key(&ctx->single, master_key, options->rounds);
    }
    ctx->is_ushape = true;
    return beanie_exact_ushape_init_key_window(&ctx->ushape,
                                       master_key,
                                       master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                                       tweak_T2,
                                       options->total_rounds,
                                       options->rounds_r1,
                                       options->rounds_r2);
}

static fwht_status_t beanie_cipher_ctx_build_codebook(const beanie_cipher_ctx_t* ctx,
                                                      bool inverse,
                                                      uint32_t* codebook,
                                                      size_t codebook_length) {
    if (ctx->is_ushape) {
        beanie_exact_ushape_key_t schedule = ctx->ushape;
        if (inverse) beanie_exact_ushape_invert(&schedule, &schedule);
        return beanie_exact_ushape_build_codebook(&schedule, codebook, codebook_length);
    }
    return inverse
        ? beanie_exact_build_inverse_codebook(&ctx->single, codebook, codebook_length)
        : beanie_exact_build_forward_codebook(&ctx->single, codebook, codebook_length);
}

static const char* beanie_linear_sweep_mode_name(beanie_linear_sweep_mode_t mode) {
    return (mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK)
        ? "fixed input masks -> all output masks"
        : "fixed output masks -> all input masks";
}

static const char* beanie_linear_sweep_fixed_side_name(beanie_linear_sweep_mode_t mode) {
    return (mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) ? "input" : "output";
}

static const char* beanie_linear_sweep_key_mode_name(const beanie_linear_sweep_options_t* options) {
    return options->key_count_is_set ? "random_keys" : "single_key";
}

static void beanie_linear_sweep_key_T2_hex(const beanie_linear_sweep_options_t* options,
                                           char* buffer,
                                           size_t buffer_size,
                                           const char** out_text) {
    if (options->key_is_set && options->ushape_mode) {
        beanie_sweep_format_u128_hex(options->key_T2_is_set ? options->key_T2 : options->key_T,
                                     buffer, buffer_size);
        *out_text = buffer;
    } else {
        *out_text = "";
    }
}

static void beanie_linear_sweep_print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key-K <hex128> --key-T <hex128> | --num-keys <n> [--seed <u64>]) "
            "--fixed-side <input|output> --csv-output <path> [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>           Number of BEANIE rounds (1-9). Default R1/R2 in U-shape mode.\n"
            "  --key-K <hex128>       128-bit cipher key K in hexadecimal (32 hex chars).\n"
            "  --key-T <hex128>       128-bit tweak T1 in hexadecimal (32 hex chars).\n"
            "  --key-T2 <hex128>      U-shape mode: second tweak T2 (must differ from --key-T).\n"
            "                         Only valid together with --key-K/--key-T.\n"
            "  --total-rounds <n>    U-shape parent cipher and TKS rounds (1-9; default: 5).\n"
            "                         R1/R2 select its final rounds, including final whitening.\n"
            "  --rounds-r1 <n>        U-shape mode: forward round count R1 (defaults to --rounds).\n"
            "  --rounds-r2 <n>        U-shape mode: backward round count R2 (defaults to --rounds).\n"
            "  --num-keys <n>         Use n uniformly random (K, T) pairs and report RMS over keys.\n"
            "                         In U-shape mode, T2 is independently sampled per key.\n"
            "  --fixed-tweak          With --num-keys, hold T1 (and T2 in U-shape mode) at the supplied\n"
            "                         values and redraw only K, so the spread over keys isolates the\n"
            "                         master key. Requires --key-T (and --key-T2 in U-shape mode).\n"
            "  --seed <u64>           Seed for the random master-key generator in multi-key mode.\n"
            "  --fixed-side <side>    Sweep fixed masks on the input or output side.\n"
            "  --csv-output <path>    Output CSV file path.\n"
            "  --zc-csv-output <path>  Write all-key exact-zero correlations to this CSV.\n"
            "  --zc-count-only       Write one exact zero-mask count per selector, not every mask.\n"
            "  --v2-top <n>           Top 2-adic Walsh candidates to store (default: 256).\n"
            "  --v2-csv-output <path>  Write top 2-adic Walsh candidates to this CSV.\n"
            "  --top <n>              Top results to store per fixed mask (default: 5).\n"
            "  --chunk-size <n>       Fixed masks to keep in memory at once. Default: auto.\n"
            "  --selectors-file <path> Explicit mask list (one hex/decimal uint32 per line,\n"
            "                         '#' comments allowed); replaces the built-in Hamming-weight\n"
            "                         1-2 enumeration. --selector-limit still applies on top of it.\n"
            "  --selector-limit <n>   Process only the first n masks (calibration/testing).\n"
            "  --backend <name>       WHT backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>          OpenMP thread count for CPU/OpenMP backends (default: 0 = auto).\n"
            "  --gpu-device <n>       CUDA device index for --backend gpu (default: 0).\n"
            "  --discovery-mode <m>   Key aggregation: rms or stable (default: rms).\n"
            "  --codebook             Precompute one codebook per key and reuse it across the chunk.\n"
            "  --allow-equal-tweaks  Permit T2 = T1 in U-shape mode (diagnostic only).\n"
            "  --dry-run              Print the planned analysis and memory estimate, then exit.\n"
            "  --force                Execute after the memory warning.\n"
            "  --unsafe-memory        Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help                 Show this message.\n",
            program);
    fprintf(stderr,
            "\n"
            "Notes:\n"
            "  This backend sweeps all Hamming-weight 1 and 2 masks in one process.\n"
            "  Each spectrum is 2^32 doubles (~32 GiB); use --chunk-size 1 unless memory permits more.\n"
            "  U-shape mode (beanie_cipher.pdf): giving --key-T2 and/or --rounds-r1/--rounds-r2 sweeps\n"
            "  U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)) instead of a plain R-round encryption/decryption.\n"
            "  U-shape GPU discovery keeps the composite codebook on-device.\n"
            "  Stable ranks mean(abs(correlation)) minus sample stddev.\n"
            "  --discovery-mode stable and the auxiliary ZC/v2 CSVs are also GPU-accelerated;\n"
            "  --backend auto picks the GPU pipeline whenever a device is available.\n"
            "  Requesting either auxiliary CSV writes both: an omitted path is derived as\n"
            "  <csv-output>_zc.csv or <csv-output>_v2_top.csv.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 5 --key-K 0x00...00 --key-T 0x00...00 --fixed-side output --csv-output linear.csv --dry-run\n"
            "  %s --rounds 5 --num-keys 4 --seed 0x1234 --fixed-side input --csv-output linear.csv --dry-run\n"
            "  %s --rounds-r1 3 --rounds-r2 4 --key-K 0x00...00 --key-T 0x00...00 --key-T2 0x11...11"
            " --fixed-side output --csv-output linear.csv --backend cpu --dry-run\n",
            program, program, program);
}

static void beanie_linear_sweep_print_plan_ushape(const beanie_linear_sweep_options_t* options) {
    char t2_buf[36];
    if (!options->ushape_mode) return;
    printf("  U-shape mode: U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P))\n");
    printf("    Parent cipher / TKS rounds: %u (bottom-connected suffixes)\n", options->total_rounds);
    printf("    Forward window: [%u,%u), backward window: [%u,%u)\n",
           options->total_rounds - options->rounds_r1, options->total_rounds,
           options->total_rounds - options->rounds_r2, options->total_rounds);
    printf("    R1 (forward/encrypt): %u\n", options->rounds_r1);
    printf("    R2 (backward/decrypt): %u\n", options->rounds_r2);
    if (options->key_is_set || options->fixed_tweak) {
        beanie_sweep_format_u128_hex(options->key_T2_is_set ? options->key_T2 : options->key_T,
                                     t2_buf, sizeof(t2_buf));
        printf("    key-T2: %s (held fixed)\n", t2_buf);
    } else {
        printf("    key-T2: independently sampled per key\n");
    }
}

static void beanie_linear_sweep_print_plan(const beanie_linear_sweep_options_t* options,
                                            size_t selector_count,
                                            size_t spectrum_bytes,
                                            size_t accumulator_bytes,
                                            size_t codebook_bytes,
                                            size_t auxiliary_bytes) {
    char k_buf[36], t_buf[36];
    const uint64_t physical_memory_bytes = beanie_sweep_detect_physical_memory_bytes();
    const uint64_t total_bytes = (uint64_t)options->chunk_size *
        ((uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes) +
        (uint64_t)codebook_bytes + (uint64_t)auxiliary_bytes;

    printf("BEANIE exact linear sweep\n");
    printf("  mode: %s\n", beanie_linear_sweep_mode_name(options->mode));
    if (!options->ushape_mode) printf("  rounds: %u\n", options->rounds);
    printf("  transform backend: %s\n", fwht_backend_name(options->backend));
    if (options->num_threads > 0) printf("  OpenMP threads: %d\n", options->num_threads);
    if (fwht_has_gpu()) printf("  GPU device: %d\n", options->gpu_device);
    printf("  total fixed masks: %zu\n", selector_count);
    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, k_buf, sizeof(k_buf));
        beanie_sweep_format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
        printf("  key-K: %s\n", k_buf);
        printf("  key-T1: %s\n", t_buf);
    } else {
        if (options->fixed_tweak) {
            char t1_buf[36];
            beanie_sweep_format_u128_hex(options->key_T, t1_buf, sizeof(t1_buf));
            printf("  master keys: %zu uniformly random K, tweak held fixed\n", options->key_count);
            printf("  key-T1: %s (held fixed)\n", t1_buf);
        } else {
            printf("  master keys: %zu uniformly random (K, T) pairs\n", options->key_count);
        }
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->discovery_mode == BEANIE_SWEEP_DISCOVERY_STABLE) {
            printf("  aggregation: stable mean(abs(correlation)) minus sample stddev\n");
        } else if (options->key_count > 1u) {
            printf("  aggregation: RMS over keys\n");
            printf("  note: the same random key sample is reused for every fixed mask\n");
        }
    }
    beanie_linear_sweep_print_plan_ushape(options);
    if (options->requested_chunk_size == 0u) {
        printf("  chunk size: %zu (auto)\n", options->chunk_size);
    } else {
        printf("  chunk size: %zu\n", options->chunk_size);
    }
    printf("  chunk spectrum memory: %.2f GiB\n",
           beanie_sweep_bytes_to_gib((uint64_t)options->chunk_size * (uint64_t)spectrum_bytes));
    if (accumulator_bytes != 0u) {
        printf("  chunk sum-squared memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib(
                   (uint64_t)options->chunk_size * (uint64_t)accumulator_bytes));
    }
    if (options->use_codebook) {
        printf("  codebook memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib((uint64_t)codebook_bytes));
    } else {
        printf("  codebook memory: 0.00 GiB (streaming mode)\n");
    }
    if (auxiliary_bytes != 0u) {
        printf("  auxiliary tracking memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib(auxiliary_bytes));
        printf("  zero-correlation CSV: %s\n", options->zc_csv_output_path);
        printf("  2-adic CSV: %s (top %zu)\n", options->v2_csv_output_path, options->v2_top_k);
    }
    printf("  minimum working memory: %.2f GiB\n", beanie_sweep_bytes_to_gib(total_bytes));
    if (physical_memory_bytes != 0u) {
        printf("  detected physical memory: %.2f GiB\n",
               beanie_sweep_bytes_to_gib(physical_memory_bytes));
        if (total_bytes > physical_memory_bytes) {
            printf("  feasibility: exceeds detected physical memory\n");
        }
    }
    printf("  top results per mask: %zu\n", options->top_k);
    printf("  csv output: %s\n", options->csv_output_path);
}

static fwht_status_t beanie_linear_sweep_fill_spectrum(
    const beanie_cipher_ctx_t* ctx,
    const beanie_linear_sweep_options_t* options,
    uint32_t fixed_mask,
    const uint32_t* codebook,
    double* spectrum,
    size_t spectrum_length) {
    /* FIXED_INPUT_MASK sweeps the input side, so the truth table is built
       over the *output* domain (ciphertext -> plaintext direction). */
    const bool inverse_direction = (options->mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK);

    if (ctx->is_ushape) {
        beanie_exact_ushape_key_t schedule = ctx->ushape;
        if (inverse_direction) beanie_exact_ushape_invert(&schedule, &schedule);
        return beanie_exact_ushape_fill_truth_table(&schedule, fixed_mask, codebook,
                                                    spectrum, spectrum_length);
    }
    return inverse_direction
        ? beanie_exact_fill_linear_output_truth_table(&ctx->single, fixed_mask, codebook,
                                                      spectrum, spectrum_length)
        : beanie_exact_fill_linear_input_truth_table(&ctx->single, fixed_mask, codebook,
                                                     spectrum, spectrum_length);
}

static void beanie_linear_sweep_write_csv_header(FILE* output,
                                                  const beanie_linear_sweep_options_t* options) {
    if (options->discovery_mode == BEANIE_SWEEP_DISCOVERY_RMS) {
        fputs("rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,"
              "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,"
              "metric_name,metric_pow2,abs_metric_pow2,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n",
              output);
    } else {
        fputs("rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,"
              "metric_name,metric_pow2,abs_metric_pow2,mean_abs_pow2,stddev_abs_pow2,"
              "rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n",
              output);
    }
}

static void beanie_linear_sweep_write_rows(FILE* output,
                                            const beanie_linear_sweep_options_t* options,
                                            const uint32_t* fixed_masks,
                                            const double* spectra,
                                            size_t chunk_size,
                                            size_t spectrum_length,
                                            const float* stable_mean_abs,
                                            const float* stable_m2_abs,
                                            beanie_sweep_top_entry_t* entries) {
    const bool use_rms = options->discovery_mode == BEANIE_SWEEP_DISCOVERY_RMS &&
        options->key_count_is_set && options->key_count > 1u;
    const bool use_stable = options->discovery_mode == BEANIE_SWEEP_DISCOVERY_STABLE;
    const char* metric_name = use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "correlation";
    const char* fixed_side = beanie_linear_sweep_fixed_side_name(options->mode);
    char key_K_hex_buffer[36];
    char key_T_hex_buffer[36];
    char key_T2_hex_buffer[36];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_K_hex = "";
    const char* key_T_hex = "";
    const char* key_T2_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, key_K_hex_buffer, sizeof(key_K_hex_buffer));
        beanie_sweep_format_u128_hex(options->key_T, key_T_hex_buffer, sizeof(key_T_hex_buffer));
        key_K_hex = key_K_hex_buffer;
        key_T_hex = key_T_hex_buffer;
    }
    beanie_linear_sweep_key_T2_hex(options, key_T2_hex_buffer, sizeof(key_T2_hex_buffer), &key_T2_hex);
    if (options->key_count_is_set) {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }

    for (chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const uint32_t fixed_mask = fixed_masks[chunk_index];
        const double* spectrum = spectra + chunk_index * spectrum_length;
        size_t rank;

        if (use_stable) {
            beanie_sweep_collect_stable_top_entries(stable_mean_abs + chunk_index * spectrum_length,
                                                    stable_m2_abs + chunk_index * spectrum_length,
                                                    spectrum_length,
                                                    0u,
                                                    options->key_count,
                                                    options->top_k,
                                                    entries);
        } else {
            beanie_sweep_collect_top_entries(spectrum, spectrum_length, 0u, options->top_k, entries);
        }

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];
            char mean_abs_buffer[64] = "";
            char stddev_abs_buffer[64] = "";

            if (entries[rank].score < 0.0) break;

            beanie_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                beanie_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer, sizeof(metric_buffer));
            }
            if (use_stable) {
                beanie_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                     mean_abs_buffer, sizeof(mean_abs_buffer));
                beanie_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                     stddev_abs_buffer, sizeof(stddev_abs_buffer));
            }

            if (use_stable) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s,%u,%u,%s,%u,%s\n",
                        options->rounds,
                        beanie_linear_sweep_key_mode_name(options),
                        key_K_hex,
                        key_T_hex,
                        num_keys_text,
                        seed_hex,
                        beanie_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count,
                        fixed_side,
                        fixed_mask,
                        beanie_exact_hamming_weight(fixed_mask),
                        rank + 1u,
                        entries[rank].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        mean_abs_buffer,
                        stddev_abs_buffer,
                        options->rounds_r1,
                        options->rounds_r2,
                        key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%u,%u,%s,%u,%s\n",
                        options->rounds,
                        beanie_linear_sweep_key_mode_name(options),
                        key_K_hex,
                        key_T_hex,
                        num_keys_text,
                        seed_hex,
                        fixed_side,
                        fixed_mask,
                        beanie_exact_hamming_weight(fixed_mask),
                        rank + 1u,
                        entries[rank].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        options->rounds_r1,
                        options->rounds_r2,
                        key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
            }
        }
    }
}

static void beanie_linear_sweep_write_rows_from_top(FILE* output,
                                                     const beanie_linear_sweep_options_t* options,
                                                     const uint32_t* fixed_masks,
                                                     const beanie_exact_top_entry_t* top_entries,
                                                     size_t chunk_size) {
    const bool use_stable = options->discovery_mode == BEANIE_SWEEP_DISCOVERY_STABLE;
    const bool use_rms = !use_stable && options->key_count_is_set && options->key_count > 1u;
    const char* metric_name = use_stable ? "mean_abs_minus_stddev" :
        use_rms ? "rms" : "correlation";
    const char* fixed_side = beanie_linear_sweep_fixed_side_name(options->mode);
    char key_K_hex_buffer[36];
    char key_T_hex_buffer[36];
    char key_T2_hex_buffer[36];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_K_hex = "";
    const char* key_T_hex = "";
    const char* key_T2_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";
    size_t chunk_index;

    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, key_K_hex_buffer, sizeof(key_K_hex_buffer));
        beanie_sweep_format_u128_hex(options->key_T, key_T_hex_buffer, sizeof(key_T_hex_buffer));
        key_K_hex = key_K_hex_buffer;
        key_T_hex = key_T_hex_buffer;
    }
    beanie_linear_sweep_key_T2_hex(options, key_T2_hex_buffer, sizeof(key_T2_hex_buffer), &key_T2_hex);
    if (options->key_count_is_set) {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }

    for (chunk_index = 0u; chunk_index < chunk_size; ++chunk_index) {
        const uint32_t fixed_mask = fixed_masks[chunk_index];
        const beanie_exact_top_entry_t* entries = top_entries + chunk_index * options->top_k;
        size_t rank;

        for (rank = 0u; rank < options->top_k; ++rank) {
            char metric_buffer[64];
            char abs_buffer[64];
            char mean_abs_buffer[64] = "";
            char stddev_abs_buffer[64] = "";

            if (entries[rank].score < 0.0) break;

            beanie_sweep_format_abs_power_of_two(entries[rank].value, abs_buffer, sizeof(abs_buffer));
            if (use_rms) {
                strncpy(metric_buffer, abs_buffer, sizeof(metric_buffer));
                metric_buffer[sizeof(metric_buffer) - 1u] = '\0';
            } else {
                beanie_sweep_format_signed_power_of_two(entries[rank].value,
                                                         metric_buffer, sizeof(metric_buffer));
            }
            if (use_stable) {
                beanie_sweep_format_abs_power_of_two(entries[rank].mean_abs,
                                                     mean_abs_buffer, sizeof(mean_abs_buffer));
                beanie_sweep_format_abs_power_of_two(entries[rank].stddev_abs,
                                                     stddev_abs_buffer, sizeof(stddev_abs_buffer));
            }

            if (use_stable) {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%s,%zu,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%s,%s,%u,%u,%s,%u,%s\n",
                        options->rounds,
                        beanie_linear_sweep_key_mode_name(options),
                        key_K_hex,
                        key_T_hex,
                        num_keys_text,
                        seed_hex,
                        beanie_sweep_discovery_mode_name(options->discovery_mode),
                        options->key_count,
                        fixed_side,
                        fixed_mask,
                        beanie_exact_hamming_weight(fixed_mask),
                        rank + 1u,
                        entries[rank].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        mean_abs_buffer,
                        stddev_abs_buffer,
                        options->rounds_r1,
                        options->rounds_r2,
                        key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
            } else {
                fprintf(output,
                        "%u,%s,%s,%s,%s,%s,%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%s,%s,%s,%u,%u,%s,%u,%s\n",
                        options->rounds,
                        beanie_linear_sweep_key_mode_name(options),
                        key_K_hex,
                        key_T_hex,
                        num_keys_text,
                        seed_hex,
                        fixed_side,
                        fixed_mask,
                        beanie_exact_hamming_weight(fixed_mask),
                        rank + 1u,
                        entries[rank].mask,
                        metric_name,
                        metric_buffer,
                        abs_buffer,
                        options->rounds_r1,
                        options->rounds_r2,
                        key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
            }
        }
    }
}

static void beanie_linear_sweep_write_aux_header(FILE* output,
                                                  const beanie_linear_sweep_options_t* options,
                                                  bool v2) {
    const bool discovery_mode = options->discovery_mode != BEANIE_SWEEP_DISCOVERY_RMS;

    fputs(discovery_mode
              ? "rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,discovery_mode,discovery_key_count,"
              : "rounds,key_mode,key_K_hex,key_T_hex,num_keys,seed_hex,",
          output);
    fputs(v2
              ? "fixed_side,fixed_mask_hex,fixed_mask_weight,rank,free_mask_hex,min_walsh_v2,keys_above_min_v2,property,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n"
              : options->zc_count_only
                  ? "fixed_side,fixed_mask_hex,fixed_mask_weight,all_key_zero_mask_count,property,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n"
                  : "fixed_side,fixed_mask_hex,fixed_mask_weight,free_mask_hex,property,rounds_r1,rounds_r2,key_T2_hex,total_rounds,round_window\n",
          output);
}

static void beanie_linear_sweep_write_aux_prefix(FILE* output,
                                                  const beanie_linear_sweep_options_t* options) {
    char key_K_hex_buffer[36];
    char key_T_hex_buffer[36];
    char num_keys_buffer[32];
    char seed_hex_buffer[32];
    const char* key_K_hex = "";
    const char* key_T_hex = "";
    const char* num_keys_text = "";
    const char* seed_hex = "";

    if (options->key_is_set) {
        beanie_sweep_format_u128_hex(options->key_K, key_K_hex_buffer, sizeof(key_K_hex_buffer));
        beanie_sweep_format_u128_hex(options->key_T, key_T_hex_buffer, sizeof(key_T_hex_buffer));
        key_K_hex = key_K_hex_buffer;
        key_T_hex = key_T_hex_buffer;
    } else {
        snprintf(num_keys_buffer, sizeof(num_keys_buffer), "%zu", options->key_count);
        snprintf(seed_hex_buffer, sizeof(seed_hex_buffer), "0x%016" PRIx64, options->seed);
        num_keys_text = num_keys_buffer;
        seed_hex = seed_hex_buffer;
    }
    fprintf(output, "%u,%s,%s,%s,%s,%s,", options->rounds,
            beanie_linear_sweep_key_mode_name(options), key_K_hex, key_T_hex, num_keys_text, seed_hex);
    if (options->discovery_mode != BEANIE_SWEEP_DISCOVERY_RMS) {
        fprintf(output, "%s,%zu,", beanie_sweep_discovery_mode_name(options->discovery_mode),
                options->key_count);
    }
}

static void beanie_linear_sweep_write_zc_entry(FILE* output,
                                               const beanie_linear_sweep_options_t* options,
                                               uint32_t fixed_mask,
                                               uint32_t free_mask) {
    char key_T2_hex_buffer[36];
    const char* key_T2_hex = "";

    beanie_linear_sweep_key_T2_hex(options, key_T2_hex_buffer, sizeof(key_T2_hex_buffer), &key_T2_hex);
    beanie_linear_sweep_write_aux_prefix(output, options);
    fprintf(output, "%s,0x%08" PRIx32 ",%u,0x%08" PRIx32 ",ZC_all_tested_keys_exact_zero,%u,%u,%s,%u,%s\n",
            beanie_linear_sweep_fixed_side_name(options->mode), fixed_mask,
            beanie_exact_hamming_weight(fixed_mask), free_mask,
            options->rounds_r1, options->rounds_r2, key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
}

static void beanie_linear_sweep_write_v2_entry(FILE* output,
                                               const beanie_linear_sweep_options_t* options,
                                               const discovery_v2_entry_t* entry,
                                               size_t rank) {
    char key_T2_hex_buffer[36];
    const char* key_T2_hex = "";

    beanie_linear_sweep_key_T2_hex(options, key_T2_hex_buffer, sizeof(key_T2_hex_buffer), &key_T2_hex);
    beanie_linear_sweep_write_aux_prefix(output, options);
    fprintf(output,
            "%s,0x%08" PRIx32 ",%u,%zu,0x%08" PRIx32 ",%u,%u,walsh_divisible_by_2_power_all_tested_keys,%u,%u,%s,%u,%s\n",
            beanie_linear_sweep_fixed_side_name(options->mode), entry->fixed_mask,
            beanie_exact_hamming_weight(entry->fixed_mask), rank, entry->free_mask,
            entry->min_walsh_v2, entry->keys_above_min_v2,
            options->rounds_r1, options->rounds_r2, key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
}

static void beanie_linear_sweep_collect_auxiliary(
    FILE* zc_output,
    const beanie_linear_sweep_options_t* options,
    uint32_t fixed_mask,
    size_t key_count,
    const uint64_t* zero_survivors,
    const uint8_t* min_walsh_v2,
    const uint8_t* key_count_at_min_v2,
    size_t spectrum_length,
    discovery_v2_entry_t* v2_entries,
    size_t* v2_entry_count) {
    size_t free_mask;

    for (free_mask = 1u; free_mask < spectrum_length; ++free_mask) {
        if (min_walsh_v2[free_mask] != DISCOVERY_V2_UNSEEN) {
            const discovery_v2_entry_t candidate = {
                fixed_mask,
                (uint32_t)free_mask,
                min_walsh_v2[free_mask],
                (uint8_t)(key_count - key_count_at_min_v2[free_mask])
            };

            discovery_v2_insert_top(v2_entries, v2_entry_count, options->v2_top_k, candidate);
        }
        if ((zero_survivors[free_mask >> 6u] & (UINT64_C(1) << (free_mask & 63u))) != 0u) {
            beanie_linear_sweep_write_zc_entry(zc_output, options, fixed_mask, (uint32_t)free_mask);
        }
    }
}

static void beanie_linear_sweep_collect_gpu_zc(FILE* output,
                                               const beanie_linear_sweep_options_t* options,
                                               uint32_t fixed_mask,
                                               const uint64_t* zero_survivors,
                                               size_t spectrum_length) {
    size_t free_mask;

    if (options->zc_count_only) {
        uint64_t count = 0u;
        const size_t word_count = (spectrum_length + 63u) / 64u;
        char key_T2_hex_buffer[36];
        const char* key_T2_hex = "";
        for (size_t word = 0u; word < word_count; ++word) {
            count += (uint64_t)__builtin_popcountll(zero_survivors[word]);
        }
        if ((zero_survivors[0] & UINT64_C(1)) != 0u) --count;
        beanie_linear_sweep_key_T2_hex(options, key_T2_hex_buffer,
                                       sizeof(key_T2_hex_buffer), &key_T2_hex);
        beanie_linear_sweep_write_aux_prefix(output, options);
        fprintf(output, "%s,0x%08" PRIx32 ",%u,%" PRIu64
                        ",ZC_all_tested_keys_exact_zero_count,%u,%u,%s,%u,%s\n",
                beanie_linear_sweep_fixed_side_name(options->mode), fixed_mask,
                beanie_exact_hamming_weight(fixed_mask), count,
                options->rounds_r1, options->rounds_r2, key_T2_hex, options->total_rounds,
                        options->ushape_mode ? "bottom_suffix_v1" : "standalone");
        return;
    }

    for (free_mask = 1u; free_mask < spectrum_length; ++free_mask) {
        if ((zero_survivors[free_mask >> 6u] & (UINT64_C(1) << (free_mask & 63u))) != 0u) {
            beanie_linear_sweep_write_zc_entry(output, options, fixed_mask, (uint32_t)free_mask);
        }
    }
}

static void beanie_linear_sweep_collect_gpu_v2(const beanie_linear_sweep_options_t* options,
                                               const beanie_exact_aux_v2_entry_t* gpu_entries,
                                               size_t gpu_entry_count,
                                               discovery_v2_entry_t* entries,
                                               size_t* entry_count) {
    size_t index;

    for (index = 0u; index < gpu_entry_count; ++index) {
        const discovery_v2_entry_t candidate = {
            gpu_entries[index].fixed_mask,
            gpu_entries[index].free_mask,
            gpu_entries[index].min_walsh_v2,
            gpu_entries[index].keys_above_min_v2
        };
        discovery_v2_insert_top(entries, entry_count, options->v2_top_k, candidate);
    }
}

static int beanie_linear_sweep_parse_options(int argc,
                                              char** argv,
                                              beanie_linear_sweep_options_t* options) {
    int index;
    bool key_K_is_set = false;
    bool key_T_is_set = false;

    memset(options, 0, sizeof(*options));
    options->total_rounds = BEANIE_EXACT_DEFAULT_TOTAL_ROUNDS;
    options->top_k = 5u;
    options->v2_top_k = 256u;
    options->backend = FWHT_BACKEND_AUTO;
    options->discovery_mode = BEANIE_SWEEP_DISCOVERY_RMS;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) {
            beanie_linear_sweep_print_usage(argv[0]);
            return 1;
        }
        if (strcmp(arg, "--total-rounds") == 0) {
            if (++index >= argc || !beanie_sweep_parse_rounds(argv[index], &options->total_rounds) ||
                !beanie_exact_rounds_supported(options->total_rounds)) {
                fprintf(stderr, "Error: --total-rounds expects an integer in [1, 9].\n");
                return -1;
            }
            options->total_rounds_is_set = true;
            continue;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !beanie_sweep_parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 9].\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--key-K") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u128_hex(argv[index], options->key_K)) {
                fprintf(stderr, "Error: --key-K expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_K_is_set = true;
            continue;
        }
        if (strcmp(arg, "--key-T") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u128_hex(argv[index], options->key_T)) {
                fprintf(stderr, "Error: --key-T expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_T_is_set = true;
            continue;
        }
        if (strcmp(arg, "--key-T2") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u128_hex(argv[index], options->key_T2)) {
                fprintf(stderr, "Error: --key-T2 expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            options->key_T2_is_set = true;
            continue;
        }
        if (strcmp(arg, "--rounds-r1") == 0) {
            if (++index >= argc || !beanie_sweep_parse_rounds(argv[index], &options->rounds_r1)) {
                fprintf(stderr, "Error: --rounds-r1 expects an integer in [1, 9].\n");
                return -1;
            }
            options->rounds_r1_is_set = true;
            continue;
        }
        if (strcmp(arg, "--rounds-r2") == 0) {
            if (++index >= argc || !beanie_sweep_parse_rounds(argv[index], &options->rounds_r2)) {
                fprintf(stderr, "Error: --rounds-r2 expects an integer in [1, 9].\n");
                return -1;
            }
            options->rounds_r2_is_set = true;
            continue;
        }
        if (strcmp(arg, "--num-keys") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->key_count) ||
                options->key_count == 0u) {
                fprintf(stderr, "Error: --num-keys expects a positive integer.\n");
                return -1;
            }
            options->key_count_is_set = true;
            continue;
        }
        if (strcmp(arg, "--seed") == 0) {
            if (++index >= argc || !beanie_sweep_parse_u64_hex(argv[index], &options->seed)) {
                fprintf(stderr, "Error: --seed expects a 64-bit hexadecimal or decimal value.\n");
                return -1;
            }
            options->seed_is_set = true;
            continue;
        }
        if (strcmp(arg, "--fixed-side") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --fixed-side expects 'input' or 'output'.\n");
                return -1;
            }
            if (strcmp(argv[index], "input") == 0) {
                options->mode = BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK;
            } else if (strcmp(argv[index], "output") == 0) {
                options->mode = BEANIE_LINEAR_SWEEP_FIXED_OUTPUT_MASK;
            } else {
                fprintf(stderr, "Error: --fixed-side expects 'input' or 'output'.\n");
                return -1;
            }
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --csv-output expects a path.\n");
                return -1;
            }
            options->csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--zc-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --zc-csv-output expects a path.\n");
                return -1;
            }
            options->zc_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--v2-csv-output") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --v2-csv-output expects a path.\n");
                return -1;
            }
            options->v2_csv_output_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--v2-top") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->v2_top_k) ||
                options->v2_top_k == 0u) {
                fprintf(stderr, "Error: --v2-top expects a positive integer.\n");
                return -1;
            }
            options->v2_top_is_set = true;
            continue;
        }
        if (strcmp(arg, "--top") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->top_k) ||
                options->top_k == 0u) {
                fprintf(stderr, "Error: --top expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--chunk-size") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->requested_chunk_size) ||
                options->requested_chunk_size == 0u) {
                fprintf(stderr, "Error: --chunk-size expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--selector-limit") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_unsigned_size(argv[index], &options->selector_limit) ||
                options->selector_limit == 0u) {
                fprintf(stderr, "Error: --selector-limit expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--selectors-file") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --selectors-file expects a path.\n");
                return -1;
            }
            options->selectors_file_path = argv[index];
            continue;
        }
        if (strcmp(arg, "--backend") == 0) {
            if (++index >= argc || !beanie_sweep_parse_backend(argv[index], &options->backend)) {
                fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--threads") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_nonnegative_int(argv[index], &options->num_threads)) {
                fprintf(stderr, "Error: --threads expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--gpu-device") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_nonnegative_int(argv[index], &options->gpu_device)) {
                fprintf(stderr, "Error: --gpu-device expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--discovery-mode") == 0) {
            if (++index >= argc ||
                !beanie_sweep_parse_discovery_mode(argv[index], &options->discovery_mode)) {
                fprintf(stderr, "Error: --discovery-mode expects rms or stable.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--codebook") == 0)     { options->use_codebook = true; continue; }
        if (strcmp(arg, "--fixed-tweak") == 0) {
            options->fixed_tweak = true;
            continue;
        }
        if (strcmp(arg, "--allow-equal-tweaks") == 0) {
            options->allow_equal_tweaks = true;
            continue;
        }
        if (strcmp(arg, "--zc-count-only") == 0) { options->zc_count_only = true; continue; }
        if (strcmp(arg, "--force") == 0)         { options->force = true; continue; }
        if (strcmp(arg, "--unsafe-memory") == 0) { options->unsafe_memory = true; continue; }
        if (strcmp(arg, "--dry-run") == 0)       { options->dry_run = true; continue; }

        fprintf(stderr, "Error: unknown option '%s'.\n", arg);
        return -1;
    }

    options->key_is_set = key_K_is_set && key_T_is_set;
    if (options->fixed_tweak) {
        /* --fixed-tweak pins the tweaks and varies K, so it needs the multi-key
           sampler, an explicit T1, and no pinned K. */
        if (!options->key_count_is_set) {
            fprintf(stderr, "Error: --fixed-tweak requires --num-keys.\n");
            return -1;
        }
        if (key_K_is_set) {
            fprintf(stderr, "Error: --fixed-tweak varies K across samples, so --key-K cannot be combined with it.\n");
            return -1;
        }
        if (!key_T_is_set) {
            fprintf(stderr, "Error: --fixed-tweak requires --key-T to name the tweak to hold fixed.\n");
            return -1;
        }
    } else if (key_K_is_set != key_T_is_set) {
        fprintf(stderr, "Error: --key-K and --key-T must both be provided together.\n");
        return -1;
    }
    if (!options->fixed_tweak && options->key_is_set == options->key_count_is_set) {
        fprintf(stderr, "Error: choose exactly one of (--key-K + --key-T) or --num-keys.\n");
        return -1;
    }
    if (options->seed_is_set && !options->key_count_is_set) {
        fprintf(stderr, "Error: --seed is only valid together with --num-keys.\n");
        return -1;
    }
    if (options->key_T2_is_set && !options->key_is_set && !options->fixed_tweak) {
        fprintf(stderr, "Error: --key-T2 is only valid together with --key-K and --key-T, or with --fixed-tweak.\n");
        return -1;
    }
    if (!options->mode_is_set) {
        fprintf(stderr, "Error: --fixed-side is required.\n");
        return -1;
    }
    if (options->csv_output_path == NULL) {
        fprintf(stderr, "Error: --csv-output is required.\n");
        return -1;
    }

    /* --rounds is the shared default for R1/R2 in U-shape mode; it is only
       mandatory on its own when the corresponding --rounds-rN was not given. */
    options->ushape_mode = options->key_T2_is_set || options->rounds_r1_is_set || options->rounds_r2_is_set;
    if (options->total_rounds_is_set && !options->ushape_mode) {
        fprintf(stderr, "Error: --total-rounds is only valid in U-shape mode.\n");
        return -1;
    }
    if (options->ushape_mode) {
        if (!options->rounds_r1_is_set) options->rounds_r1 = options->rounds;
        if (!options->rounds_r2_is_set) options->rounds_r2 = options->rounds;
        if (options->rounds_r1 > options->total_rounds || options->rounds_r2 > options->total_rounds) {
            fprintf(stderr, "Error: U-shape branch lengths must not exceed --total-rounds (%u; default 5).\n",
                    options->total_rounds);
            return -1;
        }
        if (!beanie_exact_rounds_supported(options->rounds_r1)) {
            fprintf(stderr, "Error: --rounds-r1 (or --rounds as its fallback) must be in [1, 9].\n");
            return -1;
        }
        if (!beanie_exact_rounds_supported(options->rounds_r2)) {
            fprintf(stderr, "Error: --rounds-r2 (or --rounds as its fallback) must be in [1, 9].\n");
            return -1;
        }
    } else {
        if (!beanie_exact_rounds_supported(options->rounds)) {
            fprintf(stderr, "Error: --rounds must be in [1, 9].\n");
            return -1;
        }
        options->total_rounds = options->rounds;
        options->rounds_r1 = options->rounds;
        options->rounds_r2 = options->rounds;
    }
    if (options->ushape_mode && (options->key_is_set || options->fixed_tweak) &&
        (!options->key_T2_is_set ||
         memcmp(options->key_T, options->key_T2, BEANIE_EXACT_TWEAKEY_HALF_BYTES) == 0) &&
        !options->allow_equal_tweaks) {
        fprintf(stderr,
                "Error: U-shape analysis requires --key-T2 different from --key-T; "
                "use --allow-equal-tweaks only for an identity diagnostic.\n");
        return -1;
    }

    if (options->backend == FWHT_BACKEND_OPENMP && !fwht_has_openmp()) {
        fprintf(stderr, "Error: --backend openmp requested but the OpenMP backend is unavailable.\n");
        return -1;
    }
    if (options->backend == FWHT_BACKEND_GPU && !fwht_has_gpu()) {
        fprintf(stderr, "Error: --backend gpu requested but the GPU backend is unavailable.\n");
        return -1;
    }
    if (options->discovery_mode == BEANIE_SWEEP_DISCOVERY_STABLE &&
        (!options->key_count_is_set || options->key_count < 2u)) {
        fprintf(stderr, "Error: --discovery-mode stable requires --num-keys of at least 2.\n");
        return -1;
    }

    return 0;
}

int main(int argc, char** argv) {
    beanie_linear_sweep_options_t options;
    beanie_cipher_ctx_t cipher_ctx;
    fwht_context_t* ctx = NULL;
    beanie_exact_gpu_context_t* gpu_ctx = NULL;
    fwht_config_t config;
    fwht_status_t status;
    uint32_t* fixed_masks = NULL;
    uint32_t* codebook = NULL;
    uint8_t* master_keys = NULL;
    uint8_t* tweak_T2s = NULL;
    double* spectra = NULL;
    double* sum_squared = NULL;
    float* stable_mean_abs = NULL;
    float* stable_m2_abs = NULL;
    beanie_exact_top_entry_t* gpu_top_entries = NULL;
    beanie_exact_aux_v2_entry_t* gpu_v2_entries = NULL;
    size_t* gpu_v2_counts = NULL;
    beanie_sweep_top_entry_t* entries = NULL;
    FILE* output = NULL;
    FILE* zc_output = NULL;
    FILE* v2_output = NULL;
    uint64_t* zero_survivors = NULL;
    uint8_t* min_walsh_v2 = NULL;
    uint8_t* key_count_at_min_v2 = NULL;
    discovery_v2_entry_t* v2_entries = NULL;
    size_t selector_count;
    size_t spectrum_length;
    size_t spectrum_bytes;
    size_t accumulator_bytes;
    size_t selector_bytes;
    size_t codebook_bytes;
    size_t effective_key_count;
    size_t chunk_start;
    size_t zero_words_per_selector;
    size_t auxiliary_per_selector_bytes = 0u;
    size_t auxiliary_bytes = 0u;
    size_t v2_entry_count = 0u;
    uint64_t physical_memory_bytes;
    uint64_t total_bytes;
    char* default_zc_csv_output = NULL;
    char* default_v2_csv_output = NULL;
    char* temporary_zc_csv_output = NULL;
    char* temporary_v2_csv_output = NULL;
    int parse_status;
    bool use_rms;
    bool use_stable;
    bool use_multi_key_aggregation;
    bool use_gpu_pipeline;
    bool use_auxiliary;

    parse_status = beanie_linear_sweep_parse_options(argc, argv, &options);
    if (parse_status > 0) return 0;
    if (parse_status < 0) { beanie_linear_sweep_print_usage(argv[0]); return 1; }

    if (!beanie_sweep_prepare_random_seed(options.key_count_is_set,
                                          options.seed_is_set, &options.seed)) {
        return 1;
    }
    if (options.key_count_is_set) options.seed_is_set = true;

    use_auxiliary = options.zc_csv_output_path != NULL || options.v2_csv_output_path != NULL ||
        options.v2_top_is_set;
    if (use_auxiliary) {
        if (options.zc_csv_output_path == NULL) {
            default_zc_csv_output = beanie_sweep_default_derived_csv_output(options.csv_output_path,
                                                                              "_zc.csv");
            if (default_zc_csv_output == NULL) return 1;
            options.zc_csv_output_path = default_zc_csv_output;
        }
        if (options.v2_csv_output_path == NULL) {
            default_v2_csv_output = beanie_sweep_default_derived_csv_output(options.csv_output_path,
                                                                              "_v2_top.csv");
            if (default_v2_csv_output == NULL) {
                free(default_zc_csv_output);
                return 1;
            }
            options.v2_csv_output_path = default_v2_csv_output;
        }
        if (strcmp(options.csv_output_path, options.zc_csv_output_path) == 0 ||
            strcmp(options.csv_output_path, options.v2_csv_output_path) == 0 ||
            strcmp(options.zc_csv_output_path, options.v2_csv_output_path) == 0) {
            fputs("Error: --csv-output, --zc-csv-output, and --v2-csv-output must name different files.\n",
                  stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        if (options.key_count_is_set && options.key_count > UINT8_MAX) {
            fputs("Error: auxiliary ZC/v2 output supports at most 255 tested keys.\n", stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }

    if (options.selectors_file_path != NULL) {
        fixed_masks = beanie_sweep_read_selectors_file(options.selectors_file_path, &selector_count);
        if (fixed_masks == NULL) {
            fprintf(stderr, "Error: unable to read a nonempty selector list from '%s'.\n",
                    options.selectors_file_path);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    } else {
        selector_count = beanie_exact_hamming_weight_one_two_count();
    }
    if (options.selector_limit != 0u && options.selector_limit < selector_count) {
        selector_count = options.selector_limit;
    }
    spectrum_length   = beanie_exact_domain_size();
    spectrum_bytes    = beanie_exact_required_spectrum_bytes();
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    use_stable = options.discovery_mode == BEANIE_SWEEP_DISCOVERY_STABLE;
    use_rms = options.discovery_mode == BEANIE_SWEEP_DISCOVERY_RMS && effective_key_count > 1u;
    use_multi_key_aggregation = use_rms || use_stable;
    accumulator_bytes = use_multi_key_aggregation ? spectrum_bytes : 0u;
    zero_words_per_selector = (spectrum_length + 63u) / 64u;
    if (use_auxiliary) {
        if (zero_words_per_selector > SIZE_MAX / sizeof(*zero_survivors) ||
            spectrum_length > SIZE_MAX / (2u * sizeof(*min_walsh_v2)) ||
            options.v2_top_k > SIZE_MAX / sizeof(*v2_entries)) {
            fputs("Error: auxiliary discovery memory calculation overflowed.\n", stderr);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            free(fixed_masks);
            return 1;
        }
        auxiliary_per_selector_bytes = zero_words_per_selector * sizeof(*zero_survivors) +
            2u * spectrum_length * sizeof(*min_walsh_v2);
    }
    selector_bytes    = spectrum_bytes + accumulator_bytes + auxiliary_per_selector_bytes;
    codebook_bytes    = options.use_codebook ? beanie_exact_required_codebook_bytes() : 0u;
    options.chunk_size = (options.requested_chunk_size != 0u)
        ? options.requested_chunk_size
        : beanie_sweep_choose_auto_chunk_size(selector_count, selector_bytes,
                                               codebook_bytes + (use_auxiliary
                                                                     ? options.v2_top_k * sizeof(*v2_entries)
                                                                     : 0u),
                                               BEANIE_LINEAR_SWEEP_AUTO_CHUNK_CAP);
    if (options.requested_chunk_size == 0u &&
        (options.backend == FWHT_BACKEND_GPU ||
         (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu())) &&
        options.chunk_size > 1u) {
        options.chunk_size = 1u;
    }
    if (options.chunk_size > selector_count) options.chunk_size = selector_count;

    auxiliary_bytes = use_auxiliary
        ? options.chunk_size * auxiliary_per_selector_bytes +
            options.v2_top_k * sizeof(*v2_entries)
        : 0u;
    total_bytes = (uint64_t)options.chunk_size * (uint64_t)selector_bytes
                + (uint64_t)codebook_bytes + (use_auxiliary ? options.v2_top_k * sizeof(*v2_entries) : 0u);
    physical_memory_bytes = beanie_sweep_detect_physical_memory_bytes();
    use_gpu_pipeline = (options.backend == FWHT_BACKEND_GPU) ||
        (options.backend == FWHT_BACKEND_AUTO && fwht_has_gpu());

    beanie_linear_sweep_print_plan(&options, selector_count, spectrum_bytes,
                                   accumulator_bytes, codebook_bytes, auxiliary_bytes);
    if (options.dry_run) {
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        free(fixed_masks);
        return 0;
    }
    if (!options.force) {
        fprintf(stderr,
                "Refusing to run without --force because the exact BEANIE linear sweep "
                "needs large buffers (~32 GiB per spectrum).\n");
        return 2;
    }
    if (!use_gpu_pipeline &&
        physical_memory_bytes != 0u &&
        total_bytes > physical_memory_bytes &&
        !options.unsafe_memory) {
        fprintf(stderr,
                "Refusing to run because the requested memory (%.2f GiB) exceeds "
                "detected physical memory (%.2f GiB).\n"
                "Use --dry-run to inspect the plan, or add --unsafe-memory to oversubscribe RAM.\n",
                beanie_sweep_bytes_to_gib(total_bytes),
                beanie_sweep_bytes_to_gib(physical_memory_bytes));
        return 2;
    }

    if (options.selectors_file_path == NULL) {
        fixed_masks = (uint32_t*)malloc(beanie_exact_hamming_weight_one_two_count() *
                                         sizeof(*fixed_masks));
        if (fixed_masks == NULL) {
            fprintf(stderr, "Error: unable to allocate the fixed-mask list (%s).\n", strerror(errno));
            return 1;
        }
        if (beanie_exact_enumerate_hamming_weight_one_two(
                fixed_masks, beanie_exact_hamming_weight_one_two_count())
                != beanie_exact_hamming_weight_one_two_count()) {
            fprintf(stderr, "Error: unable to enumerate the fixed masks.\n");
            free(fixed_masks);
            return 1;
        }
    }

    /* Always build master_keys buffer (stride BEANIE_EXACT_KEY_BYTES = 32) */
    master_keys = (uint8_t*)malloc(effective_key_count * BEANIE_EXACT_KEY_BYTES);
    if (master_keys == NULL) {
        fprintf(stderr, "Error: unable to allocate the master-key list (%s).\n", strerror(errno));
        free(fixed_masks);
        return 1;
    }
    /* tweak_T2s stride is BEANIE_EXACT_TWEAKEY_HALF_BYTES = 16; only meaningful
       in U-shape mode, but always allocated/filled for simplicity (negligible size). */
    tweak_T2s = (uint8_t*)malloc(effective_key_count * BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    if (tweak_T2s == NULL) {
        fprintf(stderr, "Error: unable to allocate the T2 tweak list (%s).\n", strerror(errno));
        free(master_keys);
        free(fixed_masks);
        return 1;
    }
    if (options.key_count_is_set) {
        size_t key_index;
        uint64_t random_state = options.seed;
        for (key_index = 0u; key_index < effective_key_count; ++key_index) {
            uint8_t* master_key = master_keys + key_index * BEANIE_EXACT_KEY_BYTES;
            uint8_t* tweak_T2 = tweak_T2s + key_index * BEANIE_EXACT_TWEAKEY_HALF_BYTES;

            beanie_sweep_generate_random_key(&random_state, master_key);
            do {
                beanie_linear_sweep_resolve_tweak_T2(&options, &random_state, tweak_T2);
            } while (memcmp(tweak_T2, master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                            BEANIE_EXACT_TWEAKEY_HALF_BYTES) == 0);
            /* The draws above run unconditionally so a --fixed-tweak run and a
               plain run under the same --seed walk the identical K sequence. */
            if (options.fixed_tweak) {
                memcpy(master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES, options.key_T,
                       BEANIE_EXACT_TWEAKEY_HALF_BYTES);
                memcpy(tweak_T2, options.key_T2, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
            }
        }
    } else {
        memcpy(master_keys,      options.key_K, 16u);
        memcpy(master_keys + 16, options.key_T, 16u);
        beanie_linear_sweep_resolve_tweak_T2(&options, NULL, tweak_T2s);
    }

    if (use_gpu_pipeline) {
        const int fixed_input_side = (options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK) ? 1 : 0;

        output = fopen(options.csv_output_path, "w");
        if (output == NULL) {
            fprintf(stderr, "Error: unable to open %s for writing (%s).\n",
                    options.csv_output_path, strerror(errno));
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }
        beanie_linear_sweep_write_csv_header(output, &options);

        gpu_top_entries = (beanie_exact_top_entry_t*)malloc(
            options.chunk_size * options.top_k * sizeof(*gpu_top_entries));
        if (gpu_top_entries == NULL) {
            fprintf(stderr, "Error: unable to allocate the GPU top-k buffer (%s).\n",
                    strerror(errno));
            fclose(output);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }

        if (use_auxiliary) {
            zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                                sizeof(*zero_survivors));
            v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
            gpu_v2_entries = (beanie_exact_aux_v2_entry_t*)malloc(
                options.chunk_size * options.v2_top_k * sizeof(*gpu_v2_entries));
            gpu_v2_counts = (size_t*)malloc(options.chunk_size * sizeof(*gpu_v2_counts));
            temporary_zc_csv_output = beanie_sweep_temporary_output_path(options.zc_csv_output_path);
            temporary_v2_csv_output = beanie_sweep_temporary_output_path(options.v2_csv_output_path);
            if (zero_survivors == NULL || v2_entries == NULL || gpu_v2_entries == NULL ||
                gpu_v2_counts == NULL || temporary_zc_csv_output == NULL ||
                temporary_v2_csv_output == NULL ||
                (zc_output = fopen(temporary_zc_csv_output, "w")) == NULL ||
                (v2_output = fopen(temporary_v2_csv_output, "w")) == NULL) {
                fprintf(stderr, "Error: unable to create GPU auxiliary output (%s).\n", strerror(errno));
                if (zc_output != NULL) fclose(zc_output);
                if (v2_output != NULL) fclose(v2_output);
                if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
                if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
                free(temporary_v2_csv_output); free(temporary_zc_csv_output);
                free(gpu_v2_counts); free(gpu_v2_entries); free(v2_entries); free(zero_survivors);
                free(gpu_top_entries); free(master_keys); free(tweak_T2s); fclose(output);
                free(fixed_masks);
                return 1;
            }
            beanie_linear_sweep_write_aux_header(zc_output, &options, false);
            beanie_linear_sweep_write_aux_header(v2_output, &options, true);
        }

        gpu_ctx = beanie_exact_gpu_context_create(spectrum_length, options.chunk_size,
                                                   options.top_k, options.gpu_device);
        if (gpu_ctx == NULL) {
            fprintf(stderr,
                    "Error: unable to create the BEANIE GPU context."
                    " Check CUDA availability and device memory.\n");
            if (zc_output != NULL) fclose(zc_output);
            if (v2_output != NULL) fclose(v2_output);
            if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
            if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
            free(temporary_v2_csv_output); free(temporary_zc_csv_output);
            free(gpu_v2_counts); free(gpu_v2_entries); free(v2_entries); free(zero_survivors);
            free(gpu_top_entries);
            fclose(output);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;

            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            if (options.ushape_mode && use_auxiliary) {
                status = beanie_exact_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
                    gpu_ctx, options.total_rounds, options.rounds_r1, options.rounds_r2,
                    master_keys, tweak_T2s, effective_key_count, fixed_input_side,
                    fixed_masks + chunk_start, current_chunk, options.top_k,
                    gpu_top_entries, zero_survivors, zero_words_per_selector,
                    options.v2_top_k, gpu_v2_entries, gpu_v2_counts);
            } else if (options.ushape_mode) {
                status = use_stable
                    ? beanie_exact_gpu_ushape_linear_discovery_chunk_stable(
                          gpu_ctx, options.total_rounds, options.rounds_r1, options.rounds_r2,
                          master_keys, tweak_T2s, effective_key_count, fixed_input_side,
                          fixed_masks + chunk_start, current_chunk, options.top_k,
                          gpu_top_entries)
                    : beanie_exact_gpu_ushape_linear_sweep_chunk_topk(
                          gpu_ctx, options.total_rounds, options.rounds_r1, options.rounds_r2,
                          master_keys, tweak_T2s, effective_key_count, fixed_input_side,
                          fixed_masks + chunk_start, current_chunk, options.top_k,
                          gpu_top_entries);
            } else if (use_auxiliary) {
                status = use_stable
                    ? beanie_exact_gpu_linear_discovery_chunk_stable_auxiliary(
                          gpu_ctx, options.rounds, master_keys, effective_key_count,
                          fixed_input_side, fixed_masks + chunk_start, current_chunk,
                          options.use_codebook ? 1 : 0, options.top_k, gpu_top_entries,
                          zero_survivors, zero_words_per_selector, options.v2_top_k,
                          gpu_v2_entries, gpu_v2_counts)
                    : beanie_exact_gpu_linear_sweep_chunk_topk_auxiliary(
                          gpu_ctx, options.rounds, master_keys, effective_key_count,
                          fixed_input_side, fixed_masks + chunk_start, current_chunk,
                          options.use_codebook ? 1 : 0, options.top_k, gpu_top_entries,
                          zero_survivors, zero_words_per_selector, options.v2_top_k,
                          gpu_v2_entries, gpu_v2_counts);
            } else if (use_stable) {
                status = beanie_exact_gpu_linear_discovery_chunk_stable(
                    gpu_ctx, options.rounds, master_keys, effective_key_count,
                    fixed_input_side, fixed_masks + chunk_start, current_chunk,
                    options.use_codebook ? 1 : 0, options.top_k, gpu_top_entries);
            } else {
                status = beanie_exact_gpu_linear_sweep_chunk_topk(
                    gpu_ctx,
                    options.rounds,
                    master_keys,
                    effective_key_count,
                    fixed_input_side,
                    fixed_masks + chunk_start,
                    current_chunk,
                    options.use_codebook ? 1 : 0,
                    options.top_k,
                    gpu_top_entries);
            }

            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: GPU linear sweep failed: %s.\n",
                        fwht_error_string(status));
                beanie_exact_gpu_context_destroy(gpu_ctx);
                if (zc_output != NULL) fclose(zc_output);
                if (v2_output != NULL) fclose(v2_output);
                if (temporary_zc_csv_output != NULL) remove(temporary_zc_csv_output);
                if (temporary_v2_csv_output != NULL) remove(temporary_v2_csv_output);
                free(temporary_v2_csv_output); free(temporary_zc_csv_output);
                free(gpu_v2_counts); free(gpu_v2_entries); free(v2_entries); free(zero_survivors);
                free(gpu_top_entries);
                fclose(output);
                free(master_keys);
                free(tweak_T2s);
                free(fixed_masks);
                return 1;
            }

            beanie_linear_sweep_write_rows_from_top(output, &options,
                                                     fixed_masks + chunk_start,
                                                     gpu_top_entries, current_chunk);
            if (use_auxiliary) {
                size_t chunk_index;

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_linear_sweep_collect_gpu_zc(
                        zc_output, &options, fixed_masks[chunk_start + chunk_index],
                        zero_survivors + chunk_index * zero_words_per_selector, spectrum_length);
                    beanie_linear_sweep_collect_gpu_v2(
                        &options, gpu_v2_entries + chunk_index * options.v2_top_k,
                        gpu_v2_counts[chunk_index], v2_entries, &v2_entry_count);
                }
            }
        }

        if (use_auxiliary) {
            size_t rank;

            for (rank = 0u; rank < v2_entry_count; ++rank) {
                beanie_linear_sweep_write_v2_entry(v2_output, &options, v2_entries + rank, rank + 1u);
            }
            fclose(zc_output);
            fclose(v2_output);
            if (rename(temporary_zc_csv_output, options.zc_csv_output_path) != 0 ||
                rename(temporary_v2_csv_output, options.v2_csv_output_path) != 0) {
                fprintf(stderr, "Error: unable to finalize GPU auxiliary CSV output (%s).\n",
                        strerror(errno));
                free(temporary_v2_csv_output); free(temporary_zc_csv_output);
                beanie_exact_gpu_context_destroy(gpu_ctx);
                free(gpu_v2_counts); free(gpu_v2_entries); free(v2_entries); free(zero_survivors);
                free(gpu_top_entries); free(master_keys); free(tweak_T2s); fclose(output);
                free(fixed_masks);
                return 1;
            }
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
        }

        beanie_exact_gpu_context_destroy(gpu_ctx);
        free(gpu_v2_counts);
        free(gpu_v2_entries);
        free(v2_entries);
        free(zero_survivors);
        free(gpu_top_entries);
        fclose(output);
        free(master_keys);
        free(tweak_T2s);
        free(fixed_masks);
        printf("wrote %s\n", options.csv_output_path);
        return 0;
    }

    /* CPU path */
    spectra = (double*)malloc(options.chunk_size * spectrum_bytes);
    if (spectra == NULL) {
        fprintf(stderr,
                "Error: unable to allocate the chunk spectrum buffer (%.2f GiB, %s).\n",
                beanie_sweep_bytes_to_gib((uint64_t)options.chunk_size * (uint64_t)spectrum_bytes),
                strerror(errno));
        free(master_keys);
        free(tweak_T2s);
        free(fixed_masks);
        return 1;
    }

    if (use_rms) {
        sum_squared = (double*)calloc(options.chunk_size * spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the chunk RMS buffer (%.2f GiB, %s).\n",
                    beanie_sweep_bytes_to_gib(
                        (uint64_t)options.chunk_size * (uint64_t)accumulator_bytes),
                    strerror(errno));
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }
    }
    if (use_stable) {
        stable_mean_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_mean_abs));
        stable_m2_abs = (float*)calloc(options.chunk_size * spectrum_length, sizeof(*stable_m2_abs));
        if (stable_mean_abs == NULL || stable_m2_abs == NULL) {
            fprintf(stderr, "Error: unable to allocate stable discovery buffers (%s).\n", strerror(errno));
            free(stable_m2_abs); free(stable_mean_abs); free(sum_squared);
            free(spectra); free(master_keys); free(tweak_T2s); free(fixed_masks);
            return 1;
        }
    }

    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            fprintf(stderr,
                    "Error: unable to allocate the codebook buffer (%.2f GiB, %s).\n",
                    beanie_sweep_bytes_to_gib((uint64_t)codebook_bytes),
                    strerror(errno));
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }
    }

    entries = (beanie_sweep_top_entry_t*)malloc(options.top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the top-k buffer (%s).\n", strerror(errno));
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(tweak_T2s);
        free(fixed_masks);
        return 1;
    }

    if (use_auxiliary) {
        zero_survivors = (uint64_t*)malloc(options.chunk_size * zero_words_per_selector *
                                            sizeof(*zero_survivors));
        min_walsh_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length * sizeof(*min_walsh_v2));
        key_count_at_min_v2 = (uint8_t*)malloc(options.chunk_size * spectrum_length *
                                                sizeof(*key_count_at_min_v2));
        v2_entries = (discovery_v2_entry_t*)malloc(options.v2_top_k * sizeof(*v2_entries));
        if (zero_survivors == NULL || min_walsh_v2 == NULL || key_count_at_min_v2 == NULL ||
            v2_entries == NULL) {
            fprintf(stderr, "Error: unable to allocate auxiliary discovery buffers (%s).\n", strerror(errno));
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
    }

    output = fopen(options.csv_output_path, "w");
    if (output == NULL) {
        fprintf(stderr, "Error: unable to open %s for writing (%s).\n",
                options.csv_output_path, strerror(errno));
        free(entries);
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(tweak_T2s);
        free(fixed_masks);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }
    beanie_linear_sweep_write_csv_header(output, &options);

    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.num_threads;
    config.gpu_device = options.gpu_device;
    ctx = fwht_create_context(&config);
    if (ctx == NULL) {
        fprintf(stderr, "Error: unable to create the FWHT context.\n");
        fclose(output);
        free(entries);
        free(codebook);
        free(stable_m2_abs);
        free(stable_mean_abs);
        free(sum_squared);
        free(spectra);
        free(master_keys);
        free(tweak_T2s);
        free(fixed_masks);
        free(v2_entries);
        free(key_count_at_min_v2);
        free(min_walsh_v2);
        free(zero_survivors);
        free(default_v2_csv_output);
        free(default_zc_csv_output);
        return 1;
    }

    if (use_auxiliary) {
        temporary_zc_csv_output = beanie_sweep_temporary_output_path(options.zc_csv_output_path);
        temporary_v2_csv_output = beanie_sweep_temporary_output_path(options.v2_csv_output_path);
        if (temporary_zc_csv_output == NULL || temporary_v2_csv_output == NULL) {
            fprintf(stderr, "Error: unable to allocate temporary auxiliary output paths (%s).\n", strerror(errno));
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        zc_output = fopen(temporary_zc_csv_output, "w");
        v2_output = fopen(temporary_v2_csv_output, "w");
        if (zc_output == NULL || v2_output == NULL) {
            fprintf(stderr, "Error: unable to open auxiliary CSV output (%s).\n", strerror(errno));
            if (v2_output != NULL) fclose(v2_output);
            if (zc_output != NULL) fclose(zc_output);
            remove(temporary_zc_csv_output);
            remove(temporary_v2_csv_output);
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        beanie_linear_sweep_write_aux_header(zc_output, &options, false);
        beanie_linear_sweep_write_aux_header(v2_output, &options, true);
    }

    if (!use_multi_key_aggregation) {
        if (!beanie_cipher_ctx_init(&cipher_ctx, &options, master_keys, tweak_T2s)) {
            fprintf(stderr, "Error: unable to initialize the BEANIE key schedule.\n");
            fwht_destroy_context(ctx);
            fclose(output);
            free(entries);
            free(codebook);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            return 1;
        }

        if (options.use_codebook) {
            status = beanie_cipher_ctx_build_codebook(&cipher_ctx,
                                                      options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK,
                                                      codebook, spectrum_length);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n",
                        fwht_error_string(status));
                fwht_destroy_context(ctx);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(master_keys);
                free(tweak_T2s);
                free(fixed_masks);
                return 1;
            }
        }

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;
            size_t chunk_index;

            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_sweep_initialize_auxiliary(
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length);
                }
            }

            for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                status = beanie_linear_sweep_fill_spectrum(&cipher_ctx, &options,
                                                           fixed_masks[chunk_start + chunk_index],
                                                           codebook,
                                                           spectra + chunk_index * spectrum_length,
                                                           spectrum_length);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear analysis failed: %s.\n",
                            fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(tweak_T2s);
                    free(fixed_masks);
                    return 1;
                }
            }

            status = use_auxiliary
                ? beanie_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                : beanie_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: linear FWHT transform failed: %s.\n",
                        fwht_error_string(status));
                fwht_destroy_context(ctx);
                fclose(output);
                free(entries);
                free(codebook);
                free(sum_squared);
                free(spectra);
                free(master_keys);
                free(tweak_T2s);
                free(fixed_masks);
                return 1;
            }

            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_sweep_update_auxiliary(
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                }
                beanie_sweep_normalize_f64_contiguous(spectra, spectrum_length, current_chunk);
            }

            beanie_linear_sweep_write_rows(output, &options, fixed_masks + chunk_start,
                                           spectra, current_chunk, spectrum_length,
                                           NULL, NULL, entries);
            if (use_auxiliary) {
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_linear_sweep_collect_auxiliary(
                        zc_output, &options, fixed_masks[chunk_start + chunk_index],
                        effective_key_count,
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length, v2_entries, &v2_entry_count);
                }
            }
        }
    } else {
        size_t key_index;

        for (chunk_start = 0u; chunk_start < selector_count; chunk_start += options.chunk_size) {
            const size_t current_chunk = (selector_count - chunk_start < options.chunk_size)
                ? (selector_count - chunk_start)
                : options.chunk_size;

            if (use_rms) memset(sum_squared, 0, current_chunk * spectrum_bytes);
            if (use_stable) {
                memset(stable_mean_abs, 0, current_chunk * spectrum_length * sizeof(*stable_mean_abs));
                memset(stable_m2_abs, 0, current_chunk * spectrum_length * sizeof(*stable_m2_abs));
            }
            if (use_auxiliary) {
                size_t aux_index;
                for (aux_index = 0u; aux_index < current_chunk; ++aux_index) {
                    beanie_sweep_initialize_auxiliary(
                        zero_survivors + aux_index * zero_words_per_selector,
                        min_walsh_v2 + aux_index * spectrum_length,
                        key_count_at_min_v2 + aux_index * spectrum_length,
                        spectrum_length);
                }
            }
            fprintf(stderr, "[%s %zu-%zu/%zu]\n",
                    beanie_linear_sweep_fixed_side_name(options.mode),
                    chunk_start + 1u, chunk_start + current_chunk, selector_count);

            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                const uint8_t* mk = master_keys + key_index * BEANIE_EXACT_KEY_BYTES;
                const uint8_t* t2 = tweak_T2s + key_index * BEANIE_EXACT_TWEAKEY_HALF_BYTES;
                size_t chunk_index;

                if (!beanie_cipher_ctx_init(&cipher_ctx, &options, mk, t2)) {
                    fprintf(stderr, "Error: unable to initialize the BEANIE key schedule.\n");
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(tweak_T2s);
                    free(fixed_masks);
                    return 1;
                }

                if (options.use_codebook) {
                    status = beanie_cipher_ctx_build_codebook(
                        &cipher_ctx, options.mode == BEANIE_LINEAR_SWEEP_FIXED_INPUT_MASK,
                        codebook, spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: codebook construction failed: %s.\n",
                                fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(master_keys);
                        free(tweak_T2s);
                        free(fixed_masks);
                        return 1;
                    }
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    status = beanie_linear_sweep_fill_spectrum(
                        &cipher_ctx, &options,
                        fixed_masks[chunk_start + chunk_index],
                        codebook,
                        spectra + chunk_index * spectrum_length,
                        spectrum_length);
                    if (status != FWHT_SUCCESS) {
                        fprintf(stderr, "Error: linear analysis failed: %s.\n",
                                fwht_error_string(status));
                        fwht_destroy_context(ctx);
                        fclose(output);
                        free(entries);
                        free(codebook);
                        free(sum_squared);
                        free(spectra);
                        free(master_keys);
                        free(tweak_T2s);
                        free(fixed_masks);
                        return 1;
                    }
                }

                status = (use_auxiliary || use_stable)
                    ? beanie_sweep_transform_chunk_f64_raw(ctx, spectra, spectrum_length, current_chunk)
                    : beanie_sweep_transform_chunk_f64(ctx, spectra, spectrum_length, current_chunk);
                if (status != FWHT_SUCCESS) {
                    fprintf(stderr, "Error: linear FWHT transform failed: %s.\n",
                            fwht_error_string(status));
                    fwht_destroy_context(ctx);
                    fclose(output);
                    free(entries);
                    free(codebook);
                    free(sum_squared);
                    free(spectra);
                    free(master_keys);
                    free(tweak_T2s);
                    free(fixed_masks);
                    return 1;
                }

                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    double* spectrum = spectra + chunk_index * spectrum_length;
                    if (use_auxiliary) {
                        beanie_sweep_update_auxiliary(
                            zero_survivors + chunk_index * zero_words_per_selector,
                            min_walsh_v2 + chunk_index * spectrum_length,
                            key_count_at_min_v2 + chunk_index * spectrum_length,
                            spectrum, spectrum_length);
                    }
                    if (use_rms) {
                        if (use_auxiliary) {
                            beanie_sweep_normalize_f64_contiguous(spectrum, spectrum_length, 1u);
                        }
                        beanie_exact_accumulate_squared_values(sum_squared + chunk_index * spectrum_length,
                                                               spectrum, spectrum_length);
                    } else if (use_stable) {
                        beanie_sweep_accumulate_stable_abs(stable_mean_abs + chunk_index * spectrum_length,
                                                           stable_m2_abs + chunk_index * spectrum_length,
                                                           spectrum, spectrum_length, key_index + 1u);
                    }
                }
            }

            if (use_rms) {
                size_t chunk_index;
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_exact_finish_rms(spectra + chunk_index * spectrum_length,
                                             sum_squared + chunk_index * spectrum_length,
                                             spectrum_length, effective_key_count);
                }
            }

            beanie_linear_sweep_write_rows(output, &options, fixed_masks + chunk_start,
                                           spectra, current_chunk, spectrum_length,
                                           stable_mean_abs, stable_m2_abs, entries);
            if (use_auxiliary) {
                size_t chunk_index;
                for (chunk_index = 0u; chunk_index < current_chunk; ++chunk_index) {
                    beanie_linear_sweep_collect_auxiliary(
                        zc_output, &options, fixed_masks[chunk_start + chunk_index],
                        effective_key_count,
                        zero_survivors + chunk_index * zero_words_per_selector,
                        min_walsh_v2 + chunk_index * spectrum_length,
                        key_count_at_min_v2 + chunk_index * spectrum_length,
                        spectrum_length, v2_entries, &v2_entry_count);
                }
            }
        }
    }

    if (use_auxiliary) {
        size_t entry_index;

        for (entry_index = 0u; entry_index < v2_entry_count; ++entry_index) {
            beanie_linear_sweep_write_v2_entry(v2_output, &options, v2_entries + entry_index,
                                               entry_index + 1u);
        }
        if (fclose(zc_output) != 0 || fclose(v2_output) != 0 ||
            rename(temporary_zc_csv_output, options.zc_csv_output_path) != 0 ||
            rename(temporary_v2_csv_output, options.v2_csv_output_path) != 0) {
            fprintf(stderr, "Error: unable to finalize auxiliary CSV output (%s).\n", strerror(errno));
            remove(temporary_zc_csv_output);
            remove(temporary_v2_csv_output);
            free(temporary_v2_csv_output);
            free(temporary_zc_csv_output);
            fwht_destroy_context(ctx);
            fclose(output);
            free(entries);
            free(codebook);
            free(stable_m2_abs);
            free(stable_mean_abs);
            free(sum_squared);
            free(spectra);
            free(master_keys);
            free(tweak_T2s);
            free(fixed_masks);
            free(v2_entries);
            free(key_count_at_min_v2);
            free(min_walsh_v2);
            free(zero_survivors);
            free(default_v2_csv_output);
            free(default_zc_csv_output);
            return 1;
        }
        free(temporary_v2_csv_output);
        free(temporary_zc_csv_output);
    }

    fwht_destroy_context(ctx);
    fclose(output);
    free(entries);
    free(codebook);
    free(stable_m2_abs);
    free(stable_mean_abs);
    free(sum_squared);
    free(spectra);
    free(master_keys);
    free(tweak_T2s);
    free(fixed_masks);
    free(v2_entries);
    free(key_count_at_min_v2);
    free(min_walsh_v2);
    free(zero_survivors);
    printf("wrote %s\n", options.csv_output_path);
    if (use_auxiliary) {
        printf("wrote %s\n", options.zc_csv_output_path);
        printf("wrote %s\n", options.v2_csv_output_path);
    }
    free(default_v2_csv_output);
    free(default_zc_csv_output);
    return 0;
}
