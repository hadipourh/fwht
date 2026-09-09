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

#include "../ciphers/beanie/beanie_exact.h"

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
    BEANIE_DL_FIXED_INPUT_DIFFERENCE = 0,
    BEANIE_DL_FIXED_OUTPUT_DIFFERENCE = 1
} beanie_dl_mode_t;

typedef struct {
    unsigned int rounds;
    unsigned int total_rounds;
    bool total_rounds_is_set;
    uint8_t key_K[16];
    uint8_t key_T[16];
    uint8_t key_T2[16];
    uint64_t seed;
    uint32_t difference;
    uint32_t output_mask;
    size_t top_k;
    size_t key_count;
    /* U-shape attacker model (beanie_cipher.pdf): U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)).
       Enabled when any of --key-T2/--rounds-r1/--rounds-r2 is given; otherwise
       this tool behaves exactly as before (plain single-schedule analysis). */
    unsigned int rounds_r1;
    unsigned int rounds_r2;
    fwht_backend_t backend;
    int num_threads;
    int gpu_device;
    beanie_dl_mode_t mode;
    bool key_is_set;
    bool key_count_is_set;
    bool seed_is_set;
    bool mode_is_set;
    bool output_mask_is_set;
    bool use_codebook;
    bool force;
    bool unsafe_memory;
    bool dry_run;
    bool allow_any_difference;
    bool verbose;
    bool allow_equal_tweaks;
    bool key_T2_is_set;
    /* --fixed-tweak: hold T1 (and T2 in U-shape mode) at the supplied values
       while only K is redrawn per sample, so the spread over samples isolates
       the master key from the tweak. */
    bool fixed_tweak;
    bool rounds_r1_is_set;
    bool rounds_r2_is_set;
    bool ushape_mode;
    const char* csv_out_path;
    bool csv_out_is_set;
} beanie_dl_options_t;

/* Wraps either a plain single-key schedule or a U-shape schedule pair so the
   rest of the tool can stay agnostic to which mode is active. */
typedef struct {
    bool is_ushape;
    beanie_exact_key_t single;
    beanie_exact_ushape_key_t ushape;
} beanie_cipher_ctx_t;

typedef struct {
    uint32_t mask;
    double coefficient;
    double score;
} beanie_dl_top_entry_t;

static void print_usage(const char* program) {
    fprintf(stderr,
            "Usage: %s --rounds <n> (--key-K <hex128> --key-T <hex128> | --num-keys <n> [--seed <u64>]) "
            "(--input-difference <hex32> | --output-difference <hex32>"
            " | --input-difference <hex32> --output-mask <hex32>) [options]\n"
            "\n"
            "Options:\n"
            "  --rounds <n>                 Number of BEANIE rounds (1-9). Default R1/R2 in U-shape mode.\n"
            "  --key-K <hex128>             128-bit cipher key K in hexadecimal (32 hex chars).\n"
            "  --key-T <hex128>             128-bit tweak T1 in hexadecimal (32 hex chars).\n"
            "  --key-T2 <hex128>            U-shape mode: second tweak T2 (must differ from --key-T).\n"
            "                               Only valid together with --key-K/--key-T.\n"
            "  --total-rounds <n>    U-shape parent cipher and TKS rounds (1-9; default: 5).\n"
            "                         R1/R2 select its final rounds, including final whitening.\n"
            "  --rounds-r1 <n>              U-shape mode: forward round count R1 (defaults to --rounds).\n"
            "  --rounds-r2 <n>              U-shape mode: backward round count R2 (defaults to --rounds).\n"
            "  --num-keys <n>               Use n uniformly random (K, T) pairs and report RMS.\n"
            "  --fixed-tweak                With --num-keys, hold T1 (and T2 in U-shape mode) at the\n"
            "                               supplied values and redraw only K, so the spread over keys\n"
            "                               isolates the master key. Requires --key-T (and --key-T2 in\n"
            "                               U-shape mode) and is incompatible with --key-K.\n"
            "                               In U-shape mode, T2 is independently sampled per key.\n"
            "  --seed <u64>                 Seed for the random master-key generator.\n"
            "  --input-difference <hex32>   Fix one input difference and compute all output-mask coefficients.\n"
            "  --output-difference <hex32>  Fix one output difference and compute all input-mask coefficients.\n"
            "  --output-mask <hex32>        When combined with --input-difference, evaluate only that\n"
            "                               (input-difference, output-mask) pair without the FWHT.\n"
            "  --backend <name>             WHT/pinned backend: auto, cpu, openmp, or gpu (default: auto).\n"
            "  --threads <n>                OpenMP thread count for CPU/OpenMP backend (default: 0 = auto).\n"
            "  --gpu-device <n>             CUDA device index for --backend gpu (default: 0).\n"
            "  --top <n>                    Print the strongest n masks by absolute value (default: 16).\n"
            "  --codebook                   Precompute the needed codebook instead of streaming.\n"
            "  --allow-any-difference       Bypass the Hamming-weight 1 or 2 guideline check.\n"
            "  --allow-equal-tweaks         Permit T2 = T1 in U-shape mode (diagnostic only).\n"
            "  --verbose                    In pinned-pair RMS mode, also print each per-key coefficient.\n"
            "  --csv-out <path>             Save per-key values to a CSV file for plotting.\n"
            "  --dry-run                    Print the planned analysis and memory estimate, then exit.\n"
            "  --force                      Execute the exact analysis after the memory warning.\n"
            "  --unsafe-memory              Allow execution even when requested memory exceeds detected RAM.\n"
            "  --help                       Show this message.\n"
            "\n"
            "Notes:\n"
            "  Exact BEANIE DL analysis allocates a 2^32 double spectrum (~32 GiB).\n"
            "  Multi-key RMS mode needs one more 2^32 double accumulator (~32 GiB).\n"
            "  Without --force the tool only reports the plan and exits safely.\n"
            "  Pinned-pair mode (--input-difference + --output-mask) skips the spectrum but iterates 2^32 values.\n"
            "  U-shape mode (beanie_cipher.pdf): giving --key-T2 and/or --rounds-r1/--rounds-r2 analyzes\n"
            "  U(P) = D_{K,T2,R2}(E_{K,T1,R1}(P)) instead of a plain R-round encryption/decryption.\n"
            "\n"
            "Examples:\n"
            "  %s --rounds 5 --key-K 0x0000...0000 --key-T 0x0000...0000 --input-difference 0x00000001 --dry-run\n"
            "  %s --rounds 5 --num-keys 8 --seed 0x1234 --input-difference 0x00000001 --top 8 --dry-run\n"
            "  %s --rounds 5 --key-K 0x0000...0000 --key-T 0x0000...0000 --input-difference 0x00000001 --output-mask 0x00000001\n"
            "  %s --rounds-r1 3 --rounds-r2 4 --key-K 0x00...00 --key-T 0x00...00 --key-T2 0x11...11"
            " --input-difference 0x00000001 --dry-run\n",
            program, program, program, program, program);
}

static int parse_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_u128_hex(const char* text, uint8_t out[16]) {
    const char* p;
    size_t len;
    size_t i;
    char padded[33];

    if (text == NULL || out == NULL) return 0;
    p = text;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
    len = strlen(p);
    if (len > 32u) return 0;
    memset(padded, '0', 32u);
    padded[32] = '\0';
    memcpy(padded + (32u - len), p, len);
    for (i = 0u; i < 16u; ++i) {
        const int hi = parse_hex_nibble(padded[2u * i]);
        const int lo = parse_hex_nibble(padded[2u * i + 1u]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
}

static int parse_u64_hex(const char* text, uint64_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;
    if (text == NULL || out_value == NULL) return 0;
    errno = 0;
    parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return 0;
    *out_value = (uint64_t)parsed;
    return 1;
}

static int parse_u32_hex(const char* text, uint32_t* out_value) {
    uint64_t parsed;
    if (!parse_u64_hex(text, &parsed) || parsed > UINT32_MAX) return 0;
    *out_value = (uint32_t)parsed;
    return 1;
}

static int parse_unsigned_size(const char* text, size_t* out_value) {
    char* end = NULL;
    unsigned long long parsed;
    if (text == NULL || out_value == NULL) return 0;
    errno = 0;
    parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return 0;
    *out_value = (size_t)parsed;
    return 1;
}

static int parse_nonnegative_int(const char* text, int* out_value) {
    size_t parsed;
    if (text == NULL || out_value == NULL) return 0;
    if (!parse_unsigned_size(text, &parsed) || parsed > (size_t)INT_MAX) return 0;
    *out_value = (int)parsed;
    return 1;
}

static int parse_rounds(const char* text, unsigned int* out_rounds) {
    size_t parsed;
    if (!parse_unsigned_size(text, &parsed) || parsed > UINT32_MAX) return 0;
    *out_rounds = (unsigned int)parsed;
    return 1;
}

static int read_os_random_u64(uint64_t* out_value) {
    FILE* handle;
    size_t read_count;
    if (out_value == NULL) return 0;
    handle = fopen("/dev/urandom", "rb");
    if (handle == NULL) return 0;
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

static void generate_random_key(uint64_t* state, uint8_t out_key[BEANIE_EXACT_KEY_BYTES]) {
    int i;
    for (i = 0; i < 4; ++i) {
        const uint64_t v = splitmix64_next(state);
        out_key[i * 8 + 0] = (uint8_t)(v >> 56);
        out_key[i * 8 + 1] = (uint8_t)(v >> 48);
        out_key[i * 8 + 2] = (uint8_t)(v >> 40);
        out_key[i * 8 + 3] = (uint8_t)(v >> 32);
        out_key[i * 8 + 4] = (uint8_t)(v >> 24);
        out_key[i * 8 + 5] = (uint8_t)(v >> 16);
        out_key[i * 8 + 6] = (uint8_t)(v >>  8);
        out_key[i * 8 + 7] = (uint8_t)(v      );
    }
}

/* Draws one 16-byte tweak from the same splitmix64 stream used for master
   keys, so U-shape random multi-key mode gets an independent, reproducible T2. */
static void generate_random_tweak(uint64_t* state, uint8_t out_tweak[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    int i;
    for (i = 0; i < 2; ++i) {
        const uint64_t v = splitmix64_next(state);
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

/* Resolves T2 for one key sample. Random U-shape samples reject the degenerate
    T2 = T1 case required to be absent in the attacker model. */
static void resolve_tweak_T2(const beanie_dl_options_t* options,
                             const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                             uint64_t* random_state,
                             uint8_t out_tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    if (options->key_is_set) {
        memcpy(out_tweak_T2,
               options->key_T2_is_set ? options->key_T2 : options->key_T,
               BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    } else {
        do {
            generate_random_tweak(random_state, out_tweak_T2);
        } while (memcmp(out_tweak_T2,
                        master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                        BEANIE_EXACT_TWEAKEY_HALF_BYTES) == 0);
    }
}

/* Draws one multi-key sample. The random draws happen unconditionally so that a
   --fixed-tweak run and a plain run under the same --seed walk the identical K
   sequence; --fixed-tweak then overwrites the tweak halves with the pinned
   values, leaving K as the only quantity that varies across samples. */
static void sample_key_and_tweaks(const beanie_dl_options_t* options,
                                  uint64_t* random_state,
                                  uint8_t out_master_key[BEANIE_EXACT_KEY_BYTES],
                                  uint8_t out_tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES]) {
    if (options->key_is_set) {
        memcpy(out_master_key,      options->key_K, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
        memcpy(out_master_key + 16, options->key_T, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    } else {
        generate_random_key(random_state, out_master_key);
    }
    if (options->ushape_mode) {
        resolve_tweak_T2(options, out_master_key, random_state, out_tweak_T2);
    }
    if (options->fixed_tweak) {
        memcpy(out_master_key + 16, options->key_T, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
        if (options->ushape_mode) {
            memcpy(out_tweak_T2, options->key_T2, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
        }
    }
}

static int cipher_ctx_init(beanie_cipher_ctx_t* ctx,
                            const beanie_dl_options_t* options,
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

static uint32_t cipher_ctx_apply_forward(const beanie_cipher_ctx_t* ctx, uint32_t plaintext) {
    return ctx->is_ushape
        ? beanie_exact_ushape_apply(&ctx->ushape, plaintext)
        : beanie_exact_encrypt_block(&ctx->single, plaintext);
}

static fwht_status_t cipher_ctx_build_codebook(const beanie_cipher_ctx_t* ctx,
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

static fwht_status_t cipher_ctx_dl_output_spectrum_from_input_difference(const beanie_cipher_ctx_t* ctx,
                                                                          uint32_t input_difference,
                                                                          const uint32_t* forward_codebook,
                                                                          fwht_context_t* fwht_ctx,
                                                                          double* spectrum,
                                                                          size_t spectrum_length) {
    if (ctx->is_ushape) {
        return beanie_exact_ushape_dl_spectrum(&ctx->ushape, input_difference, forward_codebook,
                                               fwht_ctx, spectrum, spectrum_length);
    }
    return beanie_exact_dl_output_spectrum_from_input_difference(&ctx->single, input_difference, forward_codebook,
                                                                  fwht_ctx, spectrum, spectrum_length);
}

static fwht_status_t cipher_ctx_dl_input_spectrum_from_output_difference(const beanie_cipher_ctx_t* ctx,
                                                                          uint32_t output_difference,
                                                                          const uint32_t* inverse_codebook,
                                                                          fwht_context_t* fwht_ctx,
                                                                          double* spectrum,
                                                                          size_t spectrum_length) {
    if (ctx->is_ushape) {
        beanie_exact_ushape_key_t inverted;
        beanie_exact_ushape_invert(&ctx->ushape, &inverted);
        return beanie_exact_ushape_dl_spectrum(&inverted, output_difference, inverse_codebook,
                                               fwht_ctx, spectrum, spectrum_length);
    }
    return beanie_exact_dl_input_spectrum_from_output_difference(&ctx->single, output_difference, inverse_codebook,
                                                                  fwht_ctx, spectrum, spectrum_length);
}

static int prepare_random_key_seed(beanie_dl_options_t* options) {
    if (options == NULL || !options->key_count_is_set) return 1;
    if (options->seed_is_set) return 1;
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
    if (sysctlbyname("hw.memsize", &memory_bytes, &size, NULL, 0) == 0) return memory_bytes;
    return 0u;
#elif defined(__linux__)
    long page_size = sysconf(_SC_PAGESIZE);
    long page_count = sysconf(_SC_PHYS_PAGES);
    if (page_size <= 0 || page_count <= 0) return 0u;
    return (uint64_t)page_size * (uint64_t)page_count;
#else
    return 0u;
#endif
}

static double bytes_to_gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static void format_u128_hex(const uint8_t key[16], char* buf, size_t buf_size) {
    snprintf(buf, buf_size,
             "0x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x",
             key[0],  key[1],  key[2],  key[3],
             key[4],  key[5],  key[6],  key[7],
             key[8],  key[9],  key[10], key[11],
             key[12], key[13], key[14], key[15]);
}

static const char* mode_name(beanie_dl_mode_t mode) {
    return (mode == BEANIE_DL_FIXED_INPUT_DIFFERENCE)
        ? "fixed input difference -> all output masks"
        : "fixed output difference -> all input masks";
}

static const char* difference_label(beanie_dl_mode_t mode) {
    return (mode == BEANIE_DL_FIXED_INPUT_DIFFERENCE) ? "input difference" : "output difference";
}

static void print_plan_ushape(const beanie_dl_options_t* options) {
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
        format_u128_hex(options->key_T2_is_set ? options->key_T2 : options->key_T, t2_buf, sizeof(t2_buf));
        printf("    key-T2: %s (held fixed)\n", t2_buf);
    } else {
        printf("    key-T2: independently sampled per key\n");
    }
}

static void print_plan_pinned(const beanie_dl_options_t* options) {
    char k_buf[36], t_buf[36];
    printf("BEANIE exact differential-linear analysis (pinned pair)\n");
    printf("  input difference: 0x%08" PRIx32 "\n", options->difference);
    printf("  output mask:      0x%08" PRIx32 "\n", options->output_mask);
    if (!options->ushape_mode) printf("  rounds: %u\n", options->rounds);
    if (options->key_is_set) {
        format_u128_hex(options->key_K, k_buf, sizeof(k_buf));
        format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
        printf("  key-K: %s\n", k_buf);
        printf("  key-T1: %s\n", t_buf);
    } else {
        if (options->fixed_tweak) {
            format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
            printf("  master keys: %zu uniformly random K, tweak held fixed\n", options->key_count);
            printf("  key-T1: %s (held fixed)\n", t_buf);
        } else {
            printf("  master keys: %zu uniformly random (K, T) pairs\n", options->key_count);
        }
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->key_count > 1u) printf("  aggregation: RMS over keys\n");
    }
    print_plan_ushape(options);
    printf("  memory: O(1) - no spectrum buffer, no FWHT (but iterates 2^32 values per key)\n");
}

static void print_plan(const beanie_dl_options_t* options,
                       size_t spectrum_bytes,
                       size_t accumulator_bytes,
                       size_t codebook_bytes) {
    char k_buf[36], t_buf[36];
    const uint64_t physical_memory_bytes = detect_physical_memory_bytes();
    const uint64_t total_bytes = (uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes
                               + (uint64_t)codebook_bytes;

    printf("BEANIE exact differential-linear analysis\n");
    printf("  mode: %s\n", mode_name(options->mode));
    if (!options->ushape_mode) printf("  rounds: %u\n", options->rounds);
    if (options->key_is_set) {
        format_u128_hex(options->key_K, k_buf, sizeof(k_buf));
        format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
        printf("  key-K: %s\n", k_buf);
        printf("  key-T1: %s\n", t_buf);
    } else {
        if (options->fixed_tweak) {
            format_u128_hex(options->key_T, t_buf, sizeof(t_buf));
            printf("  master keys: %zu uniformly random K, tweak held fixed\n", options->key_count);
            printf("  key-T1: %s (held fixed)\n", t_buf);
        } else {
            printf("  master keys: %zu uniformly random (K, T) pairs\n", options->key_count);
        }
        printf("  seed: 0x%016" PRIx64 "\n", options->seed);
        if (options->key_count > 1u) printf("  aggregation: RMS over keys\n");
    }
    print_plan_ushape(options);
    printf("  %s: 0x%08" PRIx32 "\n", difference_label(options->mode), options->difference);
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
    if (buffer == NULL || buffer_size == 0u) return;
    if (value == 0.0 || !isfinite(value)) { snprintf(buffer, buffer_size, "0"); return; }
    sign = (value < 0.0) ? "-" : "+";
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) exponent = 0.0;
    snprintf(buffer, buffer_size, "%s2^(%.4f)", sign, exponent);
}

static void format_abs_power_of_two(double value, char* buffer, size_t buffer_size) {
    double exponent;
    if (buffer == NULL || buffer_size == 0u) return;
    if (value == 0.0 || !isfinite(value)) { snprintf(buffer, buffer_size, "0"); return; }
    exponent = log2(fabs(value));
    if (fabs(exponent) < 0.00005) exponent = 0.0;
    snprintf(buffer, buffer_size, "2^(%.4f)", exponent);
}

static unsigned int pinned_dl_lowest_set_bit_index(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_ctz(value);
#else
    unsigned int index = 0u;
    while ((value & 1u) == 0u) { value >>= 1u; ++index; }
    return index;
#endif
}

static uint64_t pinned_dl_expand_zero_bit(uint64_t compressed_value, unsigned int zero_bit_index) {
    const uint64_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;
    return lower | (upper << 1u);
}

static double compute_pinned_dl_coefficient(const beanie_cipher_ctx_t* ctx,
                                             uint32_t input_difference,
                                             uint32_t output_mask) {
    long long accum = 0;
    const unsigned int split_bit = pinned_dl_lowest_set_bit_index(input_difference);
    const long long pair_count = 2147483648LL; /* 2^31 */
    long long pair_index;

    if (input_difference == 0u) {
        return 1.0;
    }

#ifdef _OPENMP
    #pragma omp parallel for reduction(+:accum) schedule(static)
#endif
    for (pair_index = 0; pair_index < pair_count; ++pair_index) {
        const uint64_t pt0 = pinned_dl_expand_zero_bit((uint64_t)pair_index, split_bit);
        const uint64_t pt1 = pt0 ^ (uint64_t)input_difference;
        const uint32_t ct0 = cipher_ctx_apply_forward(ctx, (uint32_t)pt0);
        const uint32_t ct1 = cipher_ctx_apply_forward(ctx, (uint32_t)pt1);
        const uint32_t deriv = ct0 ^ ct1;
        const unsigned int bit = beanie_exact_hamming_weight(deriv & output_mask) & 1u;
        /* Each unordered pair {x, x^delta} appears twice in the full 2^32 sum. */
        accum += bit ? -2LL : 2LL;
    }
    return (double)accum / 4294967296.0;
}

static int insert_top_entry(beanie_dl_top_entry_t* entries,
                            size_t entry_count,
                            uint32_t mask,
                            double coefficient) {
    size_t index;
    const double score = fabs(coefficient);
    if (entry_count == 0u) return 0;
    if (score <= entries[entry_count - 1u].score) return 0;
    entries[entry_count - 1u].mask = mask;
    entries[entry_count - 1u].coefficient = coefficient;
    entries[entry_count - 1u].score = score;
    for (index = entry_count - 1u; index > 0u; --index) {
        if (entries[index].score <= entries[index - 1u].score) break;
        {
            beanie_dl_top_entry_t tmp = entries[index - 1u];
            entries[index - 1u] = entries[index];
            entries[index] = tmp;
        }
    }
    return 1;
}

static void initialize_top_entries(beanie_dl_top_entry_t* entries, size_t entry_count) {
    size_t index;
    for (index = 0u; index < entry_count; ++index) {
        entries[index].mask = 0u;
        entries[index].coefficient = 0.0;
        entries[index].score = -1.0;
    }
}

static void merge_top_entries(beanie_dl_top_entry_t* dst,
                              size_t entry_count,
                              const beanie_dl_top_entry_t* src) {
    size_t index;
    for (index = 0u; index < entry_count; ++index) {
        if (src[index].score < 0.0) break;
        insert_top_entry(dst, entry_count, src[index].mask, src[index].coefficient);
    }
}

static void print_top_results(const beanie_dl_options_t* options,
                              const double* spectrum,
                              size_t spectrum_length) {
    beanie_dl_top_entry_t* entries;
    beanie_dl_top_entry_t* local_entries = NULL;
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    char signed_buffer[64];
    char abs_buffer[64];
    size_t index;

    entries = (beanie_dl_top_entry_t*)malloc(options->top_k * sizeof(*entries));
    if (entries == NULL) {
        fprintf(stderr, "Error: unable to allocate the result buffer (%s).\n", strerror(errno));
        return;
    }
    initialize_top_entries(entries, options->top_k);

#ifdef _OPENMP
    if (options->top_k > 0u && spectrum_length >= (size_t)(1u << 20)) {
        const int thread_count = omp_get_max_threads();
        local_entries = (beanie_dl_top_entry_t*)malloc(
            (size_t)thread_count * options->top_k * sizeof(*local_entries));
        if (local_entries == NULL) {
            fprintf(stderr,
                    "Warning: unable to allocate the OpenMP result buffers (%s). "
                    "Falling back to serial top-k scan.\n",
                    strerror(errno));
        } else {
            for (index = 0u; index < (size_t)thread_count; ++index) {
                initialize_top_entries(local_entries + index * options->top_k, options->top_k);
            }
            #pragma omp parallel
            {
                beanie_dl_top_entry_t* thread_entries =
                    local_entries + (size_t)omp_get_thread_num() * options->top_k;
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
        printf("Top %zu RMS differential-linear strengths by absolute value\n", options->top_k);
    } else {
        printf("Top %zu differential-linear coefficients by absolute value\n", options->top_k);
    }
    for (index = 0u; index < options->top_k; ++index) {
        if (entries[index].score < 0.0) break;
        format_abs_power_of_two(entries[index].coefficient, abs_buffer, sizeof(abs_buffer));
        if (use_rms) {
            printf("  %2zu. mask=0x%08" PRIx32 " rms=%s\n",
                   index + 1u, entries[index].mask, abs_buffer);
        } else {
            format_signed_power_of_two(entries[index].coefficient, signed_buffer, sizeof(signed_buffer));
            printf("  %2zu. mask=0x%08" PRIx32 " coefficient=%s abs=%s\n",
                   index + 1u, entries[index].mask, signed_buffer, abs_buffer);
        }
    }

    free(local_entries);
    free(entries);
}

static int parse_options(int argc, char** argv, beanie_dl_options_t* options) {
    int index;
    bool key_K_is_set = false;
    bool key_T_is_set = false;

    memset(options, 0, sizeof(*options));
    options->total_rounds = BEANIE_EXACT_DEFAULT_TOTAL_ROUNDS;
    options->top_k = 16u;
    options->backend = FWHT_BACKEND_AUTO;

    for (index = 1; index < argc; ++index) {
        const char* arg = argv[index];

        if (strcmp(arg, "--help") == 0) { print_usage(argv[0]); return 1; }
        if (strcmp(arg, "--total-rounds") == 0) {
            if (++index >= argc || !parse_rounds(argv[index], &options->total_rounds) ||
                !beanie_exact_rounds_supported(options->total_rounds)) {
                fprintf(stderr, "Error: --total-rounds expects an integer in [1, 9].\n");
                return -1;
            }
            options->total_rounds_is_set = true;
            continue;
        }
        if (strcmp(arg, "--rounds") == 0) {
            if (++index >= argc || !parse_rounds(argv[index], &options->rounds)) {
                fprintf(stderr, "Error: --rounds expects an integer in [1, 9].\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--key-K") == 0) {
            if (++index >= argc || !parse_u128_hex(argv[index], options->key_K)) {
                fprintf(stderr, "Error: --key-K expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_K_is_set = true;
            continue;
        }
        if (strcmp(arg, "--key-T") == 0) {
            if (++index >= argc || !parse_u128_hex(argv[index], options->key_T)) {
                fprintf(stderr, "Error: --key-T expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            key_T_is_set = true;
            continue;
        }
        if (strcmp(arg, "--key-T2") == 0) {
            if (++index >= argc || !parse_u128_hex(argv[index], options->key_T2)) {
                fprintf(stderr, "Error: --key-T2 expects a 128-bit hexadecimal value.\n");
                return -1;
            }
            options->key_T2_is_set = true;
            continue;
        }
        if (strcmp(arg, "--fixed-tweak") == 0) {
            options->fixed_tweak = true;
            continue;
        }
        if (strcmp(arg, "--rounds-r1") == 0) {
            if (++index >= argc || !parse_rounds(argv[index], &options->rounds_r1)) {
                fprintf(stderr, "Error: --rounds-r1 expects an integer in [1, 9].\n");
                return -1;
            }
            options->rounds_r1_is_set = true;
            continue;
        }
        if (strcmp(arg, "--rounds-r2") == 0) {
            if (++index >= argc || !parse_rounds(argv[index], &options->rounds_r2)) {
                fprintf(stderr, "Error: --rounds-r2 expects an integer in [1, 9].\n");
                return -1;
            }
            options->rounds_r2_is_set = true;
            continue;
        }
        if (strcmp(arg, "--num-keys") == 0) {
            if (++index >= argc || !parse_unsigned_size(argv[index], &options->key_count)
                    || options->key_count == 0u) {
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
        if (strcmp(arg, "--input-difference") == 0) {
            if (++index >= argc || !parse_u32_hex(argv[index], &options->difference)) {
                fprintf(stderr, "Error: --input-difference expects a 32-bit hexadecimal value.\n");
                return -1;
            }
            options->mode = BEANIE_DL_FIXED_INPUT_DIFFERENCE;
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--output-difference") == 0) {
            if (++index >= argc || !parse_u32_hex(argv[index], &options->difference)) {
                fprintf(stderr, "Error: --output-difference expects a 32-bit hexadecimal value.\n");
                return -1;
            }
            options->mode = BEANIE_DL_FIXED_OUTPUT_DIFFERENCE;
            options->mode_is_set = true;
            continue;
        }
        if (strcmp(arg, "--output-mask") == 0) {
            uint32_t tmp_mask;
            if (++index >= argc || !parse_u32_hex(argv[index], &tmp_mask)) {
                fprintf(stderr, "Error: --output-mask expects a 32-bit hexadecimal value.\n");
                return -1;
            }
            if (!options->mode_is_set || options->mode != BEANIE_DL_FIXED_INPUT_DIFFERENCE) {
                fprintf(stderr, "Error: --output-mask is only valid after --input-difference"
                                " (for pinned-pair mode).\n");
                return -1;
            }
            options->output_mask = tmp_mask;
            options->output_mask_is_set = true;
            continue;
        }
        if (strcmp(arg, "--backend") == 0) {
            if (++index >= argc) {
                fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n");
                return -1;
            }
            if (strcmp(argv[index], "auto") == 0) options->backend = FWHT_BACKEND_AUTO;
            else if (strcmp(argv[index], "cpu") == 0) options->backend = FWHT_BACKEND_CPU;
            else if (strcmp(argv[index], "openmp") == 0) options->backend = FWHT_BACKEND_OPENMP;
            else if (strcmp(argv[index], "gpu") == 0) options->backend = FWHT_BACKEND_GPU;
            else {
                fprintf(stderr, "Error: --backend expects auto, cpu, openmp, or gpu.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--threads") == 0) {
            if (++index >= argc || !parse_nonnegative_int(argv[index], &options->num_threads)) {
                fprintf(stderr, "Error: --threads expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--gpu-device") == 0) {
            if (++index >= argc || !parse_nonnegative_int(argv[index], &options->gpu_device)) {
                fprintf(stderr, "Error: --gpu-device expects a non-negative integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--top") == 0) {
            if (++index >= argc || !parse_unsigned_size(argv[index], &options->top_k)
                    || options->top_k == 0u) {
                fprintf(stderr, "Error: --top expects a positive integer.\n");
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--codebook") == 0)         { options->use_codebook = true; continue; }
        if (strcmp(arg, "--force") == 0)             { options->force = true; continue; }
        if (strcmp(arg, "--unsafe-memory") == 0)     { options->unsafe_memory = true; continue; }
        if (strcmp(arg, "--dry-run") == 0)           { options->dry_run = true; continue; }
        if (strcmp(arg, "--allow-any-difference") == 0) {
            options->allow_any_difference = true;
            continue;
        }
        if (strcmp(arg, "--allow-equal-tweaks") == 0) {
            options->allow_equal_tweaks = true;
            continue;
        }
        if (strcmp(arg, "--verbose") == 0)           { options->verbose = true; continue; }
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
        fprintf(stderr, "Error: choose exactly one of --input-difference or --output-difference.\n");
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
    if (!options->allow_any_difference &&
        !beanie_exact_has_hamming_weight_one_or_two(options->difference)) {
        fprintf(stderr,
                "Error: the fixed difference must have Hamming weight 1 or 2 "
                "under the current guideline.\n"
                "Use --allow-any-difference to bypass this check.\n");
        return -1;
    }

    return 0;
}

#define PINNED_DL_HIST_BINS 20

static void print_pinned_dl_distribution(const double* values, size_t count, double rms) {
    double vmin, vmax, vsum, vmean, sq_dev, vstd;
    size_t hist[PINNED_DL_HIST_BINS];
    size_t max_count, bar_len, i, j;
    double bin_width;
    char rms_buf[64];

    if (count == 0u) return;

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
    bin_width = (vmax - vmin) / (double)PINNED_DL_HIST_BINS;
    for (i = 0u; i < count; ++i) {
        size_t bin = (size_t)((values[i] - vmin) / bin_width);
        if (bin >= PINNED_DL_HIST_BINS) bin = PINNED_DL_HIST_BINS - 1u;
        hist[bin]++;
    }
    max_count = 0u;
    for (i = 0u; i < PINNED_DL_HIST_BINS; ++i) {
        if (hist[i] > max_count) max_count = hist[i];
    }

    printf("\n  Histogram (signed DL coefficient per key):\n");
    for (i = 0u; i < PINNED_DL_HIST_BINS; ++i) {
        const double lo = vmin + (double)i * bin_width;
        const double hi = lo + bin_width;
        bar_len = (max_count > 0u) ? (hist[i] * 40u / max_count) : 0u;
        printf("  [%+.3e, %+.3e) |", lo, hi);
        for (j = 0u; j < bar_len; ++j) printf("#");
        for (j = bar_len; j < 40u; ++j) printf(" ");
        printf("| %3zu\n", hist[i]);
    }
}

/* keys stride: BEANIE_EXACT_KEY_BYTES (K||T1) + BEANIE_EXACT_TWEAKEY_HALF_BYTES (T2, ushape only). */
#define PINNED_DL_KEY_STRIDE (BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES)

static void write_pinned_dl_csv(const char* path,
                                 const beanie_dl_options_t* options,
                                 const uint8_t* keys,
                                 const double* values,
                                 size_t count) {
    size_t i;
    FILE* f = fopen(path, "w");
    char k_buf[36], t_buf[36], t2_buf[36];

    if (f == NULL) {
        fprintf(stderr, "Warning: cannot write CSV to '%s': %s\n", path, strerror(errno));
        return;
    }
    fprintf(f, "# type=DL rounds=%u rounds_r1=%u rounds_r2=%u ushape=%d input_difference=0x%08" PRIx32
               " output_mask=0x%08" PRIx32 " seed=0x%016" PRIx64 " keys=%zu\n",
            options->rounds, options->rounds_r1, options->rounds_r2, options->ushape_mode ? 1 : 0,
            options->difference, options->output_mask, options->seed, count);
    fprintf(f, "# total_rounds=%u tks_rounds=%u round_window=%s\n",
            options->total_rounds, options->total_rounds,
            options->ushape_mode ? "bottom_suffix_v1" : "standalone");
    fprintf(f, "key_index,key_K_hex,key_T_hex,value,key_T2_hex\n");
    for (i = 0u; i < count; ++i) {
          /* U-shape samples append independently sampled T2 after K || T1. */
        const size_t stride = options->ushape_mode ? PINNED_DL_KEY_STRIDE : BEANIE_EXACT_KEY_BYTES;
        const uint8_t* k = keys ? (keys + i * stride) : NULL;
        if (k) {
            format_u128_hex(k,      k_buf, sizeof(k_buf));
            format_u128_hex(k + 16, t_buf, sizeof(t_buf));
            if (options->ushape_mode) {
                format_u128_hex(k + BEANIE_EXACT_KEY_BYTES, t2_buf, sizeof(t2_buf));
            } else {
                strncpy(t2_buf, "", sizeof(t2_buf));
            }
        } else {
            strncpy(k_buf, "0x00000000000000000000000000000000", sizeof(k_buf));
            strncpy(t_buf, "0x00000000000000000000000000000000", sizeof(t_buf));
            strncpy(t2_buf, "", sizeof(t2_buf));
        }
        fprintf(f, "%zu,%s,%s,%.17g,%s\n", i, k_buf, t_buf, values[i], t2_buf);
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

static int run_pinned_dl(const beanie_dl_options_t* options) {
    const size_t effective_key_count = options->key_count_is_set ? options->key_count : 1u;
    const bool use_rms = options->key_count_is_set && options->key_count > 1u;
    const bool save_csv = options->csv_out_is_set && use_rms;
    const bool use_gpu_backend = (options->backend == FWHT_BACKEND_GPU) ||
        (options->backend == FWHT_BACKEND_AUTO && fwht_has_gpu());
    uint64_t random_state = 0u;
    double gpu_single_value = 0.0;
    double gpu_rms = 0.0;
    double* values = NULL;
    uint8_t* master_keys_buf = NULL;
    size_t key_index;
    char k_buf[36], t_buf[36];
    char abs_buf[64];
    char signed_buf[64];
    time_t t_start;
    time_t t_now;

    print_plan_pinned(options);
    if (options->dry_run) return 0;

    if (use_rms || (use_gpu_backend && options->verbose)) {
        values = (double*)malloc(effective_key_count * sizeof(*values));
        if (values == NULL) {
            fprintf(stderr, "Error: unable to allocate per-key values buffer.\n");
            return 1;
        }
    }

    if (options->key_count_is_set) random_state = options->seed;

    if (use_gpu_backend) {
        double* value_output = (values != NULL) ? values : &gpu_single_value;
        double* rms_output   = use_rms ? &gpu_rms : NULL;

        const size_t key_stride = options->ushape_mode ? PINNED_DL_KEY_STRIDE : BEANIE_EXACT_KEY_BYTES;

        master_keys_buf = (uint8_t*)malloc(effective_key_count * key_stride);
        if (master_keys_buf == NULL) {
            fprintf(stderr, "Error: unable to allocate master-key workspace for GPU mode.\n");
            free(values);
            return 1;
        }

        for (key_index = 0u; key_index < effective_key_count; ++key_index) {
            uint8_t* key_tweak_sample = master_keys_buf + key_index * key_stride;

            sample_key_and_tweaks(options, &random_state, key_tweak_sample,
                                  options->ushape_mode
                                      ? key_tweak_sample + BEANIE_EXACT_KEY_BYTES
                                      : NULL);
        }

        fprintf(stderr,
                "  [gpu] launching fixed-pair differential-linear kernel over %zu key(s)\n",
                effective_key_count);

          if ((options->ushape_mode
                 ? beanie_exact_gpu_ushape_dl_pinned_coefficients(
                     NULL, options->total_rounds, options->rounds_r1, options->rounds_r2, master_keys_buf,
                     effective_key_count, options->difference, options->output_mask,
                     value_output, rms_output, options->gpu_device)
                 : beanie_exact_gpu_dl_pinned_coefficients(
                     NULL, options->rounds, master_keys_buf, effective_key_count,
                     options->difference, options->output_mask, value_output, rms_output,
                     options->gpu_device)) != FWHT_SUCCESS) {
            fprintf(stderr, "Error: GPU pinned differential-linear computation failed.\n");
            free(master_keys_buf);
            free(values);
            return 1;
        }

        if (use_rms) {
            if (options->verbose && values != NULL) {
                for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                    const uint8_t* key_tweak_sample = master_keys_buf + key_index * key_stride;

                    format_u128_hex(key_tweak_sample,
                                    k_buf, sizeof(k_buf));
                    format_u128_hex(key_tweak_sample + 16,
                                    t_buf, sizeof(t_buf));
                    format_signed_power_of_two(values[key_index], signed_buf, sizeof(signed_buf));
                    format_abs_power_of_two(values[key_index], abs_buf, sizeof(abs_buf));
                    printf("  key[%zu]  K=%s  T=%s  coefficient=%s  abs=%s\n",
                           key_index, k_buf, t_buf, signed_buf, abs_buf);
                }
            }
            format_abs_power_of_two(gpu_rms, abs_buf, sizeof(abs_buf));
            printf("  rms=%s  (over %zu keys)\n", abs_buf, effective_key_count);
            if (values != NULL) {
                print_pinned_dl_distribution(values, effective_key_count, gpu_rms);
            }
        } else {
            const double coeff = value_output[0u];
            format_u128_hex(master_keys_buf, k_buf, sizeof(k_buf));
            format_u128_hex(master_keys_buf + 16, t_buf, sizeof(t_buf));
            format_signed_power_of_two(coeff, signed_buf, sizeof(signed_buf));
            format_abs_power_of_two(coeff, abs_buf, sizeof(abs_buf));
            printf("  key[0]  K=%s  T=%s  coefficient=%s  abs=%s\n",
                   k_buf, t_buf, signed_buf, abs_buf);
        }

        if (save_csv) {
            write_pinned_dl_csv(options->csv_out_path, options,
                                master_keys_buf, values, effective_key_count);
        } else if (options->csv_out_is_set && !use_rms) {
            fprintf(stderr, "Note: --csv-out is only written in multi-key RMS mode.\n");
        }

        free(master_keys_buf);
        free(values);
        return 0;
    }

    /* CPU path */
    {
        uint8_t* keys_buf = NULL;

        if (save_csv) {
            keys_buf = (uint8_t*)malloc(effective_key_count * PINNED_DL_KEY_STRIDE);
            if (keys_buf == NULL) {
                fprintf(stderr, "Error: unable to allocate per-key keys buffer.\n");
                free(values);
                return 1;
            }
        }

        t_start = time(NULL);

        {
            double sum_sq = 0.0;
            for (key_index = 0u; key_index < effective_key_count; ++key_index) {
                uint8_t master_key[BEANIE_EXACT_KEY_BYTES];
                uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES];
                beanie_cipher_ctx_t ctx;
                double coeff;

                sample_key_and_tweaks(options, &random_state, master_key, tweak_T2);

                if (effective_key_count > 1u) {
                    fprintf(stderr, "  [key %zu/%zu]  %.0f%%\r",
                            key_index + 1u, effective_key_count,
                            100.0 * (double)key_index / (double)effective_key_count);
                    fflush(stderr);
                }

                if (!cipher_ctx_init(&ctx, options, master_key, tweak_T2)) {
                    fprintf(stderr, "\nError: unable to initialize the BEANIE key schedule.\n");
                    free(keys_buf);
                    free(values);
                    return 1;
                }

                coeff = compute_pinned_dl_coefficient(&ctx,
                                                       options->difference,
                                                       options->output_mask);
                if (keys_buf != NULL) {
                    memcpy(keys_buf + key_index * PINNED_DL_KEY_STRIDE, master_key,
                           BEANIE_EXACT_KEY_BYTES);
                    if (options->ushape_mode) {
                        memcpy(keys_buf + key_index * PINNED_DL_KEY_STRIDE + BEANIE_EXACT_KEY_BYTES,
                               tweak_T2, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
                    }
                }
                if (values != NULL) values[key_index] = coeff;

                if (use_rms) {
                    sum_sq += coeff * coeff;
                    if (options->verbose) {
                        format_u128_hex(master_key,      k_buf, sizeof(k_buf));
                        format_u128_hex(master_key + 16, t_buf, sizeof(t_buf));
                        format_signed_power_of_two(coeff, signed_buf, sizeof(signed_buf));
                        format_abs_power_of_two(coeff, abs_buf, sizeof(abs_buf));
                        printf("  key[%zu]  K=%s  T=%s  coefficient=%s  abs=%s\n",
                               key_index, k_buf, t_buf, signed_buf, abs_buf);
                    }
                } else {
                    format_u128_hex(master_key,      k_buf, sizeof(k_buf));
                    format_u128_hex(master_key + 16, t_buf, sizeof(t_buf));
                    format_signed_power_of_two(coeff, signed_buf, sizeof(signed_buf));
                    format_abs_power_of_two(coeff, abs_buf, sizeof(abs_buf));
                    printf("  key[0]  K=%s  T=%s  coefficient=%s  abs=%s\n",
                           k_buf, t_buf, signed_buf, abs_buf);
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
                if (values != NULL) {
                    print_pinned_dl_distribution(values, effective_key_count, rms);
                }
            }
        }

        if (save_csv) {
            write_pinned_dl_csv(options->csv_out_path, options,
                                keys_buf, values, effective_key_count);
        } else if (options->csv_out_is_set && !use_rms) {
            fprintf(stderr, "Note: --csv-out is only written in multi-key RMS mode.\n");
        }

        free(keys_buf);
        free(values);
    }
    return 0;
}

int main(int argc, char** argv) {
    beanie_dl_options_t options;
    beanie_cipher_ctx_t cipher_ctx;
    fwht_context_t* ctx = NULL;
    fwht_config_t config;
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

    resolve_plot_script(argv[0]);

    parse_status = parse_options(argc, argv, &options);
    if (parse_status > 0) return 0;
    if (parse_status < 0) { print_usage(argv[0]); return 1; }

    if (!prepare_random_key_seed(&options)) return 1;

    if (options.output_mask_is_set) return run_pinned_dl(&options);

    use_rms = options.key_count_is_set && options.key_count > 1u;

    spectrum_length   = beanie_exact_domain_size();
    spectrum_bytes    = beanie_exact_required_spectrum_bytes();
    accumulator_bytes = use_rms ? spectrum_bytes : 0u;
    codebook_bytes    = options.use_codebook ? beanie_exact_required_codebook_bytes() : 0u;
    effective_key_count = options.key_count_is_set ? options.key_count : 1u;
    total_bytes = (uint64_t)spectrum_bytes + (uint64_t)accumulator_bytes + (uint64_t)codebook_bytes;
    physical_memory_bytes = detect_physical_memory_bytes();

    if (spectrum_length == 0u || spectrum_bytes == 0u) {
        fprintf(stderr,
                "Error: exact BEANIE analysis is unavailable on this platform "
                "(requires 64-bit size_t).\n");
        return 1;
    }

    print_plan(&options, spectrum_bytes, accumulator_bytes, codebook_bytes);
    if (options.dry_run) return 0;
    if (!options.force) {
        fprintf(stderr,
                "Refusing to run without --force because exact BEANIE DL analysis "
                "needs a large buffer (~32 GiB).\n");
        return 2;
    }
    if (physical_memory_bytes != 0u && total_bytes > physical_memory_bytes
            && !options.unsafe_memory) {
        fprintf(stderr,
                "Refusing to run because the requested memory (%.2f GiB) exceeds "
                "detected physical memory (%.2f GiB).\n"
                "Use --dry-run to inspect the plan, or add --unsafe-memory to oversubscribe RAM.\n",
                bytes_to_gib(total_bytes), bytes_to_gib(physical_memory_bytes));
        return 2;
    }

    spectrum = (double*)malloc(spectrum_bytes);
    if (spectrum == NULL) {
        fprintf(stderr, "Error: unable to allocate the spectrum buffer (%.2f GiB, %s).\n",
                bytes_to_gib((uint64_t)spectrum_bytes), strerror(errno));
        return 1;
    }

    if (use_rms) {
        sum_squared = (double*)calloc(spectrum_length, sizeof(*sum_squared));
        if (sum_squared == NULL) {
            fprintf(stderr, "Error: unable to allocate the RMS accumulator buffer (%.2f GiB, %s).\n",
                    bytes_to_gib((uint64_t)accumulator_bytes), strerror(errno));
            free(spectrum);
            return 1;
        }
    }

    if (options.use_codebook) {
        codebook = (uint32_t*)malloc(codebook_bytes);
        if (codebook == NULL) {
            fprintf(stderr, "Error: unable to allocate the codebook buffer (%.2f GiB, %s).\n",
                    bytes_to_gib((uint64_t)codebook_bytes), strerror(errno));
            free(sum_squared);
            free(spectrum);
            return 1;
        }
    }

    config = fwht_default_config();
    config.backend = options.backend;
    config.num_threads = options.num_threads;
    config.gpu_device = options.gpu_device;
    ctx = fwht_create_context(&config);
    if (ctx == NULL) {
        fprintf(stderr, "Error: unable to create the FWHT context.\n");
        free(codebook);
        free(sum_squared);
        free(spectrum);
        return 1;
    }

    if (options.key_count_is_set) random_state = options.seed;

    for (key_index = 0u; key_index < effective_key_count; ++key_index) {
        uint8_t master_key[BEANIE_EXACT_KEY_BYTES];
        uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES];

        if (options.key_is_set) {
            memcpy(master_key,      options.key_K, 16u);
            memcpy(master_key + 16, options.key_T, 16u);
        } else {
            generate_random_key(&random_state, master_key);
        }
        if (options.ushape_mode) {
            resolve_tweak_T2(&options, master_key, &random_state, tweak_T2);
        }

        if (!cipher_ctx_init(&cipher_ctx, &options, master_key, tweak_T2)) {
            fprintf(stderr, "Error: unable to initialize the BEANIE key schedule.\n");
            fwht_destroy_context(ctx);
            free(codebook); free(sum_squared); free(spectrum);
            return 1;
        }

        if (options.use_codebook) {
            status = cipher_ctx_build_codebook(&cipher_ctx,
                                               options.mode != BEANIE_DL_FIXED_INPUT_DIFFERENCE,
                                               codebook, spectrum_length);
            if (status != FWHT_SUCCESS) {
                fprintf(stderr, "Error: codebook construction failed: %s.\n",
                        fwht_error_string(status));
                fwht_destroy_context(ctx);
                free(codebook); free(sum_squared); free(spectrum);
                return 1;
            }
        }

        if (options.mode == BEANIE_DL_FIXED_INPUT_DIFFERENCE) {
            status = cipher_ctx_dl_output_spectrum_from_input_difference(&cipher_ctx,
                                                                         options.difference,
                                                                         codebook,
                                                                         ctx,
                                                                         spectrum,
                                                                         spectrum_length);
        } else {
            status = cipher_ctx_dl_input_spectrum_from_output_difference(&cipher_ctx,
                                                                         options.difference,
                                                                         codebook,
                                                                         ctx,
                                                                         spectrum,
                                                                         spectrum_length);
        }
        if (status != FWHT_SUCCESS) {
            fprintf(stderr, "Error: differential-linear analysis failed: %s.\n",
                    fwht_error_string(status));
            fwht_destroy_context(ctx);
            free(codebook); free(sum_squared); free(spectrum);
            return 1;
        }

        if (use_rms) {
            beanie_exact_accumulate_squared_values(sum_squared, spectrum, spectrum_length);
        }
    }

    if (use_rms) {
        beanie_exact_finish_rms(spectrum, sum_squared, spectrum_length, effective_key_count);
    }

    print_top_results(&options, spectrum, spectrum_length);

    fwht_destroy_context(ctx);
    free(codebook);
    free(sum_squared);
    free(spectrum);
    return 0;
}
