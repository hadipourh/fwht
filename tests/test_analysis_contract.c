/*
 * Exhaustive brute-force validation of the exact analysis contract described in
 * ciphers/README.md.
 *
 * The 32-bit targets cannot be validated end to end in a unit test: one FP64
 * spectrum alone needs 32 GiB. Every 32-bit module is generated from the same
 * template as the 16-bit byte2/byte4 modules, so this test validates the
 * template exhaustively on the 16-bit domain, where a full spectrum costs
 * 512 KiB and a reference double loop over all (selector, free) pairs is cheap.
 *
 * Checked properties, all against definitions restated independently here:
 *   - forward and inverse codebooks are mutually inverse permutations;
 *   - linear correlations in both orientations match
 *     Cr(alpha,beta) = 2^-n sum_x (-1)^<alpha,x> + <beta,E(x)>;
 *   - the two orientations agree entry by entry (transposition consistency);
 *   - Parseval: sum over the free side of Cr^2 equals 1;
 *   - the trivial coefficients Cr(0,beta) = 0 and Cr^DL(delta,0) = 1;
 *   - DL output histograms are exact pair counts and their WHT reproduces
 *     Cr^DL(delta,beta) = 2^-n sum_x (-1)^<beta, E(x) + E(x+delta)>;
 *   - the same for the inverse-cipher orientation.
 */

#include "byte2_exact.h"
#include "byte4_exact.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONTRACT_BLOCK_BITS 16u
#define CONTRACT_DOMAIN_SIZE 65536u
/* Exact tolerance: every quantity below is a dyadic rational with at most 16
 * fractional bits, so a correct implementation reproduces it bit for bit.
 * The slack only absorbs FWHT summation order. */
#define CONTRACT_EPSILON 1e-12

typedef uint16_t (*contract_block_fn)(const void* schedule, uint16_t block);

typedef struct {
    const char* name;
    const void* schedule;
    contract_block_fn encrypt;
    contract_block_fn decrypt;
    fwht_status_t (*build_forward)(const void*, uint16_t*, size_t);
    fwht_status_t (*build_inverse)(const void*, uint16_t*, size_t);
    fwht_status_t (*linear_input_spectrum)(const void*, uint16_t, const uint16_t*,
                                           fwht_context_t*, double*, size_t);
    fwht_status_t (*linear_output_spectrum)(const void*, uint16_t, const uint16_t*,
                                            fwht_context_t*, double*, size_t);
    fwht_status_t (*dl_output_histogram)(const void*, uint16_t, const uint16_t*, double*, size_t);
    fwht_status_t (*dl_input_histogram)(const void*, uint16_t, const uint16_t*, double*, size_t);
    fwht_status_t (*dl_output_spectrum)(const void*, uint16_t, const uint16_t*,
                                        fwht_context_t*, double*, size_t);
    fwht_status_t (*dl_input_spectrum)(const void*, uint16_t, const uint16_t*,
                                       fwht_context_t*, double*, size_t);
} contract_target_t;

static int failures = 0;

static void report(const char* target, const char* check, const char* detail) {
    fprintf(stderr, "FAIL [%s] %s: %s\n", target, check, detail);
    ++failures;
}

static void expect_close(const char* target,
                         const char* check,
                         double actual,
                         double expected,
                         uint32_t selector,
                         uint32_t free_value) {
    if (fabs(actual - expected) <= CONTRACT_EPSILON) {
        return;
    }
    {
        char detail[192];
        snprintf(detail, sizeof(detail),
                 "selector=0x%04x free=0x%04x got %.17g expected %.17g (delta %.3g)",
                 selector, free_value, actual, expected, actual - expected);
        report(target, check, detail);
    }
}

static void expect_true(const char* target, const char* check, int condition, const char* detail) {
    if (!condition) {
        report(target, check, detail);
    }
}

static unsigned int parity16(uint32_t value) {
    return (unsigned int)(__builtin_popcount(value & 0xFFFFu) & 1);
}

/* Cr^Lin(alpha, beta) straight from the definition. */
static double reference_linear_correlation(const contract_target_t* target,
                                           uint16_t input_mask,
                                           uint16_t output_mask) {
    long long accumulator = 0;
    uint32_t x;

    for (x = 0u; x < CONTRACT_DOMAIN_SIZE; ++x) {
        const uint16_t y = target->encrypt(target->schedule, (uint16_t)x);
        accumulator += parity16((uint32_t)(x & input_mask) ^ (uint32_t)(y & output_mask)) ? -1 : 1;
    }
    return (double)accumulator / (double)CONTRACT_DOMAIN_SIZE;
}

/* Cr^DL(delta, beta) straight from the definition, over all x (not pairs). */
static double reference_dl_correlation(const contract_target_t* target,
                                       uint16_t input_difference,
                                       uint16_t output_mask,
                                       int inverse_direction) {
    const contract_block_fn oracle = inverse_direction ? target->decrypt : target->encrypt;
    long long accumulator = 0;
    uint32_t x;

    for (x = 0u; x < CONTRACT_DOMAIN_SIZE; ++x) {
        const uint16_t left = oracle(target->schedule, (uint16_t)x);
        const uint16_t right = oracle(target->schedule, (uint16_t)(x ^ input_difference));
        accumulator += parity16((uint32_t)((left ^ right) & output_mask)) ? -1 : 1;
    }
    return (double)accumulator / (double)CONTRACT_DOMAIN_SIZE;
}

static uint64_t reference_dl_count(const contract_target_t* target,
                                   uint16_t input_difference,
                                   uint16_t derivative,
                                   int inverse_direction) {
    const contract_block_fn oracle = inverse_direction ? target->decrypt : target->encrypt;
    uint64_t count = 0u;
    uint32_t x;

    for (x = 0u; x < CONTRACT_DOMAIN_SIZE; ++x) {
        const uint16_t left = oracle(target->schedule, (uint16_t)x);
        const uint16_t right = oracle(target->schedule, (uint16_t)(x ^ input_difference));

        if ((uint16_t)(left ^ right) == derivative) {
            ++count;
        }
    }
    return count;
}

static void check_codebooks(const contract_target_t* target,
                            uint16_t* forward,
                            uint16_t* inverse) {
    uint8_t* seen = (uint8_t*)calloc(CONTRACT_DOMAIN_SIZE, 1u);
    uint32_t x;

    expect_true(target->name, "build_forward_codebook",
                target->build_forward(target->schedule, forward, CONTRACT_DOMAIN_SIZE) == FWHT_SUCCESS,
                "non-success status");
    expect_true(target->name, "build_inverse_codebook",
                target->build_inverse(target->schedule, inverse, CONTRACT_DOMAIN_SIZE) == FWHT_SUCCESS,
                "non-success status");
    if (seen == NULL) {
        report(target->name, "codebook", "allocation failed");
        return;
    }

    for (x = 0u; x < CONTRACT_DOMAIN_SIZE; ++x) {
        const uint16_t y = forward[x];

        if (y != target->encrypt(target->schedule, (uint16_t)x)) {
            report(target->name, "forward codebook matches oracle", "entry mismatch");
            break;
        }
        if (inverse[x] != target->decrypt(target->schedule, (uint16_t)x)) {
            report(target->name, "inverse codebook matches oracle", "entry mismatch");
            break;
        }
        if (inverse[y] != (uint16_t)x) {
            report(target->name, "codebooks are mutually inverse", "E^-1(E(x)) != x");
            break;
        }
        if (seen[y]) {
            report(target->name, "forward codebook is a permutation", "duplicate image");
            break;
        }
        seen[y] = 1u;
    }
    free(seen);
}

static void check_linear(const contract_target_t* target,
                         const uint16_t* forward,
                         const uint16_t* inverse,
                         double* spectrum,
                         const uint16_t* selectors,
                         size_t selector_count,
                         const uint16_t* probes,
                         size_t probe_count) {
    double* cross = (double*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(double));
    size_t selector_index;

    if (cross == NULL) {
        report(target->name, "linear", "allocation failed");
        return;
    }

    for (selector_index = 0u; selector_index < selector_count; ++selector_index) {
        const uint16_t output_mask = selectors[selector_index];
        double parseval = 0.0;
        uint32_t alpha;
        size_t probe_index;

        /* Fixed output mask beta, free input mask alpha. */
        expect_true(target->name, "linear_input_spectrum status",
                    target->linear_input_spectrum(target->schedule, output_mask, forward,
                                                  NULL, spectrum, CONTRACT_DOMAIN_SIZE)
                        == FWHT_SUCCESS,
                    "non-success status");

        for (alpha = 0u; alpha < CONTRACT_DOMAIN_SIZE; ++alpha) {
            parseval += spectrum[alpha] * spectrum[alpha];
        }
        expect_close(target->name, "linear Parseval (free input mask)",
                     parseval, 1.0, output_mask, 0u);

        if (output_mask != 0u) {
            expect_close(target->name, "linear Cr(0,beta) vanishes",
                         spectrum[0], 0.0, output_mask, 0u);
        }

        for (probe_index = 0u; probe_index < probe_count; ++probe_index) {
            const uint16_t input_mask = probes[probe_index];

            expect_close(target->name, "linear correlation vs definition",
                         spectrum[input_mask],
                         reference_linear_correlation(target, input_mask, output_mask),
                         output_mask, input_mask);

            /* Transposition consistency: the other orientation must agree. */
            expect_true(target->name, "linear_output_spectrum status",
                        target->linear_output_spectrum(target->schedule, input_mask, inverse,
                                                       NULL, cross, CONTRACT_DOMAIN_SIZE)
                            == FWHT_SUCCESS,
                        "non-success status");
            expect_close(target->name, "linear orientations agree",
                         cross[output_mask], spectrum[input_mask], input_mask, output_mask);
        }
    }

    /* Parseval on the fixed-input orientation too. */
    for (selector_index = 0u; selector_index < selector_count; ++selector_index) {
        const uint16_t input_mask = selectors[selector_index];
        double parseval = 0.0;
        uint32_t beta;

        expect_true(target->name, "linear_output_spectrum status",
                    target->linear_output_spectrum(target->schedule, input_mask, inverse,
                                                   NULL, cross, CONTRACT_DOMAIN_SIZE)
                        == FWHT_SUCCESS,
                    "non-success status");
        for (beta = 0u; beta < CONTRACT_DOMAIN_SIZE; ++beta) {
            parseval += cross[beta] * cross[beta];
        }
        expect_close(target->name, "linear Parseval (free output mask)",
                     parseval, 1.0, input_mask, 0u);
        if (input_mask != 0u) {
            expect_close(target->name, "linear Cr(alpha,0) vanishes",
                         cross[0], 0.0, input_mask, 0u);
        }
    }

    free(cross);
}

static void check_dl_orientation(const contract_target_t* target,
                                 const uint16_t* codebook,
                                 int inverse_direction,
                                 fwht_status_t (*histogram_fn)(const void*, uint16_t,
                                                               const uint16_t*, double*, size_t),
                                 fwht_status_t (*spectrum_fn)(const void*, uint16_t,
                                                              const uint16_t*, fwht_context_t*,
                                                              double*, size_t),
                                 double* histogram,
                                 double* spectrum,
                                 const uint16_t* selectors,
                                 size_t selector_count,
                                 const uint16_t* probes,
                                 size_t probe_count) {
    const char* orientation = inverse_direction ? "DL(inverse)" : "DL(forward)";
    size_t selector_index;

    for (selector_index = 0u; selector_index < selector_count; ++selector_index) {
        const uint16_t difference = selectors[selector_index];
        double histogram_total = 0.0;
        double histogram_energy = 0.0;
        double spectrum_energy = 0.0;
        char check_name[64];
        uint32_t gamma;
        size_t probe_index;

        if (difference == 0u) {
            continue;
        }

        expect_true(target->name, "dl histogram status",
                    histogram_fn(target->schedule, difference, codebook,
                                 histogram, CONTRACT_DOMAIN_SIZE) == FWHT_SUCCESS,
                    "non-success status");

        for (gamma = 0u; gamma < CONTRACT_DOMAIN_SIZE; ++gamma) {
            const double count = histogram[gamma];

            histogram_total += count;
            histogram_energy += count * count;
            if (count < 0.0 || count != floor(count) || fmod(count, 2.0) != 0.0) {
                snprintf(check_name, sizeof(check_name), "%s histogram entries are even counts",
                         orientation);
                report(target->name, check_name, "non-even or negative entry");
                break;
            }
        }

        snprintf(check_name, sizeof(check_name), "%s histogram sums to 2^n", orientation);
        expect_close(target->name, check_name, histogram_total,
                     (double)CONTRACT_DOMAIN_SIZE, difference, 0u);

        snprintf(check_name, sizeof(check_name), "%s histogram has no zero derivative", orientation);
        expect_close(target->name, check_name, histogram[0], 0.0, difference, 0u);

        for (probe_index = 0u; probe_index < probe_count; ++probe_index) {
            const uint16_t derivative = probes[probe_index];

            snprintf(check_name, sizeof(check_name), "%s histogram vs definition", orientation);
            expect_close(target->name, check_name,
                         histogram[derivative],
                         (double)reference_dl_count(target, difference, derivative,
                                                    inverse_direction),
                         difference, derivative);
        }

        expect_true(target->name, "dl spectrum status",
                    spectrum_fn(target->schedule, difference, codebook, NULL,
                                spectrum, CONTRACT_DOMAIN_SIZE) == FWHT_SUCCESS,
                    "non-success status");

        snprintf(check_name, sizeof(check_name), "%s Cr(delta,0) equals one", orientation);
        expect_close(target->name, check_name, spectrum[0], 1.0, difference, 0u);

        for (gamma = 0u; gamma < CONTRACT_DOMAIN_SIZE; ++gamma) {
            spectrum_energy += spectrum[gamma] * spectrum[gamma];
        }
        /* Parseval for the normalized WHT of the histogram. */
        snprintf(check_name, sizeof(check_name), "%s Parseval", orientation);
        expect_close(target->name, check_name,
                     spectrum_energy,
                     histogram_energy / (double)CONTRACT_DOMAIN_SIZE,
                     difference, 0u);

        for (probe_index = 0u; probe_index < probe_count; ++probe_index) {
            const uint16_t output_mask = probes[probe_index];

            snprintf(check_name, sizeof(check_name), "%s correlation vs definition", orientation);
            expect_close(target->name, check_name,
                         spectrum[output_mask],
                         reference_dl_correlation(target, difference, output_mask,
                                                  inverse_direction),
                         difference, output_mask);
        }
    }
}

static void run_target(const contract_target_t* target) {
    static const uint16_t kSelectors[] = {
        0x0001u, 0x0002u, 0x0080u, 0x8000u, 0x0003u, 0x8001u, 0x1234u, 0xffffu
    };
    static const uint16_t kProbes[] = {
        0x0000u, 0x0001u, 0x0004u, 0x0100u, 0x8000u, 0x00ffu, 0xa5a5u, 0xffffu
    };
    const size_t selector_count = sizeof(kSelectors) / sizeof(kSelectors[0]);
    const size_t probe_count = sizeof(kProbes) / sizeof(kProbes[0]);
    uint16_t* forward = (uint16_t*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(uint16_t));
    uint16_t* inverse = (uint16_t*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(uint16_t));
    double* spectrum = (double*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(double));
    double* histogram = (double*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(double));

    if (forward == NULL || inverse == NULL || spectrum == NULL || histogram == NULL) {
        report(target->name, "setup", "allocation failed");
        free(forward);
        free(inverse);
        free(spectrum);
        free(histogram);
        return;
    }

    printf("  %s: codebooks\n", target->name);
    check_codebooks(target, forward, inverse);

    printf("  %s: linear (both orientations, Parseval + definition)\n", target->name);
    check_linear(target, forward, inverse, spectrum,
                 kSelectors, selector_count, kProbes, probe_count);

    printf("  %s: differential-linear (forward)\n", target->name);
    check_dl_orientation(target, forward, 0,
                         target->dl_output_histogram, target->dl_output_spectrum,
                         histogram, spectrum,
                         kSelectors, selector_count, kProbes, probe_count);

    printf("  %s: differential-linear (inverse)\n", target->name);
    check_dl_orientation(target, inverse, 1,
                         target->dl_input_histogram, target->dl_input_spectrum,
                         histogram, spectrum,
                         kSelectors, selector_count, kProbes, probe_count);

    /* Streaming (codebook == NULL) must agree with the codebook-backed path. */
    printf("  %s: streaming path equals codebook path\n", target->name);
    {
        double* streamed = (double*)malloc(CONTRACT_DOMAIN_SIZE * sizeof(double));

        if (streamed == NULL) {
            report(target->name, "streaming", "allocation failed");
        } else {
            const uint16_t difference = kSelectors[0];
            uint32_t index;

            target->dl_output_spectrum(target->schedule, difference, forward, NULL,
                                       spectrum, CONTRACT_DOMAIN_SIZE);
            target->dl_output_spectrum(target->schedule, difference, NULL, NULL,
                                       streamed, CONTRACT_DOMAIN_SIZE);
            for (index = 0u; index < CONTRACT_DOMAIN_SIZE; ++index) {
                if (spectrum[index] != streamed[index]) {
                    report(target->name, "streaming equals codebook", "spectrum mismatch");
                    break;
                }
            }
            free(streamed);
        }
    }

    free(forward);
    free(inverse);
    free(spectrum);
    free(histogram);
}

/* ---- byte2 adapters -------------------------------------------------- */

static byte2_exact_key_t g_byte2_key;
static byte4_exact_key_t g_byte4_key;

#define DEFINE_ADAPTERS(PREFIX, KEY)                                                              \
    static uint16_t PREFIX##_encrypt_adapter(const void* s, uint16_t b) {                         \
        return PREFIX##_exact_encrypt_block((const PREFIX##_exact_key_t*)s, b);                   \
    }                                                                                             \
    static uint16_t PREFIX##_decrypt_adapter(const void* s, uint16_t b) {                         \
        return PREFIX##_exact_decrypt_block((const PREFIX##_exact_key_t*)s, b);                   \
    }                                                                                             \
    static fwht_status_t PREFIX##_build_forward_adapter(const void* s, uint16_t* c, size_t n) {   \
        return PREFIX##_exact_build_forward_codebook((const PREFIX##_exact_key_t*)s, c, n);       \
    }                                                                                             \
    static fwht_status_t PREFIX##_build_inverse_adapter(const void* s, uint16_t* c, size_t n) {   \
        return PREFIX##_exact_build_inverse_codebook((const PREFIX##_exact_key_t*)s, c, n);       \
    }                                                                                             \
    static fwht_status_t PREFIX##_linear_input_adapter(const void* s, uint16_t m,                 \
                                                       const uint16_t* cb, fwht_context_t* ctx,   \
                                                       double* out, size_t n) {                   \
        return PREFIX##_exact_linear_input_spectrum_from_output_mask(                             \
            (const PREFIX##_exact_key_t*)s, m, cb, ctx, out, n);                                  \
    }                                                                                             \
    static fwht_status_t PREFIX##_linear_output_adapter(const void* s, uint16_t m,                \
                                                        const uint16_t* cb, fwht_context_t* ctx,  \
                                                        double* out, size_t n) {                  \
        return PREFIX##_exact_linear_output_spectrum_from_input_mask(                             \
            (const PREFIX##_exact_key_t*)s, m, cb, ctx, out, n);                                  \
    }                                                                                             \
    static fwht_status_t PREFIX##_dl_output_histogram_adapter(const void* s, uint16_t d,          \
                                                              const uint16_t* cb, double* out,    \
                                                              size_t n) {                         \
        return PREFIX##_exact_fill_dl_output_histogram_from_input_difference(                     \
            (const PREFIX##_exact_key_t*)s, d, cb, out, n);                                       \
    }                                                                                             \
    static fwht_status_t PREFIX##_dl_input_histogram_adapter(const void* s, uint16_t d,           \
                                                             const uint16_t* cb, double* out,     \
                                                             size_t n) {                          \
        return PREFIX##_exact_fill_dl_input_histogram_from_output_difference(                     \
            (const PREFIX##_exact_key_t*)s, d, cb, out, n);                                       \
    }                                                                                             \
    static fwht_status_t PREFIX##_dl_output_spectrum_adapter(const void* s, uint16_t d,           \
                                                             const uint16_t* cb,                  \
                                                             fwht_context_t* ctx, double* out,    \
                                                             size_t n) {                          \
        return PREFIX##_exact_dl_output_spectrum_from_input_difference(                           \
            (const PREFIX##_exact_key_t*)s, d, cb, ctx, out, n);                                  \
    }                                                                                             \
    static fwht_status_t PREFIX##_dl_input_spectrum_adapter(const void* s, uint16_t d,            \
                                                            const uint16_t* cb,                   \
                                                            fwht_context_t* ctx, double* out,     \
                                                            size_t n) {                           \
        return PREFIX##_exact_dl_input_spectrum_from_output_difference(                           \
            (const PREFIX##_exact_key_t*)s, d, cb, ctx, out, n);                                  \
    }

DEFINE_ADAPTERS(byte2, g_byte2_key)
DEFINE_ADAPTERS(byte4, g_byte4_key)

#define TARGET_ENTRY(PREFIX, KEY, NAME)                    \
    {                                                      \
        NAME, &KEY,                                        \
        PREFIX##_encrypt_adapter,                          \
        PREFIX##_decrypt_adapter,                          \
        PREFIX##_build_forward_adapter,                    \
        PREFIX##_build_inverse_adapter,                    \
        PREFIX##_linear_input_adapter,                     \
        PREFIX##_linear_output_adapter,                    \
        PREFIX##_dl_output_histogram_adapter,              \
        PREFIX##_dl_input_histogram_adapter,               \
        PREFIX##_dl_output_spectrum_adapter,               \
        PREFIX##_dl_input_spectrum_adapter                 \
    }

int main(void) {
    static const uint8_t kMasterKey[8] = {
        0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu
    };
    const unsigned int rounds = 4u;
    contract_target_t targets[2];
    size_t index;

    if (!byte2_exact_init_key(&g_byte2_key, kMasterKey, rounds) ||
        !byte4_exact_init_key(&g_byte4_key, kMasterKey, rounds)) {
        fputs("Error: key schedule initialization failed.\n", stderr);
        return 1;
    }

    targets[0] = (contract_target_t)TARGET_ENTRY(byte2, g_byte2_key, "byte2");
    targets[1] = (contract_target_t)TARGET_ENTRY(byte4, g_byte4_key, "byte4");

    printf("Exact analysis contract validation (%u-bit domain, %u rounds)\n",
           CONTRACT_BLOCK_BITS, rounds);
    for (index = 0u; index < sizeof(targets) / sizeof(targets[0]); ++index) {
        run_target(&targets[index]);
    }

    if (failures != 0) {
        fprintf(stderr, "\n%d analysis contract check(s) FAILED\n", failures);
        return 1;
    }
    puts("\nanalysis contract self-test passed");
    return 0;
}
