#include "../ciphers/beanie/beanie_exact.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t master_keys[2u * BEANIE_EXACT_KEY_BYTES];
    uint8_t tweak_T2s[2u * BEANIE_EXACT_TWEAKEY_HALF_BYTES];
    uint8_t pinned_samples[2u *
        (BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES)];
    const uint32_t fixed_mask = UINT32_C(0x00000020);
    beanie_exact_top_entry_t entries[4];
    beanie_exact_gpu_context_t* ctx;
    beanie_exact_ushape_key_t cube_schedule;

    for (size_t i = 0u; i < sizeof(master_keys); ++i) {
        master_keys[i] = (uint8_t)(17u * i + 3u);
    }
    memcpy(tweak_T2s, master_keys + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
           BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    memcpy(tweak_T2s + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
           master_keys + BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
           BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    for (size_t key_index = 0u; key_index < 2u; ++key_index) {
        uint8_t* sample = pinned_samples + key_index *
            (BEANIE_EXACT_KEY_BYTES + BEANIE_EXACT_TWEAKEY_HALF_BYTES);

        memcpy(sample, master_keys + key_index * BEANIE_EXACT_KEY_BYTES,
               BEANIE_EXACT_KEY_BYTES);
        memcpy(sample + BEANIE_EXACT_KEY_BYTES,
               tweak_T2s + key_index * BEANIE_EXACT_TWEAKEY_HALF_BYTES,
               BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    }

    ctx = beanie_exact_gpu_context_create(beanie_exact_domain_size(), 1u, 4u, 0);
    if (ctx == NULL) {
        fputs("unable to create BEANIE GPU identity-test context\n", stderr);
        return 1;
    }
    for (int fixed_input_side = 0; fixed_input_side <= 1; ++fixed_input_side) {
        memset(entries, 0, sizeof(entries));
        if (beanie_exact_gpu_ushape_linear_discovery_chunk_stable(
                ctx, 5u, 3u, 3u, master_keys, tweak_T2s, 2u,
                fixed_input_side, &fixed_mask, 1u, 4u, entries) != FWHT_SUCCESS) {
            fputs("BEANIE GPU U-shape identity sweep failed\n", stderr);
            beanie_exact_gpu_context_destroy(ctx);
            return 1;
        }
        /* T2=T1 and R2=R1 makes D(E(x)) the identity.  Its only nonzero
           linear coefficient for a fixed mask is the matching mask. */
        if (entries[0].mask != fixed_mask || fabs(entries[0].score - 1.0) > 1e-7 ||
            fabs(entries[0].mean_abs - 1.0) > 1e-7 ||
            fabs(entries[0].stddev_abs) > 1e-7) {
            fprintf(stderr,
                    "identity mismatch side=%d mask=0x%08x score=%.17g mean=%.17g stddev=%.17g\n",
                    fixed_input_side, entries[0].mask, entries[0].score,
                    entries[0].mean_abs, entries[0].stddev_abs);
            beanie_exact_gpu_context_destroy(ctx);
            return 1;
        }
    }
    {
        double coefficients[2];
        double rms;

        if (beanie_exact_gpu_ushape_linear_pinned_correlations(
                NULL, 5u, 3u, 3u, pinned_samples, 2u, fixed_mask, fixed_mask,
                coefficients, &rms, 0) != FWHT_SUCCESS ||
            fabs(coefficients[0] - 1.0) > 1e-12 ||
            fabs(coefficients[1] - 1.0) > 1e-12 ||
            fabs(rms - 1.0) > 1e-12) {
            fprintf(stderr,
                    "U-shape pinned linear identity mismatch: c0=%.17g c1=%.17g rms=%.17g\n",
                    coefficients[0], coefficients[1], rms);
            beanie_exact_gpu_context_destroy(ctx);
            return 1;
        }
        if (beanie_exact_gpu_ushape_dl_pinned_coefficients(
                NULL, 5u, 3u, 3u, pinned_samples, 2u, fixed_mask, fixed_mask,
                coefficients, &rms, 0) != FWHT_SUCCESS ||
            fabs(coefficients[0] + 1.0) > 1e-12 ||
            fabs(coefficients[1] + 1.0) > 1e-12 ||
            fabs(rms - 1.0) > 1e-12) {
            fprintf(stderr,
                    "U-shape pinned DL identity mismatch: c0=%.17g c1=%.17g rms=%.17g\n",
                    coefficients[0], coefficients[1], rms);
            beanie_exact_gpu_context_destroy(ctx);
            return 1;
        }
    }
    if (!beanie_exact_ushape_init_key(
            &cube_schedule, master_keys,
            master_keys + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
            tweak_T2s + BEANIE_EXACT_TWEAKEY_HALF_BYTES, 3u, 2u)) {
        fputs("unable to initialize cube test schedule\n", stderr);
        beanie_exact_gpu_context_destroy(ctx);
        return 1;
    }
    {
        uint32_t expected_xor = 0u;
        uint32_t gpu_xor = 0u;
        const uint32_t cube_base = UINT32_C(0x12340000);
        const uint32_t cube_mask = UINT32_C(0x000000ff);
        for (uint32_t point = 0u; point < 256u; ++point) {
            expected_xor ^= beanie_exact_ushape_apply(&cube_schedule, cube_base ^ point);
        }
        if (beanie_exact_gpu_ushape_cube_output_xor(
                &cube_schedule, cube_base, cube_mask, &gpu_xor, 0) != FWHT_SUCCESS ||
            gpu_xor != expected_xor) {
            fprintf(stderr, "cube output-XOR mismatch: gpu=0x%08x cpu=0x%08x\n",
                    gpu_xor, expected_xor);
            beanie_exact_gpu_context_destroy(ctx);
            return 1;
        }
    }
    beanie_exact_gpu_context_destroy(ctx);
    puts("BEANIE GPU U-shape identity test passed");
    return 0;
}
