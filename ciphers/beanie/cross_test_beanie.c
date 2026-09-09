/* Cross-validation: upstream BEANIE reference vs beanie_exact.
   Runs a large sample of random plaintexts (plus a few fixed edge cases) for
   every supported round count and several keys. The block is 32 bits, so
   (unlike byte2/byte4) an exhaustive 2^32 sweep is not practical here; the
   reference implementation and beanie_exact.c are compared on a large random
   sample instead.
   Requires no beanie_cipher-main headers — the reference primitives are
   inlined below (verbatim, up to renaming, from
   beanie_cipher-main/reference_implementations/c/beanie.c). */

#include "beanie_exact.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ── types and primitives verbatim (up to renaming) from beanie.c ──────── */

typedef union {
    uint16_t column[2];
    uint32_t state;
} ref_state_t;

typedef union {
    uint16_t column[8];
    uint32_t column_double[4];
    uint64_t state[2];
} ref_state_tk_t;

static const ref_state_tk_t kRefRoundConstants[10] = {
    {.state = {0x0, 0x0000000000000000}},
    {.state = {0x0, 0x13198a2e03707344}},
    {.state = {0x0, 0xa4093822299f31d0}},
    {.state = {0x0, 0x082efa98ec4e6c89}},
    {.state = {0x0, 0x452821e638d01377}},
    {.state = {0x0, 0xbe5466cf34e90c6c}},
    {.state = {0x0, 0x7ef84f78fd955cb1}},
    {.state = {0x0, 0x85840851f1ac43aa}},
    {.state = {0x0, 0xc882d32f25323c54}},
    {.state = {0x0, 0x64a51195e0e3610d}}
};

static const uint8_t kRefSBox[] = {0, 4, 2, 11, 10, 12, 9, 8, 5, 15, 13, 3, 7, 1, 6, 14};
static const uint8_t kRefSBoxInv[] = {0, 13, 2, 11, 1, 8, 14, 12, 7, 6, 4, 3, 5, 10, 15, 9};

static ref_state_t ref_sbox(ref_state_t state) {
    uint8_t column;
    for (column = 0; column < 2; ++column) {
        state.column[column] = (uint16_t)(
            ((kRefSBox[(state.column[column] >> 12) & 0xF]) << 12) |
            ((kRefSBox[(state.column[column] >> 8) & 0xF]) << 8) |
            ((kRefSBox[(state.column[column] >> 4) & 0xF]) << 4) |
            ((kRefSBox[(state.column[column] >> 0) & 0xF]) << 0));
    }
    return state;
}

static ref_state_t ref_sbox_inv(ref_state_t state) {
    uint8_t column;
    for (column = 0; column < 2; ++column) {
        state.column[column] = (uint16_t)(
            ((kRefSBoxInv[(state.column[column] >> 12) & 0xF]) << 12) |
            ((kRefSBoxInv[(state.column[column] >> 8) & 0xF]) << 8) |
            ((kRefSBoxInv[(state.column[column] >> 4) & 0xF]) << 4) |
            ((kRefSBoxInv[(state.column[column] >> 0) & 0xF]) << 0));
    }
    return state;
}

static uint32_t ref_shift(uint32_t state) {
    uint32_t state_shifted = state & 0xf0f0f0f0u;
    state_shifted |= ((state & 0x0f0f0000u) >> 16u);
    state_shifted |= ((state & 0x00000f0fu) << 16u);
    return state_shifted;
}

static uint8_t ref_xtime(uint8_t x) {
    return (uint8_t)(0xf & ((x << 1) ^ (((x >> 3) & 1) * 0x3)));
}

static uint8_t ref_multiply(uint8_t x, uint8_t y) {
    return (uint8_t)(((y & 1) * x) ^
        ((y >> 1 & 1) * ref_xtime(x)) ^
        ((y >> 2 & 1) * ref_xtime(ref_xtime(x))) ^
        ((y >> 3 & 1) * ref_xtime(ref_xtime(ref_xtime(x)))));
}

static ref_state_t ref_mix_columns(ref_state_t state) {
    int i;
    uint8_t c0, c1, c2, c3;
    for (i = 0; i < 2; ++i) {
        c0 = (uint8_t)((state.column[i] >> 12) & 0xf);
        c1 = (uint8_t)((state.column[i] >> 8) & 0xf);
        c2 = (uint8_t)((state.column[i] >> 4) & 0xf);
        c3 = (uint8_t)((state.column[i] >> 0) & 0xf);

        state.column[i] = (uint16_t)(
            ((ref_multiply(c0, 0x2) ^ ref_multiply(c1, 0x1) ^ ref_multiply(c2, 0x1) ^ ref_multiply(c3, 0x9)) << 12) |
            ((ref_multiply(c0, 0x1) ^ ref_multiply(c1, 0x4) ^ ref_multiply(c2, 0xf) ^ ref_multiply(c3, 0x1)) << 8) |
            ((ref_multiply(c0, 0xd) ^ ref_multiply(c1, 0x9) ^ ref_multiply(c2, 0x4) ^ ref_multiply(c3, 0x1)) << 4) |
            ((ref_multiply(c0, 0x1) ^ ref_multiply(c1, 0xd) ^ ref_multiply(c2, 0x1) ^ ref_multiply(c3, 0x2)) << 0));
    }
    return state;
}

static ref_state_t ref_enc(ref_state_t state, const ref_state_t* key, uint8_t R) {
    int8_t round;

    if (R == 0) {
        return state;
    }

    for (round = 0; round < (R - 1); ++round) {
        state.state ^= key[round].state;
        state = ref_sbox(state);
        state.state = ref_shift(state.state);
        state = ref_mix_columns(state);
    }

    state.state ^= key[R - 1].state;
    state = ref_sbox(state);
    state.state = ref_shift(state.state);
    state.state ^= key[R].state;

    return state;
}

static ref_state_t ref_dec(ref_state_t state, const ref_state_t* key, uint8_t R) {
    int8_t round;

    if (R == 0) {
        return state;
    }

    state.state ^= key[R].state;
    state.state = ref_shift(state.state);
    state = ref_sbox_inv(state);
    state.state ^= key[R - 1].state;

    for (round = R - 2; round >= 0; --round) {
        state = ref_mix_columns(state);
        state.state = ref_shift(state.state);
        state = ref_sbox_inv(state);
        state.state ^= key[round].state;
    }

    return state;
}

static ref_state_tk_t ref_sbox_tk(ref_state_tk_t state) {
    uint8_t column;
    for (column = 0; column < 8; ++column) {
        state.column[column] = (uint16_t)(
            ((kRefSBox[(state.column[column] >> 12) & 0xF]) << 12) |
            ((kRefSBox[(state.column[column] >> 8) & 0xF]) << 8) |
            ((kRefSBox[(state.column[column] >> 4) & 0xF]) << 4) |
            ((kRefSBox[(state.column[column] >> 0) & 0xF]) << 0));
    }
    return state;
}

static uint16_t ref_prince_m_0(uint16_t column) {
    uint8_t c0, c1, c2, c3;
    c0 = (uint8_t)((column >> 12) & 0xf);
    c1 = (uint8_t)((column >> 8) & 0xf);
    c2 = (uint8_t)((column >> 4) & 0xf);
    c3 = (uint8_t)((column >> 0) & 0xf);

    return (uint16_t)(
        (((c0 & 0x7) ^ (c1 & 0xB) ^ (c2 & 0xD) ^ (c3 & 0xE)) << 12) |
        (((c0 & 0xB) ^ (c1 & 0xD) ^ (c2 & 0xE) ^ (c3 & 0x7)) << 8) |
        (((c0 & 0xD) ^ (c1 & 0xE) ^ (c2 & 0x7) ^ (c3 & 0xB)) << 4) |
        (((c0 & 0xE) ^ (c1 & 0x7) ^ (c2 & 0xB) ^ (c3 & 0xD)) << 0));
}

static uint16_t ref_prince_m_1(uint16_t column) {
    uint8_t c0, c1, c2, c3;
    c0 = (uint8_t)((column >> 12) & 0xf);
    c1 = (uint8_t)((column >> 8) & 0xf);
    c2 = (uint8_t)((column >> 4) & 0xf);
    c3 = (uint8_t)((column >> 0) & 0xf);

    return (uint16_t)(
        (((c0 & 0xB) ^ (c1 & 0xD) ^ (c2 & 0xE) ^ (c3 & 0x7)) << 12) |
        (((c0 & 0xD) ^ (c1 & 0xE) ^ (c2 & 0x7) ^ (c3 & 0xB)) << 8) |
        (((c0 & 0xE) ^ (c1 & 0x7) ^ (c2 & 0xB) ^ (c3 & 0xD)) << 4) |
        (((c0 & 0x7) ^ (c1 & 0xB) ^ (c2 & 0xD) ^ (c3 & 0xE)) << 0));
}

static ref_state_tk_t ref_prince_m(ref_state_tk_t state) {
    state.column[3] = ref_prince_m_0(state.column[3]);
    state.column[2] = ref_prince_m_1(state.column[2]);
    state.column[1] = ref_prince_m_1(state.column[1]);
    state.column[0] = ref_prince_m_0(state.column[0]);

    state.column[7] = ref_prince_m_0(state.column[7]);
    state.column[6] = ref_prince_m_1(state.column[6]);
    state.column[5] = ref_prince_m_1(state.column[5]);
    state.column[4] = ref_prince_m_0(state.column[4]);

    return state;
}

static uint64_t ref_prince_shift(uint64_t state) {
    uint64_t shift_state = state & 0xF000F000F000F000ULL;
    uint8_t i;
    for (i = 1; i < 4; ++i) {
        uint64_t row = state & (0xF000F000F000F000ULL >> (4 * i));
        shift_state |= (row << (i * 16)) | (row >> (64 - i * 16));
    }
    return shift_state;
}

static ref_state_tk_t ref_feistel(ref_state_tk_t state) {
    ref_state_tk_t state_new = {.state = {0, 0}};

    state_new.column_double[0] = state.column_double[3];
    state_new.column_double[1] = state.column_double[1] ^ state.column_double[0];
    state_new.column_double[2] = state.column_double[1];
    state_new.column_double[3] = state.column_double[3] ^ state.column_double[2];

    return state_new;
}

static ref_state_tk_t ref_tks_shift(ref_state_tk_t state) {
    ref_state_tk_t state_new = {.state = {0, 0}};

    state_new.state[0] |= state.state[0] & 0xF000F000F000F000ULL;
    state_new.state[1] |= state.state[1] & 0xF000F000F000F000ULL;

    state_new.state[0] |= ((state.state[0] & 0x000000000F000F00ULL) << 32) | ((state.state[1] & 0x0F000F0000000000ULL) >> 32);
    state_new.state[1] |= ((state.state[1] & 0x000000000F000F00ULL) << 32) | ((state.state[0] & 0x0F000F0000000000ULL) >> 32);

    state_new.state[0] |= state.state[1] & 0x00F000F000F000F0ULL;
    state_new.state[1] |= state.state[0] & 0x00F000F000F000F0ULL;

    state_new.state[0] |= ((state.state[0] & 0x000F000F00000000ULL) >> 32) | ((state.state[1] & 0x00000000000F000FULL) << 32);
    state_new.state[1] |= ((state.state[1] & 0x000F000F00000000ULL) >> 32) | ((state.state[0] & 0x00000000000F000FULL) << 32);

    return state_new;
}

static void ref_tweak_key_schedule(ref_state_tk_t key, ref_state_tk_t* tweak, uint8_t R) {
    int8_t round;

    if (R == 0) {
        return;
    }

    for (round = 0; round < R; ++round) {
        tweak->state[0] ^= key.state[0];
        tweak->state[1] ^= key.state[1];
        tweak->state[0] ^= kRefRoundConstants[round].state[0];
        tweak->state[1] ^= kRefRoundConstants[round].state[1];

        *tweak = ref_sbox_tk(*tweak);
        *tweak = ref_prince_m(*tweak);

        tweak->state[0] = ref_prince_shift(tweak->state[0]);
        tweak->state[1] = ref_prince_shift(tweak->state[1]);

        *tweak = ref_feistel(*tweak);
        *tweak = ref_tks_shift(*tweak);
    }

    tweak->state[0] ^= key.state[0];
    tweak->state[1] ^= key.state[1];
    tweak->state[0] ^= kRefRoundConstants[R].state[0];
    tweak->state[1] ^= kRefRoundConstants[R].state[1];
}

static void ref_key_expansion(ref_state_t* round_keys, ref_state_tk_t* key, uint8_t nr_keys) {
    round_keys[0].state = key->column_double[1];
    round_keys[1].state = key->column_double[0];
    round_keys[2].state = key->column_double[3];
    round_keys[3].state = key->column_double[2];

    if (nr_keys > 4) round_keys[4].state = round_keys[0].state ^ round_keys[1].state;
    if (nr_keys > 5) round_keys[5].state = round_keys[2].state ^ round_keys[3].state;
    if (nr_keys > 6) round_keys[6].state = round_keys[0].state ^ round_keys[2].state;
    if (nr_keys > 7) round_keys[7].state = round_keys[1].state ^ round_keys[3].state;
    if (nr_keys > 8) round_keys[8].state = round_keys[0].state ^ round_keys[3].state;
    if (nr_keys > 9) round_keys[9].state = round_keys[1].state ^ round_keys[2].state;
}

/* ── test harness ─────────────────────────────────────────────────────── */

static const uint32_t kEdgeCases[4] = {0x00000000u, 0xffffffffu, 0x00000001u, 0x80000000u};

static uint32_t xorshift32(uint32_t* s) {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

/* Derive the complete parent schedule using the independent reference TKS,
   then evaluate its final `rounds` rounds (including final whitening). */
static uint32_t ref_run_suffix(const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                               unsigned int total_rounds, unsigned int rounds,
                               uint32_t plaintext, int decrypt) {
    ref_state_tk_t key = {.state = {0, 0}};
    ref_state_tk_t tweak = {.state = {0, 0}};
    ref_state_t round_keys[10];
    ref_state_t state;
    unsigned int i;

    for (i = 0; i < 8u; ++i) {
        key.state[0] = (key.state[0] << 8) | master_key[i];
    }
    for (i = 8u; i < 16u; ++i) {
        key.state[1] = (key.state[1] << 8) | master_key[i];
    }
    for (i = 16u; i < 24u; ++i) {
        tweak.state[0] = (tweak.state[0] << 8) | master_key[i];
    }
    for (i = 24u; i < 32u; ++i) {
        tweak.state[1] = (tweak.state[1] << 8) | master_key[i];
    }

    ref_tweak_key_schedule(key, &tweak, (uint8_t)total_rounds);
    ref_key_expansion(round_keys, &tweak, (uint8_t)(total_rounds + 1u));

    state.state = plaintext;
    state = decrypt ? ref_dec(state, round_keys + total_rounds - rounds, (uint8_t)rounds)
                     : ref_enc(state, round_keys + total_rounds - rounds, (uint8_t)rounds);
    return state.state;
}

static uint32_t ref_run(const uint8_t master_key[BEANIE_EXACT_KEY_BYTES], unsigned int rounds,
                        uint32_t plaintext, int decrypt) {
    return ref_run_suffix(master_key, rounds, rounds, plaintext, decrypt);
}

static int run_sample(const uint8_t master_key[BEANIE_EXACT_KEY_BYTES], unsigned int rounds,
                      const char* key_label, size_t sample_count, uint32_t* rng_state) {
    beanie_exact_key_t sched;
    size_t sample_index;
    unsigned long long mismatches = 0;

    if (!beanie_exact_init_key(&sched, master_key, rounds)) {
        fprintf(stderr, "key init failed (rounds=%u)\n", rounds);
        return 0;
    }

    for (sample_index = 0; sample_index < sample_count; ++sample_index) {
        uint32_t pt = (sample_index < 4) ? kEdgeCases[sample_index] : xorshift32(rng_state);
        uint32_t ref_ct = ref_run(master_key, rounds, pt, 0);
        uint32_t exact_ct = beanie_exact_encrypt_block(&sched, pt);

        if (ref_ct != exact_ct) {
            if (mismatches < 4) {
                fprintf(stderr, "  ENCRYPT MISMATCH key=%s rounds=%u pt=0x%08x ref=0x%08x exact=0x%08x\n",
                        key_label, rounds, pt, ref_ct, exact_ct);
            }
            mismatches++;
        }

        {
            uint32_t ref_pt2 = ref_run(master_key, rounds, ref_ct, 1);
            uint32_t exact_pt2 = beanie_exact_decrypt_block(&sched, exact_ct);

            if (ref_pt2 != pt || exact_pt2 != pt) {
                if (mismatches < 4) {
                    fprintf(stderr, "  DECRYPT MISMATCH key=%s rounds=%u ct=0x%08x ref_dec=0x%08x exact_dec=0x%08x\n",
                            key_label, rounds, ref_ct, ref_pt2, exact_pt2);
                }
                mismatches++;
            }
        }
    }

    if (mismatches == 0) {
        printf("  PASS  key=%-20s rounds=%u  (%zu enc+dec pairs)\n", key_label, rounds, sample_count);
        return 1;
    }
    fprintf(stderr, "  FAIL  key=%-20s rounds=%u  (%llu mismatches)\n", key_label, rounds, mismatches);
    return 0;
}

static int run_ushape_sample(const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             const uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
                             const char* label, size_t sample_count, uint32_t* rng_state) {
    uint8_t master_fwd[BEANIE_EXACT_KEY_BYTES];
    uint8_t master_bwd[BEANIE_EXACT_KEY_BYTES];
    beanie_exact_ushape_key_t ushape;
    size_t sample_index;
    unsigned long long mismatches = 0;

    memcpy(master_fwd, key_K, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    memcpy(master_fwd + BEANIE_EXACT_TWEAKEY_HALF_BYTES, tweak_T1, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    memcpy(master_bwd, key_K, BEANIE_EXACT_TWEAKEY_HALF_BYTES);
    memcpy(master_bwd + BEANIE_EXACT_TWEAKEY_HALF_BYTES, tweak_T2, BEANIE_EXACT_TWEAKEY_HALF_BYTES);

    if (!beanie_exact_ushape_init_key_window(&ushape, key_K, tweak_T1, tweak_T2,
                                             total_rounds, rounds_r1, rounds_r2)) {
        fprintf(stderr, "ushape key init failed (N=%u, R1=%u, R2=%u)\n", total_rounds, rounds_r1, rounds_r2);
        return 0;
    }

    for (sample_index = 0; sample_index < sample_count; ++sample_index) {
        uint32_t pt = (sample_index < 4) ? kEdgeCases[sample_index] : xorshift32(rng_state);
        uint32_t ref_mid = ref_run_suffix(master_fwd, total_rounds, rounds_r1, pt, 0);
        uint32_t ref_out = ref_run_suffix(master_bwd, total_rounds, rounds_r2, ref_mid, 1);
        uint32_t exact_mid = beanie_exact_ushape_midpoint(&ushape, pt);
        uint32_t exact_out = beanie_exact_ushape_apply(&ushape, pt);

        if (ref_mid != exact_mid || ref_out != exact_out) {
            if (mismatches < 4) {
                fprintf(stderr,
                        "  USHAPE MISMATCH key=%s N=%u R1=%u R2=%u pt=0x%08x "
                        "ref_mid=0x%08x exact_mid=0x%08x ref_out=0x%08x exact_out=0x%08x\n",
                        label, total_rounds, rounds_r1, rounds_r2, pt, ref_mid, exact_mid, ref_out, exact_out);
            }
            mismatches++;
        }
    }

    if (mismatches == 0) {
        printf("  PASS  ushape key=%-20s N=%u R1=%u R2=%u  (%zu pairs)\n", label, total_rounds, rounds_r1, rounds_r2, sample_count);
        return 1;
    }
    fprintf(stderr, "  FAIL  ushape key=%-20s R1=%u R2=%u  (%llu mismatches)\n",
            label, rounds_r1, rounds_r2, mismatches);
    return 0;
}

int main(void) {
    static const uint8_t kKeyZero[BEANIE_EXACT_KEY_BYTES] = {0};
    static const uint8_t kKeyMixed[BEANIE_EXACT_KEY_BYTES] = {
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
        0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22
    };
    static const struct { const uint8_t* key; const char* label; } keys[] = {
        {kKeyZero, "zero"},
        {kKeyMixed, "mixed"},
    };
    static const size_t kSampleCount = 20000;
    unsigned int k;
    unsigned int rounds;
    int all_pass = 1;
    uint32_t rng_state = 0xC0FFEE01u;

    puts("BEANIE cross-validation: upstream reference vs beanie_exact (random sampling)");
    puts("-------------------------------------------------------------------------------");

    for (k = 0; k < 2u; k++) {
        for (rounds = BEANIE_EXACT_MIN_ROUNDS; rounds <= BEANIE_EXACT_MAX_ROUNDS; rounds++) {
            if (!run_sample(keys[k].key, rounds, keys[k].label, kSampleCount, &rng_state)) {
                all_pass = 0;
            }
        }
    }

    /* Bottom-connected U-shape windows of the same parent variant on both
       branches. In particular, 2+3 and 3+2 retain the five-round TKS. */
    puts("-------------------------------------------------------------------------------");
    {
        static const size_t kUshapeSampleCount = 5000;
        static const struct { unsigned int total; unsigned int r1; unsigned int r2; } round_combos[] = {
            {5u, 1u, 1u}, {5u, 1u, 3u}, {5u, 3u, 1u},
            {5u, 2u, 2u}, {5u, 3u, 2u}, {5u, 2u, 3u}, {5u, 5u, 5u},
            {7u, 2u, 3u}, {7u, 3u, 2u}, {7u, 7u, 4u},
            {9u, 3u, 9u}, {9u, 9u, 3u}, {9u, 9u, 9u},
        };
        unsigned int combo;

        for (k = 0; k < 2u; k++) {
            const uint8_t* key_K = keys[k].key;
            const uint8_t* tweak_T1 = keys[k].key + BEANIE_EXACT_TWEAKEY_HALF_BYTES;
            const uint8_t* tweak_T2 = keys[(k + 1u) % 2u].key + BEANIE_EXACT_TWEAKEY_HALF_BYTES;

            for (combo = 0; combo < sizeof(round_combos) / sizeof(round_combos[0]); combo++) {
                if (!run_ushape_sample(key_K, tweak_T1, tweak_T2,
                                       round_combos[combo].total,
                                       round_combos[combo].r1, round_combos[combo].r2,
                                       keys[k].label, kUshapeSampleCount, &rng_state)) {
                    all_pass = 0;
                }
            }
        }
    }

    puts("-------------------------------------------------------------------------------");
    if (all_pass) {
        puts("ALL TESTS PASSED");
    } else {
        puts("SOME TESTS FAILED");
    }
    return all_pass ? 0 : 1;
}
