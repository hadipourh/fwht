#include "beanie_exact.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint64_t hi;
    uint64_t lo;
} beanie_exact_u128_t;

static const double kBeanieExactNormalization = 1.0 / 4294967296.0;

static const uint8_t kBeanieExactSBox[16] = {0, 4, 2, 11, 10, 12, 9, 8, 5, 15, 13, 3, 7, 1, 6, 14};
static const uint8_t kBeanieExactSBoxInv[16] = {0, 13, 2, 11, 1, 8, 14, 12, 7, 6, 4, 3, 5, 10, 15, 9};

static unsigned int beanie_exact_lowest_set_bit_index(uint32_t value);

/* The tweak-key schedule uses one round constant per round plus a final
   whitening constant; the high 64 bits of every constant are zero. */
static const beanie_exact_u128_t kBeanieExactRC[BEANIE_EXACT_MAX_ROUND_KEYS] = {
    {UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x13198a2e03707344)},
    {UINT64_C(0x0000000000000000), UINT64_C(0xa4093822299f31d0)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x082efa98ec4e6c89)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x452821e638d01377)},
    {UINT64_C(0x0000000000000000), UINT64_C(0xbe5466cf34e90c6c)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x7ef84f78fd955cb1)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x85840851f1ac43aa)},
    {UINT64_C(0x0000000000000000), UINT64_C(0xc882d32f25323c54)},
    {UINT64_C(0x0000000000000000), UINT64_C(0x64a51195e0e3610d)}
};

/* ---- 32-bit datapath primitives (S-box, ShiftRows-style nibble shuffle,
   GF(2^4) MDS MixColumns) ------------------------------------------------ */

static uint32_t beanie_exact_sbox(uint32_t state) {
    uint32_t out = 0u;
    unsigned int i;

    for (i = 0u; i < 8u; ++i) {
        out |= (uint32_t)kBeanieExactSBox[(state >> (4u * i)) & 0xFu] << (4u * i);
    }
    return out;
}

static uint32_t beanie_exact_sbox_inv(uint32_t state) {
    uint32_t out = 0u;
    unsigned int i;

    for (i = 0u; i < 8u; ++i) {
        out |= (uint32_t)kBeanieExactSBoxInv[(state >> (4u * i)) & 0xFu] << (4u * i);
    }
    return out;
}

static uint32_t beanie_exact_shift_rows(uint32_t state) {
    uint32_t shifted = state & 0xf0f0f0f0u;

    shifted |= (state & 0x0f0f0000u) >> 16u;
    shifted |= (state & 0x00000f0fu) << 16u;
    return shifted;
}

static uint8_t beanie_exact_gf16_xtime(uint8_t x) {
    return (uint8_t)(0xFu & ((unsigned int)(x << 1) ^ (((unsigned int)(x >> 3) & 1u) * 0x3u)));
}

static uint8_t beanie_exact_gf16_mul(uint8_t x, uint8_t y) {
    return (uint8_t)((((unsigned int)y & 1u) * x)
        ^ ((((unsigned int)y >> 1) & 1u) * beanie_exact_gf16_xtime(x))
        ^ ((((unsigned int)y >> 2) & 1u) * beanie_exact_gf16_xtime(beanie_exact_gf16_xtime(x)))
        ^ ((((unsigned int)y >> 3) & 1u) * beanie_exact_gf16_xtime(beanie_exact_gf16_xtime(beanie_exact_gf16_xtime(x)))));
}

static uint16_t beanie_exact_mix_one_column(uint16_t column) {
    const uint8_t c0 = (uint8_t)((column >> 12) & 0xFu);
    const uint8_t c1 = (uint8_t)((column >> 8) & 0xFu);
    const uint8_t c2 = (uint8_t)((column >> 4) & 0xFu);
    const uint8_t c3 = (uint8_t)(column & 0xFu);
    const uint8_t o0 = (uint8_t)(beanie_exact_gf16_mul(c0, 0x2u) ^ beanie_exact_gf16_mul(c1, 0x1u)
        ^ beanie_exact_gf16_mul(c2, 0x1u) ^ beanie_exact_gf16_mul(c3, 0x9u));
    const uint8_t o1 = (uint8_t)(beanie_exact_gf16_mul(c0, 0x1u) ^ beanie_exact_gf16_mul(c1, 0x4u)
        ^ beanie_exact_gf16_mul(c2, 0xFu) ^ beanie_exact_gf16_mul(c3, 0x1u));
    const uint8_t o2 = (uint8_t)(beanie_exact_gf16_mul(c0, 0xDu) ^ beanie_exact_gf16_mul(c1, 0x9u)
        ^ beanie_exact_gf16_mul(c2, 0x4u) ^ beanie_exact_gf16_mul(c3, 0x1u));
    const uint8_t o3 = (uint8_t)(beanie_exact_gf16_mul(c0, 0x1u) ^ beanie_exact_gf16_mul(c1, 0xDu)
        ^ beanie_exact_gf16_mul(c2, 0x1u) ^ beanie_exact_gf16_mul(c3, 0x2u));

    return (uint16_t)(((uint16_t)o0 << 12) | ((uint16_t)o1 << 8) | ((uint16_t)o2 << 4) | (uint16_t)o3);
}

static uint32_t beanie_exact_mix_columns(uint32_t state) {
    const uint16_t hi = beanie_exact_mix_one_column((uint16_t)(state >> 16));
    const uint16_t lo = beanie_exact_mix_one_column((uint16_t)(state & 0xFFFFu));

    return ((uint32_t)hi << 16) | (uint32_t)lo;
}

/* ---- 128-bit tweak-key schedule (PRINCE/TWEAKEY-style) ---------------- */

static uint64_t beanie_exact_sbox_nibbles64(uint64_t state) {
    uint64_t out = 0u;
    unsigned int i;

    for (i = 0u; i < 16u; ++i) {
        out |= (uint64_t)kBeanieExactSBox[(state >> (4u * i)) & 0xFu] << (4u * i);
    }
    return out;
}

static uint16_t beanie_exact_prince_m0(uint16_t column) {
    const unsigned int c0 = (column >> 12) & 0xFu;
    const unsigned int c1 = (column >> 8) & 0xFu;
    const unsigned int c2 = (column >> 4) & 0xFu;
    const unsigned int c3 = column & 0xFu;

    return (uint16_t)((((c0 & 0x7u) ^ (c1 & 0xBu) ^ (c2 & 0xDu) ^ (c3 & 0xEu)) << 12)
                     | (((c0 & 0xBu) ^ (c1 & 0xDu) ^ (c2 & 0xEu) ^ (c3 & 0x7u)) << 8)
                     | (((c0 & 0xDu) ^ (c1 & 0xEu) ^ (c2 & 0x7u) ^ (c3 & 0xBu)) << 4)
                     | ((c0 & 0xEu) ^ (c1 & 0x7u) ^ (c2 & 0xBu) ^ (c3 & 0xDu)));
}

static uint16_t beanie_exact_prince_m1(uint16_t column) {
    const unsigned int c0 = (column >> 12) & 0xFu;
    const unsigned int c1 = (column >> 8) & 0xFu;
    const unsigned int c2 = (column >> 4) & 0xFu;
    const unsigned int c3 = column & 0xFu;

    return (uint16_t)((((c0 & 0xBu) ^ (c1 & 0xDu) ^ (c2 & 0xEu) ^ (c3 & 0x7u)) << 12)
                     | (((c0 & 0xDu) ^ (c1 & 0xEu) ^ (c2 & 0x7u) ^ (c3 & 0xBu)) << 8)
                     | (((c0 & 0xEu) ^ (c1 & 0x7u) ^ (c2 & 0xBu) ^ (c3 & 0xDu)) << 4)
                     | ((c0 & 0x7u) ^ (c1 & 0xBu) ^ (c2 & 0xDu) ^ (c3 & 0xEu)));
}

/* Each 64-bit half is four 16-bit columns; the outer two use M0, the inner
   two use M1 (mirrors the reference implementation's column[0..3]/[4..7]). */
static uint64_t beanie_exact_prince_m_half(uint64_t half) {
    const uint16_t top    = beanie_exact_prince_m0((uint16_t)(half >> 48));
    const uint16_t upper  = beanie_exact_prince_m1((uint16_t)(half >> 32));
    const uint16_t lower  = beanie_exact_prince_m1((uint16_t)(half >> 16));
    const uint16_t bottom = beanie_exact_prince_m0((uint16_t)half);

    return ((uint64_t)top << 48) | ((uint64_t)upper << 32) | ((uint64_t)lower << 16) | (uint64_t)bottom;
}

static uint64_t beanie_exact_prince_shift(uint64_t state) {
    uint64_t shifted = state & UINT64_C(0xF000F000F000F000);
    unsigned int i;

    for (i = 1u; i < 4u; ++i) {
        const uint64_t row = state & (UINT64_C(0xF000F000F000F000) >> (4u * i));
        shifted |= (row << (i * 16u)) | (row >> (64u - i * 16u));
    }
    return shifted;
}

static void beanie_exact_feistel(uint64_t* hi, uint64_t* lo) {
    const uint32_t w0 = (uint32_t)(*hi >> 32);
    const uint32_t w1 = (uint32_t)(*hi & 0xFFFFFFFFu);
    const uint32_t w2 = (uint32_t)(*lo >> 32);
    const uint32_t w3 = (uint32_t)(*lo & 0xFFFFFFFFu);

    *hi = ((uint64_t)(w0 ^ w1) << 32) | (uint64_t)w2;
    *lo = ((uint64_t)(w2 ^ w3) << 32) | (uint64_t)w0;
}

static void beanie_exact_tks_shift(uint64_t* hi, uint64_t* lo) {
    const uint64_t old_hi = *hi;
    const uint64_t old_lo = *lo;
    uint64_t new_hi = old_hi & UINT64_C(0xF000F000F000F000);
    uint64_t new_lo = old_lo & UINT64_C(0xF000F000F000F000);

    new_hi |= ((old_hi & UINT64_C(0x000000000F000F00)) << 32) | ((old_lo & UINT64_C(0x0F000F0000000000)) >> 32);
    new_lo |= ((old_lo & UINT64_C(0x000000000F000F00)) << 32) | ((old_hi & UINT64_C(0x0F000F0000000000)) >> 32);

    new_hi |= old_lo & UINT64_C(0x00F000F000F000F0);
    new_lo |= old_hi & UINT64_C(0x00F000F000F000F0);

    new_hi |= ((old_hi & UINT64_C(0x000F000F00000000)) >> 32) | ((old_lo & UINT64_C(0x00000000000F000F)) << 32);
    new_lo |= ((old_lo & UINT64_C(0x000F000F00000000)) >> 32) | ((old_hi & UINT64_C(0x00000000000F000F)) << 32);

    *hi = new_hi;
    *lo = new_lo;
}

static void beanie_exact_run_tks(uint64_t key_hi, uint64_t key_lo,
                                  uint64_t* tweak_hi, uint64_t* tweak_lo,
                                  unsigned int rounds) {
    uint64_t hi = *tweak_hi;
    uint64_t lo = *tweak_lo;
    unsigned int round;

    for (round = 0u; round < rounds; ++round) {
        hi ^= key_hi;
        lo ^= key_lo;
        hi ^= kBeanieExactRC[round].hi;
        lo ^= kBeanieExactRC[round].lo;

        hi = beanie_exact_sbox_nibbles64(hi);
        lo = beanie_exact_sbox_nibbles64(lo);

        hi = beanie_exact_prince_m_half(hi);
        lo = beanie_exact_prince_m_half(lo);

        hi = beanie_exact_prince_shift(hi);
        lo = beanie_exact_prince_shift(lo);

        beanie_exact_feistel(&hi, &lo);
        beanie_exact_tks_shift(&hi, &lo);
    }

    hi ^= key_hi;
    lo ^= key_lo;
    hi ^= kBeanieExactRC[rounds].hi;
    lo ^= kBeanieExactRC[rounds].lo;

    *tweak_hi = hi;
    *tweak_lo = lo;
}

static void beanie_exact_key_expansion(uint64_t tweak_hi, uint64_t tweak_lo,
                                        uint32_t* round_keys, unsigned int key_count) {
    const uint32_t w0 = (uint32_t)(tweak_hi >> 32);
    const uint32_t w1 = (uint32_t)(tweak_hi & 0xFFFFFFFFu);
    const uint32_t w2 = (uint32_t)(tweak_lo >> 32);
    const uint32_t w3 = (uint32_t)(tweak_lo & 0xFFFFFFFFu);

    if (key_count > 0u) round_keys[0] = w0;
    if (key_count > 1u) round_keys[1] = w1;
    if (key_count > 2u) round_keys[2] = w2;
    if (key_count > 3u) round_keys[3] = w3;
    if (key_count > 4u) round_keys[4] = round_keys[0] ^ round_keys[1];
    if (key_count > 5u) round_keys[5] = round_keys[2] ^ round_keys[3];
    if (key_count > 6u) round_keys[6] = round_keys[0] ^ round_keys[2];
    if (key_count > 7u) round_keys[7] = round_keys[1] ^ round_keys[3];
    if (key_count > 8u) round_keys[8] = round_keys[0] ^ round_keys[3];
    if (key_count > 9u) round_keys[9] = round_keys[1] ^ round_keys[2];
}

static void beanie_exact_load_u128_be(const uint8_t bytes[16], uint64_t* hi, uint64_t* lo) {
    uint64_t h = 0u;
    uint64_t l = 0u;
    unsigned int i;

    for (i = 0u; i < 8u; ++i) {
        h = (h << 8) | bytes[i];
    }
    for (i = 8u; i < 16u; ++i) {
        l = (l << 8) | bytes[i];
    }
    *hi = h;
    *lo = l;
}

/* ---- datapath rounds --------------------------------------------------- */

static uint32_t beanie_exact_encrypt_with_keys(const uint32_t* round_keys,
                                                unsigned int rounds,
                                                int has_final_round,
                                                uint32_t plaintext) {
    uint32_t state = plaintext;
    unsigned int round;

    if (!has_final_round) {
        for (round = 0u; round < rounds; ++round) {
            state ^= round_keys[round];
            state = beanie_exact_sbox(state);
            state = beanie_exact_shift_rows(state);
            state = beanie_exact_mix_columns(state);
        }
        return state;
    }

    for (round = 0u; round < rounds - 1u; ++round) {
        state ^= round_keys[round];
        state = beanie_exact_sbox(state);
        state = beanie_exact_shift_rows(state);
        state = beanie_exact_mix_columns(state);
    }

    state ^= round_keys[rounds - 1u];
    state = beanie_exact_sbox(state);
    state = beanie_exact_shift_rows(state);
    state ^= round_keys[rounds];

    return state;
}

static uint32_t beanie_exact_decrypt_with_keys(const uint32_t* round_keys,
                                                unsigned int rounds,
                                                int has_final_round,
                                                uint32_t ciphertext) {
    uint32_t state = ciphertext;
    int round;

    if (!has_final_round) {
        for (round = (int)rounds - 1; round >= 0; --round) {
            state = beanie_exact_mix_columns(state);
            state = beanie_exact_shift_rows(state);
            state = beanie_exact_sbox_inv(state);
            state ^= round_keys[round];
        }
        return state;
    }

    state ^= round_keys[rounds];
    state = beanie_exact_shift_rows(state);
    state = beanie_exact_sbox_inv(state);
    state ^= round_keys[rounds - 1u];

    for (round = (int)rounds - 2; round >= 0; --round) {
        /* MixColumns and the nibble shuffle are both involutions, so the
           forward primitives are reused unchanged when decrypting. */
        state = beanie_exact_mix_columns(state);
        state = beanie_exact_shift_rows(state);
        state = beanie_exact_sbox_inv(state);
        state ^= round_keys[round];
    }

    return state;
}

static fwht_status_t beanie_exact_validate_schedule(const beanie_exact_key_t* schedule) {
    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    if (!beanie_exact_rounds_supported(schedule->rounds)) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    if (schedule->has_final_round != 0 && schedule->has_final_round != 1) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_exact_validate_full_length(size_t length) {
    const size_t domain_size = beanie_exact_domain_size();

    if (domain_size == 0u || length != domain_size) {
        return FWHT_ERROR_INVALID_SIZE;
    }
    return FWHT_SUCCESS;
}

static fwht_status_t beanie_exact_transform_and_normalize(fwht_context_t* ctx,
                                                           double* spectrum,
                                                           size_t spectrum_length) {
    fwht_status_t status;
    long long index;

    status = (ctx != NULL)
        ? fwht_transform_f64(ctx, spectrum, spectrum_length)
        : fwht_f64(spectrum, spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (spectrum_length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)spectrum_length; ++index) {
        spectrum[(size_t)index] *= kBeanieExactNormalization;
    }
    return FWHT_SUCCESS;
}

int beanie_exact_rounds_supported(unsigned int rounds) {
    return rounds >= BEANIE_EXACT_MIN_ROUNDS && rounds <= BEANIE_EXACT_MAX_ROUNDS;
}

int beanie_exact_init_key_kt(beanie_exact_key_t* schedule,
                             const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             const uint8_t tweak_T[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                             unsigned int rounds) {
    uint64_t key_hi;
    uint64_t key_lo;
    uint64_t tweak_hi;
    uint64_t tweak_lo;

    if (schedule == NULL || key_K == NULL || tweak_T == NULL || !beanie_exact_rounds_supported(rounds)) {
        return 0;
    }

    beanie_exact_load_u128_be(key_K, &key_hi, &key_lo);
    beanie_exact_load_u128_be(tweak_T, &tweak_hi, &tweak_lo);

    beanie_exact_run_tks(key_hi, key_lo, &tweak_hi, &tweak_lo, rounds);

    memset(schedule, 0, sizeof(*schedule));
    schedule->rounds = rounds;
    schedule->has_final_round = 1;
    beanie_exact_key_expansion(tweak_hi, tweak_lo, schedule->round_keys, rounds + 1u);

    return 1;
}

int beanie_exact_init_key(beanie_exact_key_t* schedule,
                          const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                          unsigned int rounds) {
    if (master_key == NULL) {
        return 0;
    }
    return beanie_exact_init_key_kt(schedule,
                                    master_key,
                                    master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                                    rounds);
}

int beanie_exact_init_key_window_kt(beanie_exact_key_t* schedule,
                                    const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                    const uint8_t tweak_T[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                    unsigned int total_rounds,
                                    unsigned int start_round,
                                    unsigned int rounds) {
    beanie_exact_key_t full_schedule;
    const int has_final_round = start_round + rounds == total_rounds;
    const unsigned int key_count = rounds + (has_final_round ? 1u : 0u);

    if (schedule == NULL || key_K == NULL || tweak_T == NULL ||
        !beanie_exact_rounds_supported(total_rounds) || rounds == 0u || rounds > total_rounds ||
        start_round > total_rounds - rounds ||
        !beanie_exact_init_key_kt(&full_schedule, key_K, tweak_T, total_rounds)) {
        return 0;
    }

    memset(schedule, 0, sizeof(*schedule));
    schedule->rounds = rounds;
    schedule->has_final_round = has_final_round;
    memcpy(schedule->round_keys,
           full_schedule.round_keys + start_round,
           key_count * sizeof(schedule->round_keys[0]));
    return 1;
}

int beanie_exact_init_key_window(beanie_exact_key_t* schedule,
                                 const uint8_t master_key[BEANIE_EXACT_KEY_BYTES],
                                 unsigned int total_rounds,
                                 unsigned int start_round,
                                 unsigned int rounds) {
    if (master_key == NULL) {
        return 0;
    }
    return beanie_exact_init_key_window_kt(schedule,
                                           master_key,
                                           master_key + BEANIE_EXACT_TWEAKEY_HALF_BYTES,
                                           total_rounds,
                                           start_round,
                                           rounds);
}

uint32_t beanie_exact_encrypt_block(const beanie_exact_key_t* schedule, uint32_t plaintext) {
    if (schedule == NULL || !beanie_exact_rounds_supported(schedule->rounds)) {
        return 0u;
    }
    return beanie_exact_encrypt_with_keys(schedule->round_keys,
                                          schedule->rounds,
                                          schedule->has_final_round,
                                          plaintext);
}

uint32_t beanie_exact_decrypt_block(const beanie_exact_key_t* schedule, uint32_t ciphertext) {
    if (schedule == NULL || !beanie_exact_rounds_supported(schedule->rounds)) {
        return 0u;
    }
    return beanie_exact_decrypt_with_keys(schedule->round_keys,
                                          schedule->rounds,
                                          schedule->has_final_round,
                                          ciphertext);
}

static fwht_status_t beanie_exact_ushape_validate_schedule(const beanie_exact_ushape_key_t* schedule) {
    fwht_status_t status;

    if (schedule == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_schedule(&schedule->forward);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_validate_schedule(&schedule->backward);
}

int beanie_exact_ushape_init_key(beanie_exact_ushape_key_t* schedule,
                                 const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 const uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                 unsigned int rounds_r1,
                                 unsigned int rounds_r2) {
    return beanie_exact_ushape_init_key_window(schedule, key_K, tweak_T1, tweak_T2,
                                               BEANIE_EXACT_DEFAULT_TOTAL_ROUNDS,
                                               rounds_r1, rounds_r2);
}

int beanie_exact_ushape_init_key_window(beanie_exact_ushape_key_t* schedule,
                                        const uint8_t key_K[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        const uint8_t tweak_T1[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        const uint8_t tweak_T2[BEANIE_EXACT_TWEAKEY_HALF_BYTES],
                                        unsigned int total_rounds,
                                        unsigned int rounds_r1,
                                        unsigned int rounds_r2) {
    beanie_exact_ushape_key_t result;

    if (schedule == NULL || key_K == NULL || tweak_T1 == NULL || tweak_T2 == NULL ||
        !beanie_exact_rounds_supported(total_rounds) ||
        rounds_r1 == 0u || rounds_r1 > total_rounds ||
        rounds_r2 == 0u || rounds_r2 > total_rounds) {
        return 0;
    }
    if (!beanie_exact_init_key_window_kt(&result.forward, key_K, tweak_T1,
                                         total_rounds, total_rounds - rounds_r1, rounds_r1)) {
        return 0;
    }
    if (!beanie_exact_init_key_window_kt(&result.backward, key_K, tweak_T2,
                                         total_rounds, total_rounds - rounds_r2, rounds_r2)) {
        return 0;
    }
    *schedule = result;
    return 1;
}

uint32_t beanie_exact_ushape_midpoint(const beanie_exact_ushape_key_t* schedule, uint32_t plaintext) {
    if (schedule == NULL) {
        return 0u;
    }
    return beanie_exact_encrypt_block(&schedule->forward, plaintext);
}

uint32_t beanie_exact_ushape_apply(const beanie_exact_ushape_key_t* schedule, uint32_t plaintext) {
    if (schedule == NULL) {
        return 0u;
    }
    return beanie_exact_decrypt_block(&schedule->backward, beanie_exact_encrypt_block(&schedule->forward, plaintext));
}

fwht_status_t beanie_exact_ushape_cube_output_xor(const beanie_exact_ushape_key_t* schedule,
                                                   uint32_t cube_base,
                                                   uint32_t cube_mask,
                                                   uint32_t* out_output_xor) {
    fwht_status_t status;
    uint32_t free_bits[BEANIE_EXACT_BLOCK_BITS];
    uint32_t remaining_mask = cube_mask;
    uint32_t output_xor = 0u;
    unsigned int cube_dimension = 0u;
    uint64_t cube_size;

    if (out_output_xor == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_ushape_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if ((cube_base & cube_mask) != 0u) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }

    while (remaining_mask != 0u) {
        free_bits[cube_dimension++] = remaining_mask & (~remaining_mask + 1u);
        remaining_mask &= remaining_mask - 1u;
    }
    cube_size = UINT64_C(1) << cube_dimension;

#ifdef _OPENMP
    if (cube_size >= UINT64_C(1) << 16u) {
        #pragma omp parallel
        {
            const unsigned int thread_index = (unsigned int)omp_get_thread_num();
            const unsigned int thread_count = (unsigned int)omp_get_num_threads();
            const uint64_t start = cube_size * thread_index / thread_count;
            const uint64_t end = cube_size * (thread_index + 1u) / thread_count;
            uint64_t gray_code = start ^ (start >> 1u);
            uint32_t plaintext = cube_base;
            uint32_t partial_output_xor = 0u;

            while (gray_code != 0u) {
                const unsigned int bit_index = beanie_exact_lowest_set_bit_index((uint32_t)gray_code);

                plaintext ^= free_bits[bit_index];
                gray_code &= gray_code - 1u;
            }
            for (uint64_t cube_index = start; cube_index < end; ++cube_index) {
                partial_output_xor ^= beanie_exact_ushape_apply(schedule, plaintext);
                if (cube_index + 1u < end) {
                    const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                    const unsigned int bit_index = beanie_exact_lowest_set_bit_index(
                        (uint32_t)((cube_index ^ (cube_index >> 1u)) ^ next_gray_code));

                    plaintext ^= free_bits[bit_index];
                }
            }

            #pragma omp critical
            output_xor ^= partial_output_xor;
        }
    } else
#endif
    {
        uint64_t gray_code = 0u;
        uint32_t plaintext = cube_base;
        uint64_t cube_index;

        for (cube_index = 0u; cube_index < cube_size; ++cube_index) {
            output_xor ^= beanie_exact_ushape_apply(schedule, plaintext);
            if (cube_index + 1u < cube_size) {
                const uint64_t next_gray_code = (cube_index + 1u) ^ ((cube_index + 1u) >> 1u);
                const unsigned int bit_index = beanie_exact_lowest_set_bit_index(
                    (uint32_t)(gray_code ^ next_gray_code));

                plaintext ^= free_bits[bit_index];
                gray_code = next_gray_code;
            }
        }
    }

    *out_output_xor = output_xor;
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_ushape_cube_output_histogram(const beanie_exact_ushape_key_t* schedule,
                                                         uint32_t cube_base,
                                                         uint32_t cube_mask,
                                                         double* histogram,
                                                         size_t histogram_length) {
    fwht_status_t status;
    const uint64_t cube_size = UINT64_C(1) << beanie_exact_hamming_weight(cube_mask);
    long long cube_index;

    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_ushape_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    status = beanie_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS || (cube_base & cube_mask) != 0u) {
        return status == FWHT_SUCCESS ? FWHT_ERROR_INVALID_ARGUMENT : status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (cube_size >= UINT64_C(1) << 16u)
#endif
    for (cube_index = 0; cube_index < (long long)cube_size; ++cube_index) {
        uint64_t subset = (uint64_t)cube_index;
        uint32_t remaining_mask = cube_mask;
        uint32_t plaintext = cube_base;

        while (remaining_mask != 0u) {
            const uint32_t free_bit = remaining_mask & (~remaining_mask + 1u);

            if ((subset & UINT64_C(1)) != 0u) {
                plaintext |= free_bit;
            }
            subset >>= 1u;
            remaining_mask &= remaining_mask - 1u;
        }

#ifdef _OPENMP
        #pragma omp atomic update
#endif
        histogram[beanie_exact_ushape_apply(schedule, plaintext)] += 1.0;
    }
    return FWHT_SUCCESS;
}

void beanie_exact_ushape_invert(const beanie_exact_ushape_key_t* schedule,
                                beanie_exact_ushape_key_t* inverted) {
    if (schedule == NULL || inverted == NULL) {
        return;
    }
    if (inverted == schedule) {
        const beanie_exact_key_t tmp = inverted->forward;
        inverted->forward = inverted->backward;
        inverted->backward = tmp;
        return;
    }
    inverted->forward = schedule->backward;
    inverted->backward = schedule->forward;
}

unsigned int beanie_exact_hamming_weight(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcount(value);
#else
    unsigned int weight = 0u;
    while (value != 0u) {
        value &= value - 1u;
        ++weight;
    }
    return weight;
#endif
}

int beanie_exact_has_hamming_weight_one_or_two(uint32_t value) {
    const unsigned int weight = beanie_exact_hamming_weight(value);
    return weight == 1u || weight == 2u;
}

size_t beanie_exact_hamming_weight_one_two_count(void) {
    return 32u + (32u * 31u) / 2u;
}

size_t beanie_exact_enumerate_hamming_weight_one_two(uint32_t* out_values, size_t capacity) {
    size_t index = 0u;
    unsigned int first_bit;
    unsigned int second_bit;

    for (first_bit = 0u; first_bit < BEANIE_EXACT_BLOCK_BITS; ++first_bit) {
        if (out_values != NULL && index < capacity) {
            out_values[index] = UINT32_C(1) << first_bit;
        }
        ++index;
    }

    for (first_bit = 0u; first_bit < BEANIE_EXACT_BLOCK_BITS; ++first_bit) {
        for (second_bit = first_bit + 1u; second_bit < BEANIE_EXACT_BLOCK_BITS; ++second_bit) {
            if (out_values != NULL && index < capacity) {
                out_values[index] = (UINT32_C(1) << first_bit) | (UINT32_C(1) << second_bit);
            }
            ++index;
        }
    }

    return index;
}

size_t beanie_exact_domain_size(void) {
    if (sizeof(size_t) < sizeof(uint64_t)) {
        return 0u;
    }
    return ((size_t)1u) << BEANIE_EXACT_BLOCK_BITS;
}

size_t beanie_exact_required_codebook_bytes(void) {
    const size_t domain_size = beanie_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(uint32_t)) {
        return 0u;
    }
    return domain_size * sizeof(uint32_t);
}

size_t beanie_exact_required_spectrum_bytes(void) {
    const size_t domain_size = beanie_exact_domain_size();

    if (domain_size == 0u || domain_size > SIZE_MAX / sizeof(double)) {
        return 0u;
    }
    return domain_size * sizeof(double);
}

size_t beanie_exact_gpu_auxiliary_metadata_bytes(size_t selector_count) {
    const size_t domain_size = beanie_exact_domain_size();
    const size_t zero_words = (domain_size + 63u) / 64u;
    const size_t bytes_per_selector = 2u * domain_size + zero_words * sizeof(uint64_t);

    if (domain_size == 0u || selector_count > SIZE_MAX / bytes_per_selector) {
        return 0u;
    }
    return selector_count * bytes_per_selector;
}

size_t beanie_exact_gpu_auxiliary_reduction_bytes(size_t v2_top_k) {
    const size_t candidates_per_rank =
        (size_t)BEANIE_EXACT_GPU_AUX_REDUCTION_BLOCKS + 1u;
    size_t candidate_count;
    if (v2_top_k == 0u || v2_top_k > SIZE_MAX / candidates_per_rank) {
        return 0u;
    }
    candidate_count = v2_top_k * candidates_per_rank;
    if (candidate_count > SIZE_MAX / BEANIE_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES ||
        v2_top_k > (SIZE_MAX - candidate_count *
            BEANIE_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES) / sizeof(uint32_t)) {
        return 0u;
    }
    return candidate_count * BEANIE_EXACT_GPU_AUX_REDUCTION_CANDIDATE_BYTES +
        v2_top_k * sizeof(uint32_t);
}

static unsigned int beanie_exact_lowest_set_bit_index(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_ctz(value);
#else
    unsigned int index = 0u;
    while ((value & 1u) == 0u) {
        value >>= 1u;
        ++index;
    }
    return index;
#endif
}

static uint64_t beanie_exact_expand_zero_bit(uint64_t compressed_value, unsigned int zero_bit_index) {
    const uint64_t lower_mask = (zero_bit_index == 0u)
        ? 0u
        : ((UINT64_C(1) << zero_bit_index) - 1u);
    const uint64_t lower = compressed_value & lower_mask;
    const uint64_t upper = compressed_value & ~lower_mask;

    return lower | (upper << 1u);
}

fwht_status_t beanie_exact_build_forward_codebook(const beanie_exact_key_t* schedule,
                                                  uint32_t* codebook,
                                                  size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = beanie_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_build_inverse_codebook(const beanie_exact_key_t* schedule,
                                                  uint32_t* codebook,
                                                  size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = beanie_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_ushape_build_codebook(const beanie_exact_ushape_key_t* schedule,
                                                uint32_t* codebook,
                                                size_t codebook_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_ushape_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (codebook == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(codebook_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (codebook_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)codebook_length; ++value) {
        codebook[(size_t)value] = beanie_exact_ushape_apply(schedule, (uint32_t)(uint64_t)value);
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_ushape_fill_truth_table(const beanie_exact_ushape_key_t* schedule,
                                                   uint32_t mask,
                                                   const uint32_t* codebook,
                                                   double* truth_table,
                                                   size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_ushape_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = (codebook != NULL)
            ? codebook[(size_t)value]
            : beanie_exact_ushape_apply(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (beanie_exact_hamming_weight(output & mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_ushape_linear_spectrum(const beanie_exact_ushape_key_t* schedule,
                                                  uint32_t mask,
                                                  const uint32_t* codebook,
                                                  fwht_context_t* ctx,
                                                  double* spectrum,
                                                  size_t spectrum_length) {
    fwht_status_t status = beanie_exact_ushape_fill_truth_table(schedule, mask, codebook,
                                                                spectrum, spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t beanie_exact_ushape_fill_dl_output_histogram(const beanie_exact_ushape_key_t* schedule,
                                                           uint32_t input_difference,
                                                           const uint32_t* codebook,
                                                           double* histogram,
                                                           size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = beanie_exact_ushape_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = beanie_exact_lowest_set_bit_index(input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = beanie_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)input_difference;
            uint32_t left;
            uint32_t right;
            uint32_t derivative;

            left = (codebook != NULL)
                ? codebook[(size_t)value]
                : beanie_exact_ushape_apply(schedule, (uint32_t)value);
            right = (codebook != NULL)
                ? codebook[(size_t)paired]
                : beanie_exact_ushape_apply(schedule, (uint32_t)paired);
            derivative = left ^ right;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_ushape_dl_spectrum(const beanie_exact_ushape_key_t* schedule,
                                              uint32_t input_difference,
                                              const uint32_t* codebook,
                                              fwht_context_t* ctx,
                                              double* spectrum,
                                              size_t spectrum_length) {
    fwht_status_t status = beanie_exact_ushape_fill_dl_output_histogram(schedule, input_difference, codebook,
                                                                        spectrum, spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t beanie_exact_fill_linear_input_truth_table(const beanie_exact_key_t* schedule,
                                                         uint32_t output_mask,
                                                         const uint32_t* forward_codebook,
                                                         double* truth_table,
                                                         size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t output = (forward_codebook != NULL)
            ? forward_codebook[(size_t)value]
            : beanie_exact_encrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (beanie_exact_hamming_weight(output & output_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_fill_linear_output_truth_table(const beanie_exact_key_t* schedule,
                                                          uint32_t input_mask,
                                                          const uint32_t* inverse_codebook,
                                                          double* truth_table,
                                                          size_t truth_table_length) {
    fwht_status_t status;
    long long value;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (truth_table == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(truth_table_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (truth_table_length >= (size_t)(1u << 20))
#endif
    for (value = 0; value < (long long)truth_table_length; ++value) {
        const uint32_t input = (inverse_codebook != NULL)
            ? inverse_codebook[(size_t)value]
            : beanie_exact_decrypt_block(schedule, (uint32_t)(uint64_t)value);

        truth_table[(size_t)value] = (beanie_exact_hamming_weight(input & input_mask) & 1u) ? -1.0 : 1.0;
    }
    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_linear_input_spectrum_from_output_mask(const beanie_exact_key_t* schedule,
                                                                  uint32_t output_mask,
                                                                  const uint32_t* forward_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = beanie_exact_fill_linear_input_truth_table(schedule,
                                                                       output_mask,
                                                                       forward_codebook,
                                                                       spectrum,
                                                                       spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t beanie_exact_linear_output_spectrum_from_input_mask(const beanie_exact_key_t* schedule,
                                                                  uint32_t input_mask,
                                                                  const uint32_t* inverse_codebook,
                                                                  fwht_context_t* ctx,
                                                                  double* spectrum,
                                                                  size_t spectrum_length) {
    fwht_status_t status = beanie_exact_fill_linear_output_truth_table(schedule,
                                                                        input_mask,
                                                                        inverse_codebook,
                                                                        spectrum,
                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t beanie_exact_fill_dl_output_histogram_from_input_difference(const beanie_exact_key_t* schedule,
                                                                            uint32_t input_difference,
                                                                            const uint32_t* forward_codebook,
                                                                            double* histogram,
                                                                            size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (input_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = beanie_exact_lowest_set_bit_index(input_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = beanie_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)input_difference;
            uint32_t left;
            uint32_t right;
            uint32_t derivative;

            left = (forward_codebook != NULL)
                ? forward_codebook[(size_t)value]
                : beanie_exact_encrypt_block(schedule, (uint32_t)value);
            right = (forward_codebook != NULL)
                ? forward_codebook[(size_t)paired]
                : beanie_exact_encrypt_block(schedule, (uint32_t)paired);
            derivative = left ^ right;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_fill_dl_input_histogram_from_output_difference(const beanie_exact_key_t* schedule,
                                                                            uint32_t output_difference,
                                                                            const uint32_t* inverse_codebook,
                                                                            double* histogram,
                                                                            size_t histogram_length) {
    fwht_status_t status;
    const uint64_t domain_length = (uint64_t)histogram_length;

    status = beanie_exact_validate_schedule(schedule);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    if (histogram == NULL) {
        return FWHT_ERROR_NULL_POINTER;
    }
    status = beanie_exact_validate_full_length(histogram_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }

    memset(histogram, 0, histogram_length * sizeof(*histogram));
    if (output_difference == 0u) {
        histogram[0] = (double)domain_length;
        return FWHT_SUCCESS;
    }

    {
        const unsigned int split_bit = beanie_exact_lowest_set_bit_index(output_difference);
        const long long pair_count = (long long)(domain_length >> 1u);
        long long pair_index;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (pair_count >= (long long)(1u << 20))
#endif
        for (pair_index = 0; pair_index < pair_count; ++pair_index) {
            const uint64_t value = beanie_exact_expand_zero_bit((uint64_t)pair_index, split_bit);
            const uint64_t paired = value ^ (uint64_t)output_difference;
            uint32_t left;
            uint32_t right;
            uint32_t derivative;

            left = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)value]
                : beanie_exact_decrypt_block(schedule, (uint32_t)value);
            right = (inverse_codebook != NULL)
                ? inverse_codebook[(size_t)paired]
                : beanie_exact_decrypt_block(schedule, (uint32_t)paired);
            derivative = left ^ right;

#ifdef _OPENMP
            #pragma omp atomic update
#endif
            histogram[(size_t)derivative] += 2.0;
        }
    }

    return FWHT_SUCCESS;
}

fwht_status_t beanie_exact_dl_output_spectrum_from_input_difference(const beanie_exact_key_t* schedule,
                                                                     uint32_t input_difference,
                                                                     const uint32_t* forward_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length) {
    fwht_status_t status = beanie_exact_fill_dl_output_histogram_from_input_difference(schedule,
                                                                                        input_difference,
                                                                                        forward_codebook,
                                                                                        spectrum,
                                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

fwht_status_t beanie_exact_dl_input_spectrum_from_output_difference(const beanie_exact_key_t* schedule,
                                                                     uint32_t output_difference,
                                                                     const uint32_t* inverse_codebook,
                                                                     fwht_context_t* ctx,
                                                                     double* spectrum,
                                                                     size_t spectrum_length) {
    fwht_status_t status = beanie_exact_fill_dl_input_histogram_from_output_difference(schedule,
                                                                                        output_difference,
                                                                                        inverse_codebook,
                                                                                        spectrum,
                                                                                        spectrum_length);
    if (status != FWHT_SUCCESS) {
        return status;
    }
    return beanie_exact_transform_and_normalize(ctx, spectrum, spectrum_length);
}

void beanie_exact_accumulate_squared_values(double* sum_squared,
                                            const double* values,
                                            size_t length) {
    long long index;

    if (sum_squared == NULL || values == NULL) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        const double value = values[(size_t)index];
        sum_squared[(size_t)index] += value * value;
    }
}

void beanie_exact_finish_rms(double* out_rms,
                             const double* sum_squared,
                             size_t length,
                             size_t key_count) {
    long long index;

    if (out_rms == NULL || sum_squared == NULL || key_count == 0u) {
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (length >= (size_t)(1u << 20))
#endif
    for (index = 0; index < (long long)length; ++index) {
        out_rms[(size_t)index] = sqrt(sum_squared[(size_t)index] / (double)key_count);
    }
}

#ifdef USE_CUDA
extern beanie_exact_gpu_context_t* fwhtc_beanie_gpu_context_create(size_t spectrum_length,
                                                                   size_t max_chunk_size,
                                                                   size_t max_top_k,
                                                                   int gpu_device);
extern void fwhtc_beanie_gpu_context_destroy(beanie_exact_gpu_context_t* ctx);
extern fwht_status_t fwhtc_beanie_gpu_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_beanie_gpu_dl_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_beanie_gpu_dl_pinned_coefficients(beanie_exact_gpu_context_t* ctx,
                                                             unsigned int rounds,
                                                             const uint8_t* master_keys,
                                                             size_t key_count,
                                                             uint32_t input_difference,
                                                             uint32_t output_mask,
                                                             double* out_values,
                                                             double* out_rms,
                                                             int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_ushape_linear_pinned_correlations(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_ushape_dl_pinned_coefficients(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_dl_output_spectrum_from_input_difference(
    const beanie_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_dl_window_topk(
    const beanie_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_ushape_dl_window_topk(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device);
extern fwht_status_t fwhtc_beanie_gpu_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_beanie_gpu_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries);
extern fwht_status_t fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t*, unsigned int, unsigned int, unsigned int, const uint8_t*, const uint8_t*,
    size_t, int, const uint32_t*, size_t, size_t, beanie_exact_top_entry_t*);
extern fwht_status_t fwhtc_beanie_gpu_ushape_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t*, unsigned int, unsigned int, unsigned int, const uint8_t*, const uint8_t*,
    size_t, int, const uint32_t*, size_t, size_t, beanie_exact_top_entry_t*);
extern fwht_status_t fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t*, unsigned int, unsigned int, unsigned int, const uint8_t*, const uint8_t*,
    size_t, const uint32_t*, size_t, size_t, beanie_exact_top_entry_t*);
extern fwht_status_t fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t*, unsigned int, unsigned int, unsigned int, const uint8_t*, const uint8_t*,
    size_t, int, const uint32_t*, size_t, size_t, beanie_exact_top_entry_t*, uint64_t*,
    size_t, size_t, beanie_exact_aux_v2_entry_t*, size_t*);
extern fwht_status_t fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t*, unsigned int, unsigned int, unsigned int, const uint8_t*, const uint8_t*,
    size_t, const uint32_t*, size_t, size_t, beanie_exact_top_entry_t*, uint64_t*,
    size_t, size_t, beanie_exact_aux_v2_entry_t*, size_t*);
extern fwht_status_t fwhtc_beanie_gpu_ushape_cube_divisibility(
    const beanie_exact_ushape_key_t*, size_t, uint32_t, uint32_t, int, int,
    uint8_t*, uint8_t*, uint64_t*, size_t, uint32_t*, int);
extern fwht_status_t fwhtc_beanie_gpu_ushape_cube_output_xor(
    const beanie_exact_ushape_key_t*, uint32_t, uint32_t, uint32_t*, int);
extern fwht_status_t fwhtc_beanie_gpu_auxiliary_chunk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    int use_codebook,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts);
extern fwht_status_t fwht_beanie_ushape_gpu_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule,
    uint32_t cube_base,
    uint32_t cube_mask,
    uint32_t* out_output_xor,
    int gpu_device);
extern fwht_status_t fwht_beanie_ushape_gpu_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device);
#endif

fwht_status_t beanie_exact_ushape_gpu_cube_output_xor(const beanie_exact_ushape_key_t* schedule,
                                                       uint32_t cube_base,
                                                       uint32_t cube_mask,
                                                       uint32_t* out_output_xor,
                                                       int gpu_device) {
#ifdef USE_CUDA
    return fwht_beanie_ushape_gpu_cube_output_xor(schedule,
                                                   cube_base,
                                                   cube_mask,
                                                   out_output_xor,
                                                   gpu_device);
#else
    (void)schedule;
    (void)cube_base;
    (void)cube_mask;
    (void)out_output_xor;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_ushape_gpu_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t cube_base,
    uint32_t cube_mask,
    int track_count_v2,
    int track_zero_counts,
    uint8_t* out_min_count_v2,
    uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors,
    size_t zero_count_survivor_words,
    uint32_t* out_output_xors,
    int gpu_device) {
#ifdef USE_CUDA
    return fwht_beanie_ushape_gpu_cube_divisibility(schedules,
                                                     key_count,
                                                     cube_base,
                                                     cube_mask,
                                                     track_count_v2,
                                                     track_zero_counts,
                                                     out_min_count_v2,
                                                     out_key_count_at_min_v2,
                                                     out_zero_count_survivors,
                                                     zero_count_survivor_words,
                                                     out_output_xors,
                                                     gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)cube_base;
    (void)cube_mask;
    (void)track_count_v2;
    (void)track_zero_counts;
    (void)out_min_count_v2;
    (void)out_key_count_at_min_v2;
    (void)out_zero_count_survivors;
    (void)zero_count_survivor_words;
    (void)out_output_xors;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_dl_output_spectrum_from_input_difference(
    const beanie_exact_key_t* schedule,
    uint32_t input_difference,
    int use_codebook,
    double* spectrum,
    size_t spectrum_length,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_dl_output_spectrum_from_input_difference(schedule,
                                                                     input_difference,
                                                                     use_codebook,
                                                                     spectrum,
                                                                     spectrum_length,
                                                                     gpu_device);
#else
    (void)schedule;
    (void)input_difference;
    (void)use_codebook;
    (void)spectrum;
    (void)spectrum_length;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_dl_window_topk(
    const beanie_exact_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    int use_codebook,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_dl_window_topk(schedules,
                                          key_count,
                                          input_difference,
                                          use_codebook,
                                          discovery_mode,
                                          top_k,
                                          out_top_entries,
                                          gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)input_difference;
    (void)use_codebook;
    (void)discovery_mode;
    (void)top_k;
    (void)out_top_entries;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_dl_window_topk(
    const beanie_exact_ushape_key_t* schedules,
    size_t key_count,
    uint32_t input_difference,
    beanie_exact_discovery_mode_t discovery_mode,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_dl_window_topk(schedules,
                                                 key_count,
                                                 input_difference,
                                                 discovery_mode,
                                                 top_k,
                                                 out_top_entries,
                                                 gpu_device);
#else
    (void)schedules;
    (void)key_count;
    (void)input_difference;
    (void)discovery_mode;
    (void)top_k;
    (void)out_top_entries;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

beanie_exact_gpu_context_t* beanie_exact_gpu_context_create(size_t spectrum_length,
                                                             size_t max_chunk_size,
                                                             size_t max_top_k,
                                                             int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_context_create(spectrum_length, max_chunk_size, max_top_k, gpu_device);
#else
    (void)spectrum_length;
    (void)max_chunk_size;
    (void)max_top_k;
    (void)gpu_device;
    return NULL;
#endif
}

void beanie_exact_gpu_context_destroy(beanie_exact_gpu_context_t* ctx) {
#ifdef USE_CUDA
    fwhtc_beanie_gpu_context_destroy(ctx);
#else
    (void)ctx;
#endif
}

fwht_status_t beanie_exact_gpu_linear_sweep_chunk_topk(beanie_exact_gpu_context_t* ctx,
                                                        unsigned int rounds,
                                                        const uint8_t* master_keys,
                                                        size_t key_count,
                                                        int fixed_input_side,
                                                        const uint32_t* fixed_masks,
                                                        size_t mask_count,
                                                        int use_codebook,
                                                        size_t top_k,
                                                        beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_linear_sweep_chunk_topk(ctx,
                                                   rounds,
                                                   master_keys,
                                                   key_count,
                                                   fixed_input_side,
                                                   fixed_masks,
                                                   mask_count,
                                                   use_codebook,
                                                   top_k,
                                                   out_top_entries);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)fixed_input_side;
    (void)fixed_masks;
    (void)mask_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_dl_sweep_chunk_topk(beanie_exact_gpu_context_t* ctx,
                                                    unsigned int rounds,
                                                    const uint8_t* master_keys,
                                                    size_t key_count,
                                                    const uint32_t* input_differences,
                                                    size_t difference_count,
                                                    int use_codebook,
                                                    size_t top_k,
                                                    beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_dl_sweep_chunk_topk(ctx,
                                               rounds,
                                               master_keys,
                                               key_count,
                                               input_differences,
                                               difference_count,
                                               use_codebook,
                                               top_k,
                                               out_top_entries);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_differences;
    (void)difference_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_linear_discovery_chunk_stable(beanie_exact_gpu_context_t* ctx,
                                                              unsigned int rounds,
                                                              const uint8_t* master_keys,
                                                              size_t key_count,
                                                              int fixed_input_side,
                                                              const uint32_t* fixed_masks,
                                                              size_t mask_count,
                                                              int use_codebook,
                                                              size_t top_k,
                                                              beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_linear_discovery_chunk_stable(ctx,
                                                         rounds,
                                                         master_keys,
                                                         key_count,
                                                         fixed_input_side,
                                                         fixed_masks,
                                                         mask_count,
                                                         use_codebook,
                                                         top_k,
                                                         out_top_entries);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)fixed_input_side;
    (void)fixed_masks;
    (void)mask_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_dl_discovery_chunk_stable(beanie_exact_gpu_context_t* ctx,
                                                          unsigned int rounds,
                                                          const uint8_t* master_keys,
                                                          size_t key_count,
                                                          const uint32_t* input_differences,
                                                          size_t difference_count,
                                                          int use_codebook,
                                                          size_t top_k,
                                                          beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_dl_discovery_chunk_stable(ctx,
                                                     rounds,
                                                     master_keys,
                                                     key_count,
                                                     input_differences,
                                                     difference_count,
                                                     use_codebook,
                                                     top_k,
                                                     out_top_entries);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_differences;
    (void)difference_count;
    (void)use_codebook;
    (void)top_k;
    (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_linear_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx, unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
    const uint8_t* master_keys, const uint8_t* tweak_T2s, size_t key_count,
    int fixed_input_side, const uint32_t* fixed_masks, size_t mask_count, size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count, fixed_input_side,
        fixed_masks, mask_count, top_k, out_top_entries);
#else
    (void)ctx; (void)total_rounds; (void)rounds_r1; (void)rounds_r2; (void)master_keys; (void)tweak_T2s;
    (void)key_count; (void)fixed_input_side; (void)fixed_masks; (void)mask_count;
    (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_linear_sweep_chunk_topk(
    beanie_exact_gpu_context_t* ctx, unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
    const uint8_t* master_keys, const uint8_t* tweak_T2s, size_t key_count,
    int fixed_input_side, const uint32_t* fixed_masks, size_t mask_count, size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_linear_sweep_chunk_topk(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count, fixed_input_side,
        fixed_masks, mask_count, top_k, out_top_entries);
#else
    (void)ctx; (void)total_rounds; (void)rounds_r1; (void)rounds_r2; (void)master_keys; (void)tweak_T2s;
    (void)key_count; (void)fixed_input_side; (void)fixed_masks; (void)mask_count;
    (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_dl_discovery_chunk_stable(
    beanie_exact_gpu_context_t* ctx, unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
    const uint8_t* master_keys, const uint8_t* tweak_T2s, size_t key_count,
    const uint32_t* input_differences, size_t difference_count, size_t top_k,
    beanie_exact_top_entry_t* out_top_entries) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        input_differences, difference_count, top_k, out_top_entries);
#else
    (void)ctx; (void)total_rounds; (void)rounds_r1; (void)rounds_r2; (void)master_keys; (void)tweak_T2s;
    (void)key_count; (void)input_differences; (void)difference_count;
    (void)top_k; (void)out_top_entries;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx, unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
    const uint8_t* master_keys, const uint8_t* tweak_T2s, size_t key_count,
    int fixed_input_side, const uint32_t* fixed_masks, size_t mask_count, size_t top_k,
    beanie_exact_top_entry_t* out_top_entries, uint64_t* out_zero_survivors,
    size_t zero_words_per_selector, size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries, size_t* out_v2_counts) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_linear_discovery_chunk_stable_auxiliary(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count, fixed_input_side,
        fixed_masks, mask_count, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries, out_v2_counts);
#else
    (void)ctx; (void)total_rounds; (void)rounds_r1; (void)rounds_r2; (void)master_keys; (void)tweak_T2s;
    (void)key_count; (void)fixed_input_side; (void)fixed_masks; (void)mask_count;
    (void)top_k; (void)out_top_entries; (void)out_zero_survivors;
    (void)zero_words_per_selector; (void)v2_top_k; (void)out_v2_entries; (void)out_v2_counts;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx, unsigned int total_rounds, unsigned int rounds_r1, unsigned int rounds_r2,
    const uint8_t* master_keys, const uint8_t* tweak_T2s, size_t key_count,
    const uint32_t* input_differences, size_t difference_count, size_t top_k,
    beanie_exact_top_entry_t* out_top_entries, uint64_t* out_zero_survivors,
    size_t zero_words_per_selector, size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries, size_t* out_v2_counts) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_dl_discovery_chunk_stable_auxiliary(
        ctx, total_rounds, rounds_r1, rounds_r2, master_keys, tweak_T2s, key_count,
        input_differences, difference_count, top_k, out_top_entries, out_zero_survivors,
        zero_words_per_selector, v2_top_k, out_v2_entries, out_v2_counts);
#else
    (void)ctx; (void)total_rounds; (void)rounds_r1; (void)rounds_r2; (void)master_keys; (void)tweak_T2s;
    (void)key_count; (void)input_differences; (void)difference_count;
    (void)top_k; (void)out_top_entries; (void)out_zero_survivors;
    (void)zero_words_per_selector; (void)v2_top_k; (void)out_v2_entries; (void)out_v2_counts;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_cube_divisibility(
    const beanie_exact_ushape_key_t* schedules, size_t key_count,
    uint32_t cube_base, uint32_t cube_mask, int track_count_v2, int track_zero_counts,
    uint8_t* out_min_count_v2, uint8_t* out_key_count_at_min_v2,
    uint64_t* out_zero_count_survivors, size_t zero_count_survivor_words,
    uint32_t* out_output_xors, int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_cube_divisibility(
        schedules, key_count, cube_base, cube_mask, track_count_v2, track_zero_counts,
        out_min_count_v2, out_key_count_at_min_v2, out_zero_count_survivors,
        zero_count_survivor_words, out_output_xors, gpu_device);
#else
    (void)schedules; (void)key_count; (void)cube_base; (void)cube_mask;
    (void)track_count_v2; (void)track_zero_counts; (void)out_min_count_v2;
    (void)out_key_count_at_min_v2; (void)out_zero_count_survivors;
    (void)zero_count_survivor_words; (void)out_output_xors; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_cube_output_xor(
    const beanie_exact_ushape_key_t* schedule, uint32_t cube_base, uint32_t cube_mask,
    uint32_t* out_output_xor, int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_cube_output_xor(
        schedule, cube_base, cube_mask, out_output_xor, gpu_device);
#else
    (void)schedule; (void)cube_base; (void)cube_mask; (void)out_output_xor; (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

static fwht_status_t beanie_exact_gpu_auxiliary_chunk(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* selectors,
    size_t selector_count,
    int use_codebook,
    size_t top_k,
    int differential_linear,
    int primary_mode,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_auxiliary_chunk(ctx,
                                           rounds,
                                           master_keys,
                                           key_count,
                                           fixed_input_side,
                                           selectors,
                                           selector_count,
                                           use_codebook,
                                           top_k,
                                           differential_linear,
                                           primary_mode,
                                           out_top_entries,
                                           out_zero_survivors,
                                           zero_words_per_selector,
                                           v2_top_k,
                                           out_v2_entries,
                                           out_v2_counts);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)fixed_input_side;
    (void)selectors;
    (void)selector_count;
    (void)use_codebook;
    (void)top_k;
    (void)differential_linear;
    (void)primary_mode;
    (void)out_top_entries;
    (void)out_zero_survivors;
    (void)zero_words_per_selector;
    (void)v2_top_k;
    (void)out_v2_entries;
    (void)out_v2_counts;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_linear_sweep_chunk_topk_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_exact_gpu_auxiliary_chunk(ctx, rounds, master_keys, key_count, fixed_input_side,
                                             fixed_masks, mask_count, use_codebook, top_k, 0, 0,
                                             out_top_entries, out_zero_survivors,
                                             zero_words_per_selector, v2_top_k,
                                             out_v2_entries, out_v2_counts);
}

fwht_status_t beanie_exact_gpu_dl_sweep_chunk_topk_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_exact_gpu_auxiliary_chunk(ctx, rounds, master_keys, key_count, 0,
                                             input_differences, difference_count, use_codebook,
                                             top_k, 1, 0, out_top_entries, out_zero_survivors,
                                             zero_words_per_selector, v2_top_k,
                                             out_v2_entries, out_v2_counts);
}

fwht_status_t beanie_exact_gpu_linear_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    int fixed_input_side,
    const uint32_t* fixed_masks,
    size_t mask_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_exact_gpu_auxiliary_chunk(ctx, rounds, master_keys, key_count, fixed_input_side,
                                             fixed_masks, mask_count, use_codebook, top_k, 0, 1,
                                             out_top_entries, out_zero_survivors,
                                             zero_words_per_selector, v2_top_k,
                                             out_v2_entries, out_v2_counts);
}

fwht_status_t beanie_exact_gpu_dl_discovery_chunk_stable_auxiliary(
    beanie_exact_gpu_context_t* ctx,
    unsigned int rounds,
    const uint8_t* master_keys,
    size_t key_count,
    const uint32_t* input_differences,
    size_t difference_count,
    int use_codebook,
    size_t top_k,
    beanie_exact_top_entry_t* out_top_entries,
    uint64_t* out_zero_survivors,
    size_t zero_words_per_selector,
    size_t v2_top_k,
    beanie_exact_aux_v2_entry_t* out_v2_entries,
    size_t* out_v2_counts) {
    return beanie_exact_gpu_auxiliary_chunk(ctx, rounds, master_keys, key_count, 0,
                                             input_differences, difference_count, use_codebook,
                                             top_k, 1, 1, out_top_entries, out_zero_survivors,
                                             zero_words_per_selector, v2_top_k,
                                             out_v2_entries, out_v2_counts);
}

fwht_status_t beanie_exact_gpu_dl_pinned_coefficients(beanie_exact_gpu_context_t* ctx,
                                                       unsigned int rounds,
                                                       const uint8_t* master_keys,
                                                       size_t key_count,
                                                       uint32_t input_difference,
                                                       uint32_t output_mask,
                                                       double* out_values,
                                                       double* out_rms,
                                                       int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_dl_pinned_coefficients(ctx,
                                                  rounds,
                                                  master_keys,
                                                  key_count,
                                                  input_difference,
                                                  output_mask,
                                                  out_values,
                                                  out_rms,
                                                  gpu_device);
#else
    (void)ctx;
    (void)rounds;
    (void)master_keys;
    (void)key_count;
    (void)input_difference;
    (void)output_mask;
    (void)out_values;
    (void)out_rms;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_linear_pinned_correlations(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_mask,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_linear_pinned_correlations(
        ctx, total_rounds, rounds_r1, rounds_r2, key_tweak_samples, key_count, input_mask,
        output_mask, out_values, out_rms, gpu_device);
#else
    (void)ctx;
    (void)total_rounds;
    (void)rounds_r1;
    (void)rounds_r2;
    (void)key_tweak_samples;
    (void)key_count;
    (void)input_mask;
    (void)output_mask;
    (void)out_values;
    (void)out_rms;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}

fwht_status_t beanie_exact_gpu_ushape_dl_pinned_coefficients(
    beanie_exact_gpu_context_t* ctx,
    unsigned int total_rounds,
    unsigned int rounds_r1,
    unsigned int rounds_r2,
    const uint8_t* key_tweak_samples,
    size_t key_count,
    uint32_t input_difference,
    uint32_t output_mask,
    double* out_values,
    double* out_rms,
    int gpu_device) {
#ifdef USE_CUDA
    return fwhtc_beanie_gpu_ushape_dl_pinned_coefficients(
        ctx, total_rounds, rounds_r1, rounds_r2, key_tweak_samples, key_count, input_difference,
        output_mask, out_values, out_rms, gpu_device);
#else
    (void)ctx;
    (void)total_rounds;
    (void)rounds_r1;
    (void)rounds_r2;
    (void)key_tweak_samples;
    (void)key_count;
    (void)input_difference;
    (void)output_mask;
    (void)out_values;
    (void)out_rms;
    (void)gpu_device;
    return FWHT_ERROR_BACKEND_UNAVAILABLE;
#endif
}
