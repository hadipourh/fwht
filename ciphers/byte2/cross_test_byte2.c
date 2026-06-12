/* Cross-validation: original byte2 reference vs byte2_exact.
   Runs all 65536 plaintexts for every round count and two keys.
   Requires no applecipher.h — types are defined inline here. */

#include "byte2_exact.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ── types normally provided by applecipher.h ─────────────────────────── */
typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef __uint128_t u128;
typedef struct { uint8_t data[8];  } state64;
typedef struct { uint8_t data[16]; } state128;

/* ── original cipher primitives (verbatim from byte2.c) ──────────────── */

static state64 ref_xor64(state64 a, state64 b) {
    state64 res;
    int i;
    for (i = 0; i < 8; i++) res.data[i] = a.data[i] ^ b.data[i];
    return res;
}

static int ref_S(int i, bool inv) {
    if (inv) {
        int S_arr[16] = {2, 6, 10, 14, 0, 11, 4, 15, 3, 8, 12, 7, 1, 9, 5, 13};
        return S_arr[i];
    } else {
        int S_arr[16] = {4, 12, 0, 8, 6, 14, 1, 11, 9, 13, 2, 5, 10, 15, 3, 7};
        return S_arr[i];
    }
}

static state64 ref_sLayer(state64 input, bool inv) {
    state64 out;
    int i;
    for (i = 0; i < 8; i++) {
        if (inv)
            out.data[i] = (uint8_t)(ref_S(input.data[i] / 16, true)  * 16 + ref_S(input.data[i] % 16, true));
        else
            out.data[i] = (uint8_t)(ref_S(input.data[i] / 16, false) * 16 + ref_S(input.data[i] % 16, false));
    }
    return out;
}

static state64 ref_r(state64 input, bool inv) {
    state64 out;
    int i;
    for (i = 0; i < 8; i++) {
        if (inv)
            out.data[i] = (uint8_t)((input.data[i] >> i) + ((input.data[i] << (8 - i)) & 0xff));
        else
            out.data[i] = (uint8_t)(((input.data[i] << i) & 0xff) + (input.data[i] >> (8 - i)));
    }
    return out;
}

static state64 ref_bigR(state64 input) {
    state64 out;
    int R[8] = {6, 5, 2, 7, 4, 1, 0, 3};
    int i;
    for (i = 0; i < 8; i++) out.data[i] = input.data[R[i]];
    return out;
}

static state64 ref_bs(state64 input, bool inv) {
    state64 out;
    int i;
    if (inv)
        for (i = 0; i < 8; i++) out.data[i] = (uint8_t)((171 * input.data[i] + 119) % 256);
    else
        for (i = 0; i < 8; i++) out.data[i] = (uint8_t)((3   * input.data[i] + 155) % 256);
    return out;
}

static state128 ref_runde(state128 input, state64 key, bool inv) {
    state64 left, right, out_right;
    state128 out;
    int i;
    for (i = 0; i < 8; i++) {
        left.data[i]  = input.data[i];
        right.data[i] = input.data[i + 8];
    }
    if (!inv) {
        out_right = ref_bs(ref_xor64(ref_bigR(left),
                                     ref_r(ref_sLayer(ref_xor64(right, key), false), false)),
                           false);
        for (i = 0; i < 8; i++) { out.data[i]     = right.data[i];     }
        for (i = 0; i < 8; i++) { out.data[i + 8] = out_right.data[i]; }
    } else {
        out_right = ref_bigR(ref_xor64(ref_r(ref_sLayer(ref_xor64(left, key), false), false),
                                       ref_bs(right, true)));
        for (i = 0; i < 8; i++) { out.data[i]     = out_right.data[i]; }
        for (i = 0; i < 8; i++) { out.data[i + 8] = left.data[i];      }
    }
    return out;
}

static u16 ref_byte2(u16 p, u128 k, int rounds) {
    state128 state;
    int i;
    memset(state.data, 0, 16);
    state.data[2]  = (uint8_t)(p >> 8);
    state.data[10] = (uint8_t)(p & 0xff);
    for (i = rounds - 1; i >= 0; i--) {
        state64 _k;
        memset(_k.data, 0, 8);
        _k.data[2] = (uint8_t)((k >> (8 * i)) & 0xff);
        state = ref_runde(state, _k, false);
    }
    return (u16)((state.data[2] << 8) + state.data[10]);
}

static u16 ref_byte2_dec(u16 p, u128 k, int rounds) {
    state128 state;
    int i;
    memset(state.data, 0, 16);
    state.data[2]  = (uint8_t)(p >> 8);
    state.data[10] = (uint8_t)(p & 0xff);
    for (i = 0; i < rounds; i++) {
        state64 _k;
        memset(_k.data, 0, 8);
        _k.data[2] = (uint8_t)((k >> (8 * i)) & 0xff);
        state = ref_runde(state, _k, true);
    }
    return (u16)((state.data[2] << 8) + state.data[10]);
}

/* ── test harness ─────────────────────────────────────────────────────── */

static int run_exhaustive(u128 ref_key, uint64_t exact_key_le64,
                          unsigned int rounds, const char* key_label) {
    byte2_exact_key_t sched;
    uint32_t pt;
    unsigned long long mismatches = 0;

    if (!byte2_exact_init_key_le64(&sched, exact_key_le64, rounds)) {
        fprintf(stderr, "key init failed (rounds=%u)\n", rounds);
        return 0;
    }

    for (pt = 0; pt < 65536u; pt++) {
        u16 ref_ct  = ref_byte2    ((u16)pt, ref_key, (int)rounds);
        u16 exact_ct = byte2_exact_encrypt_block(&sched, (uint16_t)pt);
        if (ref_ct != exact_ct) {
            if (mismatches < 4) {
                fprintf(stderr,
                        "  ENCRYPT MISMATCH key=%s rounds=%u pt=0x%04x "
                        "ref=0x%04x exact=0x%04x\n",
                        key_label, rounds, pt, ref_ct, exact_ct);
            }
            mismatches++;
        }

        u16 ref_pt2   = ref_byte2_dec((u16)ref_ct,  ref_key, (int)rounds);
        u16 exact_pt2 = byte2_exact_decrypt_block(&sched, exact_ct);
        if (ref_pt2 != (u16)pt || exact_pt2 != (uint16_t)pt) {
            if (mismatches < 4) {
                fprintf(stderr,
                        "  DECRYPT MISMATCH key=%s rounds=%u ct=0x%04x "
                        "ref_dec=0x%04x exact_dec=0x%04x\n",
                        key_label, rounds, ref_ct, ref_pt2, exact_pt2);
            }
            mismatches++;
        }
    }

    if (mismatches == 0) {
        printf("  PASS  key=%-20s rounds=%u  (65536 enc+dec pairs)\n",
               key_label, rounds);
        return 1;
    }
    fprintf(stderr, "  FAIL  key=%-20s rounds=%u  (%llu mismatches)\n",
            key_label, rounds, mismatches);
    return 0;
}

int main(void) {
    /* Two independent test keys */
    static const struct { u128 ref; uint64_t exact; const char* label; } keys[] = {
        { (u128)UINT64_C(0x0102030405060708), UINT64_C(0x0102030405060708), "0x0102030405060708" },
        { (u128)UINT64_C(0xdeadbeefcafebabe), UINT64_C(0xdeadbeefcafebabe), "0xdeadbeefcafebabe" },
    };
    unsigned int k, rounds;
    int all_pass = 1;

    puts("byte2 cross-validation: reference vs byte2_exact (all 65536 plaintexts)");
    puts("-------------------------------------------------------------------------");

    for (k = 0; k < 2u; k++) {
        for (rounds = 1u; rounds <= BYTE2_EXACT_MAX_ROUNDS; rounds++) {
            if (!run_exhaustive(keys[k].ref, keys[k].exact, rounds, keys[k].label))
                all_pass = 0;
        }
    }

    puts("-------------------------------------------------------------------------");
    if (all_pass)
        puts("ALL TESTS PASSED");
    else
        puts("SOME TESTS FAILED");
    return all_pass ? 0 : 1;
}
