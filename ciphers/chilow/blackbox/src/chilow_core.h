#ifndef CHILOW_CORE_H
#define CHILOW_CORE_H

#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>

/*
 * Shared ChiLow core routines used by both the CUDA DLCT implementation and
 * the portable host self-test. The logic mirrors the reference implementation
 * in code/gpu/chilow/chilow.c, but is packaged into reusable functions and
 * structures that can execute on the CPU and GPU.
 */

#ifdef __CUDACC__
#define CHILOW_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define CHILOW_HOST_DEVICE static inline
#endif

#define CHILOW_NUM_ROUNDS 8
#define CHILOW_MASK_32  0xFFFFFFFFULL
#define CHILOW_MASK_40  0xFFFFFFFFFFULL
#define CHILOW_MASK_63  0x7FFFFFFFFFFFFFFFULL
#define CHILOW_MASK_21  0x1FFFFFULL
#define CHILOW_MASK_19  0x7FFFFULL
#define CHILOW_MASK_17  0x1FFFFULL
#define CHILOW_MASK_15  0x7FFFULL
#define CHILOW_MASK_33  0x1FFFFFFFFULL
#define CHILOW_MASK_31  0x7FFFFFFFULL
#define CHILOW_MASK_64  0xFFFFFFFFFFFFFFFFULL

typedef struct {
    uint64_t lo;
    uint64_t hi;
} ChilowU128;

typedef struct {
    uint32_t matrix32_state[32];
    uint32_t matrix32_prf[32];
    uint64_t matrix40[40];
    uint64_t matrix64[64];
    ChilowU128 matrix128[128];
    uint64_t round_constants32[CHILOW_NUM_ROUNDS];
    uint64_t round_constants40[CHILOW_NUM_ROUNDS];
} ChilowTables;

typedef enum {
    CHILOW_ROUND_COMPLETE = 0,  /* R full rounds used in cryptanalysis (integral, DLCT) */
    CHILOW_ROUND_HALF     = 1,  /* R rounds where the final linear layer is omitted */
    CHILOW_ROUND_SPEC     = 2   /* Full specification (final round without diffusion) */
} ChilowRoundMode;

/* -------------------------------------------------------------------------- */
/* Utility helpers                                                            */
/* -------------------------------------------------------------------------- */

CHILOW_HOST_DEVICE int chilow_popcount32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}

CHILOW_HOST_DEVICE int chilow_popcount64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

CHILOW_HOST_DEVICE uint64_t chilow_rotr(uint64_t value, int shift, int width) {
    if (width == 0) {
        return 0ULL;
    }
    uint64_t mask = (width == 64) ? CHILOW_MASK_64 : ((1ULL << width) - 1ULL);
    value &= mask;
    shift %= width;
    return ((value >> shift) | (value << (width - shift))) & mask;
}

CHILOW_HOST_DEVICE uint64_t chilow_rotl(uint64_t value, int shift, int width) {
    if (width == 0) {
        return 0ULL;
    }
    uint64_t mask = (width == 64) ? CHILOW_MASK_64 : ((1ULL << width) - 1ULL);
    value &= mask;
    shift %= width;
    return ((value << shift) | (value >> (width - shift))) & mask;
}

CHILOW_HOST_DEVICE ChilowU128 chilow_make_key(uint64_t key_hi, uint64_t key_lo) {
    ChilowU128 key;
    key.lo = key_lo;
    key.hi = key_hi;
    return key;
}

/* -------------------------------------------------------------------------- */
/* Chi / ChiChi transforms                                                     */
/* -------------------------------------------------------------------------- */

CHILOW_HOST_DEVICE uint64_t chilow_chi(uint64_t input, uint64_t mask, int width) {
    uint64_t rot1 = chilow_rotr(input, 1, width) & mask;
    uint64_t rot2 = chilow_rotr(input, 2, width) & mask;
    return (input ^ ((~rot1) & rot2)) & mask;
}

CHILOW_HOST_DEVICE uint64_t chilow_chichi(uint64_t input,
                                          uint64_t small_mask,
                                          uint64_t large_mask,
                                          int split_pos) {
    uint64_t lower_part = input & small_mask;
    uint64_t upper_part = (input >> (split_pos - 1)) & large_mask;

    uint64_t transformed_lower = chilow_chi(lower_part, small_mask, split_pos - 1);
    uint64_t transformed_upper = chilow_chi(upper_part, large_mask, split_pos + 1);

    uint64_t linear_mix = 0ULL;
    linear_mix |= (((input >> split_pos) ^ (input >> (split_pos - 3))) & 1ULL) << (split_pos - 3);
    linear_mix |= (((input >> (split_pos - 1)) ^ (input >> (split_pos - 2))) & 1ULL) << (split_pos - 2);
    linear_mix |= (((input >> (split_pos - 3)) ^ (input >> (split_pos - 1)) ^ (input >> split_pos)) & 1ULL) << (split_pos - 1);
    linear_mix |= (((input >> split_pos) ^ (input >> (split_pos - 2))) & 1ULL) << split_pos;

    return ((transformed_upper << (split_pos - 1)) | transformed_lower) ^ linear_mix;
}

typedef struct {
    uint32_t *chi_inverse_15;
    uint32_t *chi_inverse_17;
    uint32_t *chi_inverse_19;
    uint32_t *chi_inverse_21;
} ChilowInverseTables;

static inline void chilow_release_inverse_tables(ChilowInverseTables *tables) {
    if (tables == NULL) {
        return;
    }
    free(tables->chi_inverse_15);
    free(tables->chi_inverse_17);
    free(tables->chi_inverse_19);
    free(tables->chi_inverse_21);
    tables->chi_inverse_15 = NULL;
    tables->chi_inverse_17 = NULL;
    tables->chi_inverse_19 = NULL;
    tables->chi_inverse_21 = NULL;
}

static inline int chilow_build_chi_inverse_table(uint32_t *inverse_table, unsigned int width) {
    const uint32_t count = UINT32_C(1) << width;
    const uint64_t mask = (UINT64_C(1) << width) - UINT64_C(1);
    uint32_t input;

    if (inverse_table == NULL || width == 0u || width >= 32u) {
        return 0;
    }
    for (input = 0u; input < count; ++input) {
        inverse_table[input] = UINT32_MAX;
    }
    for (input = 0u; input < count; ++input) {
        const uint32_t output = (uint32_t)chilow_chi(input, mask, (int)width);

        if (inverse_table[output] != UINT32_MAX) {
            return 0;
        }
        inverse_table[output] = input;
    }
    for (input = 0u; input < count; ++input) {
        if (inverse_table[input] == UINT32_MAX) {
            return 0;
        }
    }
    return 1;
}

static inline int chilow_init_inverse_tables(ChilowInverseTables *tables) {
    if (tables == NULL) {
        return 0;
    }
    tables->chi_inverse_15 = NULL;
    tables->chi_inverse_17 = NULL;
    tables->chi_inverse_19 = NULL;
    tables->chi_inverse_21 = NULL;

    tables->chi_inverse_15 = (uint32_t *)malloc((UINT32_C(1) << 15u) * sizeof(uint32_t));
    tables->chi_inverse_17 = (uint32_t *)malloc((UINT32_C(1) << 17u) * sizeof(uint32_t));
    tables->chi_inverse_19 = (uint32_t *)malloc((UINT32_C(1) << 19u) * sizeof(uint32_t));
    tables->chi_inverse_21 = (uint32_t *)malloc((UINT32_C(1) << 21u) * sizeof(uint32_t));
    if (tables->chi_inverse_15 == NULL || tables->chi_inverse_17 == NULL ||
        tables->chi_inverse_19 == NULL || tables->chi_inverse_21 == NULL ||
        !chilow_build_chi_inverse_table(tables->chi_inverse_15, 15u) ||
        !chilow_build_chi_inverse_table(tables->chi_inverse_17, 17u) ||
        !chilow_build_chi_inverse_table(tables->chi_inverse_19, 19u) ||
        !chilow_build_chi_inverse_table(tables->chi_inverse_21, 21u)) {
        chilow_release_inverse_tables(tables);
        return 0;
    }
    return 1;
}

static inline uint64_t chilow_chichi_inverse(const ChilowInverseTables *tables,
                                              uint64_t output,
                                              unsigned int split_pos) {
    uint64_t unmixed;
    const uint32_t *lower_inverse;
    const uint32_t *upper_inverse;
    const uint64_t lower_mask = (UINT64_C(1) << (split_pos - 1u)) - UINT64_C(1);
    const uint64_t state_mask = (UINT64_C(1) << (2u * split_pos)) - UINT64_C(1);
    const uint64_t small_mask = split_pos == 16u ? CHILOW_MASK_15 : CHILOW_MASK_19;
    const uint64_t large_mask = split_pos == 16u ? CHILOW_MASK_17 : CHILOW_MASK_21;
    unsigned int bridge;

    if (tables == NULL || (split_pos != 16u && split_pos != 20u)) {
        return 0u;
    }
    lower_inverse = split_pos == 16u ? tables->chi_inverse_15 : tables->chi_inverse_19;
    upper_inverse = split_pos == 16u ? tables->chi_inverse_17 : tables->chi_inverse_21;
    output &= state_mask;

    /* The feed-forward layer occupies four bits, so its exact inverse has 16 candidates. */
    for (bridge = 0u; bridge < 16u; ++bridge) {
        const uint64_t lambda = ((uint64_t)(bridge & 1u) << (split_pos - 3u)) ^
                                ((uint64_t)((bridge >> 1u) & 1u) << (split_pos - 2u)) ^
                                ((uint64_t)((bridge >> 2u) & 1u) << (split_pos - 1u)) ^
                                ((uint64_t)((bridge >> 3u) & 1u) << split_pos);
        uint64_t candidate;

        unmixed = output ^ lambda;
        candidate = (uint64_t)lower_inverse[unmixed & lower_mask] |
                    ((uint64_t)upper_inverse[unmixed >> (split_pos - 1u)] <<
                     (split_pos - 1u));
        if (chilow_chichi(candidate, small_mask, large_mask, (int)split_pos) == output) {
            return candidate;
        }
    }
    return 0u;
}

CHILOW_HOST_DEVICE ChilowU128 chilow_chichi128(ChilowU128 input);
CHILOW_HOST_DEVICE uint32_t chilow_apply_linear32(uint32_t input, const uint32_t *matrix);
CHILOW_HOST_DEVICE uint64_t chilow_apply_linear40(uint64_t input, const uint64_t *matrix);
CHILOW_HOST_DEVICE uint64_t chilow_apply_linear64(uint64_t input, const uint64_t *matrix);
CHILOW_HOST_DEVICE ChilowU128 chilow_apply_linear128(ChilowU128 input, const ChilowU128 *matrix);
static inline void chilow_init_tables(ChilowTables *tables);

typedef struct {
    ChilowTables tables;
    ChilowInverseTables inverse_tables;
    uint32_t inverse_linear32[32];
    uint32_t inverse_linear32_transpose[32];
    uint64_t inverse_linear40[40];
    uint64_t inverse_linear40_transpose[40];
} ChilowDataEnvironment;

typedef struct {
    int variant;
    uint64_t mask;
    uint64_t initial_key_xor;
    uint64_t round_injections[CHILOW_NUM_ROUNDS];
} ChilowDataPlan;

static inline int chilow_invert_linear32(const uint32_t *matrix, uint32_t *inverse) {
    uint32_t work[32];
    int column;

    for (column = 0; column < 32; ++column) {
        work[column] = matrix[column];
        inverse[column] = UINT32_C(1) << column;
    }
    for (column = 0; column < 32; ++column) {
        int pivot = column;
        int row;

        while (pivot < 32 && ((work[pivot] >> column) & UINT32_C(1)) == 0u) {
            ++pivot;
        }
        if (pivot == 32) {
            return 0;
        }
        if (pivot != column) {
            const uint32_t work_swap = work[column];
            const uint32_t inverse_swap = inverse[column];

            work[column] = work[pivot];
            inverse[column] = inverse[pivot];
            work[pivot] = work_swap;
            inverse[pivot] = inverse_swap;
        }
        for (row = 0; row < 32; ++row) {
            if (row != column && ((work[row] >> column) & UINT32_C(1)) != 0u) {
                work[row] ^= work[column];
                inverse[row] ^= inverse[column];
            }
        }
    }
    return 1;
}

static inline int chilow_invert_linear40(const uint64_t *matrix, uint64_t *inverse) {
    uint64_t work[40];
    int column;

    for (column = 0; column < 40; ++column) {
        work[column] = matrix[column];
        inverse[column] = UINT64_C(1) << column;
    }
    for (column = 0; column < 40; ++column) {
        int pivot = column;
        int row;

        while (pivot < 40 && ((work[pivot] >> column) & UINT64_C(1)) == 0u) {
            ++pivot;
        }
        if (pivot == 40) {
            return 0;
        }
        if (pivot != column) {
            const uint64_t work_swap = work[column];
            const uint64_t inverse_swap = inverse[column];

            work[column] = work[pivot];
            inverse[column] = inverse[pivot];
            work[pivot] = work_swap;
            inverse[pivot] = inverse_swap;
        }
        for (row = 0; row < 40; ++row) {
            if (row != column && ((work[row] >> column) & UINT64_C(1)) != 0u) {
                work[row] ^= work[column];
                inverse[row] ^= inverse[column];
            }
        }
    }
    return 1;
}

static inline void chilow_transpose_linear32(const uint32_t *matrix, uint32_t *transpose) {
    int row;

    for (row = 0; row < 32; ++row) {
        transpose[row] = 0u;
    }
    for (row = 0; row < 32; ++row) {
        int column;
        for (column = 0; column < 32; ++column) {
            if (((matrix[row] >> column) & UINT32_C(1)) != 0u) {
                transpose[column] |= UINT32_C(1) << row;
            }
        }
    }
}

static inline void chilow_transpose_linear40(const uint64_t *matrix, uint64_t *transpose) {
    int row;

    for (row = 0; row < 40; ++row) {
        transpose[row] = 0u;
    }
    for (row = 0; row < 40; ++row) {
        int column;
        for (column = 0; column < 40; ++column) {
            if (((matrix[row] >> column) & UINT64_C(1)) != 0u) {
                transpose[column] |= UINT64_C(1) << row;
            }
        }
    }
}

static inline void chilow_data_environment_release(ChilowDataEnvironment *environment) {
    if (environment != NULL) {
        chilow_release_inverse_tables(&environment->inverse_tables);
    }
}

static inline int chilow_data_environment_init(ChilowDataEnvironment *environment) {
    if (environment == NULL) {
        return 0;
    }
    environment->inverse_tables.chi_inverse_15 = NULL;
    environment->inverse_tables.chi_inverse_17 = NULL;
    environment->inverse_tables.chi_inverse_19 = NULL;
    environment->inverse_tables.chi_inverse_21 = NULL;
    chilow_init_tables(&environment->tables);
    if (!chilow_init_inverse_tables(&environment->inverse_tables) ||
        !chilow_invert_linear32(environment->tables.matrix32_state, environment->inverse_linear32) ||
        !chilow_invert_linear40(environment->tables.matrix40, environment->inverse_linear40)) {
        chilow_data_environment_release(environment);
        return 0;
    }
    chilow_transpose_linear32(environment->inverse_linear32,
                              environment->inverse_linear32_transpose);
    chilow_transpose_linear40(environment->inverse_linear40,
                              environment->inverse_linear40_transpose);
    return 1;
}

static inline int chilow_data_plan_init(const ChilowDataEnvironment *environment,
                                        ChilowDataPlan *plan,
                                        int variant,
                                        ChilowU128 key,
                                        uint64_t tweak) {
    ChilowU128 round_key;
    uint64_t round_tweak;
    int round;

    if (environment == NULL || plan == NULL || (variant != 32 && variant != 40)) {
        return 0;
    }
    plan->variant = variant;
    plan->mask = variant == 32 ? CHILOW_MASK_32 : CHILOW_MASK_40;
    plan->initial_key_xor = key.hi & plan->mask;
    round_key = key;
    round_tweak = tweak ^ round_key.lo;
    for (round = 0; round < CHILOW_NUM_ROUNDS; ++round) {
        round_key.hi ^= variant == 32
            ? environment->tables.round_constants32[round]
            : environment->tables.round_constants40[round];
        round_tweak = chilow_chichi(round_tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        round_key = chilow_chichi128(round_key);
        round_tweak = chilow_apply_linear64(round_tweak, environment->tables.matrix64);
        round_key = chilow_apply_linear128(round_key, environment->tables.matrix128);
        plan->round_injections[round] = round_tweak & plan->mask;
        round_tweak ^= round_key.lo;
    }
    return 1;
}

static inline uint64_t chilow_data_apply_nonlinear(const ChilowDataPlan *plan, uint64_t state) {
    return plan->variant == 32
        ? chilow_chichi(state, CHILOW_MASK_15, CHILOW_MASK_17, 16)
        : chilow_chichi(state, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
}

static inline uint64_t chilow_data_apply_nonlinear_inverse(const ChilowDataEnvironment *environment,
                                                           const ChilowDataPlan *plan,
                                                           uint64_t state) {
    return plan->variant == 32
        ? chilow_chichi_inverse(&environment->inverse_tables, state, 16u)
        : chilow_chichi_inverse(&environment->inverse_tables, state, 20u) & CHILOW_MASK_40;
}

static inline uint64_t chilow_data_apply_linear(const ChilowDataEnvironment *environment,
                                                 const ChilowDataPlan *plan,
                                                 uint64_t state) {
    return plan->variant == 32
        ? (uint64_t)chilow_apply_linear32((uint32_t)state, environment->tables.matrix32_state)
        : chilow_apply_linear40(state, environment->tables.matrix40);
}

static inline uint64_t chilow_data_apply_linear_inverse(const ChilowDataEnvironment *environment,
                                                         const ChilowDataPlan *plan,
                                                         uint64_t state) {
    return plan->variant == 32
        ? (uint64_t)chilow_apply_linear32((uint32_t)state, environment->inverse_linear32)
        : chilow_apply_linear40(state, environment->inverse_linear40);
}

static inline uint64_t chilow_data_forward_window(const ChilowDataEnvironment *environment,
                                                   const ChilowDataPlan *plan,
                                                   uint64_t state,
                                                   unsigned int start_round,
                                                   unsigned int round_count) {
    unsigned int round;

    state &= plan->mask;
    for (round = start_round; round < start_round + round_count; ++round) {
        state = chilow_data_apply_linear(environment, plan,
                                         chilow_data_apply_nonlinear(plan, state));
        state ^= plan->round_injections[round];
    }
    return state & plan->mask;
}

static inline uint64_t chilow_data_inverse_window(const ChilowDataEnvironment *environment,
                                                   const ChilowDataPlan *plan,
                                                   uint64_t state,
                                                   unsigned int start_round,
                                                   unsigned int round_count) {
    unsigned int round = start_round + round_count;

    state &= plan->mask;
    while (round > start_round) {
        --round;
        state = chilow_data_apply_linear_inverse(environment, plan,
                                                 state ^ plan->round_injections[round]);
        state = chilow_data_apply_nonlinear_inverse(environment, plan, state);
    }
    return state & plan->mask;
}

static inline uint64_t chilow_data_forward(const ChilowDataEnvironment *environment,
                                           const ChilowDataPlan *plan,
                                           uint64_t state,
                                           unsigned int round_count) {
    return chilow_data_forward_window(environment, plan, state ^ plan->initial_key_xor,
                                      0u, round_count);
}

static inline uint64_t chilow_data_inverse(const ChilowDataEnvironment *environment,
                                           const ChilowDataPlan *plan,
                                           uint64_t state,
                                           unsigned int round_count) {
    return chilow_data_inverse_window(environment, plan, state, 0u, round_count) ^
           plan->initial_key_xor;
}

static inline uint64_t chilow_data_middle_output(const ChilowDataEnvironment *environment,
                                                 const ChilowDataPlan *plan,
                                                 uint64_t state,
                                                 unsigned int start_round,
                                                 unsigned int round_count) {
    if (round_count == 0u) {
        return state & plan->mask;
    }
    state = chilow_data_forward_window(environment, plan, state, start_round, round_count - 1u);
    return chilow_data_apply_nonlinear(plan, state);
}

static inline uint64_t chilow_data_lower_boundary_mask(const ChilowDataEnvironment *environment,
                                                        const ChilowDataPlan *plan,
                                                        uint64_t nonlinear_output_mask) {
    return plan->variant == 32
        ? (uint64_t)chilow_apply_linear32((uint32_t)nonlinear_output_mask,
                                          environment->inverse_linear32_transpose)
        : chilow_apply_linear40(nonlinear_output_mask,
                                environment->inverse_linear40_transpose);
}

CHILOW_HOST_DEVICE ChilowU128 chilow_chichi128(ChilowU128 input) {
    ChilowU128 result;

    uint64_t lower_63 = input.lo & CHILOW_MASK_63;
    uint64_t chi_lower = chilow_chi(lower_63, CHILOW_MASK_63, 63);

    uint64_t upper_65 = (input.hi << 1) | ((input.lo >> 63) & 1ULL);
    uint64_t upper_msb = (input.hi >> 63) & 1ULL;

    uint64_t rot1_val = (upper_msb << 63) | ((upper_65 >> 1) & CHILOW_MASK_63);
    uint64_t rot1_msb = upper_65 & 1ULL;

    uint64_t rot2_val = (rot1_msb << 63) | ((rot1_val >> 1) & CHILOW_MASK_63);
    uint64_t rot2_msb = rot1_val & 1ULL;

    uint64_t chi_upper_msb = (upper_msb ^ ((~rot1_msb) & rot2_msb)) & 1ULL;
    uint64_t chi_upper_val = upper_65 ^ ((~rot1_val) & rot2_val);

    chi_lower = (chi_lower & CHILOW_MASK_63) | ((chi_upper_val & 1ULL) << 63);
    chi_upper_val = ((chi_upper_val >> 1) & CHILOW_MASK_63) | (chi_upper_msb << 63);

    uint64_t mix_lo = 0ULL, mix_hi = 0ULL;
    mix_lo |= (((input.hi & 1ULL) ^ (input.lo >> 61)) & 1ULL) << 61;
    mix_lo |= (((input.lo >> 63) ^ (input.lo >> 62)) & 1ULL) << 62;
    mix_lo |= (((input.lo >> 61) ^ (input.lo >> 63) ^ (input.hi & 1ULL)) & 1ULL) << 63;
    mix_hi |= (((input.hi & 1ULL) ^ (input.lo >> 62)) & 1ULL);

    result.lo = chi_lower ^ mix_lo;
    result.hi = chi_upper_val ^ mix_hi;
    return result;
}

/* -------------------------------------------------------------------------- */
/* Linear layers                                                               */
/* -------------------------------------------------------------------------- */

CHILOW_HOST_DEVICE uint32_t chilow_apply_linear32(uint32_t input, const uint32_t *matrix) {
    uint32_t output = 0U;
    for (int bit = 0; bit < 32; ++bit) {
        int parity = chilow_popcount32(matrix[bit] & input) & 1;
        output |= ((uint32_t)parity << bit);
    }
    return output;
}

CHILOW_HOST_DEVICE uint64_t chilow_apply_linear40(uint64_t input, const uint64_t *matrix) {
    uint64_t output = 0ULL;
    input &= CHILOW_MASK_40;
    for (int bit = 0; bit < 40; ++bit) {
        int parity = chilow_popcount64(matrix[bit] & input) & 1;
        output |= ((uint64_t)parity << bit);
    }
    return output & CHILOW_MASK_40;
}

CHILOW_HOST_DEVICE uint64_t chilow_apply_linear64(uint64_t input, const uint64_t *matrix) {
    uint64_t output = 0ULL;
    for (int bit = 0; bit < 64; ++bit) {
        int parity = chilow_popcount64(matrix[bit] & input) & 1;
        output |= ((uint64_t)parity << bit);
    }
    return output;
}

CHILOW_HOST_DEVICE ChilowU128 chilow_apply_linear128(ChilowU128 input, const ChilowU128 *matrix) {
    ChilowU128 output = {0ULL, 0ULL};
    for (int bit = 0; bit < 64; ++bit) {
        int parity = (chilow_popcount64(matrix[bit].lo & input.lo) ^
                      chilow_popcount64(matrix[bit].hi & input.hi)) & 1;
        output.lo |= ((uint64_t)parity << bit);
    }
    for (int bit = 64; bit < 128; ++bit) {
        int parity = (chilow_popcount64(matrix[bit].lo & input.lo) ^
                      chilow_popcount64(matrix[bit].hi & input.hi)) & 1;
        output.hi |= ((uint64_t)parity << (bit - 64));
    }
    return output;
}

/* -------------------------------------------------------------------------- */
/* Round functions                                                             */
/* -------------------------------------------------------------------------- */

CHILOW_HOST_DEVICE uint64_t chilow_decrypt32_spec(const ChilowTables *tables,
                                                  uint32_t ciphertext,
                                                  uint64_t tweak,
                                                  ChilowU128 key) {
    uint32_t plaintext = ciphertext ^ (uint32_t)(key.hi & CHILOW_MASK_32);
    uint32_t tag = ciphertext ^ (uint32_t)((key.hi >> 32) & CHILOW_MASK_32);
    tweak ^= key.lo;

    for (int round = 0; round < CHILOW_NUM_ROUNDS - 1; ++round) {
        key.hi ^= tables->round_constants32[round];

        plaintext = (uint32_t)chilow_chichi(plaintext, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tag = (uint32_t)chilow_chichi(tag, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear32(plaintext, tables->matrix32_state);
        tag = chilow_apply_linear32(tag, tables->matrix32_prf);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (uint32_t)(tweak & CHILOW_MASK_32);
        tag ^= (uint32_t)((tweak >> 32) & CHILOW_MASK_32);
        tweak ^= key.lo;
    }

    plaintext = (uint32_t)chilow_chichi(plaintext, CHILOW_MASK_15, CHILOW_MASK_17, 16);
    tag = (uint32_t)chilow_chichi(tag, CHILOW_MASK_15, CHILOW_MASK_17, 16);
    tweak = chilow_apply_linear64(tweak, tables->matrix64);
    plaintext ^= (uint32_t)(tweak & CHILOW_MASK_32);
    tag ^= (uint32_t)((tweak >> 32) & CHILOW_MASK_32);

    return ((uint64_t)tag << 32) | (uint64_t)plaintext;
}

CHILOW_HOST_DEVICE uint64_t chilow_decrypt32_complete(const ChilowTables *tables,
                                                      uint32_t ciphertext,
                                                      uint64_t tweak,
                                                      ChilowU128 key,
                                                      int num_rounds) {
    uint32_t plaintext = ciphertext ^ (uint32_t)(key.hi & CHILOW_MASK_32);
    uint32_t tag = ciphertext ^ (uint32_t)((key.hi >> 32) & CHILOW_MASK_32);
    tweak ^= key.lo;

    for (int round = 0; round < num_rounds; ++round) {
        key.hi ^= tables->round_constants32[round];

        plaintext = (uint32_t)chilow_chichi(plaintext, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tag = (uint32_t)chilow_chichi(tag, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear32(plaintext, tables->matrix32_state);
        tag = chilow_apply_linear32(tag, tables->matrix32_prf);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (uint32_t)(tweak & CHILOW_MASK_32);
        tag ^= (uint32_t)((tweak >> 32) & CHILOW_MASK_32);
        tweak ^= key.lo;
    }

    return ((uint64_t)tag << 32) | (uint64_t)plaintext;
}

CHILOW_HOST_DEVICE uint64_t chilow_decrypt32_half(const ChilowTables *tables,
                                                  uint32_t ciphertext,
                                                  uint64_t tweak,
                                                  ChilowU128 key,
                                                  int num_rounds) {
    uint32_t plaintext = ciphertext ^ (uint32_t)(key.hi & CHILOW_MASK_32);
    uint32_t tag = ciphertext ^ (uint32_t)((key.hi >> 32) & CHILOW_MASK_32);
    tweak ^= key.lo;

    for (int round = 0; round < num_rounds - 1; ++round) {
        key.hi ^= tables->round_constants32[round];

        plaintext = (uint32_t)chilow_chichi(plaintext, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tag = (uint32_t)chilow_chichi(tag, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear32(plaintext, tables->matrix32_state);
        tag = chilow_apply_linear32(tag, tables->matrix32_prf);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (uint32_t)(tweak & CHILOW_MASK_32);
        tag ^= (uint32_t)((tweak >> 32) & CHILOW_MASK_32);
        tweak ^= key.lo;
    }

    if (num_rounds > 0) {
        plaintext = (uint32_t)chilow_chichi(plaintext, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        tag = (uint32_t)chilow_chichi(tag, CHILOW_MASK_15, CHILOW_MASK_17, 16);
        plaintext ^= (uint32_t)(tweak & CHILOW_MASK_32);
        tag ^= (uint32_t)((tweak >> 32) & CHILOW_MASK_32);
    }

    return ((uint64_t)tag << 32) | (uint64_t)plaintext;
}

CHILOW_HOST_DEVICE uint64_t chilow_decrypt40_spec(const ChilowTables *tables,
                                                  uint64_t ciphertext,
                                                  uint64_t tweak,
                                                  ChilowU128 key) {
    uint64_t plaintext = ciphertext ^ (key.hi & CHILOW_MASK_40);
    tweak ^= key.lo;

    for (int round = 0; round < CHILOW_NUM_ROUNDS - 1; ++round) {
        key.hi ^= tables->round_constants40[round];

        plaintext = chilow_chichi(plaintext, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear40(plaintext, tables->matrix40);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (tweak & CHILOW_MASK_40);
        tweak ^= key.lo;
    }

    plaintext = chilow_chichi(plaintext, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
    tweak = chilow_apply_linear64(tweak, tables->matrix64);

    plaintext ^= (tweak & CHILOW_MASK_40);
    return plaintext & CHILOW_MASK_40;
}

CHILOW_HOST_DEVICE uint64_t chilow_decrypt40_complete(const ChilowTables *tables,
                                                      uint64_t ciphertext,
                                                      uint64_t tweak,
                                                      ChilowU128 key,
                                                      int num_rounds) {
    uint64_t plaintext = ciphertext ^ (key.hi & CHILOW_MASK_40);
    tweak ^= key.lo;

    for (int round = 0; round < num_rounds; ++round) {
        key.hi ^= tables->round_constants40[round];

        plaintext = chilow_chichi(plaintext, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear40(plaintext, tables->matrix40);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (tweak & CHILOW_MASK_40);
        tweak ^= key.lo;
    }

    return plaintext & CHILOW_MASK_40;
}

CHILOW_HOST_DEVICE uint64_t chilow_decrypt40_half(const ChilowTables *tables,
                                                  uint64_t ciphertext,
                                                  uint64_t tweak,
                                                  ChilowU128 key,
                                                  int num_rounds) {
    uint64_t plaintext = ciphertext ^ (key.hi & CHILOW_MASK_40);
    tweak ^= key.lo;

    for (int round = 0; round < num_rounds - 1; ++round) {
        key.hi ^= tables->round_constants40[round];

        plaintext = chilow_chichi(plaintext, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
        tweak = chilow_chichi(tweak, CHILOW_MASK_31, CHILOW_MASK_33, 32);
        key = chilow_chichi128(key);

        plaintext = chilow_apply_linear40(plaintext, tables->matrix40);
        tweak = chilow_apply_linear64(tweak, tables->matrix64);
        key = chilow_apply_linear128(key, tables->matrix128);

        plaintext ^= (tweak & CHILOW_MASK_40);
        tweak ^= key.lo;
    }

    if (num_rounds > 0) {
        plaintext = chilow_chichi(plaintext, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
        plaintext = (plaintext ^ (tweak & CHILOW_MASK_40)) & CHILOW_MASK_40;
    }

    return plaintext & CHILOW_MASK_40;
}

/* -------------------------------------------------------------------------- */
/* Round-mode dispatcher                                                       */
/* -------------------------------------------------------------------------- */

CHILOW_HOST_DEVICE uint64_t chilow_run32(const ChilowTables *tables,
                                         uint32_t ciphertext,
                                         uint64_t tweak,
                                         ChilowU128 key,
                                         int rounds,
                                         ChilowRoundMode mode) {
    switch (mode) {
        case CHILOW_ROUND_COMPLETE:
            return chilow_decrypt32_complete(tables, ciphertext, tweak, key, rounds);
        case CHILOW_ROUND_HALF:
            return chilow_decrypt32_half(tables, ciphertext, tweak, key, rounds);
        case CHILOW_ROUND_SPEC:
        default:
            return chilow_decrypt32_spec(tables, ciphertext, tweak, key);
    }
}

CHILOW_HOST_DEVICE uint64_t chilow_run40(const ChilowTables *tables,
                                         uint64_t ciphertext,
                                         uint64_t tweak,
                                         ChilowU128 key,
                                         int rounds,
                                         ChilowRoundMode mode) {
    switch (mode) {
        case CHILOW_ROUND_COMPLETE:
            return chilow_decrypt40_complete(tables, ciphertext, tweak, key, rounds);
        case CHILOW_ROUND_HALF:
            return chilow_decrypt40_half(tables, ciphertext, tweak, key, rounds);
        case CHILOW_ROUND_SPEC:
        default:
            return chilow_decrypt40_spec(tables, ciphertext, tweak, key);
    }
}

/* -------------------------------------------------------------------------- */
/* Linear matrix generation (host side)                                        */
/* -------------------------------------------------------------------------- */

static inline void chilow_generate_matrices32(uint32_t *matrix, const int alpha[3], const int beta[3]) {
    for (int row = 0; row < 32; ++row) {
        uint32_t matrix_row = 0U;
        for (int term = 0; term < 3; ++term) {
            int col = (alpha[term] * row + beta[term]) % 32;
            matrix_row |= (1U << col);
        }
        matrix[row] = matrix_row;
    }
}

static inline void chilow_generate_matrices40(uint64_t *matrix, const int alpha[3], const int beta[3]) {
    for (int row = 0; row < 40; ++row) {
        uint64_t matrix_row = 0ULL;
        for (int term = 0; term < 3; ++term) {
            int col = (alpha[term] * row + beta[term]) % 40;
            matrix_row |= (1ULL << col);
        }
        matrix[row] = matrix_row;
    }
}

static inline void chilow_generate_matrices64(uint64_t *matrix, const int alpha[3], const int beta[3]) {
    for (int row = 0; row < 64; ++row) {
        uint64_t matrix_row = 0ULL;
        for (int term = 0; term < 3; ++term) {
            int col = (alpha[term] * row + beta[term]) % 64;
            matrix_row |= (1ULL << col);
        }
        matrix[row] = matrix_row;
    }
}

static inline void chilow_generate_matrices128(ChilowU128 *matrix, const int alpha[3], const int beta[3]) {
    for (int row = 0; row < 128; ++row) {
        ChilowU128 matrix_row = {0ULL, 0ULL};
        for (int term = 0; term < 3; ++term) {
            int col = (alpha[term] * row + beta[term]) % 128;
            if (col < 64) {
                matrix_row.lo |= (1ULL << col);
            } else {
                matrix_row.hi |= (1ULL << (col - 64));
            }
        }
        matrix[row] = matrix_row;
    }
}

static inline void chilow_init_tables(ChilowTables *tables) {
    static const int state_alpha[3]   = {11, 11, 11};
    static const int state_beta[3]    = {5, 9, 12};
    static const int prf_beta[3]      = {1, 26, 30};
    static const int state40_alpha[3] = {17, 17, 17};
    static const int state40_beta[3]  = {1, 9, 30};
    static const int tweak_alpha[3]   = {3, 3, 3};
    static const int tweak_beta[3]    = {1, 26, 50};
    static const int key_alpha[3]     = {17, 17, 17};
    static const int key_beta[3]      = {7, 11, 14};

    chilow_generate_matrices32(tables->matrix32_state, state_alpha, state_beta);
    chilow_generate_matrices32(tables->matrix32_prf, state_alpha, prf_beta);
    chilow_generate_matrices40(tables->matrix40, state40_alpha, state40_beta);
    chilow_generate_matrices64(tables->matrix64, tweak_alpha, tweak_beta);
    chilow_generate_matrices128(tables->matrix128, key_alpha, key_beta);

    static const uint64_t rc32[CHILOW_NUM_ROUNDS] = {
        0x0000001000000000ULL, 0x0000002100000000ULL, 0x0000004200000000ULL, 0x0000008300000000ULL,
        0x0000010400000000ULL, 0x0000020500000000ULL, 0x0000040600000000ULL, 0x0000080700000000ULL
    };
    static const uint64_t rc40[CHILOW_NUM_ROUNDS] = {
        0x8000001000000000ULL, 0x8000002100000000ULL, 0x8000004200000000ULL, 0x8000008300000000ULL,
        0x8000010400000000ULL, 0x8000020500000000ULL, 0x8000040600000000ULL, 0x8000080700000000ULL
    };

    for (int i = 0; i < CHILOW_NUM_ROUNDS; ++i) {
        tables->round_constants32[i] = rc32[i];
        tables->round_constants40[i] = rc40[i];
    }
}

#endif /* CHILOW_CORE_H */
