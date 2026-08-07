#pragma once

#include "chilow_core.h"

#include <cstdint>

struct ChilowCudaInverseTables {
    const uint32_t* chi_inverse_15 = nullptr;
    const uint32_t* chi_inverse_17 = nullptr;
    const uint32_t* chi_inverse_19 = nullptr;
    const uint32_t* chi_inverse_21 = nullptr;
};

struct ChilowCudaParams {
    ChilowDataPlan plan{};
    uint32_t linear32[32] = {};
    uint32_t inverse_linear32[32] = {};
    uint64_t linear40[40] = {};
    uint64_t inverse_linear40[40] = {};
    ChilowCudaInverseTables inverse_tables{};
};

inline ChilowCudaParams chilow_cuda_make_params(const ChilowDataEnvironment& environment,
                                                const ChilowDataPlan& plan,
                                                const ChilowCudaInverseTables& inverse_tables) {
    ChilowCudaParams params{};

    params.plan = plan;
    for (int index = 0; index < 32; ++index) {
        params.linear32[index] = environment.tables.matrix32_state[index];
        params.inverse_linear32[index] = environment.inverse_linear32[index];
    }
    for (int index = 0; index < 40; ++index) {
        params.linear40[index] = environment.tables.matrix40[index];
        params.inverse_linear40[index] = environment.inverse_linear40[index];
    }
    params.inverse_tables = inverse_tables;
    return params;
}

#ifdef __CUDACC__

__device__ __forceinline__ uint64_t chilow_cuda_chichi_inverse(const ChilowCudaInverseTables& tables,
                                                                uint64_t output,
                                                                unsigned int split_pos) {
    const uint32_t* lower_inverse = split_pos == 16u ? tables.chi_inverse_15 : tables.chi_inverse_19;
    const uint32_t* upper_inverse = split_pos == 16u ? tables.chi_inverse_17 : tables.chi_inverse_21;
    const uint64_t lower_mask = (UINT64_C(1) << (split_pos - 1u)) - UINT64_C(1);
    const uint64_t state_mask = (UINT64_C(1) << (2u * split_pos)) - UINT64_C(1);
    const uint64_t small_mask = split_pos == 16u ? CHILOW_MASK_15 : CHILOW_MASK_19;
    const uint64_t large_mask = split_pos == 16u ? CHILOW_MASK_17 : CHILOW_MASK_21;

    output &= state_mask;
    for (unsigned int bridge = 0u; bridge < 16u; ++bridge) {
        const uint64_t bridge_mask =
            (static_cast<uint64_t>(bridge & 1u) << (split_pos - 3u)) ^
            (static_cast<uint64_t>((bridge >> 1u) & 1u) << (split_pos - 2u)) ^
            (static_cast<uint64_t>((bridge >> 2u) & 1u) << (split_pos - 1u)) ^
            (static_cast<uint64_t>((bridge >> 3u) & 1u) << split_pos);
        const uint64_t unmixed = output ^ bridge_mask;
        const uint64_t candidate = static_cast<uint64_t>(lower_inverse[unmixed & lower_mask]) |
            (static_cast<uint64_t>(upper_inverse[unmixed >> (split_pos - 1u)]) << (split_pos - 1u));

        if (chilow_chichi(candidate, small_mask, large_mask, static_cast<int>(split_pos)) == output) {
            return candidate;
        }
    }
    return 0ULL;
}

__device__ __forceinline__ uint64_t chilow_cuda_apply_nonlinear(const ChilowCudaParams* params,
                                                                  uint64_t state) {
    return params->plan.variant == 32
        ? chilow_chichi(state, CHILOW_MASK_15, CHILOW_MASK_17, 16)
        : chilow_chichi(state, CHILOW_MASK_19, CHILOW_MASK_21, 20) & CHILOW_MASK_40;
}

__device__ __forceinline__ uint64_t chilow_cuda_apply_nonlinear_inverse(const ChilowCudaParams* params,
                                                                          uint64_t state) {
    return params->plan.variant == 32
        ? chilow_cuda_chichi_inverse(params->inverse_tables, state, 16u)
        : chilow_cuda_chichi_inverse(params->inverse_tables, state, 20u) & CHILOW_MASK_40;
}

__device__ __forceinline__ uint64_t chilow_cuda_apply_linear(const ChilowCudaParams* params,
                                                              uint64_t state) {
    return params->plan.variant == 32
        ? static_cast<uint64_t>(chilow_apply_linear32(static_cast<uint32_t>(state), params->linear32))
        : chilow_apply_linear40(state, params->linear40);
}

__device__ __forceinline__ uint64_t chilow_cuda_apply_linear_inverse(const ChilowCudaParams* params,
                                                                      uint64_t state) {
    return params->plan.variant == 32
        ? static_cast<uint64_t>(chilow_apply_linear32(static_cast<uint32_t>(state), params->inverse_linear32))
        : chilow_apply_linear40(state, params->inverse_linear40);
}

__device__ __forceinline__ uint64_t chilow_cuda_forward_window(const ChilowCudaParams* params,
                                                                uint64_t state,
                                                                unsigned int start_round,
                                                                unsigned int round_count) {
    state &= params->plan.mask;
    for (unsigned int round = start_round; round < start_round + round_count; ++round) {
        state = chilow_cuda_apply_linear(params, chilow_cuda_apply_nonlinear(params, state));
        state ^= params->plan.round_injections[round];
    }
    return state & params->plan.mask;
}

__device__ __forceinline__ uint64_t chilow_cuda_inverse_window(const ChilowCudaParams* params,
                                                                uint64_t state,
                                                                unsigned int start_round,
                                                                unsigned int round_count) {
    unsigned int round = start_round + round_count;

    state &= params->plan.mask;
    while (round > start_round) {
        --round;
        state = chilow_cuda_apply_linear_inverse(params, state ^ params->plan.round_injections[round]);
        state = chilow_cuda_apply_nonlinear_inverse(params, state);
    }
    return state & params->plan.mask;
}

__device__ __forceinline__ uint64_t chilow_cuda_middle_output(const ChilowCudaParams* params,
                                                               uint64_t state,
                                                               unsigned int start_round,
                                                               unsigned int round_count) {
    if (round_count == 0u) {
        return state & params->plan.mask;
    }
    state = chilow_cuda_forward_window(params, state, start_round, round_count - 1u);
    return chilow_cuda_apply_nonlinear(params, state);
}

#endif