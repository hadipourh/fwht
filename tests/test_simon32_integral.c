#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main simon32_integral_program_main
#include "../tools/simon32_integral.c"
#undef main

int main(void) {
    static const uint32_t sample_output_xors[] = {
        UINT32_C(0x12345678),
        UINT32_C(0x9abcdef0),
        UINT32_C(0x12345679),
        UINT32_C(0x9abcdef1),
    };
    simon32_integral_constant_sum_t constant_sum;
    uint32_t constant_parity_basis[SIMON32_EXACT_BLOCK_BITS];
    uint32_t basis_pivots[SIMON32_EXACT_BLOCK_BITS] = {0u};
    uint8_t min_count_v2[4];
    uint8_t key_count_at_min_v2[4];
    uint64_t zero_count_survivors[1];
    simon32_integral_v2_entry_t v2_entries[2];
    size_t basis_rank = 0u;
    size_t basis_count;
    size_t basis_index;
    size_t sample_index;

    {
        simon32_integral_options_t options;
        char* valid_argv[] = {
            "simon32_integral", "--rounds", "8", "--key", "0x1918111009080100",
            "--cube-mask-sweep", "--cube-base", "0"
        };
        char* conflicting_argv[] = {
            "simon32_integral", "--rounds", "8", "--key", "0x1918111009080100",
            "--cube-mask", "0x1", "--cube-mask-sweep"
        };
        char* nonzero_base_argv[] = {
            "simon32_integral", "--rounds", "8", "--key", "0x1918111009080100",
            "--cube-mask-sweep", "--cube-base", "0x1"
        };
        char* output_path;

        if (simon32_integral_parse_options(
                (int)(sizeof(valid_argv) / sizeof(valid_argv[0])), valid_argv, &options) != 0 ||
            !options.cube_mask_sweep || options.cube_mask_is_set || options.cube_base != 0u) {
            fputs("cube-mask sweep options were not parsed correctly\n", stderr);
            return 1;
        }
        if (simon32_integral_parse_options(
                (int)(sizeof(conflicting_argv) / sizeof(conflicting_argv[0])),
                conflicting_argv,
                &options) == 0 ||
            simon32_integral_parse_options(
                (int)(sizeof(nonzero_base_argv) / sizeof(nonzero_base_argv[0])),
                nonzero_base_argv,
                &options) == 0) {
            fputs("cube-mask sweep accepted an incompatible fixed cube configuration\n", stderr);
            return 1;
        }
        for (basis_index = 0u; basis_index < SIMON32_EXACT_BLOCK_BITS; ++basis_index) {
            const uint32_t cube_mask = simon32_integral_sweep_cube_mask((unsigned int)basis_index);

            if (simon32_exact_hamming_weight(cube_mask) != SIMON32_EXACT_BLOCK_BITS - 1u ||
                cube_mask != (UINT32_MAX ^ (UINT32_C(1) << basis_index))) {
                fputs("cube-mask sweep did not enumerate the 32 one-inactive-bit masks\n", stderr);
                return 1;
            }
        }
        output_path = simon32_integral_sweep_output_path("integral.csv", 7u);
        if (output_path == NULL || strcmp(output_path, "integral.csv.inactive-bit-07") != 0) {
            fputs("cube-mask sweep output path is not unique per inactive bit\n", stderr);
            free(output_path);
            return 1;
        }
        free(output_path);
    }

    simon32_integral_initialize_constant_sum(&constant_sum);
    for (sample_index = 0u;
         sample_index < sizeof(sample_output_xors) / sizeof(sample_output_xors[0]);
         ++sample_index) {
        simon32_integral_update_constant_sum(&constant_sum,
                                             sample_output_xors[sample_index],
                                             sample_index);
    }
    if (constant_sum.is_constant ||
        constant_sum.expected_output_xor != sample_output_xors[0] ||
        constant_sum.first_different_key_index != 1u ||
        constant_sum.first_different_output_xor != sample_output_xors[1] ||
        constant_sum.difference_rank != 2u) {
        fputs("nonconstant output-XOR sum was not detected\n", stderr);
        return 1;
    }
    basis_count = simon32_integral_kernel_basis(constant_sum.difference_pivots,
                                                constant_parity_basis);
    if (basis_count != SIMON32_EXACT_BLOCK_BITS - constant_sum.difference_rank) {
        fputs("constant-parity kernel dimension is incorrect\n", stderr);
        return 1;
    }
    for (basis_index = 0u; basis_index < basis_count; ++basis_index) {
        const unsigned int expected_parity = simon32_integral_parity(
            constant_parity_basis[basis_index] & sample_output_xors[0]);

        for (sample_index = 1u;
             sample_index < sizeof(sample_output_xors) / sizeof(sample_output_xors[0]);
             ++sample_index) {
            if (expected_parity != simon32_integral_parity(
                                       constant_parity_basis[basis_index] &
                                       sample_output_xors[sample_index])) {
                fputs("constant-parity kernel basis did not preserve component parity\n", stderr);
                return 1;
            }
        }
        simon32_integral_insert_row(basis_pivots,
                                    &basis_rank,
                                    constant_parity_basis[basis_index]);
    }
    if (basis_rank != basis_count) {
        fputs("constant-parity kernel basis is linearly dependent\n", stderr);
        return 1;
    }

    if (simon32_integral_count_from_walsh(8.0, 8u) != 0u ||
        simon32_integral_count_from_walsh(0.0, 8u) != 4u ||
        simon32_integral_count_from_walsh(-8.0, 8u) != 8u) {
        fputs("component count derived from Walsh coefficient is incorrect\n", stderr);
        return 1;
    }

    simon32_integral_initialize_divisibility(min_count_v2,
                                              key_count_at_min_v2,
                                              zero_count_survivors,
                                              4u);
    if (zero_count_survivors[0] != (~UINT64_C(1))) {
        fputs("zero-count survivor initialization did not exclude the zero mask\n", stderr);
        return 1;
    }
    simon32_integral_update_count_v2(min_count_v2 + 1u, key_count_at_min_v2 + 1u, 12u);
    simon32_integral_update_count_v2(min_count_v2 + 1u, key_count_at_min_v2 + 1u, 4u);
    simon32_integral_update_count_v2(min_count_v2 + 1u, key_count_at_min_v2 + 1u, 8u);
    simon32_integral_update_count_v2(min_count_v2 + 1u, key_count_at_min_v2 + 1u, 0u);
    simon32_integral_update_count_v2(min_count_v2 + 2u, key_count_at_min_v2 + 2u, 8u);
    simon32_integral_update_count_v2(min_count_v2 + 2u, key_count_at_min_v2 + 2u, 0u);
    simon32_integral_update_count_v2(min_count_v2 + 3u, key_count_at_min_v2 + 3u, 6u);
    simon32_integral_update_count_v2(min_count_v2 + 3u, key_count_at_min_v2 + 3u, 5u);
    if (min_count_v2[1] != 2u || key_count_at_min_v2[1] != 2u ||
        min_count_v2[2] != 3u || key_count_at_min_v2[2] != 1u ||
        min_count_v2[3] != 0u || key_count_at_min_v2[3] != 1u) {
        fputs("component-count v2 reducer did not retain the finite minimum\n", stderr);
        return 1;
    }
    if (simon32_integral_collect_v2_entries(min_count_v2,
                                             key_count_at_min_v2,
                                             4u,
                                             4u,
                                             v2_entries,
                                             2u) != 2u ||
        v2_entries[0].output_mask != 2u || v2_entries[0].min_count_v2 != 3u ||
        v2_entries[0].keys_above_min_v2 != 3u ||
        v2_entries[1].output_mask != 1u || v2_entries[1].min_count_v2 != 2u ||
        v2_entries[1].keys_above_min_v2 != 2u) {
        fprintf(stderr,
            "component-count v2 top ordering is incorrect: "
            "[%08x,%u,%u] [%08x,%u,%u]\n",
            v2_entries[0].output_mask,
            v2_entries[0].min_count_v2,
            v2_entries[0].keys_above_min_v2,
            v2_entries[1].output_mask,
            v2_entries[1].min_count_v2,
            v2_entries[1].keys_above_min_v2);
        return 1;
    }

    puts("simon32 integral constant-sum self-test passed");
    return 0;
}