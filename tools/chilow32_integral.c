#include "../ciphers/chilow/chilow32_exact.h"

static fwht_status_t chilow32_integral_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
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

#define SIMON32_INTEGRAL_CIPHER_HEADER "../ciphers/chilow/chilow32_exact.h"
#define SIMON32_INTEGRAL_CIPHER_NAME "ChiLow-32"
#define SIMON32_INTEGRAL_ROUNDS_RANGE "[1, 8]"
#define SIMON32_INTEGRAL_KEY_USAGE \
    "  --key-high <hex64>    High 64 bits of one 128-bit master key.\n" \
    "  --key-low <hex64>     Low 64 bits of one 128-bit master key.\n" \
    "  --tweak <hex64>       One 64-bit tweak for a single configuration.\n" \
    "  --zero-tweak          Keep the tweak at zero while sampling keys.\n"
#define SIMON32_INTEGRAL_SINGLE_KEY_EXAMPLE \
    "--key-high 0xfedcba9876543210 --key-low 0x7766554433221100 --tweak 0x0011223344556677"
#define SIMON32_INTEGRAL_KEY_SYNOPSIS \
    "--key-high <hex64> --key-low <hex64> --tweak <hex64>"
#define SIMON32_INTEGRAL_OPTIONS_EXTRA_FIELDS \
    uint64_t key_high; \
    uint64_t key_low; \
    uint64_t tweak; \
    bool key_high_set; \
    bool key_low_set; \
    bool tweak_set; \
    bool zero_tweak; \
    size_t cube_mask_sweep_active_bits; \
    bool cube_mask_sweep_active_is_set;
#define SIMON32_INTEGRAL_PARSE_KEY(text, options) ((void)(text), (void)(options), 0)
#define SIMON32_INTEGRAL_PARSE_EXTRA_OPTION(argument, argc, argv, index, options) \
    (strcmp((argument), "--key-high") == 0 ? \
        ((++(*(index)) >= (argc) || !simon32_integral_parse_u64((argv)[*(index)], &(options)->key_high)) ? \
            -1 : ((options)->key_high_set = true, (options)->key_is_set = true, 1)) : \
     strcmp((argument), "--key-low") == 0 ? \
        ((++(*(index)) >= (argc) || !simon32_integral_parse_u64((argv)[*(index)], &(options)->key_low)) ? \
            -1 : ((options)->key_low_set = true, (options)->key_is_set = true, 1)) : \
     strcmp((argument), "--tweak") == 0 ? \
        ((++(*(index)) >= (argc) || !simon32_integral_parse_u64((argv)[*(index)], &(options)->tweak)) ? \
            -1 : ((options)->tweak_set = true, (options)->key_is_set = true, 1)) : \
      strcmp((argument), "--zero-tweak") == 0 ? ((options)->zero_tweak = true, 1) : \
            strcmp((argument), "--cube-mask-sweep-active") == 0 ? \
                    ((++(*(index)) >= (argc) || \
                        !simon32_integral_parse_size((argv)[*(index)], &(options)->cube_mask_sweep_active_bits) || \
                        (options)->cube_mask_sweep_active_bits == 0u || \
                        (options)->cube_mask_sweep_active_bits > CHILOW32_EXACT_BLOCK_BITS) ? \
                            -1 : ((options)->cube_mask_sweep_active_is_set = true, 1)) : 0)
#define SIMON32_INTEGRAL_VALIDATE_EXTRA_OPTIONS(options) \
    (!(options)->zero_tweak || (!(options)->key_is_set && (options)->key_count_is_set)) && \
    (!(options)->cube_mask_sweep_active_is_set || \
     ((options)->cube_mask_sweep_active_bits > 0u && \
      (options)->cube_mask_sweep_active_bits <= CHILOW32_EXACT_BLOCK_BITS)) && \
    (!(options)->key_is_set || ((options)->key_high_set && (options)->key_low_set && (options)->tweak_set))
#define SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options) \
    fprintf((output), "0x%016" PRIx64 ",0x%016" PRIx64 ",0x%016" PRIx64, \
            (options)->key_high, (options)->key_low, (options)->tweak)
#define SIMON32_INTEGRAL_WRITE_RANDOM_KEY(output, options) \
    fputs((options)->zero_tweak ? ",,0x0000000000000000," : ",,,", (output))
#define SIMON32_INTEGRAL_CSV_SAMPLE_HEADER "key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys"
#define SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE "single_configuration"
#define SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE(options) \
    ((options)->zero_tweak ? "random_keys_zero_tweak" : "random_configurations")
#define SIMON32_INTEGRAL_SAMPLE_SINGULAR "configuration"
#define SIMON32_INTEGRAL_SAMPLE_PLURAL "configurations"
#define SIMON32_INTEGRAL_PROGRESS_LABEL "configuration"
#define SIMON32_INTEGRAL_PRINT_SAMPLE_PLAN_EXTRA(output, options) \
    do { \
        if ((options)->zero_tweak) { \
            fprintf((output), "  tweak: fixed 0x0000000000000000\n"); \
        } \
    } while (0)
#define SIMON32_INTEGRAL_HAS_ACTIVE_CUBE_SWEEP(options) \
    ((options)->cube_mask_sweep_active_is_set)
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_BITS(options) \
    ((unsigned int)(options)->cube_mask_sweep_active_bits)
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_SYNOPSIS \
    " | --cube-mask-sweep-active <k>"
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_USAGE \
    "  --cube-mask-sweep-active <k>  Evaluate every cube mask with k active input bits (1 <= k <= 32).\n"
#define SIMON32_INTEGRAL_ACTIVE_CUBE_SWEEP_DETAILS \
    "--cube-mask-sweep-active evaluates every mask with the requested active-bit count. Its\n" \
    "--cube-base is a fixed-value template retained only on each cube's inactive coordinates.\n"
#define SIMON32_INTEGRAL_INIT_SCHEDULE(schedule, options, random_state) \
    chilow32_exact_init_key((schedule), \
                            (options)->key_is_set ? (options)->key_high : simon32_integral_splitmix64_next((random_state)), \
                            (options)->key_is_set ? (options)->key_low : simon32_integral_splitmix64_next((random_state)), \
                            (options)->key_is_set ? (options)->tweak : \
                                ((options)->zero_tweak ? UINT64_C(0) : simon32_integral_splitmix64_next((random_state))), \
                            (options)->rounds)

#define simon32_exact_key_t chilow32_exact_key_t
#define SIMON32_EXACT_BLOCK_BITS CHILOW32_EXACT_BLOCK_BITS
#define simon32_exact_rounds_supported chilow32_exact_rounds_supported
#define simon32_exact_hamming_weight chilow32_exact_hamming_weight
#define simon32_exact_required_spectrum_bytes chilow32_exact_required_spectrum_bytes
#define simon32_exact_domain_size chilow32_exact_domain_size
#define simon32_exact_cube_output_xor chilow32_exact_cube_output_xor
#define simon32_exact_cube_output_histogram chilow32_exact_cube_output_histogram
#define simon32_exact_gpu_cube_output_xor chilow32_exact_gpu_cube_output_xor
#define simon32_exact_gpu_cube_divisibility chilow32_integral_gpu_cube_divisibility

#include "simon32_integral.c"

static void chilow32_integral_gpu_progress(size_t configuration_index,
                                           size_t configuration_count,
                                           void* user_data) {
    (void)user_data;
    simon32_integral_print_configuration_progress(configuration_index,
                                                   configuration_count);
}

static fwht_status_t chilow32_integral_gpu_cube_divisibility(
    const chilow32_exact_key_t* schedules,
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
    return chilow32_exact_gpu_cube_divisibility_with_progress(
        schedules,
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
        gpu_device,
        chilow32_integral_gpu_progress,
        NULL);
}