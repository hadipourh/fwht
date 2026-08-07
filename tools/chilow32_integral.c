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
    "  --tweak <hex64>       One 64-bit tweak for a single configuration.\n"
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
    bool tweak_set;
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
            -1 : ((options)->tweak_set = true, (options)->key_is_set = true, 1)) : 0)
#define SIMON32_INTEGRAL_VALIDATE_EXTRA_OPTIONS(options) \
    (!(options)->key_is_set || ((options)->key_high_set && (options)->key_low_set && (options)->tweak_set))
#define SIMON32_INTEGRAL_WRITE_SINGLE_KEY(output, options) \
    fprintf((output), "0x%016" PRIx64 ",0x%016" PRIx64 ",0x%016" PRIx64, \
            (options)->key_high, (options)->key_low, (options)->tweak)
#define SIMON32_INTEGRAL_CSV_SAMPLE_HEADER "key_mode,key_high_hex,key_low_hex,tweak_hex,num_keys"
#define SIMON32_INTEGRAL_SINGLE_SAMPLE_MODE "single_configuration"
#define SIMON32_INTEGRAL_RANDOM_SAMPLE_MODE "random_configurations"
#define SIMON32_INTEGRAL_SAMPLE_SINGULAR "configuration"
#define SIMON32_INTEGRAL_SAMPLE_PLURAL "configurations"
#define SIMON32_INTEGRAL_PROGRESS_LABEL "configuration"
#define SIMON32_INTEGRAL_INIT_SCHEDULE(schedule, options, random_state) \
    chilow32_exact_init_key((schedule), \
                            (options)->key_is_set ? (options)->key_high : simon32_integral_splitmix64_next((random_state)), \
                            (options)->key_is_set ? (options)->key_low : simon32_integral_splitmix64_next((random_state)), \
                            (options)->key_is_set ? (options)->tweak : simon32_integral_splitmix64_next((random_state)), \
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
    const size_t spectrum_length = chilow32_exact_domain_size();
    const size_t expected_zero_words = (spectrum_length + 63u) / 64u;
    const uint64_t cube_size = UINT64_C(1) << chilow32_exact_hamming_weight(cube_mask);
    fwht_config_t config;
    fwht_context_t* context;
    double* raw_walsh;
    size_t key_index;
    fwht_status_t status = FWHT_SUCCESS;

    if (schedules == NULL || key_count == 0u || out_output_xors == NULL ||
        (track_count_v2 != 0 && (out_min_count_v2 == NULL || out_key_count_at_min_v2 == NULL)) ||
        (track_zero_counts != 0 &&
         (out_zero_count_survivors == NULL || zero_count_survivor_words != expected_zero_words))) {
        return FWHT_ERROR_INVALID_ARGUMENT;
    }
    raw_walsh = (double*)malloc(spectrum_length * sizeof(*raw_walsh));
    if (raw_walsh == NULL) {
        return FWHT_ERROR_OUT_OF_MEMORY;
    }
    config = fwht_default_config();
    config.backend = FWHT_BACKEND_GPU;
    config.gpu_device = gpu_device;
    context = fwht_create_context(&config);
    if (context == NULL) {
        free(raw_walsh);
        return FWHT_ERROR_BACKEND_UNAVAILABLE;
    }
    simon32_integral_initialize_divisibility(track_count_v2 != 0 ? out_min_count_v2 : NULL,
                                              track_count_v2 != 0 ? out_key_count_at_min_v2 : NULL,
                                              track_zero_counts != 0 ? out_zero_count_survivors : NULL,
                                              spectrum_length);
    for (key_index = 0u; key_index < key_count; ++key_index) {
        simon32_integral_print_configuration_progress(key_index, key_count);
        status = chilow32_exact_cube_output_histogram(schedules + key_index,
                                                       cube_base,
                                                       cube_mask,
                                                       raw_walsh,
                                                       spectrum_length);
        if (status != FWHT_SUCCESS) {
            break;
        }
        status = fwht_transform_f64(context, raw_walsh, spectrum_length);
        if (status != FWHT_SUCCESS) {
            break;
        }
        simon32_integral_update_divisibility(raw_walsh,
                                             spectrum_length,
                                             cube_size,
                                             track_count_v2 != 0 ? out_min_count_v2 : NULL,
                                             track_count_v2 != 0 ? out_key_count_at_min_v2 : NULL,
                                             track_zero_counts != 0 ? out_zero_count_survivors : NULL,
                                             out_output_xors + key_index);
    }
    fwht_destroy_context(context);
    free(raw_walsh);
    return status;
}