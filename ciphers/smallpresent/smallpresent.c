#include "smallpresent.h"

#include <string.h>

static const uint8_t kSmallpresentSbox[16] = {
    0xc, 0x5, 0x6, 0xb, 0x9, 0x0, 0xa, 0xd,
    0x3, 0xe, 0xf, 0x8, 0x4, 0x7, 0x1, 0x2
};

static const uint8_t kSmallpresentInverseSbox[16] = {
    0x5, 0xe, 0xf, 0x8, 0xc, 0x1, 0x2, 0xd,
    0xb, 0x4, 0x6, 0x3, 0x0, 0x7, 0x9, 0xa
};

uint64_t smallpresent_block_mask(unsigned int ns) {
    const unsigned int bits = 4u * ns;

    if (ns == 0u || ns > SMALLPRESENT_MAX_NS) {
        return 0u;
    }
    return bits == 64u ? UINT64_MAX : (UINT64_C(1) << bits) - 1u;
}

size_t smallpresent_domain_size(unsigned int ns) {
    const unsigned int bits = 4u * ns;

    if (ns == 0u || ns > SMALLPRESENT_MAX_EXACT_NS || bits >= 8u * sizeof(size_t)) {
        return 0u;
    }
    return (size_t)1u << bits;
}

static uint64_t smallpresent_sbox_layer(uint64_t state, unsigned int ns, int inverse) {
    uint64_t output = 0u;
    unsigned int index;
    const uint8_t* table = inverse ? kSmallpresentInverseSbox : kSmallpresentSbox;

    for (index = 0u; index < ns; ++index) {
        output |= (uint64_t)table[(state >> (4u * index)) & 0xfu] << (4u * index);
    }
    return output;
}

static uint64_t smallpresent_permute(uint64_t state, unsigned int ns, int inverse) {
    const unsigned int bits = 4u * ns;
    uint64_t output = 0u;
    unsigned int index;

    for (index = 0u; index < bits; ++index) {
        const unsigned int destination = index == bits - 1u
            ? bits - 1u
            : (inverse ? 4u * index : ns * index) % (bits - 1u);

        output |= ((state >> index) & 1u) << destination;
    }
    return output;
}

static void smallpresent_update_key(uint8_t key_bits[80], unsigned int round_counter) {
    uint8_t rotated[80];
    uint8_t sbox_input = 0u;
    uint8_t sbox_output;
    unsigned int index;

    for (index = 0u; index < 80u; ++index) {
        rotated[index] = key_bits[(index + 80u - 61u) % 80u];
    }
    memcpy(key_bits, rotated, sizeof(rotated));
    for (index = 0u; index < 4u; ++index) {
        sbox_input |= key_bits[76u + index] << index;
    }
    sbox_output = kSmallpresentSbox[sbox_input];
    for (index = 0u; index < 4u; ++index) {
        key_bits[76u + index] = (sbox_output >> index) & 1u;
    }
    for (index = 0u; index < 5u; ++index) {
        key_bits[15u + index] ^= (round_counter >> index) & 1u;
    }
}

static uint64_t smallpresent_extract_round_key(const uint8_t key_bits[80], unsigned int ns) {
    uint64_t round_key = 0u;
    unsigned int index;

    for (index = 0u; index < 4u * ns; ++index) {
        round_key |= (uint64_t)key_bits[16u + index] << index;
    }
    return round_key;
}

int smallpresent_init_schedule(smallpresent_schedule_t* schedule,
                               const uint8_t master_key[SMALLPRESENT_KEY_BYTES],
                               unsigned int ns,
                               unsigned int rounds) {
    uint8_t key_bits[80];
    unsigned int index;

    if (schedule == NULL || master_key == NULL || ns == 0u || ns > SMALLPRESENT_MAX_NS ||
        rounds == 0u || rounds > SMALLPRESENT_MAX_ROUNDS) {
        return 0;
    }
    for (index = 0u; index < 80u; ++index) {
        key_bits[index] = (master_key[SMALLPRESENT_KEY_BYTES - 1u - index / 8u] >> (index % 8u)) & 1u;
    }
    memset(schedule, 0, sizeof(*schedule));
    schedule->ns = ns;
    schedule->rounds = rounds;
    for (index = 0u; index <= rounds; ++index) {
        schedule->round_keys[index] = smallpresent_extract_round_key(key_bits, ns);
        if (index < rounds) {
            smallpresent_update_key(key_bits, index + 1u);
        }
    }
    return 1;
}

uint64_t smallpresent_encrypt_block(const smallpresent_schedule_t* schedule, uint64_t plaintext) {
    uint64_t state;
    unsigned int index;

    if (schedule == NULL) {
        return 0u;
    }
    state = plaintext & smallpresent_block_mask(schedule->ns);
    for (index = 0u; index < schedule->rounds; ++index) {
        state ^= schedule->round_keys[index];
        state = smallpresent_sbox_layer(state, schedule->ns, 0);
        state = smallpresent_permute(state, schedule->ns, 0);
    }
    return state ^ schedule->round_keys[schedule->rounds];
}

uint64_t smallpresent_decrypt_block(const smallpresent_schedule_t* schedule, uint64_t ciphertext) {
    uint64_t state;
    unsigned int index;

    if (schedule == NULL) {
        return 0u;
    }
    state = ciphertext ^ schedule->round_keys[schedule->rounds];
    for (index = schedule->rounds; index > 0u; --index) {
        state = smallpresent_permute(state, schedule->ns, 1);
        state = smallpresent_sbox_layer(state, schedule->ns, 1);
        state ^= schedule->round_keys[index - 1u];
    }
    return state;
}