#ifndef LIBFWHT_TOOLS_DISCOVERY_ZC_V2_H
#define LIBFWHT_TOOLS_DISCOVERY_ZC_V2_H

#include <stddef.h>
#include <stdint.h>

#define DISCOVERY_V2_UNSEEN UINT8_C(0xfe)

typedef struct {
    uint32_t fixed_mask;
    uint32_t free_mask;
    uint8_t min_walsh_v2;
    uint8_t keys_above_min_v2;
} discovery_v2_entry_t;

static uint8_t discovery_nonzero_i64_v2(int64_t value) {
    const uint64_t magnitude = value < 0
        ? (uint64_t)(-(value + 1)) + UINT64_C(1)
        : (uint64_t)value;

#if defined(__GNUC__) || defined(__clang__)
    return (uint8_t)__builtin_ctzll(magnitude);
#else
    uint8_t valuation = 0u;
    uint64_t remaining = magnitude;

    while ((remaining & UINT64_C(1)) == 0u) {
        ++valuation;
        remaining >>= 1u;
    }
    return valuation;
#endif
}

static void discovery_v2_update(uint8_t* min_walsh_v2,
                                uint8_t* key_count_at_min_v2,
                                int64_t walsh_numerator) {
    uint8_t valuation;

    if (walsh_numerator == 0) {
        return;
    }
    valuation = discovery_nonzero_i64_v2(walsh_numerator);
    if (*min_walsh_v2 == DISCOVERY_V2_UNSEEN || valuation < *min_walsh_v2) {
        *min_walsh_v2 = valuation;
        *key_count_at_min_v2 = 1u;
    } else if (valuation == *min_walsh_v2) {
        ++*key_count_at_min_v2;
    }
}

static int discovery_v2_entry_better(const discovery_v2_entry_t* left,
                                     const discovery_v2_entry_t* right) {
    if (left->min_walsh_v2 != right->min_walsh_v2) {
        return left->min_walsh_v2 > right->min_walsh_v2;
    }
    if (left->keys_above_min_v2 != right->keys_above_min_v2) {
        return left->keys_above_min_v2 > right->keys_above_min_v2;
    }
    if (left->fixed_mask != right->fixed_mask) {
        return left->fixed_mask < right->fixed_mask;
    }
    return left->free_mask < right->free_mask;
}

static void discovery_v2_insert_top(discovery_v2_entry_t* entries,
                                    size_t* entry_count,
                                    size_t entry_capacity,
                                    discovery_v2_entry_t candidate) {
    size_t insertion;

    if (*entry_count < entry_capacity) {
        entries[*entry_count] = candidate;
        insertion = *entry_count;
        ++*entry_count;
    } else {
        if (!discovery_v2_entry_better(&candidate, &entries[entry_capacity - 1u])) {
            return;
        }
        entries[entry_capacity - 1u] = candidate;
        insertion = entry_capacity - 1u;
    }
    while (insertion > 0u && discovery_v2_entry_better(&entries[insertion], &entries[insertion - 1u])) {
        const discovery_v2_entry_t temporary = entries[insertion - 1u];

        entries[insertion - 1u] = entries[insertion];
        entries[insertion] = temporary;
        --insertion;
    }
}

#endif