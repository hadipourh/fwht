#include "../tools/sweep_common.h"
#include "../tools/speck32_sweep_common.h"
#include "../tools/byte2_sweep_common.h"
#include "../tools/byte4_sweep_common.h"
#include "../tools/beanie_sweep_common.h"

#include <stdio.h>

static int check_entry(const sweep_top_entry_t* entry,
                       uint32_t expected_mask,
                       double expected_value) {
    return entry->mask == expected_mask && entry->value == expected_value;
}

int main(void) {
    static const double values[] = {1.0, -0.75, 0.5, -0.25};
    sweep_top_entry_t entries[2];

    sweep_collect_top_entries(values, 4u, 0u, 2u, entries);
    if (!check_entry(&entries[0], 0u, 1.0) ||
        !check_entry(&entries[1], 1u, -0.75)) {
        fprintf(stderr, "top-k ranking with index zero enabled failed\n");
        return 1;
    }

    sweep_collect_top_entries(values, 4u, 1u, 2u, entries);
    if (!check_entry(&entries[0], 1u, -0.75) ||
        !check_entry(&entries[1], 2u, 0.5)) {
        fprintf(stderr, "top-k ranking with index zero excluded failed\n");
        return 1;
    }

    puts("sweep top-k regression test passed");
    /* Compatibility names and cipher adapters must preserve the same ranking. */
    speck32_sweep_top_entry_t legacy[2];
    beanie_sweep_top_entry_t beanie[2];
    byte2_sweep_top_entry_t byte2[2];
    byte4_sweep_top_entry_t byte4[2];
    speck32_sweep_collect_top_entries(values, 4u, 1u, 2u, legacy);
    beanie_sweep_collect_top_entries(values, 4u, 1u, 2u, beanie);
    byte2_sweep_collect_top_entries(values, 4u, 2u, byte2);
    byte4_sweep_collect_top_entries(values, 4u, 2u, byte4);
    for (size_t i = 0; i < 2; ++i) {
        if (!check_entry(&legacy[i], entries[i].mask, entries[i].value) ||
            !check_entry(&beanie[i], entries[i].mask, entries[i].value) ||
            byte2[i].mask != i || byte2[i].value != values[i] ||
            byte4[i].mask != i || byte4[i].value != values[i]) return 1;
    }
    puts("sweep compatibility adapters passed");
    return 0;
}
