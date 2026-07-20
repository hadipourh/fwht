#include "../tools/speck32_sweep_common.h"

#include <stdio.h>

static int check_entry(const speck32_sweep_top_entry_t* entry,
                       uint32_t expected_mask,
                       double expected_value) {
    return entry->mask == expected_mask && entry->value == expected_value;
}

int main(void) {
    static const double values[] = {1.0, -0.75, 0.5, -0.25};
    speck32_sweep_top_entry_t entries[2];

    speck32_sweep_collect_top_entries(values, 4u, 0u, 2u, entries);
    if (!check_entry(&entries[0], 0u, 1.0) ||
        !check_entry(&entries[1], 1u, -0.75)) {
        fprintf(stderr, "top-k ranking with index zero enabled failed\n");
        return 1;
    }

    speck32_sweep_collect_top_entries(values, 4u, 1u, 2u, entries);
    if (!check_entry(&entries[0], 1u, -0.75) ||
        !check_entry(&entries[1], 2u, 0.5)) {
        fprintf(stderr, "top-k ranking with index zero excluded failed\n");
        return 1;
    }

    puts("sweep top-k regression test passed");
    return 0;
}