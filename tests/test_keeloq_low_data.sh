#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEST_DIR=$(mktemp -d)
trap 'rm -rf "$TEST_DIR"' EXIT

run_slide() {
    local steps=$1 output=$2
    "$ROOT_DIR/build/keeloq_low_data_slide" \
        --data-size 64 --trials 1 --seed 0x20260802 \
        --structure oracle-orbit --macro-steps "$steps" \
        --match-mask 0xffffffff --distinguished-mask 0 \
        --csv-output "$output"
}

run_slide 1 "$TEST_DIR/q1.csv"
run_slide 2 "$TEST_DIR/q2.csv"

awk -F, 'NR == 2 && $8 == 63 && $9 == 63 && $10 == 63 { ok = 1 } END { exit !ok }' \
    "$TEST_DIR/q1.csv"
awk -F, 'NR == 2 && $8 == 62 && $9 == 62 && $10 == 62 { ok = 1 } END { exit !ok }' \
    "$TEST_DIR/q2.csv"

if "$ROOT_DIR/build/keeloq_low_data_slide" \
    --data-size 65536 --trials 1 --structure random --macro-steps 1 \
    --match-mask 0xffffffff --csv-output "$TEST_DIR/invalid.csv" >/dev/null 2>&1; then
    printf '%s\n' 'accepted a data size that is not below 2^16' >&2
    exit 1
fi

"$ROOT_DIR/build/keeloq_integral" \
    --rounds 528 --num-keys 2 --seed 1 --cube-mask 0x00007fff \
    --backend cpu --report-output "$TEST_DIR/integral.txt" --dry-run \
    >"$TEST_DIR/integral-plan.txt"
rg -q 'cube dimension: 15' "$TEST_DIR/integral-plan.txt"
rg -q 'points per key: 32768' "$TEST_DIR/integral-plan.txt"

printf '%s\n' 'KeeLoq low-data structural and integral tests passed'
