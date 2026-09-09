#!/bin/sh
# Dry-run only: no full-codebook allocation, result file, or GPU required.
check_run() {
    expected_status=$1
    expected_text=$2
    shift 2
    actual_status=0
    actual_output=$("$@" 2>&1) || actual_status=$?
    if [ "$actual_status" -ne "$expected_status" ]; then
        printf 'Unexpected exit status %s (expected %s): %s\n%s\n' \
            "$actual_status" "$expected_status" "$*" "$actual_output" >&2
        exit 1
    fi
    case "$actual_output" in
        *"$expected_text"*) ;;
        *) printf 'Missing "%s": %s\n%s\n' "$expected_text" "$*" "$actual_output" >&2; exit 1 ;;
    esac
}

for program in beanie_linear beanie_dl beanie_linear_sweep beanie_dl_sweep; do
    case "$program" in
        beanie_linear) set -- --input-mask 0x1 --output-mask 0x1 ;;
        beanie_dl) set -- --input-difference 0x1 --output-mask 0x1 ;;
        beanie_linear_sweep) set -- --fixed-side input --csv-output build/beanie_unused_dry_run.csv ;;
        beanie_dl_sweep) set -- --csv-output build/beanie_unused_dry_run.csv ;;
    esac
    set -- "./build/$program" "$@" --num-keys 2 --seed 0x1234 --backend cpu --dry-run
    check_run 0 'Forward window: [3,5), backward window: [2,5)' "$@" --rounds-r1 2 --rounds-r2 3
    check_run 0 'Forward window: [2,5), backward window: [3,5)' "$@" --rounds-r1 3 --rounds-r2 2
    check_run 0 'Forward window: [5,7), backward window: [4,7)' "$@" --total-rounds 7 --rounds-r1 2 --rounds-r2 3
    check_run 0 'Forward window: [0,9), backward window: [8,9)' "$@" --total-rounds 9 --rounds-r1 9 --rounds-r2 1
    check_run 0 'Forward window: [3,5), backward window: [2,5)' "$@" --rounds 2 --rounds-r2 3
    check_run 1 'must not exceed --total-rounds' "$@" --rounds-r1 6 --rounds-r2 3
    check_run 1 'must not exceed --total-rounds' "$@" --rounds-r1 2 --rounds-r2 6
    check_run 1 'must be in [1, 9]' "$@" --rounds-r1 0 --rounds-r2 3
    check_run 1 '--total-rounds expects' "$@" --total-rounds 0 --rounds-r1 2 --rounds-r2 3
    check_run 1 '--total-rounds expects' "$@" --total-rounds 10 --rounds-r1 2 --rounds-r2 3
    check_run 1 '--total-rounds expects' "$@" --total-rounds 4294967295 --rounds-r1 2 --rounds-r2 3
    check_run 1 '--total-rounds is only valid in U-shape mode' "$@" --total-rounds 7 --rounds 3
done
set -- ./build/beanie_integral --num-keys 2 --seed 0x1234 --cube-mask 0xf --backend cpu --dry-run
check_run 0 'parent/TKS=5 (bottom suffixes)' "$@" --rounds-r1 2 --rounds-r2 3
check_run 0 'parent/TKS=7 (bottom suffixes)' "$@" --total-rounds 7 --rounds-r1 2 --rounds-r2 3
check_run 1 'must not exceed --total-rounds' "$@" --rounds-r1 6 --rounds-r2 3
check_run 1 '--total-rounds expects' "$@" --total-rounds 10 --rounds-r1 2 --rounds-r2 3
printf 'BEANIE round-option self-test passed\n'
