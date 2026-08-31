# GPU precision comparison: kernel versus transfer (NVIDIA H200)

The first run in this repository that separates the transform itself from the
cost of returning the result to the host, and the first that measures the fp16
Tensor Core path on a datacenter GPU.

| item | value |
|---|---|
| host | `h200gpu001` |
| GPU | NVIDIA H200, compute capability 9.0, 132 SMs |
| CPU | 2 x AMD EPYC 9554 64-Core |
| CUDA toolkit | 12.6.1 |
| date | 2026-08-31 |

Same machine as `../h200_epyc9554_20260829/`, which characterises `int32_t`
across sizes. This run instead fixes a set of batch shapes and compares all
four GPU data types against each other.

## Build and run

```bash
make CXX=/usr/bin/g++ test-gpu
```

`CXX` is set explicitly because the login shell's Spack compiler wrapper fails
on this host.

## Method

Every cell is the median of 20 timed runs after 2 untimed warm-ups, on a
monotonic wall clock. The input is restored on the device before each run, so
repeated in-place transforms cannot grow the values out of range. Two timings
come from each run:

- **kernel** — the transform plus synchronisation, input already on the device.
- **kernel + device-to-host copy** — the same, plus copying the result back.

The host-to-device copy is outside both. All four data types share the same
timed region, which earlier versions of this test did not: `fp64` used a
host-array entry point that performed its own transfers inside the timer, and
`i32` did the same, so neither was comparable to `fp32` or `fp16`.

## What it shows

At n = 32768, batch 10000:

| type | kernel | kernel + copy | kernel share |
|---|---|---|---|
| `i32` | 2304.6 us | 44.7 ms | 5.2% |
| `fp64` | 4276.3 us | 105.4 ms | 4.1% |
| `fp32` | 2349.7 us | 52.9 ms | 4.4% |
| `fp16` | 677.0 us | 26.0 ms | 2.6% |

**The copy dominates.** Backing it out gives about 26 GB/s for every type,
which is pageable-memory bandwidth over PCIe, not a property of the transform.
A caller that leaves data on the device avoids essentially all of it.

**Three of the four types are bandwidth-bound.** `i32` and `fp32` move the same
bytes and take the same time; `fp64` moves twice as many and takes 1.82x as
long.

**The fp16 Tensor Core path is not.** It is 3.47x faster than `fp32` while
moving half the bytes, so about 1.7x of that is the matrix-multiply path rather
than the smaller data. The margin is wider at n = 8192 and 16384, where `fp32`
takes 4.7x and 4.5x the fp16 time.

Below batch 100 every type sits near 20 to 30 us, which is kernel-launch
overhead rather than work, so only the larger batches carry information.

## Exactness

Every `[verify]` line reported exact agreement with the CPU `int32_t` reference,
including fp16, at all eight sizes and all batch sizes.

That agreement is weaker evidence than it looks. fp16 has an 11-bit significand,
so it represents every integer exactly only to 2048 and every even integer to
4096; since Walsh values share n's parity and are bounded by n, exactness is
guaranteed only for n <= 4096. The larger sizes pass because the test uses
random Boolean inputs, whose coefficients sit near sqrt(n) and stay far inside
the representable range. A function with a large coefficient that is not a
multiple of the local spacing (16, at n = 32768) would round, and nothing would
report it.

## Provenance

Console transcript of the run, lightly reformatted: the box-drawing precision
banner and the per-row `[verify]` lines are summarised rather than repeated 40
times, and check marks are transcribed as `OK`. The numbers are unchanged. A
byte-exact copy was written on the host at `/tmp/test_gpu_h200_20260831.txt`.

This is a correctness test that also prints timings, not a benchmark harness, so
it writes no CSV. Treat the figures as indicative of the kernel-versus-transfer
split rather than as a tuned throughput measurement.
