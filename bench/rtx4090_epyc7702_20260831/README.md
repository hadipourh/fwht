# GPU comparison against Dao-AILab (NVIDIA RTX 4090)

The only measurement of `pyfwht` against a competing GPU library, and the only
one that exercises the zero-copy DLPack path the paper describes.

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB, driver 580.65.06 |
| CPU | AMD EPYC 7702 64-Core, 128 threads |
| CUDA | `nvcc` 12.8.93; PyTorch 2.11.0+cu128 |
| LibFWHT | 3.0.0 |
| date | 2026-08-31 |

Supersedes an earlier run on a different RTX 4090 host, which was captured one
commit before `fp64` was routed away from the register-tile kernel and so
recorded a regression rather than the library's behaviour.

## Files

- `compare_fast_hadamard_20260831.txt` — `pyfwht` against Dao-AILab's
  `fast-hadamard-transform`. Both libraries transform GPU-resident PyTorch
  tensors with no host transfer inside the timed region; `pyfwht` receives them
  through DLPack without copying. 50 samples after 10 warm-ups.
- `test_gpu_20260831.txt` — the GPU test suite, which also prints the kernel
  time separately from the kernel plus the copy back to the host. The GDDR6X
  counterpart to the HBM3e run in `../h200_epyc9554_20260831/`.
- `environment.txt` — machine, toolkit and library versions.

## What it shows

**`pyfwht` fp16 is the fastest of the six paths at every size.** It averages
2783 GOps/s against Dao's 2063, and at n = 8192 reaches 4331 GOps/s where Dao
reaches 3087, a factor of 1.40. That path is the Tensor Core kernel adapted
from HadaCore.

**`pyfwht` fp32 trails Dao by about 1.42x on average**, 0.057 ms against
0.040 ms at n = 8192. Both libraries run the same arithmetic on the same
device, so the gap is kernel design rather than hardware: `pyfwht` used a
shared-memory kernel with a block-wide barrier on every stage until this
comparison prompted the register-tile kernel, which took n = 8192 from
0.091 ms to 0.057 ms.

**fp64 uses the shared-memory kernel deliberately.** The register-tile path is
slower for 8-byte elements, measured on this hardware at both 16 and 8 elements
per thread, so it is restricted to 4-byte types.

**The kernel is a small part of the elapsed time.** At n = 32768, batch 10000,
the kernels take 5706 us (`int32_t`), 5704 us (fp32), 13571 us (fp64) and
1479 us (fp16), while the same calls including the copy back to the host take
far longer. `int32_t` and fp32 move the same bytes and take the same time,
which is the bandwidth limit showing through, and the same pattern the H200 run
records on a different memory technology.

All 13 correctness tests pass, with exact agreement against the CPU `int32_t`
reference for `int32_t`, fp32, fp64 and fp16 at every size and batch size.

## Reproducing

From the repository root, use a Python environment with CUDA-enabled PyTorch
matching the installed CUDA toolkit. The comparison dependency requires internet
access to install:

```bash
python -m pip install setuptools wheel packaging ninja
USE_CUDA=1 python -m pip install ./python
python -m pip install --no-build-isolation git+https://github.com/Dao-AILab/fast-hadamard-transform.git
python python/examples/compare_fast_hadamard.py --repeats 50 --warmup 10
make CXX=/usr/bin/g++ test-gpu TEST_REQUIRE_GPU=1
```
