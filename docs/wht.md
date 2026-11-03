# Walsh-Hadamard Background

This note gives a practical but precise explanation of the Walsh-Hadamard transform (WHT) and the implementation ideas used inside libfwht. Definitions for technical terms appear inline so newcomers can follow along without a separate glossary.

---

## 1. Intuition: Mixing With ±1 Patterns

The WHT takes an input vector of length `n = 2^k` (k is a non-negative integer) and correlates it with every possible pattern made solely of +1 and −1 values.

- **Walsh basis:** The complete set of +1/−1 patterns. “Basis” means any vector can be written as a weighted sum of these patterns.
- **Walsh spectrum:** The list of all correlation weights (one per basis pattern). Large magnitude values indicate the input strongly resembles that pattern. A sign flip simply means the pattern needs to be inverted.

Formally, if we view the input as a function `f : {0,1}^k → R`, the (unnormalized) Walsh coefficient for pattern `u ∈ {0,1}^k` is

```
W(u) = sum_{x ∈ {0,1}^k} f(x) · (-1)^{u·x}
```

where `u·x` is the bitwise dot product modulo 2 (XOR of pairwise ANDs). This is the version implemented by libfwht; other texts sometimes divide the right-hand side by `n = 2^k` (orthogonal normalization) or by `sqrt(n)` (orthonormal normalization).

When working with Boolean truth tables we map `0 → +1` and `1 → −1` before running the transform. This keeps the spectrum centered around zero, which makes cryptographic metrics such as nonlinearity easier to read.

---

## 2. Matrix View and a Tiny Example

The order-2 Hadamard matrix is:

```
H2 = [[ 1,  1],
	  [ 1, -1]]
```

Larger matrices follow the recursion

```
H_{2n} = [[H_n,  H_n],
		  [H_n, -H_n]]
```

For example, the order-4 matrix is:

```
H4 = [[ 1,  1,  1,  1],
	  [ 1, -1,  1, -1],
	  [ 1,  1, -1, -1],
	  [ 1, -1, -1,  1]]
```

Multiplying `H4` by an input `[a0, a1, a2, a3]` produces the four Walsh coefficients. Naïvely multiplying an `n × n` matrix by a vector costs `n^2` operations, which becomes `4^k` when `n = 2^k`—far too slow beyond tiny inputs.

---

## 3. Fast Walsh-Hadamard Transform (FWHT)

FWHT reorganizes the same math into `k` stages of **butterflies**. A butterfly is the two-point map `(x, y) → (x + y, x − y)`. Every stage doubles the distance between the partners:

```
Stage 0: stride 1  → combine neighbors
Stage 1: stride 2  → combine pairs two apart
...
Stage k-1: stride 2^(k-1) → combine the two halves
```

Key points:
- **Operation count:** Each stage has `n / 2` butterflies and each butterfly performs one addition and one subtraction. The total is `k · 2^k = n · log2(n)` arithmetic operations for `n = 2^k`.
- **Recursive form:** One step of the FWHT can be written as `FWHT_{2n}(a, b) = (FWHT_n(a + b), FWHT_n(a − b))`, which is just the matrix recursion expressed over vectors `a` (first half) and `b` (second half).
- **Power-of-two requirement:** Each stage splits the data into two equal halves, so `n` must stay divisible by two all the way down. libfwht checks this via `fwht_is_power_of_2()` before launching a transform.
- **Normalization:** libfwht leaves the spectrum unscaled by default. To invert that transform, apply it again and divide by `n`; scaling by `1 / sqrt(n)` produces the orthonormal transform `H_n / sqrt(n)`.

Because every stage performs `n` additions/subtractions, the total work satisfies the recurrence `T(n) = 2 · T(n/2) + n`, whose solution is `T(n) = n log2 n`.

---

## 4. Data Types and Numerical Intent

- **`int32` (fast default):** Exact arithmetic as long as intermediate sums stay in range. Suits Boolean and cryptographic workloads where determinism matters.
- **`int32` safe mode:** Uses checked additions and subtractions to detect overflow. It returns `FWHT_ERROR_OVERFLOW`; as with most in-place checked operations, do not use the partially transformed buffer after an error.
- **`float64`:** Doubles the dynamic range and keeps fractional terms, useful for probability distributions or filtering pipelines.
- **`float32` and `float16`:** CUDA batch APIs provide `float32`; the device-pointer FP16 API accepts binary16 data. FP16 can trade accuracy for throughput. There is no public bfloat16 API.

---

## 5. CPU Techniques Inside libfwht

1. **SIMD (Single Instruction, Multiple Data):** AVX2/SSE2 on x86 and NEON on ARM allow one instruction to update multiple butterflies when the relevant path is available in the build.
2. **Cache-friendly batching:** `fwht_i32_batch` and `fwht_f64_batch` operate on many signals of the same length, which can improve locality and reduce per-transform overhead.
3. **Bit-packed Boolean input:** `fwht_boolean_packed` and `fwht_boolean_batch` accept `uint64_t`-packed truth tables, reducing caller-side input storage. The CPU implementation expands the bits to `int32_t` $\pm1$ values and then uses the regular optimized butterfly; it is not a direct popcount-domain transform.

---

## 6. GPU Techniques Inside libfwht

### 6.1 Shared-memory tiling

CUDA shared memory is an explicitly managed on-chip scratchpad. We tile a large vector into chunks that fit inside shared memory, run multiple butterfly stages there, then write the chunk back to global memory. This minimizes expensive global loads/stores.

### 6.2 Bank-conflict-aware strides

Shared memory is divided into banks (hardware lanes). When two threads address the same bank, the hardware serializes the access. We pick radix sizes and strides so threads land on different banks, especially on GPUs with 32 banks where naive strides would conflict.

### 6.3 Warp shuffles

A warp is the smallest scheduling unit on NVIDIA GPUs (32 threads). **Warp shuffle instructions** let threads exchange register values without touching memory. LibFWHT's multi-element shuffle path applies to batched transforms with $32 < n \le 512$ when that optimization is enabled.

### 6.4 Persistent GPU contexts

Creating CUDA buffers and streams inside every API call adds overhead. libfwht exposes `fwht_gpu_context_*` helpers that reuse those resources. The host-facing compute calls still transfer their inputs and outputs and synchronize before returning.

---

## 7. Tensor Core Path

The FP16 device API accepts IEEE-754 binary16 buffers. For CUDA devices with compute capability 8.0 through 9.x and supported sizes ($256$ through $32768$), it attempts the optimized FP16 path; otherwise it falls back to conversion through the FP32 CUDA transform. There is no public bfloat16 path.

- **Precision:** FP16 values have limited range and precision. Use `int32_t` or `double` when exact coefficients are required.
- **Fallback:** Unsupported architectures, sizes, or optimized-kernel failures use the FP16-to-FP32 conversion path instead of failing solely because the optimized path is unavailable.

---

## 8. Putting Theory Into Practice

1. **FWHT computes a dense Walsh spectrum in $O(n \log_2 n)$ operations** for `n = 2^k`.
2. **CPU optimizations** (SIMD and batching) reduce constant factors. Packed Boolean input reduces the size of the caller's truth table before the CPU path expands it for the butterfly.
3. **GPU optimizations** (tiling, bank-aware strides, warp shuffles) harness thousands of threads efficiently.
4. **FP16 GPU execution** can improve throughput when its precision and range are appropriate for the workload.

Because libfwht consolidates all of these techniques behind a stable API, beginners can focus on correct data preparation while experts still get access to high-end features such as GPU profiling, persistent contexts, and mixed-precision kernels.

---

## 9. Two Useful Properties to Remember

- **Self-inverse up to scaling:** Applying the WHT twice brings you back to the original signal up to a factor of `n`. In symbols, `H_n · H_n = n · I_n`, where `I_n` is the identity matrix. Practically, this means you can invert a transform by running FWHT again and then dividing by `n`.
- **Energy preservation with orthonormal scaling:** If you scale by `1/√n` to form `H_n / √n`, then the total energy (sum of squares) of the input equals the total energy of the spectrum. This is the Walsh analogue of Parseval’s identity for the Fourier transform.
