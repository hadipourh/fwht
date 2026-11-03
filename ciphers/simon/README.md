# Simon32 Exact Tools

This folder has the exact Simon32/64 code for libfwht.

Core files:

- `simon32_exact.h`: public API
- `simon32_exact.c`: exact linear, differential-linear, boomerang-linear, and cube parity core
- `simon32_gpu.cu`: CUDA one-mask and cube/integral backends
- `simon32_gpu_sweep.cu`: native CUDA linear, differential-linear, and boomerang-linear sweeps
- `test_simon32_exact.c`: self-test
- `simon32_linear_sweep.py`: sweep fixed input and output masks
- `simon32_dl_sweep.py`: sweep fixed input differences

Tools and focused tests are in the repository-level `tools/` and `tests/`
directories:

- `tools/simon32_linear.c` and `tools/simon32_dl.c`: one-mask exact analyses
- `tools/simon32_linear_sweep.c`, `tools/simon32_dl_sweep.c`, and
  `tools/simon32_boomerang_linear_sweep.c`: shared-process sweeps
- `tools/simon32_integral.c`: cube/integral parity discovery
- `tests/test_simon32_integral.c`: constant-sum and divisibility reducer self-test

## Cipher

SIMON 32/64 is a 32-bit block cipher with a 64-bit key from the SIMON/SPECK family (Beaulieu et al., NSA 2013).

- Block: 32 bits (two 16-bit words x, y)
- Key: 64 bits (four 16-bit key words, loaded little-endian)
- Rounds: 32
- Round function: (x, y) → (y ⊕ f(x) ⊕ k_i, x), where f(x) = (S¹x ∧ S⁸x) ⊕ S²x
- Key schedule: z_0 sequence, key constant c = 0xFFFC

Test vector (from the original paper):

```
Key:        1918 1110 0908 0100
Plaintext:  6565 6877
Ciphertext: c69b e9bb
```

## Build

From the repository root:

```bash
make test-simon32 NO_CUDA=1
make test-simon32-integral NO_CUDA=1
make simon32-linear NO_CUDA=1
make simon32-dl NO_CUDA=1
make simon32-boomerang-linear-sweep NO_CUDA=1
make simon32-integral NO_CUDA=1
```

When `nvcc` is installed and usable, libfwht enables CUDA automatically. Build
without `NO_CUDA=1`:

```bash
make test-simon32
make test-simon32-integral
make simon32-linear
make simon32-dl
make simon32-boomerang-linear-sweep
make simon32-integral
```

The `simon32-linear` target also builds `build/simon32_linear_sweep`, and `simon32-dl`
also builds `build/simon32_dl_sweep`. `simon32-integral` builds
`build/simon32_integral`.

`simon32-boomerang-linear-sweep` builds
`build/simon32_boomerang_linear_sweep`.

## Self-Tests

```bash
./build/test_simon32_exact
./build/test_simon32_integral
```

## Direct Sweep Backends

`build/simon32_linear_sweep` and `build/simon32_dl_sweep` are the primary
discovery commands. The examples use `--selector-weight 1` for 32 one-bit
selectors or `--selector-weight 1-2` for all 528 one-bit and two-bit selectors.
The latter is the default.

Create an output directory once:

```bash
mkdir -p build/simon32_runs
```

GPU performance: the sweep now generates spectra, runs the FWHT, and reduces
ranking, ZC, and Walsh-$v_2$ data on device. This removes the former full
codebook and spectrum host/device round trips; only ranking records, the final
ZC bitmap, and bounded Walsh-$v_2$ results return to the host. With
`--chunk-size 1`, `--codebook` is disabled because it cannot be reused.

Inspect the exact memory plan with `--dry-run` before using these commands.
They request ranking, all-key ZC, and finite Walsh-$v_2$ results from the same
GPU sweep, so no separate discovery passes are needed.

Combined stable linear sweep for one-bit fixed input masks:

```bash
./build/simon32_linear_sweep \
  --rounds 11 \
  --num-keys 6 \
  --seed 0x1234 \
  --fixed-side input \
  --selector-weight 1 \
  --discovery-mode stable \
  --top 128 \
  --v2-top 128 \
  --chunk-size 1 \
  --backend gpu \
  --csv-output build/simon32_runs/linear_r11_stable_k6_gpu.csv \
  --zc-csv-output build/simon32_runs/linear_r11_zc_k6_gpu.csv \
  --v2-csv-output build/simon32_runs/linear_r11_v2_k6_gpu.csv \
  --force
```

Combined stable differential-linear sweep for one-bit input differences:

```bash
./build/simon32_dl_sweep \
  --rounds 11 \
  --num-keys 6 \
  --seed 0x1234 \
  --selector-weight 1 \
  --discovery-mode stable \
  --top 128 \
  --v2-top 128 \
  --chunk-size 1 \
  --backend gpu \
  --csv-output build/simon32_runs/dl_r11_stable_k6_gpu.csv \
  --zc-csv-output build/simon32_runs/dl_r11_zc_k6_gpu.csv \
  --v2-csv-output build/simon32_runs/dl_r11_v2_k6_gpu.csv \
  --force
```

### Lower-Tail Discovery

`--discovery-mode lower-tail` ranks a candidate by the mean absolute
coefficient over its weakest sampled keys. For $n$ keys and
`--tail-fraction q`, it retains $m=\lceil qn\rceil$ values per candidate and
reports

$$
S_q = \frac{1}{m}\sum_{i=1}^{m}|c|_{(i)},
$$

where the values are ordered from smallest to largest. This rewards uniformly
large correlations without penalizing unusually strong keys, while allowing a
small weak-key population to reduce the score. The default is `q=0.20`; a
20-key sweep therefore retains the weakest four keys.

The implementation is exact, not a moment approximation. CPU/OpenMP and CUDA
keep $m$ slot-major FP32 minima planes and update them once after each FWHT. The
additional accumulator storage is $4m2^{32}$ bytes per selector: 64 GiB at
`m=4`, in addition to the 32 GiB working spectrum. Use `--dry-run` to inspect
the actual chunk requirement before running.

For example, run a lower-tail GPU linear discovery sweep:

```bash
./build/simon32_linear_sweep \
  --rounds 11 \
  --num-keys 20 \
  --seed 0x1234 \
  --fixed-side input \
  --selector-weight 1 \
  --discovery-mode lower-tail \
  --tail-fraction 0.20 \
  --top 128 \
  --chunk-size 1 \
  --backend gpu \
  --csv-output build/simon32_runs/linear_r11_lower_tail_k20_gpu.csv \
  --force
```

The differential-linear sweep accepts the same `--discovery-mode lower-tail`
and `--tail-fraction` options. Its device reducer continues to exclude the
trivial zero output mask.

For a single exact differential-linear selector, pass a `--selectors-file` that
contains one input difference instead of `--selector-weight`. That selector
uses the same CPU/OpenMP and device-resident GPU paths as the sweep. The two
options cannot be combined. The one-mask tool
`build/simon32_dl --input-difference <hex32>` also evaluates one input difference.

## Discovery-Selected Distribution Figures

`simon32_pinned_distribution.py` selects the largest score from a SIMON32
linear or differential-linear stable/RMS/lower-tail ranking CSV, samples that
pinned pair over fresh GPU keys, then writes PDF and PNG distribution figures.
The sampled CSV records the selection mode, metric, score, rank, source sweep
filename, and lower-tail $q/m$ provenance when applicable. The plotted key
distribution is always the new sample; the discovery objective only chooses the
pinned pair.

For example, create a 10,000-key figure from the 11-round stable linear sweep
above:

```bash
python3 ciphers/simon/simon32_pinned_distribution.py \
  --sweep-csv build/simon32_runs/linear_r11_stable_k6_gpu.csv \
  --selection-mode stable \
  --num-keys 10000 \
  --seed 0x20260817 \
  --gpu-device 0 \
  --csv-out build/simon32_runs/linear_r11_stable_distribution_k10000.csv \
  --figure-out build/simon32_runs/linear_r11_stable_distribution_k10000
```

For a lower-tail sweep CSV, pass `--selection-mode lower-tail`; the figure
records and labels the retained fraction and number of weak-key samples.

Use `--dry-run` to show the selected row and both commands without launching a
full-domain experiment. `--no-plot` retains the sampled CSV without rendering.

## Boomerang-Linear Discovery

`build/simon32_boomerang_linear_sweep` ranks return-error masks for a fixed input
difference $\alpha$, ciphertext shift $\beta$, and return-error mask $\gamma$. For a key
$K$ and encryption permutation $E_K$, it evaluates

$$
r_{K,\alpha,\beta}(x) =
E_K^{-1}(E_K(x) \oplus \beta) \oplus
E_K^{-1}(E_K(x \oplus \alpha) \oplus \beta),
\qquad
e_{K,\alpha,\beta}(x) = r_{K,\alpha,\beta}(x) \oplus \alpha,
$$

then applies one FWHT to the return-error histogram to obtain

$$
\operatorname{BLCT}_K(\alpha,\beta,\gamma) =
\sum_e \#\{x : e_{K,\alpha,\beta}(x)=e\}(-1)^{\langle \gamma,e \rangle}.
$$

The command excludes the trivial $\gamma=0$ coefficient. It uses the exact
pair symmetry $e(x)=e(x\oplus\alpha)$, so it evaluates $2^{31}$ representatives for each
nonzero $(\alpha,\beta)$ pair and adds two to the corresponding histogram bin.

`--input-selector-weight 1|1-2` and `--output-selector-weight 1|1-2` control
the two selector sweeps independently; `--selector-weight` configures both.
The default is the Cartesian product of all 528 nonzero weight-one/two values
on each side. `--input-difference <hex32>` and `--output-difference <hex32>`
pin either side to one nonzero value and replace that side's selector sweep.

Pinned CPU/OpenMP run:

```bash
./build/simon32_boomerang_linear_sweep \
  --rounds 8 \
  --key 0x1918111009080100 \
  --input-difference 0x00000001 \
  --output-difference 0x00000002 \
  --backend openmp \
  --csv-output build/simon32_runs/bl_r8_pinned.csv \
  --force
```

Stable CUDA discovery over all one-bit input/ciphertext-shift pairs:

```bash
./build/simon32_boomerang_linear_sweep \
  --rounds 11 \
  --num-keys 6 \
  --seed 0x1234 \
  --selector-weight 1 \
  --discovery-mode stable \
  --top 128 \
  --chunk-size 1 \
  --backend gpu \
  --csv-output build/simon32_runs/bl_r11_stable_k6_gpu.csv \
  --force
```

On CUDA, each chunk uploads only its paired selector controls and the current
key schedule. The forward codebook when requested, return-error pair histogram,
FP64 spectrum, FWHT, RMS/stable accumulators, and top-$k$ reduction remain on
device. The host receives only the bounded top-$k$ records. A full-domain chunk
uses 32 GiB for the spectrum and 16 GiB for pair counts; RMS/stable aggregation
adds 32 GiB, and `--codebook` adds 16 GiB. As with the direct sweeps, a GPU
chunk of one pair disables `--codebook` because it has no reuse opportunity.

## Discovery Modes And Auxiliary Outputs

`--discovery-mode rms|stable` selects root-mean-square ranking (the default) or
mean absolute correlation minus sample standard deviation. Stable mode requires
at least two random keys. `--selector-weight 1|1-2` chooses the 32 one-bit
selectors or all 528 one-bit/two-bit selectors (the default).

Ranking uses `--csv-output PATH`, ZC uses `--zc-csv-output PATH`, and
Walsh-$v_2$ uses `--v2-csv-output PATH`; requested output paths must differ.
Each ZC row is zero for every tested key. Each `$v_2$` row reports the minimum
2-adic valuation of its nonzero raw Walsh numerators and the number of keys
above that minimum; an all-zero pair is ZC-only.

The consumers are independent: ZC uses a packed bitmap, about 0.5 GiB per active
selector at the full `2^32` domain; Walsh-$v_2$ uses two one-byte arrays, about
8 GiB. Requesting both uses about 8.5 GiB, while either property can run without
ranking state. Property-only multi-key runs evaluate every tested key but do not
allocate RMS/stable ranking accumulators. Walsh-$v_2$ supports at most 255 keys
because its count-at-floor state is one byte.

## Cube/Integral Analysis

`build/simon32_integral` evaluates the cube
$\{b \oplus s : s \subseteq m\}$, where `--cube-base b` defaults to zero and
`--cube-mask m` supplies the free coordinates. The base must have zeroes in the
free coordinates.

Without a divisibility CSV, the tool streams the XOR sum $C_K$ of encrypted cube
outputs. It checks whether the full 32-bit sum is constant across sampled keys.
It also reports the GF(2) kernel of $C_K \oplus C_{K_0}$: every output mask in
this kernel has a component XOR sum that is constant across the tested keys,
even when the full output-XOR sum is not constant. This is the cheap
XOR-integral property, not an exact-balance claim.

Single-key CPU evaluation with a nonzero base. The base and free mask do not
overlap, so the cube has a fixed high half and eight free low bits:

```bash
./build/simon32_integral \
  --rounds 8 \
  --key 0x1918111009080100 \
  --cube-base 0x12340000 \
  --cube-mask 0x000000ff \
  --backend cpu
```

Sampled-key integral constant-parity discovery on OpenMP. The tool reports the
kernel of the 63 output-XOR differences relative to the first of these 64
deterministic keys; this does not claim a property for all keys:

```bash
./build/simon32_integral \
  --rounds 8 \
  --num-keys 64 \
  --seed 0x1234 \
  --cube-base 0x12340000 \
  --cube-mask 0x0000ffff \
  --backend openmp \
  --threads 8
```

Inspect automatic backend selection with a dimension-20 cube. `auto` chooses
CUDA when it is available at this threshold, otherwise it selects the CPU/OpenMP
path:

```bash
./build/simon32_integral \
  --rounds 8 \
  --num-keys 64 \
  --seed 0x1234 \
  --cube-base 0x12300000 \
  --cube-mask 0x000fffff \
  --backend auto \
  --dry-run
```

On a CUDA-enabled build, explicit selection uses `--backend gpu` and
`--gpu-device`; it intentionally fails rather than falling back when CUDA is
unavailable:

```bash
./build/simon32_integral \
  --rounds 8 \
  --num-keys 64 \
  --seed 0x1234 \
  --cube-base 0x12300000 \
  --cube-mask 0x000fffff \
  --backend gpu \
  --gpu-device 0 \
  --dry-run
```

Each tested key produces one 32-bit output-XOR sum $C_K$. For a component mask
$\beta$, its one-count parity is $\langle\beta,C_K\rangle$. The tool reports a
basis for every $\beta$ whose parity remains constant over the tested keys,
and labels the constant parity of each basis vector. This is exact for the
supplied key sample; it makes no Markov, wrong-key, or coefficient-independence
assumption. The CPU/OpenMP path streams the cube in Gray-code order with $O(1)$
memory. The CUDA parity backend reduces cube outputs per device block and copies
only those partial XORs to the host. `--backend auto` selects CUDA when available
for parity cubes of dimension at least 20; use `--backend gpu` to require it.
One key gives the full 32-dimensional kernel trivially, so only a multi-key run
tests cross-key constancy. Each additional key can only preserve or shrink the
reported kernel. Use independent key samples for discovery and follow-up
validation; a finite sample does not prove a property for all $2^{64}$ keys.

### All-Output Count Divisibility

`--v2-csv-output` enables the separate, all-output component-count analysis. For
each tested key it builds the cube output histogram

$$
H(y) = \#\{x \in \mathcal C : E_K(x) = y\},
$$

then applies one FWHT to obtain $W(\beta)$. The exact component one-count is

$$
N_\beta = \frac{2^d - W(\beta)}{2},
$$

where $d$ is the cube dimension. The CSV retains the requested top nontrivial
finite values of $v_2(N_\beta)$ across all tested keys, so it omits $v_2=0$
because divisibility by $2^0=1$ is tautological. A zero count is divisible by
every power of two and is therefore excluded from the finite floor; request
`--zero-csv-output` to record masks with $N_\beta=0$ for every tested key.
The reported valuation is $v_2(N_\beta)$, not $v_2(W(\beta))$; the Walsh value
is the exact intermediate used to recover the component count.

This mode evaluates every nonzero output mask, rather than only output bits. It
is intentionally opt-in and requires `--force`: the exact 32-bit histogram/WHT
buffer is 32 GiB; finite-$v_2$ tracking adds 8 GiB; the optional all-zero bitmap
adds 0.5 GiB. On CPU/OpenMP these are host allocations. On CUDA, the histogram,
FWHT, and metadata updates are device-resident; only the 8 GiB finite-$v_2$
metadata and optional 0.5 GiB zero bitmap are copied to the host for CSV output.
The selected CUDA device therefore needs at least 40 GiB for finite-$v_2$ alone,
or 40.5 GiB when the all-zero bitmap is requested. A zero-count CSV can itself
contain many masks, so keep it opt-in.

Inspect a CPU/OpenMP count-divisibility run before allocating its 40 GiB working
set:

```bash
./build/simon32_integral \
  --rounds 8 \
  --num-keys 64 \
  --seed 0x1234 \
  --cube-base 0x12340000 \
  --cube-mask 0x0000ffff \
  --backend openmp \
  --threads 8 \
  --v2-top 256 \
  --v2-csv-output build/simon32_runs/integral_r8_count_v2.csv \
  --dry-run
```

On a CUDA-enabled build, the same request keeps the full spectrum on the chosen
device. Automatic backend selection prefers CUDA for every all-output
divisibility request because its FWHT is always over $2^{32}$ values:

```bash
./build/simon32_integral \
  --rounds 8 \
  --num-keys 64 \
  --seed 0x1234 \
  --cube-base 0x12340000 \
  --cube-mask 0x0000ffff \
  --backend gpu \
  --gpu-device 0 \
  --v2-top 256 \
  --v2-csv-output build/simon32_runs/integral_r8_count_v2_gpu.csv \
  --zero-csv-output build/simon32_runs/integral_r8_zero.csv \
  --dry-run
```

After reviewing either plan, replace `--dry-run` with `--force` to execute it.
The `min_component_count_v2` field is the exact finite floor over the tested key
sample; `keys_above_min_v2` counts tested keys with a strictly larger valuation
or a zero component count.

Dimension 27 and above requires an explicit `--force`. Inspect the plan first:

```bash
./build/simon32_integral \
  --rounds 8 \
  --key 0x1918111009080100 \
  --cube-mask 0x07ffffff \
  --backend openmp \
  --threads 8 \
  --dry-run
```

After reviewing the `2^27`-point plan, replace `--dry-run` with `--force` to run
it. Parity, finite component-count divisibility, and all-zero component discovery
are independent consumers; request only the result required for the experiment.

## GPU Backend Notes

- `build/simon32_dl`, `build/simon32_linear_sweep`,
  `build/simon32_dl_sweep`, and `build/simon32_integral` accept
  `--backend auto|cpu|openmp|gpu`.
- The linear, DL, and boomerang-linear tools accept `--gpu-device N` (default 0).
  Setting `CUDA_VISIBLE_DEVICES` before launch also selects a physical GPU.
- Integral parity and count divisibility use `--gpu-device N` for their direct
  CUDA kernels.
- Pinned-pair queries do not allocate a codebook or invoke the FWHT.
- Integral parity uses its own direct CUDA kernel and does not allocate a
  codebook or invoke the FWHT. Integral count divisibility instead builds its
  cube histogram, applies the device-resident FWHT, and tracks finite `$v_2$`
  and optional zero-count metadata without copying the 32 GiB spectrum to host.

The full $2^{32}$ spectrum is 32 GiB in FP64. A GPU DL sweep additionally
uses a 16 GiB pair-count histogram while constructing each spectrum; ZC and
Walsh-$v_2$ add their documented 0.5 GiB and 8 GiB auxiliary buffers. Inspect
the plan and ensure the selected GPU has enough memory before execution.

- `--dl-histogram-mode auto` selects a direct `double` histogram when the pair-count buffer would not fit in available HBM. Use `pair` to force the bandwidth-optimized path or `direct` to force the memory-saving path. Direct mode does not currently support pre-FWHT DDT artifacts.
- `--ddt-v2-csv-output` and `--ddt-zero-csv-output` are supported on the DL GPU sweep. The device updates DDT zero-survivor and $v_2$ metadata from those pair counts before FWHT, reduces finalists on-device, and transfers only bounded candidates plus per-selector zero counts. When only DDT output is requested (no ranking, ZC, or Walsh-$v_2$), the sweep skips spectrum expansion and the FWHT entirely.
