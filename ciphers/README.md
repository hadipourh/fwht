# Cipher Analysis Guide

This directory contains exact reduced-round analysis tools built on LibFWHT.
The shared workflows cover linear, differential-linear, and integral analysis.
Some targets also provide boomerang-linear discovery.

This guide defines the common analysis contract.
Each target README remains the authority for its block layout, key encoding, round window, command-line options, and backend support.

## Target Documentation

- [SIMON-32](simon/README.md): linear, differential-linear, boomerang-linear, and integral tools.
- [SPECK-32](speck/README.md): linear, differential-linear, boomerang-linear, and integral tools.
- [KATAN32](katan/README.md): linear, differential-linear, pinned-pair, and integral tools.
- [ChiLow-32](chilow/README.md): linear, differential-linear, and integral tools for the tweakable construction.
- [KeeLoq](keeloq/README.md): linear, differential-linear, and integral tools.
- [BEANIE](beanie/README.md): linear, differential-linear, and integral tools.
- [RC5-16](rc5/README.md): exact full-block analysis of RC5 with 16-bit words and 32-bit blocks.
- [SmallPresent](smallpresent/README.md): a small-domain comparison target for linear and differential-linear workflows.
- `byte2/` and `byte4/`: 16-bit validation targets with no separate README. Their small domain lets `tests/test_analysis_contract.c` check the claims of this contract by brute force, which a 32-bit target's full spectrum is too large to allow.

The legacy `rc532_*` command names implement RC5-16/r/16: both 16-bit words are packed into a complete 32-bit block, so its linear, differential-linear, and integral results cover the full block-codebook domain.

## Analysis Contract

For a cipher permutation $E_k : \mathbb{F}_2^n \to \mathbb{F}_2^n$, every exact full-codebook result evaluates all $2^n$ inputs for the stated key and round window.
The tools report normalized Walsh coefficients as correlations.
Do not call a reported correlation a bias unless it is explicitly divided by two.

Every cipher integration must define the following items explicitly:

- block width, word layout, bit numbering, and natural unsigned-integer mask order;
- key or configuration encoding and deterministic sampled-key generation;
- round-window convention, including the meaning of any start-round or offset parameter;
- forward encryption and inverse decryption oracles for that exact convention;
- supported analysis directions and whether the backend is CPU, OpenMP, CUDA, or a fallback;
- known-answer, inverse, and reduced-round tests.

Never infer an omitted round convention from a target's name or default number of rounds.
Do not silently truncate masks, differences, keys, or output words.

## Full-Codebook Linear Analysis

For nonzero masks $\alpha,\beta \in \mathbb{F}_2^n$, the linear correlation is

$$
\operatorname{Cr}^{\mathrm{Lin}}_k(\alpha,\beta)
= 2^{-n}
  \sum_{x \in \mathbb{F}_2^n}
  (-1)^{\langle \alpha,x \rangle + \langle \beta,E_k(x) \rangle}.
$$

Fixing one side allows one WHT to compute every coefficient on the other side.
For a fixed input mask $\alpha$, construct the output-indexed sign table

$$
t_k(y)=(-1)^{\langle \alpha,E_k^{-1}(y) \rangle}.
$$

Its WHT over $y$ gives every output-mask correlation.
For a fixed output mask $\beta$, construct the input-indexed sign table

$$
u_k(x)=(-1)^{\langle \beta,E_k(x) \rangle}.
$$

Its WHT over $x$ gives every input-mask correlation.
Use the target's forward or inverse codebook only when it can be reused enough to justify its memory cost.
Otherwise, stream the required oracle evaluations.

## Full-Codebook Differential-Linear Analysis

For a nonzero input difference $\delta$ and output mask $\beta$, define

$$
\operatorname{Cr}^{\mathrm{DL}}_k(\delta,\beta)
= 2^{-n}
  \sum_{x \in \mathbb{F}_2^n}
  (-1)^{\langle \beta,E_k(x)+E_k(x+\delta) \rangle}.
$$

Build the output-difference histogram

$$
N_{k,\delta}(\gamma)
= \#\{x : E_k(x)+E_k(x+\delta)=\gamma\}.
$$

The normalized WHT of $N_{k,\delta}$ gives every output-mask coefficient for the fixed difference.
For the reverse orientation, use the corresponding inverse-cipher derivative histogram.
Do not transform a raw list of derivative values when the histogram is sufficient.

The zero output mask is trivial because $\operatorname{Cr}^{\mathrm{DL}}_k(\delta,0)=1$.
Discovery and auxiliary-output paths must exclude that mask.

The pairs $x,x+\delta$ contribute the same derivative output.
Implementations may enumerate one representative from each pair and restore the multiplicity exactly.

## Selector Sweeps

The default exact discovery space fixes a small selector and exhausts the free side through one WHT per selector and key.
For an $n$-bit target, the standard selector set contains every nonzero mask or difference of Hamming weight one or two:

$$
q = n + \binom{n}{2}.
$$

For $n=32$, this gives $q=528$ fixed selectors and $q(2^{32}-1)$ nontrivial pairs per orientation.
Use the one-bit selector mode when an experiment specifically requires 32 selectors.
Do not enumerate all $2^n$ fixed selectors by default.

Where a sweep provides `--selectors-file`, it replaces selector-weight
enumeration with an explicit list of hexadecimal or decimal `uint32` selectors.
It is mutually exclusive with `--selector-weight`; see the target README and
`--help` for the selector orientation and parser details.

Sweep outputs must record sufficient provenance to reproduce each row, including the cipher, round window, selector orientation, selector value, key mode, sampled-key count, random seed, ranking mode, and output rank.
Use separate output paths for distinct sweeps and derived auxiliary results.

## Multi-Key Discovery And Confirmation

For one key, preserve the signed correlation.
Across keys, never rank candidates by the signed mean because opposite signs can cancel.

For discovery, use stable ranking whenever at least two independently sampled keys are available.
For a candidate $\pi$, let $c_i(\pi)$ be its correlation under sampled key $k_i$, and define $a_i(\pi)=|c_i(\pi)|$.
With $K \geq 2$ discovery keys, compute

$$
\overline{a}(\pi)=\frac{1}{K}\sum_{i=1}^{K}a_i(\pi),
\qquad
s_a(\pi)=\left(
  \frac{1}{K-1}\sum_{i=1}^{K}
  \left(a_i(\pi)-\overline{a}(\pi)\right)^2
\right)^{1/2},
$$

and rank by

$$
S(\pi)=\overline{a}(\pi)-s_a(\pi).
$$

The stable score favors correlations that persist across keys and penalizes candidates driven by a small number of outlier keys.
The current sweep binaries expose this policy as `--discovery-mode stable`.
They retain `--discovery-mode rms` for RMS-based ranking compatibility.
The SIMON-32, SPECK-32, KATAN32, and RC5-16 linear and differential-linear sweeps additionally offer `--discovery-mode lower-tail`, which ranks by the mean absolute correlation over the weakest `--tail-fraction` of the sampled keys, for finding pairs that stay usable on the worst keys rather than on average.

Confirm selected pairs on a new, independent key sample rather than reusing discovery keys.
For confirmation coefficients $d_i$, report

$$
\operatorname{RMS}_{\mathrm{conf}}
= \left(\frac{1}{K_{\mathrm{conf}}}
  \sum_{i=1}^{K_{\mathrm{conf}}}d_i^2\right)^{1/2}.
$$

The mean square estimates the selected pair's key-averaged second moment.
Its square root has ordinary finite-sample variation and is not generally an unbiased estimator of population RMS.
The discovery score and confirmation RMS measure different quantities, so they need not agree.

## Auxiliary Discovery Outputs

The sweep backends can retain auxiliary properties in addition to a ranked CSV.

- Zero-correlation output records pairs that are exactly zero for every tested key.
- Walsh $v_2$ output ranks nonzero raw Walsh numerators by their minimum two-adic valuation across tested keys, then by the number of keys attaining that floor.
- Differential-linear sweeps may also provide pre-WHT DDT output. `--ddt-v2-csv-output`
  ranks nonzero derivative-histogram cells by their minimum two-adic valuation;
  `--ddt-zero-csv-output` records cells that are exactly zero for every tested
  key. These describe raw output-difference counts, not Walsh coefficients.

An all-key zero candidate belongs only in the zero-correlation output.
For a nonzero input difference of a permutation, exclude the trivial DDT cell
at output difference zero from DDT discovery output.
Auxiliary state is opt-in because it requires substantial memory at a full 32-bit domain.
Pre-WHT DDT output and its backend coverage are target-specific. The target
README and command `--help` define the available outputs, limits, and defaults.

## Integral Cube Analysis

An integral cube ranges over

$$
\{\mathit{cube\_base} + z : z \subseteq \mathit{cube\_mask}\}.
$$

The base must not set a coordinate selected by the mask.
Integral frontends evaluate the XOR of selected output words over this cube and can reduce key-to-key output differences to find output-component parities that remain constant across the sampled keys.
Such a kernel is exact for the tested keys only.
Adding independent keys can only shrink it.

Cube-sweep support is target-specific. BEANIE, KATAN32, KeeLoq, RC5-16, SIMON32,
SPECK32, and ChiLow-32 expose `--cube-mask-sweep`. This mode fixes `cube_base` to zero and
evaluates the 32 cubes

$$
\mathtt{0xffffffff} \mathbin{\mathtt{xor}} (1 \ll b),
\qquad 0 \leq b < 32,
$$

so each cube has exactly one inactive input bit.
Per-cube output files receive an `inactive-bit-XX` suffix to preserve provenance.
ChiLow-32 additionally offers `--cube-mask-sweep-active <k>` to evaluate all
$\binom{32}{k}$ cubes with exactly $k$ active input bits; its base is a
template for the inactive coordinates. Consult a target's `--help` before
assuming either sweep form is available.

Some integral commands also provide all-component zero-count and $v_2$ analysis through a full output histogram and WHT.
These modes require the same full-domain memory planning as linear and differential-linear spectra.

## Memory And Backend Rules

Exact 32-bit full-codebook analysis is intentionally memory-intensive.
A `uint32_t` codebook of $2^{32}$ outputs uses 16 GiB.
An FP64 spectrum of the same length uses 32 GiB.
Raw unnormalized Walsh numerators can reach $\pm 2^{32}$, so an `int32_t` spectrum cannot represent every exact coefficient.

Follow these rules:

- Run `--dry-run` before a full-domain job and require explicit force flags for allocations.
- Prefer streaming for one-off queries and reuse one direction-specific codebook only when it amortizes its cost.
- Reuse transform contexts and contiguous buffers across same-sized work.
- Keep GPU data resident when a target provides a device-resident build, histogram, transform, and reduction path.
- Parallelize over keys or bounded selector chunks, never by allocating a full-domain buffer per worker.
- Treat CPU, OpenMP, and CUDA availability as target-specific capabilities rather than interchangeable guarantees.

## Adding Or Extending A Cipher

1. Define the exact round-reduced encryption and decryption conventions.
2. Record block, key, word, and bit-order conventions in the target README.
3. Add known-answer and encrypt-decrypt inversion tests before analysis code.
4. Implement linear and differential-linear table or histogram builders using LibFWHT rather than a private transform implementation.
5. Add fixed-selector enumeration with one-bit and one-or-two-bit modes.
6. Implement deterministic multi-key aggregation, stable discovery, and independent confirmation support.
7. Add integral cube analysis when the target supports it, including the one-inactive-bit sweep when the active domain is 32 bits.
8. Add CPU/OpenMP checks and CUDA equivalence checks where a CUDA backend exists.
9. Document memory requirements, unsupported directions, and exact command examples in the target README.

## Validation Checklist

- Verify published vectors and encryption-decryption inversion.
- Check round boundaries, including the first and final supported reduced rounds.
- Compare small domains against brute-force scalar reference code.
- Verify that forward and inverse orientations use the same mask order and normalization.
- Check that a DL zero output mask is excluded from nontrivial discovery output.
- Verify selector counts: 32 for one-bit mode and 528 for one-or-two-bit 32-bit mode.
- Check stable-score accumulation against an offline calculation of mean absolute correlation and sample standard deviation.
- Confirm selected pairs on keys not used in discovery.
- Check that integral cube sweeps enumerate each of the 32 one-inactive-bit masks once and use distinct output paths.
- Compare CPU, OpenMP, and CUDA results on tractable samples before scheduling a full-domain run.