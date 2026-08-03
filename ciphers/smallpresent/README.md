# SmallPRESENT Exact Comparison Sweeps

`smallpresent-comparison-sweep` performs an exhaustive comparison of three
key-averaged distinguishers over every nonzero input difference $\alpha$ and
output difference or mask $\beta$. It intentionally supports only
SmallPRESENT-1 and SmallPRESENT-2. The SmallPRESENT-2 run has $255^2 = 65,025$
input/output pairs and $255^3 = 16,581,375$ boomerang-linear candidates; larger
variants are not practical for an all-pairs exact CPU sweep.

For each sampled key $K$, with $E = E_K$, the CSV ranks:

$$
B_K(\alpha, \beta) = \Pr_x\left[
E^{-1}(E(x) \mathbin{\oplus} \beta) \mathbin{\oplus}
E^{-1}(E(x \mathbin{\oplus} \alpha) \mathbin{\oplus} \beta) = \alpha
\right]
$$

$$
C_K(\alpha, \beta)^2 =
\left(
\mathop{\mathbb{E}}_x (-1)^{\langle
E(x) \mathbin{\oplus} E(x \mathbin{\oplus} \alpha), \beta
\rangle}
\right)^2
$$

$$
L_K(\alpha, \beta, \gamma)^2 =
\left(
\mathop{\mathbb{E}}_x (-1)^{\langle e_{K,\alpha,\beta}(x), \gamma\rangle}
\right)^2,
\qquad
e_{K,\alpha,\beta}(x) =
E^{-1}(E(x) \mathbin{\oplus} \beta) \mathbin{\oplus}
E^{-1}(E(x \mathbin{\oplus} \alpha) \mathbin{\oplus} \beta) \mathbin{\oplus} \alpha.
$$

The boomerang metric is a probability. Differential-linear and
boomerang-linear metrics are squared correlations, making all three ranking
values nonnegative and directly suitable for average or stable aggregation.

Build the tool with:

```sh
make NO_CUDA=1 smallpresent-comparison-sweep
```

Run the all-pairs average comparison with reproducible random keys:

```sh
./build/smallpresent_comparison_sweep \
  --ns 2 --rounds 5 --num-keys 20 --seed 0x1234 \
  --discovery-mode average --top 20 --backend openmp --threads 10 \
  --csv-output smallpresent_comparison_r5_average.csv --force
```

For stable discovery, at least two keys are required. It ranks
$\operatorname{mean}(m_K) - \operatorname{sampleStdDev}(m_K)$ for each positive
per-key metric $m_K$:

```sh
./build/smallpresent_comparison_sweep \
  --ns 2 --rounds 5 --num-keys 20 --seed 0x1234 \
  --discovery-mode stable --top 20 --backend openmp --threads 10 \
  --csv-output smallpresent_comparison_r5_stable.csv --force
```

The unified CSV uses `attack` values `boomerang`, `differential_linear`, and
`boomerang_linear`. The latter additionally contains the nonzero
`return_error_mask_hex` $\gamma$.

Run the focused checks with:

```sh
make NO_CUDA=1 test-smallpresent test-smallpresent-comparison-sweep
```