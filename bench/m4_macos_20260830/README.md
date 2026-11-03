# Cross-library benchmark environment: Apple M4

Comparisons against other Walsh-Hadamard implementations, from Python (SymPy,
Hadamard.jl) and from C (FFTW), plus a second CPU versus OpenMP sweep, measured
on the development laptop. Backend is the host CPU path; this folder holds no
GPU data.

| item | value |
|---|---|
| host | Apple M4 (arm64), macOS |
| cores | 10 |
| pyfwht | built against the in-repo `src/`, CPU and AUTO backends |
| date | 2026-08-30 |

## Files

`sympy_vs_pyfwht.csv` — pyfwht against SymPy's reference transform, \(2^{6}\)
to \(2^{19}\), 14 rows, all `PASS` with exact agreement. pyfwht is 579x to
8165x faster. This measures a compiled backend against a pure-Python reference.

`pyfwht_vs_hadamardjl.csv` — pyfwht's AUTO backend against Julia's Hadamard.jl,
\(2^{6}\) to \(2^{30}\), 25 rows, 5 repetitions each, Julia given 10 threads,
all `PASS` with max abs diff 0.

`fwht_cpu_openmp_m4.csv` — paired CPU versus OpenMP sweep, \(2^{10}\) to
\(2^{30}\), 21 rows, 20 balanced paired samples per size, 10 OpenMP workers.
Every size passed its check. Same tool and settings as
`../m4_macos_20260717/`, so it is a second sample of that sweep; the table is in
`../benchmarks.md`.

The FFTW files are described with their results below.

## Result that changed

pyfwht leads on 19 of 25 sizes. Hadamard.jl leads on the top 6, from
\(2^{25}\) upward, by 1.02x at \(2^{25}\) rising to 1.61x at \(2^{30}\).

The earlier undated run reported pyfwht ahead at 24 of 25 sizes with
Hadamard.jl leading only at \(2^{30}\) by 1.37x. The crossover is therefore not
a single end point but begins at \(2^{25}\), where the working set leaves cache
and the comparison becomes bandwidth bound. The paper's text was updated to
match this measurement.

`fftw_vs_libfwht.csv` and `fftw_vs_libfwht_run2.csv` — LibFWHT against FFTW's
rank-\(n\) size-2 DHT route, 46 rows each covering single-thread and
forced-OpenMP modes, all `PASS` with max abs diff 0.

Single-thread is reproducible to within 0.04x per size across the two runs:
**2.47x to 3.26x**, narrowing from 3.2x at \(2^{8}\) to about 2.5x at
\(2^{28}\). Threaded is stable only above \(2^{20}\), at **1.0x to 2.1x**;
below that it is dominated by thread overhead and the ordering is not
reproducible between runs.

Run 1's \(2^{10}\) threaded row is an artifact from external load, 0.002324 s
against 0.000121 s in run 2. Quote run 2.

## Why these runs exist

Both benchmarks previously produced no artifact, and both called
`pyfwht.transform`, an entry point that no longer exists in the package. The
scripts now call `fwht_f64_backend`, which has the same in-place float64
semantics, and both write a CSV.

## Reproduce

```bash
python bench/compare_sympy_fwht.py \
  --csv bench/m4_macos_20260830/sympy_vs_pyfwht.csv

python bench/compare_pyfwht_vs_hadamardjl.py \
  --min-power 6 --max-power 30 --repeat 5 --julia-threads 10 \
  --csv bench/m4_macos_20260830/pyfwht_vs_hadamardjl.csv

make thread-bench
./build/compare_fwht_cpu_openmp \
  --threads 10 --min-exp 10 --max-exp 30 \
  --samples 20 --min-sample-ms 100 \
  --check-max-exp 20 --check-trials 2 \
  --csv bench/m4_macos_20260830/fwht_cpu_openmp_m4.csv

make -C bench fftw
./bench/compare_fftw_fwht --csv bench/m4_macos_20260830/fftw_vs_libfwht.csv
```

The Hadamard.jl command needs an upstream Hadamard.jl checkout, by default in
`otherlibs/Hadamard.jl`, which is not part of this repository. Pass
`--julia-project <path>` to use another location. The FFTW command needs FFTW
installed where `pkg-config` can find it.
