# Benchmark data index

Every measurement run lives in its own folder named for the hardware it ran on,
with a `README.md` recording the machine, the command, and which paper claims it
supports. Nothing measured should sit loose in `bench/`.

Naming is `<device>_<host-cpu>_<date>` for GPU runs and `<cpu>_<os>_<date>` for
host runs.

## By backend

| folder | backends | machine | status |
|---|---|---|---|
| `m4_macos_20260717/` | CPU, OpenMP | Apple M4, 10 cores | current, cited by the paper |
| `m4_macos_20260830/` | CPU, OpenMP, Python comparisons | Apple M4, 10 cores | current; its CPU/OpenMP sweep is a second sample |
| `epyc7742_linux_20260717/` | CPU, OpenMP | AMD EPYC 7742, 128 cores | superseded by `epyc7742_linux_20260830/` |
| `epyc7742_linux_20260830/` | CPU, OpenMP, FFHT | AMD EPYC 7742, 256 workers | current, transcribed |
| `epyc9554_linux_20260830/` | CPU (8-worker OpenMP, batched sboxU), GPU (sboxU kernel) | AMD EPYC 9554 + H200 | current; FFHT half superseded by 7742 |
| `h200_epyc9554_20260829/` | GPU | NVIDIA H200 | current |
| `h200_epyc9554_20260831/` | GPU | NVIDIA H200 | current; kernel vs transfer, all four data types |
| `rtxpro6000_epyc9534_20260830/` | GPU | RTX PRO 6000 Blackwell | current |
| `rtx4090_epyc7702_20260831/` | GPU | RTX 4090 | current; the only Dao-AILab comparison |

`benchmarks.md` is the running log of all these runs, including the FFTW, FFHT,
`Hadamard.jl`, and Python comparisons that produced table rows rather than
plotted curves.

## Which paper claims have backing data

Verified against the files themselves:

| claim | source | status |
|---|---|---|
| OpenMP overtakes CPU at \(2^{18}\); 4.13x at \(2^{22}\); 2.01x at \(2^{30}\) | `m4_macos_20260717/` | backed |
| 2.00x versus `sboxU` at \(2^{29}\) | `m4_macos_20260717/` | backed |
| 2.7 to 4.2x versus `FFTW`, single thread | `m4_macos_20260830/` | **contradicted: measured 2.47-3.26x** |
| pyfwht versus `Hadamard.jl` and SymPy | `m4_macos_20260830/` | backed |
| `FFHT` faster on single-thread x86 | `epyc7742_linux_20260830/` | backed, transcribed |
| GPU kernel 17.709 ms and end-to-end 358.880 ms at \(2^{30}\) | `h200_epyc9554_20260829/` | backed |
| Per-data-type kernel vs copy table; fp16 3.47x fp32 | `h200_epyc9554_20260831/` | backed, transcript only |
| pyfwht fp16 ahead of Dao-AILab at every size | `rtx4090_epyc7702_20260831/` | backed, transcript only |

## Open items

Every table and figure in the paper is now backed by a folder here. The
CPU/OpenMP table takes its Apple M4 rows from `m4_macos_20260717/` and its x86
rows from `epyc7742_linux_20260830/`, and the values match those CSVs exactly.

One gap remains. The EPYC 7742 file was reconstructed from a console
transcript, so its `cpu_min_us`, `cpu_max_us`, `openmp_min_us`, `openmp_max_us`
and the two speedup bounds are empty in all 21 rows. The medians the paper
quotes are present and correct; what is missing is the spread of the 20
samples. Nothing in the paper claims dispersion for those rows, so no statement
is unsupported, but the file cannot show how stable the speedups are. Re-running
the sweep on that host with the tool, rather than transcribing it, would fill
the columns without changing a number.

The sboxU artifacts record `sboxu_commit = unknown`. Their revision was
confirmed instead by hashing all 68 C++ sources against the pinned
`7066b825c979` checkout.
