# Benchmark data index

Every measurement run lives in its own folder named for the hardware it ran on,
with a `README.md` recording the machine, the command, and which paper claims it
supports. Nothing measured should sit loose in `bench/`. "The paper" in these
files is the LibFWHT paper, [ePrint 2026/1997](https://eprint.iacr.org/2026/1997).

Naming is `<device>_<host-cpu>_<date>` for GPU runs and `<cpu>_<os>_<date>` for
host runs.

## By backend

| folder | backends | machine | status |
|---|---|---|---|
| `m4_macos_20260717/` | CPU, OpenMP | Apple M4, 10 cores | current, cited by the paper |
| `m4_macos_20260830/` | CPU, OpenMP, Python comparisons | Apple M4, 10 cores | current; its CPU/OpenMP sweep is a second sample |
| `epyc7742_linux_20260717/` | CPU, OpenMP | AMD EPYC 7742, 128 cores | sweep to \(2^{29}\) |
| `epyc7742_linux_20260830/` | CPU, OpenMP, FFHT | AMD EPYC 7742, 256 workers | current |
| `epyc9554_linux_20260830/` | CPU (8-worker OpenMP, batched sboxU), GPU (sboxU kernel) | AMD EPYC 9554 + H200 | current |
| `h200_epyc9554_20260829/` | GPU | NVIDIA H200 | current |
| `h200_epyc9554_20260831/` | GPU | NVIDIA H200 | kernel vs transfer, all four data types |
| `rtxpro6000_epyc9534_20260830/` | GPU | RTX PRO 6000 Blackwell | current |
| `rtx4090_epyc7702_20260831/` | GPU | RTX 4090 | comparison against Dao-AILab |

`benchmarks.md` is the running log of all these runs, including the FFTW, FFHT,
`Hadamard.jl`, and Python comparisons that produced table rows rather than
plotted curves.
