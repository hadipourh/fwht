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
| `gpu_unidentified_20260717/` | GPU | **device never recorded** | superseded |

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
| CPU/OpenMP table, all 8 rows | `draft/report/`, no CSV | **artifact missing** |
| former GPU rows, A30 and H100 | `draft/report/`, no CSV | replaced by the two GPU folders |

## Open items

The paper's CPU/OpenMP table is transcribed from the campaign documented in
`draft/report/report_evaluation.tex`, an Apple M4 and an AMD EPYC 9254 measured
as means over 10 repetitions. Those hosts are real and their numbers are
recorded there, but the raw CSVs were never archived, so nothing in `bench/` can
regenerate or check them. The archived sweeps are a later M4 campaign and a
different server, both medians over 20 samples, which is why their numbers
differ from the table.

Re-measuring both hosts with the 20-sample sweep would give that table an
artifact, make it agree with the latency figure, and remove the discrepancy
where the table claims 2.16x at \(2^{30}\) while the figure text says 2.01x.
Both current GPU servers carry EPYC processors, so the x86 half could be
measured there and kept beside an existing machine record.

The batched sboxU sweep was re-run on 2026-08-30 with its host and GPU
recorded, so the only run left with no machine identity is the superseded GPU
run in `gpu_unidentified_20260717/`. The new sboxU artifacts record
`sboxu_commit = unknown`, but their sboxU revision was confirmed by hashing all
68 C++ sources against the pinned `7066b825c979` checkout.
