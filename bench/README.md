# Benchmark data index

Every measurement run lives in its own folder named for the hardware it ran on,
with a `README.md` recording the machine, the command, and which paper claims it
supports. Nothing measured should sit loose in `bench/`.

Naming is `<device>_<host-cpu>_<date>` for GPU runs and `<cpu>_<os>_<date>` for
host runs.

## By backend

| folder | backends | machine | status |
|---|---|---|---|
| `m4_macos_20260717/` | CPU, OpenMP | Apple M4, 10 cores | current |
| `epyc7742_linux_20260717/` | CPU, OpenMP | AMD EPYC 7742, 128 cores | current, but not the paper's x86 host |
| `h200_epyc9554_20260829/` | GPU | NVIDIA H200 | current |
| `rtxpro6000_epyc9534_20260830/` | GPU | RTX PRO 6000 Blackwell | current |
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
| 2.7 to 4.2x versus `FFTW`, single thread | `benchmarks.md`, 2026-04-18 | backed |
| GPU kernel 17.709 ms and end-to-end 358.880 ms at \(2^{30}\) | `h200_epyc9554_20260829/` | backed |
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

Two runs have no host recorded anywhere, the report included: the batched
12-worker sboxU host sweep in `benchmarks.md`, and the superseded GPU run in
`gpu_unidentified_20260717/`.
