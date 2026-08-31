# Third-party code

LibFWHT is distributed under the GNU General Public License version 3 or later,
as stated in `LICENSE`. That license governs the project as a whole. Some parts
of the project originate elsewhere and carry their own, GPL-compatible terms,
which continue to apply to those parts. This file records them.

There are two distinct cases below, and they carry different obligations.


## 1. Code adapted into the library itself

This is code that ships inside the compiled library, so its license terms travel
with every binary LibFWHT produces.

### Meta HadaCore — fp16 Tensor Core Hadamard transform

| | |
|---|---|
| Upstream | `meta-pytorch/applied-ai`, `hadamard_transform_cuda.cu` |
| Used in | `src/fwht_cuda_fp16.cuh` (adapted), `src/fwht_cuda.cu` (small-N warp-shuffle kernels) |
| Reference copy | `meta/hadamard_transform_cuda.cu` |
| License | BSD 3-Clause |

`src/fwht_cuda_fp16.cuh` is derived from Meta's implementation. The Hadamard
16x16 bit patterns (`had_16_p1`, `had_16_p2`, `had_16_mask`), the
`mma.sync.aligned.m16n8k16` register layout, and the `__shfl_xor_sync`
coalescing strategy all come from that source. The chunked launchers for sizes
256 through 32768 follow its structure.

The BSD 3-Clause license requires that redistributions in source form retain the
copyright notice, the list of conditions, and the disclaimer below.

<!--
  ATTENTION: the copyright line and license text below must be replaced with the
  verbatim contents of the upstream LICENSE file before any public release. The
  BSD 3-Clause attribution is asserted by the header comment in
  src/fwht_cuda_fp16.cuh and has not been checked against the upstream
  repository from this machine. If upstream turns out to use different terms,
  this section must be rewritten to match them. Apache-2.0 would also be
  GPL-3.0-compatible; a copyleft license would not be, and would require
  removing the adapted code.
-->

```
BSD 3-Clause License

Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

BSD 3-Clause is a permissive license and is compatible with GPL-3.0. Combining
it into a GPL-3.0 project is allowed, the combined work is distributed under
GPL-3.0, and LibFWHT's own license does not change. The terms above continue to
apply to Meta's contribution.


## 2. Unmodified libraries kept for benchmarking

`otherlibs/` holds upstream copies of libraries used only as comparison
baselines. They are not compiled into LibFWHT and are not part of its build.
Each keeps its own license file, which is where its terms live.

| Directory | License | File |
|---|---|---|
| `FFHT/` | MIT | `LICENSE.md` |
| `Hadamard.jl/` | MIT, Steven G. Johnson | `LICENSE.md` |
| `daoslab/` | BSD 3-Clause | `LICENSE` |
| `fftw-3.3.10/` | GPL-2.0-or-later | `COPYING` |
| `hadamard-transform/` | MIT | `LICENSE` |
| `sboxU/` | Leo Perrin, see file | `LICENSE.md` |
| `SparseFHT/` | **no license file present** | — |

`meta/` holds a reference copy of Meta's original CUDA implementation, used for
comparison, alongside standalone reference scripts. It carries no license file
of its own; its terms are those recorded in section 1.

Two items need attention before a public release: `SparseFHT/` carries no
license file, so its redistribution terms are unknown, and `meta/` should carry
a copy of the upstream license rather than relying on this file.
