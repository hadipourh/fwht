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
| Verbatim copies | `meta/hadamard_transform_cuda.cu`, `meta/hadamard_transform.cpp`, `meta/setup.py`, `meta/test.py` |
| License | BSD 3-Clause |

`src/fwht_cuda_fp16.cuh` is derived from Meta's implementation. The Hadamard
16x16 bit patterns (`had_16_p1`, `had_16_p2`, `had_16_mask`), the
`mma.sync.aligned.m16n8k16` register layout, and the `__shfl_xor_sync`
coalescing strategy all come from that source. The chunked launchers for sizes
256 through 32768 follow its structure.

`meta/` additionally carries near-verbatim copies of the upstream files, kept as
a reference implementation for benchmarking. Those are tracked and published
with this repository, so they are redistributed too, and the upstream files
carry no copyright header of their own.

The BSD 3-Clause license requires that redistributions in source form retain the
copyright notice, the list of conditions, and the disclaimer below. That
requirement covers both the adapted code in `src/` and the copies in `meta/`.

<!--
  Verified against https://github.com/meta-pytorch/applied-ai (LICENSE) on
  2026-08-31: the license is BSD 3-Clause, the copyright line reads exactly
  "Copyright 2024 Meta" with no "(c)" and no "All rights reserved.", and the
  third condition uses the standard "Neither the name of the copyright holder
  nor the names of its contributors" wording rather than naming Meta. The body
  reproduced below is the canonical BSD 3-Clause template that this matches.
-->

```
BSD 3-Clause License

Copyright 2024 Meta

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


### DLPack — zero-copy tensor exchange header

| | |
|---|---|
| Upstream | `dmlc/dlpack`, `include/dlpack/dlpack.h` |
| Used in | `python/include/dlpack/dlpack.h` (bundled verbatim), included by `python/src/bindings.cpp` |
| License | Apache License 2.0 |

The header declares the `DLManagedTensor` structures that `pyfwht` uses to
accept GPU tensors from PyTorch, CuPy and JAX without copying. It is bundled
because recent PyTorch releases no longer ship `dlpack.h`, and the entry points
that depend on it are otherwise dropped from the build without any error.

The file carries its own copyright notice, `Copyright (c) 2017 by
Contributors`. Apache 2.0 is compatible with GPL-3.0 and, like the BSD 3-Clause
material above, it applies to that file while the combined work stays under
GPL-3.0.


## 2. Local benchmarking copies, not distributed

`otherlibs/` holds upstream copies of FFHT, FFTW, Hadamard.jl, SparseFHT,
sboxU, Dao-AILab's `fast-hadamard-transform`, and `hadamard-transform`. They are
used only as comparison baselines, are not compiled into LibFWHT, and are
excluded from version control by `.gitignore`, so this repository does not
redistribute them and they place no notice obligation on it. Each directory
keeps whatever license file it shipped with; consult those before copying any of
them elsewhere.
