# From Meta's HadaCore implementation in the public meta-pytorch/applied-ai
# repository, kept here as a reference implementation for benchmarking.
#
# Copyright 2024 Meta
# Licensed under the BSD 3-Clause License. The copyright notice, conditions
# and disclaimer that license requires are reproduced in
# THIRD_PARTY_LICENSES.md at the root of this repository.

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

versions = [
    "-gencode",
    "arch=compute_80,code=sm_80",
    "-gencode",
    "arch=compute_89,code=sm_89",
    "-gencode",
    "arch=compute_90,code=sm_90",
] # TODO: assumes installed CUDA toolkit supports sm_80 to sm_90

setup(
    name='faster_hadamard_transform',
    ext_modules=[
        CUDAExtension(
            name="faster_hadamard_transform",
            sources=[
                "hadamard_transform.cpp",
                "hadamard_transform_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-lineinfo",
                    '--ptxas-options=--warn-on-local-memory-usage',
                    '--ptxas-options=--warn-on-spills',
                ] + versions
            }
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)