# Shared Make/Python build policy. Keep values literal: setup.py reads these
# assignments without evaluating Make expressions or invoking Make.
FWHT_C_STANDARD = c99
FWHT_CXX_STANDARD = c++17
FWHT_C_SOURCES = fwht_analysis.c fwht_backend.c fwht_batch.c fwht_core.c fwht_sbox.c fwht_simd_avx2.c
FWHT_CUDA_SOURCES = fwht_cuda.cu fwht_cuda_lat.cu
FWHT_CUDA_ARCH_CANDIDATES = 80 86 89 90 120
FWHT_CUDA_ARCH_FALLBACK = 80 86 89 90
