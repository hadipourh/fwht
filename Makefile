# Fast Walsh-Hadamard Transform (FWHT) Library
# Makefile
#
# Copyright (C) 2025 Hosein Hadipour
#
# Author: Hosein Hadipour <hsn.hadipour@gmail.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

# ============================================================================
# Configuration
# ============================================================================

RUN_TESTS ?= 0
# Test runs are quiet even if the caller's shell enables library tracing.
# Use TEST_VERBOSE=1 to opt into dispatch diagnostics for these commands.
TEST_VERBOSE ?= 0
TEST_REQUIRE_GPU ?= 0
TEST_RUN_ENV = FWHT_LOG_DISPATCH=$(if $(filter 1,$(TEST_VERBOSE)),1,0) FWHT_TEST_REQUIRE_GPU=$(TEST_REQUIRE_GPU)
.DEFAULT_GOAL := all
include build_config.mk
# Portable by default; opt into machine-specific instructions with NO_SIMD=0.
NO_SIMD ?= 1
PREFIX ?= /usr/local
DESTDIR ?=

CC = gcc
CXX = g++
NVCC = nvcc
CC_VERSION_TEXT := $(shell $(CC) --version 2>/dev/null | head -n 1)
CXX_VERSION_TEXT := $(shell $(CXX) --version 2>/dev/null | head -n 1)

ifneq ($(findstring clang,$(CC_VERSION_TEXT)),)
CC_NO_PASS_FAILED_FLAG = -Wno-pass-failed
endif

ifneq ($(findstring clang,$(CXX_VERSION_TEXT)),)
CXX_NO_PASS_FAILED_FLAG = -Wno-pass-failed
endif

BASE_CFLAGS = -std=$(FWHT_C_STANDARD) -O3 -Wall -Wextra -pedantic -pthread -I$(INCLUDE_DIR) $(CC_NO_PASS_FAILED_FLAG)
CFLAGS = $(BASE_CFLAGS)
BASE_CXXFLAGS = -std=$(FWHT_CXX_STANDARD) -O3 -Wall -Wextra -pedantic -pthread -I$(INCLUDE_DIR) $(CXX_NO_PASS_FAILED_FLAG)
CXXFLAGS = $(BASE_CXXFLAGS)
ifeq ($(NO_SIMD),1)
	CFLAGS +=
	CXXFLAGS +=
else
	CFLAGS += -march=native
	CXXFLAGS += -march=native
endif
NVCCFLAGS = -O3 -I$(INCLUDE_DIR) --compiler-options -fPIC -std=$(FWHT_CXX_STANDARD)

# Intersect the common target policy with what this toolkit can compile.
# An explicit CUDA_ARCH_LIST is honored verbatim by both Make and Python.
CUDA_SUPPORTED_ARCHS := $(shell $(NVCC) --list-gpu-arch 2>/dev/null)
CUDA_ARCH_LIST ?= $(if $(strip $(CUDA_SUPPORTED_ARCHS)),$(filter $(FWHT_CUDA_ARCH_CANDIDATES),$(patsubst compute_%,%,$(CUDA_SUPPORTED_ARCHS))),$(FWHT_CUDA_ARCH_FALLBACK))

ifneq ($(strip $(CUDA_ARCH_LIST)),)
CUDA_ARCH_LIST_LAST := $(lastword $(CUDA_ARCH_LIST))
NVCC_ARCH_FLAGS := $(foreach arch,$(CUDA_ARCH_LIST),-gencode arch=compute_$(arch),code=sm_$(arch))
NVCC_ARCH_FLAGS += -gencode arch=compute_$(CUDA_ARCH_LIST_LAST),code=compute_$(CUDA_ARCH_LIST_LAST)
else
NVCC_ARCH_FLAGS := -arch=sm_80
endif
NVCCFLAGS += $(NVCC_ARCH_FLAGS)
LDFLAGS = -pthread

# Platform Detection (early, needed for conditional source lists)
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
BUILD_PLATFORM := $(UNAME_S)-$(UNAME_M)

# Directories
SRC_DIR = src
INCLUDE_DIR = include
TEST_DIR = tests
BUILD_DIR = build
LIB_DIR = lib
TOOLS_DIR = tools
BENCH_DIR = bench
EXAMPLES_DIR = examples
BUILD_PLATFORM_STAMP = $(BUILD_DIR)/.platform-$(BUILD_PLATFORM)

# Output
LIB_NAME = libfwht
STATIC_LIB = $(LIB_DIR)/$(LIB_NAME).a
SHARED_LIB = $(LIB_DIR)/$(LIB_NAME)$(SHARED_EXT)
CALLBACK_LIB = $(LIB_DIR)/libfwht_callbacks.a
TEST_BIN = $(BUILD_DIR)/test_correctness
SWEEP_TOPK_TEST_BIN = $(BUILD_DIR)/test_sweep_topk
SWEEP_TOPK_TEST_SRC = $(TEST_DIR)/test_sweep_topk.c
SPECK32_TEST_BIN = $(BUILD_DIR)/test_speck32_exact
SPECK32_LINEAR_BIN = $(BUILD_DIR)/speck32_linear
SPECK32_LINEAR_SWEEP_BIN = $(BUILD_DIR)/speck32_linear_sweep
SPECK32_DL_BIN = $(BUILD_DIR)/speck32_dl
SPECK32_DL_SWEEP_BIN = $(BUILD_DIR)/speck32_dl_sweep
SPECK32_INTEGRAL_BIN = $(BUILD_DIR)/speck32_integral
CLI_SRC = $(TOOLS_DIR)/fwht_cli.c
CLI_BIN = $(BUILD_DIR)/fwht_cli
TUNER_SRC = $(TOOLS_DIR)/backend_tuner.c
TUNER_BIN = $(BUILD_DIR)/backend_tuner
THREAD_BENCH_SRC = $(BENCH_DIR)/compare_fwht_cpu_openmp.c
THREAD_BENCH_BIN = $(BUILD_DIR)/compare_fwht_cpu_openmp
EXAMPLE_SRC = $(EXAMPLES_DIR)/example_basic.c
EXAMPLE_BIN = $(EXAMPLES_DIR)/example_basic
EXAMPLE2_SRC = $(EXAMPLES_DIR)/example_boolean_packed.c
EXAMPLE2_BIN = $(EXAMPLES_DIR)/example_boolean_packed
EXAMPLE3_SRC = $(EXAMPLES_DIR)/example_batch.c
EXAMPLE3_BIN = $(EXAMPLES_DIR)/example_batch
EXAMPLE4_SRC = $(EXAMPLES_DIR)/example_gpu_multi_precision.cu
EXAMPLE4_BIN = $(EXAMPLES_DIR)/example_gpu_multi_precision
SPECK32_CIPHER_DIR = ciphers/speck
SPECK32_MODULE_SRC = $(SPECK32_CIPHER_DIR)/speck32_exact.c
SPECK32_TEST_SRC = $(SPECK32_CIPHER_DIR)/test_speck32_exact.c
SPECK32_LINEAR_SRC = $(TOOLS_DIR)/speck32_linear.c
SPECK32_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/speck32_linear_sweep.c
SPECK32_DL_SRC = $(TOOLS_DIR)/speck32_dl.c
SPECK32_DL_SWEEP_SRC = $(TOOLS_DIR)/speck32_dl_sweep.c
SPECK32_BOOMERANG_LINEAR_SWEEP_BIN = $(BUILD_DIR)/speck32_boomerang_linear_sweep
SPECK32_BOOMERANG_LINEAR_SWEEP_TEST_BIN = $(BUILD_DIR)/test_speck32_boomerang_linear_sweep
SPECK32_BOOMERANG_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/speck32_boomerang_linear_sweep.c
SPECK32_BOOMERANG_LINEAR_SWEEP_TEST_SRC = $(TEST_DIR)/test_speck32_boomerang_linear_sweep.c
SPECK32_INTEGRAL_SRC = $(TOOLS_DIR)/speck32_integral.c
SPECK32_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_speck32_sweep_csv
SPECK32_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_speck32_sweep_csv.c
CHILOW32_CIPHER_DIR = ciphers/chilow
CHILOW32_TEST_BIN = $(BUILD_DIR)/test_chilow32_exact
CHILOW32_MODULE_SRC = $(CHILOW32_CIPHER_DIR)/chilow32_exact.c
CHILOW32_TEST_SRC = $(CHILOW32_CIPHER_DIR)/test_chilow32_exact.c
CHILOW32_INTEGRAL_BIN = $(BUILD_DIR)/chilow32_integral
CHILOW32_INTEGRAL_SRC = $(TOOLS_DIR)/chilow32_integral.c
CHILOW32_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_chilow32_integral
CHILOW32_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_chilow32_integral.c
CHILOW32_LINEAR_BIN = $(BUILD_DIR)/chilow32_linear
CHILOW32_LINEAR_SRC = $(TOOLS_DIR)/chilow32_linear.c
CHILOW32_LINEAR_SWEEP_BIN = $(BUILD_DIR)/chilow32_linear_sweep
CHILOW32_DL_BIN = $(BUILD_DIR)/chilow32_dl
CHILOW32_DL_SRC = $(TOOLS_DIR)/chilow32_dl.c
CHILOW32_DL_SWEEP_BIN = $(BUILD_DIR)/chilow32_dl_sweep
CHILOW32_SWEEP_SRC = $(TOOLS_DIR)/chilow32_sweep.c
CHILOW32_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_chilow32_sweep_csv
CHILOW32_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_chilow32_sweep_csv.c
KATAN32_CIPHER_DIR = ciphers/katan
KATAN32_TEST_BIN = $(BUILD_DIR)/test_katan32_exact
KATAN32_LINEAR_BIN = $(BUILD_DIR)/katan32_linear
KATAN32_DL_BIN = $(BUILD_DIR)/katan32_dl
KATAN32_LINEAR_SWEEP_BIN = $(BUILD_DIR)/katan32_linear_sweep
KATAN32_DL_SWEEP_BIN = $(BUILD_DIR)/katan32_dl_sweep
KATAN32_INTEGRAL_BIN = $(BUILD_DIR)/katan32_integral
KATAN32_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_katan32_integral
KATAN32_MODULE_SRC = $(KATAN32_CIPHER_DIR)/katan32_exact.c
KATAN32_TEST_SRC = $(KATAN32_CIPHER_DIR)/test_katan32_exact.c
KATAN32_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_katan32_sweep_csv
KATAN32_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_katan32_sweep_csv.c
KATAN32_ANALYSIS_SRC = $(TOOLS_DIR)/katan32_analysis.c
KATAN32_SWEEP_SRC = $(TOOLS_DIR)/katan32_sweep.c
KATAN32_INTEGRAL_SRC = $(TOOLS_DIR)/katan32_integral.c
KATAN32_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_katan32_integral.c
KATAN32_MODULE_OBJ = $(BUILD_DIR)/katan32_exact.o
KATAN32_ANALYSIS_OBJ = $(BUILD_DIR)/katan32_analysis.o
KATAN32_SWEEP_OBJ = $(BUILD_DIR)/katan32_sweep.o
RC532_CIPHER_DIR = ciphers/rc5
RC532_TEST_BIN = $(BUILD_DIR)/test_rc532_exact
RC532_LINEAR_BIN = $(BUILD_DIR)/rc532_linear
RC532_LINEAR_SWEEP_BIN = $(BUILD_DIR)/rc532_linear_sweep
RC532_DL_BIN = $(BUILD_DIR)/rc532_dl
RC532_DL_SWEEP_BIN = $(BUILD_DIR)/rc532_dl_sweep
RC532_INTEGRAL_BIN = $(BUILD_DIR)/rc532_integral
RC532_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_rc532_integral
RC532_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_rc532_sweep_csv
RC532_PINNED_DL_TEST_BIN = $(BUILD_DIR)/test_rc532_dl_pinned
RC532_PINNED_LINEAR_TEST_BIN = $(BUILD_DIR)/test_rc532_linear_pinned
RC532_MODULE_SRC = $(RC532_CIPHER_DIR)/rc532_exact.c
RC532_TEST_SRC = $(RC532_CIPHER_DIR)/test_rc532_exact.c
RC532_LINEAR_SRC = $(TOOLS_DIR)/rc532_linear.c
RC532_SWEEP_SRC = $(TOOLS_DIR)/rc532_sweep.c
RC532_DL_SRC = $(TOOLS_DIR)/rc532_dl.c
RC532_INTEGRAL_SRC = $(TOOLS_DIR)/rc532_integral.c
RC532_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_rc532_integral.c
RC532_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_rc532_sweep_csv.c
RC532_PINNED_DL_TEST_SRC = $(TEST_DIR)/test_rc532_dl_pinned.c
RC532_PINNED_LINEAR_TEST_SRC = $(TEST_DIR)/test_rc532_linear_pinned.c
SMALLPRESENT_CIPHER_DIR = ciphers/smallpresent
SMALLPRESENT_TEST_BIN = $(BUILD_DIR)/test_smallpresent
SMALLPRESENT_LINEAR_BIN = $(BUILD_DIR)/smallpresent_linear
SMALLPRESENT_LINEAR_SWEEP_BIN = $(BUILD_DIR)/smallpresent_linear_sweep
SMALLPRESENT_DL_BIN = $(BUILD_DIR)/smallpresent_dl
SMALLPRESENT_DL_SWEEP_BIN = $(BUILD_DIR)/smallpresent_dl_sweep
SMALLPRESENT_COMPARISON_SWEEP_BIN = $(BUILD_DIR)/smallpresent_comparison_sweep
SMALLPRESENT_COMPARISON_SWEEP_TEST_BIN = $(BUILD_DIR)/test_smallpresent_comparison_sweep
SMALLPRESENT_MODULE_SRC = $(SMALLPRESENT_CIPHER_DIR)/smallpresent.c
SMALLPRESENT_TEST_SRC = $(SMALLPRESENT_CIPHER_DIR)/test_smallpresent.c
SMALLPRESENT_LINEAR_SRC = $(TOOLS_DIR)/smallpresent_linear.c
SMALLPRESENT_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/smallpresent_linear_sweep.c
SMALLPRESENT_DL_SRC = $(TOOLS_DIR)/smallpresent_dl.c
SMALLPRESENT_COMPARISON_SWEEP_SRC = $(TOOLS_DIR)/smallpresent_comparison_sweep.c
SMALLPRESENT_COMPARISON_SWEEP_TEST_SRC = $(TEST_DIR)/test_smallpresent_comparison_sweep.c
SIMON32_CIPHER_DIR = ciphers/simon
SIMON32_TEST_BIN = $(BUILD_DIR)/test_simon32_exact
SIMON32_LINEAR_BIN = $(BUILD_DIR)/simon32_linear
SIMON32_LINEAR_SWEEP_BIN = $(BUILD_DIR)/simon32_linear_sweep
SIMON32_DL_BIN = $(BUILD_DIR)/simon32_dl
SIMON32_DL_SWEEP_BIN = $(BUILD_DIR)/simon32_dl_sweep
SIMON32_BOOMERANG_LINEAR_SWEEP_BIN = $(BUILD_DIR)/simon32_boomerang_linear_sweep
SIMON32_BOOMERANG_LINEAR_SWEEP_TEST_BIN = $(BUILD_DIR)/test_simon32_boomerang_linear_sweep
SIMON32_INTEGRAL_BIN = $(BUILD_DIR)/simon32_integral
SIMON32_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_simon32_integral
SIMON32_MODULE_SRC = $(SIMON32_CIPHER_DIR)/simon32_exact.c
SIMON32_TEST_SRC = $(SIMON32_CIPHER_DIR)/test_simon32_exact.c
SIMON32_LINEAR_SRC = $(TOOLS_DIR)/simon32_linear.c
SIMON32_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/simon32_linear_sweep.c
SIMON32_DL_SRC = $(TOOLS_DIR)/simon32_dl.c
SIMON32_DL_SWEEP_SRC = $(TOOLS_DIR)/simon32_dl_sweep.c
SIMON32_BOOMERANG_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/simon32_boomerang_linear_sweep.c
SIMON32_BOOMERANG_LINEAR_SWEEP_TEST_SRC = $(TEST_DIR)/test_simon32_boomerang_linear_sweep.c
SIMON32_INTEGRAL_SRC = $(TOOLS_DIR)/simon32_integral.c
SIMON32_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_simon32_integral.c
SIMON32_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_simon32_sweep_csv
SIMON32_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_simon32_sweep_csv.c
KEELOQ_CIPHER_DIR = ciphers/keeloq
KEELOQ_TEST_BIN = $(BUILD_DIR)/test_keeloq_exact
KEELOQ_LINEAR_BIN = $(BUILD_DIR)/keeloq_linear
KEELOQ_LINEAR_SWEEP_BIN = $(BUILD_DIR)/keeloq_linear_sweep
KEELOQ_DL_BIN = $(BUILD_DIR)/keeloq_dl
KEELOQ_DL_SWEEP_BIN = $(BUILD_DIR)/keeloq_dl_sweep
KEELOQ_INTEGRAL_BIN = $(BUILD_DIR)/keeloq_integral
KEELOQ_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_keeloq_integral
KEELOQ_LOW_DATA_SLIDE_BIN = $(BUILD_DIR)/keeloq_low_data_slide
KEELOQ_MODULE_SRC = $(KEELOQ_CIPHER_DIR)/keeloq_exact.c
KEELOQ_TEST_SRC = $(KEELOQ_CIPHER_DIR)/test_keeloq_exact.c
KEELOQ_LINEAR_SRC = $(TOOLS_DIR)/keeloq_linear.c
KEELOQ_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/keeloq_linear_sweep.c
KEELOQ_DL_SRC = $(TOOLS_DIR)/keeloq_dl.c
KEELOQ_DL_SWEEP_SRC = $(TOOLS_DIR)/keeloq_dl_sweep.c
KEELOQ_INTEGRAL_SRC = $(TOOLS_DIR)/keeloq_integral.c
KEELOQ_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_keeloq_integral.c
KEELOQ_LOW_DATA_SLIDE_SRC = $(TOOLS_DIR)/keeloq_low_data_slide.c
BYTE2_CIPHER_DIR = ciphers/byte2
BYTE2_TEST_BIN = $(BUILD_DIR)/test_byte2_exact
BYTE2_LINEAR_BIN = $(BUILD_DIR)/byte2_linear
BYTE2_LINEAR_SWEEP_BIN = $(BUILD_DIR)/byte2_linear_sweep
BYTE2_DL_BIN = $(BUILD_DIR)/byte2_dl
BYTE2_DL_SWEEP_BIN = $(BUILD_DIR)/byte2_dl_sweep
BYTE2_MODULE_SRC = $(BYTE2_CIPHER_DIR)/byte2_exact.c
BYTE2_TEST_SRC = $(BYTE2_CIPHER_DIR)/test_byte2_exact.c
BYTE2_LINEAR_SRC = $(TOOLS_DIR)/byte2_linear.c
BYTE2_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/byte2_linear_sweep.c
BYTE2_DL_SRC = $(TOOLS_DIR)/byte2_dl.c
BYTE2_DL_SWEEP_SRC = $(TOOLS_DIR)/byte2_dl_sweep.c
BYTE4_CIPHER_DIR = ciphers/byte4
BYTE4_TEST_BIN = $(BUILD_DIR)/test_byte4_exact
BYTE4_LINEAR_BIN = $(BUILD_DIR)/byte4_linear
BYTE4_LINEAR_SWEEP_BIN = $(BUILD_DIR)/byte4_linear_sweep
BYTE4_DL_BIN = $(BUILD_DIR)/byte4_dl
BYTE4_DL_SWEEP_BIN = $(BUILD_DIR)/byte4_dl_sweep
BYTE4_MODULE_SRC = $(BYTE4_CIPHER_DIR)/byte4_exact.c
BYTE4_TEST_SRC = $(BYTE4_CIPHER_DIR)/test_byte4_exact.c
BYTE4_LINEAR_SRC = $(TOOLS_DIR)/byte4_linear.c
BYTE4_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/byte4_linear_sweep.c
BYTE4_DL_SRC = $(TOOLS_DIR)/byte4_dl.c
BYTE4_DL_SWEEP_SRC = $(TOOLS_DIR)/byte4_dl_sweep.c
BEANIE_CIPHER_DIR = ciphers/beanie
BEANIE_TEST_BIN = $(BUILD_DIR)/test_beanie_exact
BEANIE_LINEAR_BIN = $(BUILD_DIR)/beanie_linear
BEANIE_LINEAR_SWEEP_BIN = $(BUILD_DIR)/beanie_linear_sweep
BEANIE_DL_BIN = $(BUILD_DIR)/beanie_dl
BEANIE_DL_SWEEP_BIN = $(BUILD_DIR)/beanie_dl_sweep
BEANIE_INTEGRAL_BIN = $(BUILD_DIR)/beanie_integral
BEANIE_INTEGRAL_TEST_BIN = $(BUILD_DIR)/test_beanie_integral
BEANIE_MODULE_SRC = $(BEANIE_CIPHER_DIR)/beanie_exact.c
BEANIE_TEST_SRC = $(BEANIE_CIPHER_DIR)/test_beanie_exact.c
BEANIE_LINEAR_SRC = $(TOOLS_DIR)/beanie_linear.c
BEANIE_LINEAR_SWEEP_SRC = $(TOOLS_DIR)/beanie_linear_sweep.c
BEANIE_DL_SRC = $(TOOLS_DIR)/beanie_dl.c
BEANIE_DL_SWEEP_SRC = $(TOOLS_DIR)/beanie_dl_sweep.c
BEANIE_INTEGRAL_SRC = $(TOOLS_DIR)/beanie_integral.c
BEANIE_INTEGRAL_TEST_SRC = $(TEST_DIR)/test_beanie_integral.c
BEANIE_SWEEP_CSV_TEST_BIN = $(BUILD_DIR)/test_beanie_sweep_csv
BEANIE_SWEEP_CSV_TEST_SRC = $(TEST_DIR)/test_beanie_sweep_csv.c
BEANIE_GPU_USHAPE_TEST_BIN = $(BUILD_DIR)/test_beanie_gpu_ushape
BEANIE_GPU_USHAPE_TEST_SRC = $(TEST_DIR)/test_beanie_gpu_ushape.c

# Source files (CPU)
SRCS = $(addprefix $(SRC_DIR)/,$(FWHT_C_SOURCES))
OBJS = $(patsubst $(SRC_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS))

# CUDA source files
CORE_CUDA_SRCS = $(addprefix $(SRC_DIR)/,$(FWHT_CUDA_SOURCES))
CIPHER_CUDA_SRCS = $(wildcard ciphers/*/*.cu)
CORE_CUDA_OBJS = $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CORE_CUDA_SRCS))
CALLBACK_CUDA_OBJS = $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/callbacks/%.o,$(CORE_CUDA_SRCS))
CIPHER_CUDA_OBJS = $(patsubst ciphers/%.cu,$(BUILD_DIR)/ciphers/%.o,$(CIPHER_CUDA_SRCS))
CUDA_SRCS = $(CORE_CUDA_SRCS) $(CIPHER_CUDA_SRCS)
CUDA_OBJS = $(CORE_CUDA_OBJS) $(CIPHER_CUDA_OBJS)
CIPHER_CPU_SUPPORT_SRCS = $(BEANIE_MODULE_SRC) $(CHILOW32_MODULE_SRC) $(KATAN32_MODULE_SRC) $(RC532_MODULE_SRC) $(SIMON32_MODULE_SRC) $(SPECK32_MODULE_SRC) $(KEELOQ_MODULE_SRC)
CIPHER_CPU_SUPPORT_OBJS = $(patsubst ciphers/%.c,$(BUILD_DIR)/ciphers/%.o,$(CIPHER_CPU_SUPPORT_SRCS))

# Test files
TEST_SRCS = $(TEST_DIR)/test_correctness.c
TEST_OBJS = $(patsubst $(TEST_DIR)/%.c,$(BUILD_DIR)/%.o,$(TEST_SRCS))

# ============================================================================
# Platform Detection
# ============================================================================

# (UNAME_S is set earlier, before source file lists)

# Detect CUDA availability
CUDA_AVAILABLE := $(shell which nvcc 2>/dev/null)
ifdef CUDA_AVAILABLE
    HAS_CUDA = 1
else
    HAS_CUDA = 0
endif

# Check whether nvcc is usable with our flags (e.g., supports -std=c++17)
ifeq ($(HAS_CUDA),1)
NVCC_TEST_OK := $(shell echo "int main(){}" > /tmp/nvcc_test_$$.cu && \
	$(NVCC) $(NVCCFLAGS) -c /tmp/nvcc_test_$$.cu -o /tmp/nvcc_test_$$.o >/dev/null 2>&1 && \
	echo 1 || echo 0; rm -f /tmp/nvcc_test_$$.cu /tmp/nvcc_test_$$.o)
else
NVCC_TEST_OK := 0
endif

ifeq ($(UNAME_S),Darwin)
    # macOS
    SHARED_FLAGS = -dynamiclib -install_name @rpath/libfwht.dylib
    SHARED_EXT = .dylib
    # OpenMP on macOS (Homebrew; override for a custom installation).
    OMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null)
    ifneq ($(NO_OPENMP),1)
		OPENMP_CFLAGS = -Xpreprocessor -fopenmp -isystem $(OMP_PREFIX)/include
		OPENMP_CXXFLAGS = -Xpreprocessor -fopenmp -isystem $(OMP_PREFIX)/include
        OPENMP_LDFLAGS = -L$(OMP_PREFIX)/lib -lomp
        # Apply OpenMP flags by default
        CFLAGS += $(OPENMP_CFLAGS)
        CXXFLAGS += $(OPENMP_CXXFLAGS)
        LDFLAGS += $(OPENMP_LDFLAGS)
    endif
else ifeq ($(UNAME_S),Linux)
    # Linux
    SHARED_FLAGS = -shared -fPIC
    SHARED_EXT = .so
    # OpenMP on Linux
    ifneq ($(NO_OPENMP),1)
        OPENMP_CFLAGS = -fopenmp
        OPENMP_CXXFLAGS = -fopenmp
        OPENMP_LDFLAGS = -fopenmp
        # Apply OpenMP flags by default
        CFLAGS += $(OPENMP_CFLAGS)
        CXXFLAGS += $(OPENMP_CXXFLAGS)
        LDFLAGS += $(OPENMP_LDFLAGS)
    endif
endif

# CUDA configuration (only enable if nvcc exists and passes probe)
ifeq ($(HAS_CUDA),1)
	ifndef NO_CUDA
		ifeq ($(NVCC_TEST_OK),1)
				USE_CUDA = 1
				CFLAGS += -DUSE_CUDA
				CXXFLAGS += -DUSE_CUDA
		NVCCFLAGS += -DUSE_CUDA
		CUDA_LDFLAGS = -L/usr/local/cuda/lib64 -lcudart
		CUDA_INCFLAGS = -I/usr/local/cuda/include
				# Try to detect CUDA path
				CUDA_PATH := $(shell dirname $(shell dirname $(shell which nvcc)))
				ifneq ($(CUDA_PATH),)
			CUDA_LDFLAGS = -L$(CUDA_PATH)/lib64 -lcudart
			CUDA_INCFLAGS = -I$(CUDA_PATH)/include
				endif
		CUDA_LDFLAGS += -lstdc++
		CFLAGS += $(CUDA_INCFLAGS)
		CXXFLAGS += $(CUDA_INCFLAGS)
		endif
	endif
endif

# Optional cipher implementation archive, never linked into libfwht itself.
ifeq ($(USE_CUDA),1)
CIPHER_LINK_DEP = $(LIB_DIR)/libfwht_ciphers.a
CIPHER_LINK_LIB = $(CIPHER_LINK_DEP)
CIPHER_CPPFLAGS = -DFWHT_SIMON32_GPU_IMPLEMENTATION -DFWHT_KEELOQ_GPU_IMPLEMENTATION
$(CIPHER_LINK_DEP): $(CIPHER_CUDA_OBJS) $(CIPHER_CPU_SUPPORT_OBJS)
	rm -f $@
	ar rcs $@ $^
endif
.PHONY: cipher-lib
cipher-lib: directories lib $(CIPHER_LINK_DEP)

# CPU-only builds export CUDA fallback symbols that CUDA builds replace. Keep
# their objects separate so switching NO_CUDA cannot reuse incompatible files.
BUILD_CONFIG_ID := $(shell printf '%s\n' '$(CC)' '$(CXX)' '$(CFLAGS)' '$(CXXFLAGS)' '$(NVCCFLAGS)' '$(LDFLAGS)' '$(CUDA_LDFLAGS)' '$(FWHT_C_SOURCES)' '$(FWHT_CUDA_SOURCES)' | cksum | cut -d' ' -f1)
BUILD_VARIANT := $(if $(USE_CUDA),cuda,cpu)-$(BUILD_CONFIG_ID)
BUILD_PLATFORM_STAMP = $(BUILD_DIR)/.platform-$(BUILD_PLATFORM)-$(BUILD_VARIANT)

EXAMPLE_TARGETS = $(EXAMPLE_BIN) $(EXAMPLE2_BIN) $(EXAMPLE3_BIN)
ifeq ($(USE_CUDA),1)
EXAMPLE_TARGETS += $(EXAMPLE4_BIN)
endif

# ============================================================================
# Build Targets
# ============================================================================
.PHONY: all clean test install lib static shared directories bench thread-bench cli tune-backend ffht-bench fftw-bench resync-lib platform-sanity test-sweep-topk test-speck32 test-speck32-sweep-csv test-speck32-boomerang-linear-sweep speck32-linear speck32-linear-sweep speck32-dl speck32-dl-sweep speck32-boomerang-linear-sweep test-chilow32 chilow32-linear chilow32-dl chilow32-integral test-katan32 test-katan32-sweep-csv test-katan32-integral katan32-linear katan32-linear-sweep katan32-dl katan32-dl-sweep katan32-integral test-rc532 test-rc532-sweep-csv test-rc532-integral rc532-linear rc532-linear-sweep rc532-dl rc532-dl-sweep rc532-integral test-smallpresent test-smallpresent-comparison-sweep smallpresent-linear smallpresent-linear-sweep smallpresent-dl smallpresent-dl-sweep smallpresent-comparison-sweep test-simon32 test-simon32-boomerang-linear-sweep simon32-linear simon32-linear-sweep simon32-dl simon32-dl-sweep simon32-boomerang-linear-sweep simon32-integral test-simon32-integral test-simon32-sweep-csv test-keeloq test-keeloq-integral test-keeloq-low-data keeloq-linear keeloq-linear-sweep keeloq-dl keeloq-dl-sweep keeloq-integral keeloq-low-data-slide test-byte2 byte2-linear byte2-linear-sweep byte2-dl byte2-dl-sweep test-byte4 byte4-linear byte4-linear-sweep byte4-dl byte4-dl-sweep test-beanie test-beanie-integral test-beanie-gpu-ushape beanie-linear beanie-linear-sweep beanie-dl beanie-dl-sweep test-beanie-sweep-csv FORCE

ifeq ($(RUN_TESTS),1)
all: directories lib test
else
all: directories lib
endif

# Convenience alias (common typo)
example: examples

# Create build directories
directories:
	@mkdir -p $(BUILD_DIR) $(LIB_DIR)

platform-sanity: $(BUILD_PLATFORM_STAMP)

FORCE:

$(BUILD_PLATFORM_STAMP): FORCE | directories
	@set -e; \
	other_stamps=$$(find $(BUILD_DIR) -maxdepth 1 -name '.platform-*' ! -name '.platform-$(BUILD_PLATFORM)-$(BUILD_VARIANT)' -print); \
	legacy_artifacts=; \
	if [ ! -f "$(BUILD_PLATFORM_STAMP)" ]; then \
		legacy_artifacts=$$(find $(BUILD_DIR) -maxdepth 1 ! -name '.platform-*' ! -path '$(BUILD_DIR)' -print -quit); \
		if [ -z "$$legacy_artifacts" ] && { [ -e "$(STATIC_LIB)" ] || [ -e "$(SHARED_LIB)" ] || [ -e "$(LIB_DIR)/$(LIB_NAME).dylib" ]; }; then \
			legacy_artifacts=1; \
		fi; \
	fi; \
	if [ -n "$$other_stamps" ] || [ -n "$$legacy_artifacts" ]; then \
		rm -rf $(BUILD_DIR)/* $(STATIC_LIB) $(SHARED_LIB) $(CALLBACK_LIB) $(LIB_DIR)/$(LIB_NAME).so $(LIB_DIR)/$(LIB_NAME).dylib $(LIB_DIR)/libfwht_ciphers.a; \
		rm -f $(BUILD_DIR)/.platform-*; \
	fi; \
	if [ ! -f "$(BUILD_PLATFORM_STAMP)" ]; then \
		touch "$(BUILD_PLATFORM_STAMP)"; \
	fi

# Build both static and shared libraries
lib: platform-sanity static shared

# Compatibility target used by downstream sibling projects such as libgl.
resync-lib: lib

# Build command-line utility
cli: directories lib $(CLI_BIN)

# Run backend tuning utility
tune-backend: directories lib $(TUNER_BIN)
	@echo "Running backend tuning utility..."
	@$(TUNER_BIN)

# Static library
static: directories $(STATIC_LIB)

ifeq ($(USE_CUDA),1)
$(STATIC_LIB): $(OBJS) $(CORE_CUDA_OBJS)
	@echo "Creating static library (with CUDA): $@"
	rm -f $@
	ar rcs $@ $^
else
$(STATIC_LIB): $(OBJS)
	@echo "Creating static library: $@"
	rm -f $@
	ar rcs $@ $^
endif

# Shared library
shared: directories $(SHARED_LIB)

# Keep existing explicit .so consumers working on macOS.
ifeq ($(UNAME_S),Darwin)
shared: $(LIB_DIR)/$(LIB_NAME).so
$(LIB_DIR)/$(LIB_NAME).so: $(SHARED_LIB)
	ln -sf $(notdir $(SHARED_LIB)) $@
endif

ifeq ($(USE_CUDA),1)
$(SHARED_LIB): $(OBJS) $(CORE_CUDA_OBJS)
	@echo "Creating shared library (with CUDA): $@"
	$(CC) $(SHARED_FLAGS) -o $@ $^ $(LDFLAGS) $(CUDA_LDFLAGS)
else
$(SHARED_LIB): $(OBJS)
	@echo "Creating shared library: $@"
	$(CC) $(SHARED_FLAGS) -o $@ $^ $(LDFLAGS)
endif

$(CLI_BIN): $(CLI_SRC) $(SHARED_LIB)
	@echo "Building CLI tool: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

$(TUNER_BIN): $(TUNER_SRC) $(STATIC_LIB)
	@echo "Building backend tuning tool: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

# Compile source files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c $(BUILD_PLATFORM_STAMP) Makefile
	@echo "Compiling: $<"
	$(CC) $(CFLAGS) -MMD -MP -fPIC -c $< -o $@

# Compile CUDA files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(BUILD_PLATFORM_STAMP) Makefile
	@echo "Compiling CUDA: $<"
	$(NVCC) $(NVCCFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/ciphers/%.o: ciphers/%.cu $(BUILD_PLATFORM_STAMP) Makefile
	@mkdir -p $(@D)
	@echo "Compiling CUDA: $<"
	$(NVCC) $(NVCCFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/ciphers/%.o: ciphers/%.c $(BUILD_PLATFORM_STAMP) Makefile
	@mkdir -p $(@D)
	@echo "Compiling: $<"
	$(CC) $(CFLAGS) -MMD -MP -fPIC -c $< -o $@

$(KATAN32_MODULE_OBJ): $(KATAN32_MODULE_SRC) $(BUILD_PLATFORM_STAMP)
	@echo "Compiling: $<"
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -MMD -MP -c $< -o $@

$(KATAN32_ANALYSIS_OBJ): $(KATAN32_ANALYSIS_SRC) $(BUILD_PLATFORM_STAMP)
	@echo "Compiling: $<"
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

$(KATAN32_SWEEP_OBJ): $(KATAN32_SWEEP_SRC) $(BUILD_PLATFORM_STAMP)
	@echo "Compiling: $<"
	$(CC) $(CFLAGS) -Wno-unused-function -c $< -o $@

# Compile test files
$(BUILD_DIR)/%.o: $(TEST_DIR)/%.c $(BUILD_PLATFORM_STAMP) Makefile
	@echo "Compiling test: $<"
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

# Build test executable
ifeq ($(USE_CUDA),1)
test: $(BUILD_DIR)/test_gpu
endif
test: directories lib $(TEST_OBJS)
	@echo "Building test suite..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(CXXFLAGS) $(TEST_OBJS) -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -o $(TEST_BIN) $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
else
	$(CC) $(CFLAGS) $(TEST_OBJS) -L$(LIB_DIR) -lfwht -o $(TEST_BIN) $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Running CPU tests..."
	@$(TEST_RUN_ENV) $(TEST_BIN)
ifeq ($(USE_CUDA),1)
	@echo ""
	@echo "Running GPU tests..."
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_gpu
endif

# Build benchmark executable
bench: directories lib
ifeq ($(USE_CUDA),1)
	@echo "Building benchmark (CUDA enabled)..."
	$(CXX) $(CXXFLAGS) $(BENCH_DIR)/fwht_bench.c -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BUILD_DIR)/fwht_bench -Wl,-rpath,$(abspath $(LIB_DIR))
else
	@echo "Building benchmark..."
	$(CC) $(CFLAGS) $(BENCH_DIR)/fwht_bench.c -L$(LIB_DIR) -lfwht $(LDFLAGS) -lm -o $(BUILD_DIR)/fwht_bench -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: ./build/fwht_bench [options]"

# Build the paired single-thread CPU versus OpenMP benchmark.
thread-bench: directories $(STATIC_LIB)
	@echo "Building CPU versus OpenMP benchmark..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(CXXFLAGS) $(THREAD_BENCH_SRC) -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(THREAD_BENCH_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
else
	$(CC) $(CFLAGS) $(THREAD_BENCH_SRC) -L$(LIB_DIR) -lfwht $(LDFLAGS) -lm -o $(THREAD_BENCH_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: ./build/compare_fwht_cpu_openmp --threads <workers>"

# Build FFHT vs libfwht comparison benchmark (CPU-only, single-threaded)
.PHONY: ffht-bench
ffht-bench: directories lib
	@echo "Building FFHT vs libfwht benchmarks..."
	$(MAKE) -C $(BENCH_DIR) ffht
	@echo "Run with (on x86-64 host):"
	@echo "  cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht      # float comparison"
	@echo "  cd bench && LD_LIBRARY_PATH=../lib ./compare_ffht_fwht_fp64 # fp64 comparison"

# Build FFTW vs libfwht comparison benchmark (CPU-only, double precision)
.PHONY: fftw-bench
fftw-bench: directories lib
	@echo "Building FFTW vs libfwht benchmark..."
	$(MAKE) -C $(BENCH_DIR) fftw
	@echo "Run with:"
	@if [ "$(UNAME_S)" = "Darwin" ]; then \
		echo "  cd bench && DYLD_LIBRARY_PATH=$(OMP_PREFIX)/lib:../lib ./compare_fftw_fwht"; \
	else \
		echo "  cd bench && LD_LIBRARY_PATH=../lib ./compare_fftw_fwht"; \
	fi

.PHONY: sbox-bench
sbox-bench: directories lib $(BUILD_DIR)/bench_sbox_lat
	@echo "Running S-box LAT benchmark"
	$(BUILD_DIR)/bench_sbox_lat


$(BUILD_DIR)/bench_sbox_lat: $(BENCH_DIR)/bench_sbox_lat.c $(STATIC_LIB)
	@echo "Building S-box LAT benchmark: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

# Build example programs
examples: directories lib $(EXAMPLE_TARGETS)
	@echo "Example binaries available in $(EXAMPLES_DIR)/"

$(EXAMPLE_BIN): $(EXAMPLE_SRC) $(STATIC_LIB)
	@echo "Building example: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

$(EXAMPLE2_BIN): $(EXAMPLE2_SRC) $(STATIC_LIB)
	@echo "Building example: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

$(EXAMPLE3_BIN): $(EXAMPLE3_SRC) $(STATIC_LIB)
	@echo "Building example: $@"
	$(CC) $(CFLAGS) $< -L$(LIB_DIR) -lfwht -lm -o $@ -Wl,-rpath,$(abspath $(LIB_DIR))

ifeq ($(USE_CUDA),1)
$(EXAMPLE4_BIN): $(EXAMPLE4_SRC) $(STATIC_LIB)
	@echo "Building example: $@"
	$(NVCC) $(NVCCFLAGS) $< -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -o $@ -Xlinker -rpath -Xlinker $(abspath $(LIB_DIR))
endif

# Build and run GPU-specific tests (only if CUDA available)
.PHONY: test-gpu bench-gpu
ifeq ($(USE_CUDA),1)
$(BUILD_DIR)/test_gpu: $(TEST_DIR)/test_gpu.c tests/gpu_test_availability.h include/fwht.h include/fwht_cuda.h $(SHARED_LIB) Makefile
	@echo "Building GPU test suite..."
	$(CXX) $(CXXFLAGS) $< -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -o $@ -lm -Wl,-rpath,$(abspath $(LIB_DIR))

test-gpu: lib $(BUILD_DIR)/test_gpu
	@echo "Running GPU tests..."
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_gpu

bench-gpu: lib $(BUILD_DIR)/test_gpu
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_gpu --benchmark
else
test-gpu:
	@echo "GPU tests skipped (CUDA not available)"

bench-gpu:
	@echo "GPU benchmarks require a CUDA build"
	@exit 1
endif

# Run only CPU tests
test-cpu: directories lib $(TEST_OBJS)
	@echo "Building CPU test suite..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(CXXFLAGS) $(TEST_OBJS) -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -o $(TEST_BIN) $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
else
	$(CC) $(CFLAGS) $(TEST_OBJS) -L$(LIB_DIR) -lfwht -o $(TEST_BIN) $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Running CPU tests..."
	@$(TEST_RUN_ENV) $(TEST_BIN)

# Build and run batch FWHT tests
test-batch: directories lib
	@echo "Building batch test suite..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_batch.c -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -o $(BUILD_DIR)/test_batch $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
else
	$(CC) $(CFLAGS) $(TEST_DIR)/test_batch.c -L$(LIB_DIR) -lfwht -o $(BUILD_DIR)/test_batch $(LDFLAGS) -lm -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Running batch tests..."
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_batch

test-sweep-topk: directories lib
	@echo "Building sweep top-k regression test..."
	$(CC) $(CFLAGS) -Wno-unused-function $(SWEEP_TOPK_TEST_SRC) -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SWEEP_TOPK_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running sweep top-k regression test..."
	@$(SWEEP_TOPK_TEST_BIN)

test-speck32: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_TEST_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Speck32 exact self-test..."
	@$(SPECK32_TEST_BIN)

test-speck32-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(SPECK32_SWEEP_CSV_TEST_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Speck32 sweep CSV self-test..."
	@$(SPECK32_SWEEP_CSV_TEST_BIN)

.PHONY: test-chilow32-sweep-csv
test-chilow32-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(CHILOW32_SWEEP_CSV_TEST_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running ChiLow-32 sweep CSV self-test..."
	@$(CHILOW32_SWEEP_CSV_TEST_BIN)

test-katan32: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KATAN32_TEST_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running KATAN32 exact self-test..."
	@$(KATAN32_TEST_BIN)

test-katan32-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(KATAN32_SWEEP_CSV_TEST_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running KATAN32 sweep CSV self-test..."
	@$(KATAN32_SWEEP_CSV_TEST_BIN)

test-katan32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 integral adapter self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(KATAN32_INTEGRAL_TEST_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running KATAN32 integral adapter self-test..."
	@$(KATAN32_INTEGRAL_TEST_BIN)

test-rc532: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(RC532_TEST_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running RC5-16 (32-bit block) exact self-test..."
	@$(RC532_TEST_BIN)

test-rc532-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_SWEEP_CSV_TEST_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running RC5-16 (32-bit block) sweep CSV self-test..."
	@$(RC532_SWEEP_CSV_TEST_BIN)

.PHONY: test-rc532-dl-pinned
test-rc532-dl-pinned: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 pinned differential-linear self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_PINNED_DL_TEST_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_PINNED_DL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running RC5-16 pinned differential-linear self-test..."
	@$(RC532_PINNED_DL_TEST_BIN)

.PHONY: test-rc532-linear-pinned
test-rc532-linear-pinned: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 pinned linear self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_PINNED_LINEAR_TEST_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_PINNED_LINEAR_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running RC5-16 pinned linear self-test..."
	@$(RC532_PINNED_LINEAR_TEST_BIN)

test-rc532-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) integral adapter self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_INTEGRAL_TEST_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running RC5-16 (32-bit block) integral adapter self-test..."
	@$(RC532_INTEGRAL_TEST_BIN)

rc532-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) exact linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(RC532_LINEAR_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(RC532_LINEAR_BIN) --help"
	@$(MAKE) rc532-linear-sweep NO_CUDA=$(NO_CUDA)

rc532-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_SWEEP_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(RC532_LINEAR_SWEEP_BIN) --help"

rc532-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) exact differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(RC532_DL_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(RC532_DL_BIN) --help"
	@$(MAKE) rc532-dl-sweep NO_CUDA=$(NO_CUDA)

rc532-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(RC532_SWEEP_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(RC532_DL_SWEEP_BIN) --help"

rc532-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building RC5-16 (32-bit block) exact integral-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(RC532_INTEGRAL_SRC) $(RC532_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(RC532_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(RC532_INTEGRAL_BIN) --help"

test-smallpresent: directories lib $(CIPHER_LINK_DEP)
	@echo "Building SmallPRESENT specification-vector self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_TEST_SRC) $(SMALLPRESENT_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(LDFLAGS) -lm -o $(SMALLPRESENT_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running SmallPRESENT specification-vector self-test..."
	@$(SMALLPRESENT_TEST_BIN)

test-smallpresent-comparison-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building SmallPRESENT comparison-sweep self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_COMPARISON_SWEEP_TEST_SRC) $(SMALLPRESENT_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(LDFLAGS) -lm -o $(SMALLPRESENT_COMPARISON_SWEEP_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running SmallPRESENT comparison-sweep self-test..."
	@$(SMALLPRESENT_COMPARISON_SWEEP_TEST_BIN)

smallpresent-linear: directories lib
	@echo "Building SmallPRESENT CPU pinned linear evaluator..."
	$(CC) $(CFLAGS) -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_LINEAR_SRC) $(SMALLPRESENT_MODULE_SRC) $(LDFLAGS) -lm -o $(SMALLPRESENT_LINEAR_BIN)
	@echo "Run with: $(SMALLPRESENT_LINEAR_BIN) --help"

smallpresent-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building SmallPRESENT CPU linear-discovery tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_LINEAR_SWEEP_SRC) $(SMALLPRESENT_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(LDFLAGS) -lm -o $(SMALLPRESENT_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SMALLPRESENT_LINEAR_SWEEP_BIN) --help"

smallpresent-dl: directories lib
	@echo "Building SmallPRESENT CPU pinned differential-linear evaluator..."
	$(CC) $(CFLAGS) -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_DL_SRC) $(SMALLPRESENT_MODULE_SRC) $(LDFLAGS) -lm -o $(SMALLPRESENT_DL_BIN)
	@echo "Run with: $(SMALLPRESENT_DL_BIN) --help"

smallpresent-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building SmallPRESENT CPU differential-linear discovery tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -DSMALLPRESENT_DIFFERENTIAL_LINEAR=1 -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_LINEAR_SWEEP_SRC) $(SMALLPRESENT_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(LDFLAGS) -lm -o $(SMALLPRESENT_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SMALLPRESENT_DL_SWEEP_BIN) --help"

smallpresent-comparison-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building SmallPRESENT all-pairs comparison sweep..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -I$(SMALLPRESENT_CIPHER_DIR) $(SMALLPRESENT_COMPARISON_SWEEP_SRC) $(SMALLPRESENT_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(LDFLAGS) -lm -o $(SMALLPRESENT_COMPARISON_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SMALLPRESENT_COMPARISON_SWEEP_BIN) --help"

katan32-linear: directories lib $(KATAN32_MODULE_OBJ) $(KATAN32_ANALYSIS_OBJ) $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 linear-analysis tool..."

ifeq ($(USE_CUDA),1)
	$(CXX) $(KATAN32_ANALYSIS_OBJ) $(KATAN32_MODULE_OBJ) $(STATIC_LIB) $(CUDA_LDFLAGS) $(LDFLAGS) -Wl,-rpath,$(CUDA_PATH)/lib64 -lm -o $(KATAN32_LINEAR_BIN)
else
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KATAN32_ANALYSIS_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: $(KATAN32_LINEAR_BIN) --help"
	@$(MAKE) katan32-linear-sweep NO_CUDA=$(NO_CUDA)

katan32-linear-sweep: directories lib $(KATAN32_MODULE_OBJ) $(KATAN32_SWEEP_OBJ) $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 linear sweep backend..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(KATAN32_SWEEP_OBJ) $(KATAN32_MODULE_OBJ) $(STATIC_LIB) $(CUDA_LDFLAGS) $(LDFLAGS) -Wl,-rpath,$(CUDA_PATH)/lib64 -lm -o $(KATAN32_LINEAR_SWEEP_BIN)
else
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(KATAN32_SWEEP_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: $(KATAN32_LINEAR_SWEEP_BIN) --help"

katan32-dl: directories lib $(KATAN32_MODULE_OBJ) $(KATAN32_ANALYSIS_OBJ) $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 differential-linear tool..."

ifeq ($(USE_CUDA),1)
	$(CXX) $(KATAN32_ANALYSIS_OBJ) $(KATAN32_MODULE_OBJ) $(STATIC_LIB) $(CUDA_LDFLAGS) $(LDFLAGS) -Wl,-rpath,$(CUDA_PATH)/lib64 -lm -o $(KATAN32_DL_BIN)
else
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KATAN32_ANALYSIS_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: $(KATAN32_DL_BIN) --help"
	@$(MAKE) katan32-dl-sweep NO_CUDA=$(NO_CUDA)

katan32-dl-sweep: directories lib $(KATAN32_MODULE_OBJ) $(KATAN32_SWEEP_OBJ) $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 differential-linear sweep backend..."
ifeq ($(USE_CUDA),1)
	$(CXX) $(KATAN32_SWEEP_OBJ) $(KATAN32_MODULE_OBJ) $(STATIC_LIB) $(CUDA_LDFLAGS) $(LDFLAGS) -Wl,-rpath,$(CUDA_PATH)/lib64 -lm -o $(KATAN32_DL_SWEEP_BIN)
else
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(KATAN32_SWEEP_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
endif
	@echo "Run with: $(KATAN32_DL_SWEEP_BIN) --help"

katan32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KATAN32 cube/integral parity tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KATAN32_INTEGRAL_SRC) $(KATAN32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KATAN32_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(KATAN32_INTEGRAL_BIN) --help"

speck32-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_LINEAR_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_LINEAR_BIN) --help"
	@$(MAKE) speck32-linear-sweep NO_CUDA=$(NO_CUDA)

speck32-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_LINEAR_SWEEP_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_LINEAR_SWEEP_BIN) --help"

speck32-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_DL_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_DL_BIN) --help"
	@$(MAKE) speck32-dl-sweep NO_CUDA=$(NO_CUDA)

speck32-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_DL_SWEEP_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_DL_SWEEP_BIN) --help"

test-speck32-boomerang-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 boomerang-linear sweep self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(SPECK32_BOOMERANG_LINEAR_SWEEP_TEST_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_BOOMERANG_LINEAR_SWEEP_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Speck32 boomerang-linear sweep self-test..."
	@$(SPECK32_BOOMERANG_LINEAR_SWEEP_TEST_BIN)

speck32-boomerang-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 boomerang-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_BOOMERANG_LINEAR_SWEEP_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_BOOMERANG_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_BOOMERANG_LINEAR_SWEEP_BIN) --help"

speck32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Speck32 cube/integral parity tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SPECK32_INTEGRAL_SRC) $(SPECK32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SPECK32_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SPECK32_INTEGRAL_BIN) --help"

test-chilow32: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 exact adapter self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(CHILOW32_TEST_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running ChiLow-32 exact adapter self-test..."
	@$(CHILOW32_TEST_BIN)

.PHONY: test-chilow32-integral
test-chilow32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 integral option self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(CHILOW32_INTEGRAL_TEST_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running ChiLow-32 integral option self-test..."
	@$(CHILOW32_INTEGRAL_TEST_BIN)

chilow32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 exact integral tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(CHILOW32_INTEGRAL_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(CHILOW32_INTEGRAL_BIN) --help"

chilow32-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 exact linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(CHILOW32_LINEAR_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(CHILOW32_LINEAR_BIN) --help"
	@$(MAKE) chilow32-linear-sweep NO_CUDA=$(NO_CUDA)

chilow32-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(CHILOW32_SWEEP_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(CHILOW32_LINEAR_SWEEP_BIN) --help"

chilow32-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 exact differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(CHILOW32_DL_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(CHILOW32_DL_BIN) --help"
	@$(MAKE) chilow32-dl-sweep NO_CUDA=$(NO_CUDA)

chilow32-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building ChiLow-32 differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(CHILOW32_SWEEP_SRC) $(CHILOW32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(CHILOW32_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(CHILOW32_DL_SWEEP_BIN) --help"

test-simon32: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_TEST_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Simon32 exact self-test..."
	@$(SIMON32_TEST_BIN)

test-simon32-boomerang-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 boomerang-linear sweep self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(SIMON32_BOOMERANG_LINEAR_SWEEP_TEST_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_BOOMERANG_LINEAR_SWEEP_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Simon32 boomerang-linear sweep self-test..."
	@$(SIMON32_BOOMERANG_LINEAR_SWEEP_TEST_BIN)

simon32-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_LINEAR_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_LINEAR_BIN) --help"
	@$(MAKE) simon32-linear-sweep NO_CUDA=$(NO_CUDA)

simon32-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_LINEAR_SWEEP_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_LINEAR_SWEEP_BIN) --help"

simon32-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_DL_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_DL_BIN) --help"
	@$(MAKE) simon32-dl-sweep NO_CUDA=$(NO_CUDA)

simon32-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_DL_SWEEP_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_DL_SWEEP_BIN) --help"

simon32-boomerang-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 boomerang-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_BOOMERANG_LINEAR_SWEEP_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_BOOMERANG_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_BOOMERANG_LINEAR_SWEEP_BIN) --help"

simon32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 cube/integral parity tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(SIMON32_INTEGRAL_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(SIMON32_INTEGRAL_BIN) --help"

test-simon32-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 integral constant-sum self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(SIMON32_INTEGRAL_TEST_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Simon32 integral constant-sum self-test..."
	@$(SIMON32_INTEGRAL_TEST_BIN)

test-simon32-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building Simon32 sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(SIMON32_SWEEP_CSV_TEST_SRC) $(SIMON32_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(SIMON32_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running Simon32 sweep CSV self-test..."
	@$(SIMON32_SWEEP_CSV_TEST_BIN)

test-keeloq: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_TEST_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(KEELOQ_TEST_BIN)

keeloq-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq exact linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_LINEAR_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(MAKE) keeloq-linear-sweep NO_CUDA=$(NO_CUDA)

keeloq-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_LINEAR_SWEEP_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))

keeloq-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq exact differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_DL_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(MAKE) keeloq-dl-sweep NO_CUDA=$(NO_CUDA)

keeloq-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_DL_SWEEP_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))

keeloq-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq cube/integral parity tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_INTEGRAL_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(KEELOQ_INTEGRAL_BIN) --help"

test-keeloq-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq integral CLI self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(KEELOQ_INTEGRAL_TEST_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running KeeLoq integral CLI self-test..."
	@$(KEELOQ_INTEGRAL_TEST_BIN)

keeloq-low-data-slide: directories lib $(CIPHER_LINK_DEP)
	@echo "Building KeeLoq low-data slide measurement harness..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(KEELOQ_LOW_DATA_SLIDE_SRC) $(KEELOQ_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(KEELOQ_LOW_DATA_SLIDE_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(KEELOQ_LOW_DATA_SLIDE_BIN) --help"

test-keeloq-low-data: keeloq-low-data-slide keeloq-integral
	@bash tests/test_keeloq_low_data.sh

test-byte2: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte2 exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE2_TEST_SRC) $(BYTE2_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE2_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running byte2 exact self-test..."
	@$(BYTE2_TEST_BIN)

byte2-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte2 linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE2_LINEAR_SRC) $(BYTE2_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE2_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE2_LINEAR_BIN) --help"
	@$(MAKE) byte2-linear-sweep NO_CUDA=$(NO_CUDA)

byte2-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte2 linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE2_LINEAR_SWEEP_SRC) $(BYTE2_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE2_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE2_LINEAR_SWEEP_BIN) --help"

byte2-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte2 differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE2_DL_SRC) $(BYTE2_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE2_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE2_DL_BIN) --help"
	@$(MAKE) byte2-dl-sweep NO_CUDA=$(NO_CUDA)

byte2-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte2 differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE2_DL_SWEEP_SRC) $(BYTE2_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE2_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE2_DL_SWEEP_BIN) --help"

test-byte4: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte4 exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE4_TEST_SRC) $(BYTE4_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE4_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running byte4 exact self-test..."
	@$(BYTE4_TEST_BIN)

byte4-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte4 linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE4_LINEAR_SRC) $(BYTE4_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE4_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE4_LINEAR_BIN) --help"
	@$(MAKE) byte4-linear-sweep NO_CUDA=$(NO_CUDA)

byte4-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte4 linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE4_LINEAR_SWEEP_SRC) $(BYTE4_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE4_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE4_LINEAR_SWEEP_BIN) --help"

byte4-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte4 differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE4_DL_SRC) $(BYTE4_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE4_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE4_DL_BIN) --help"
	@$(MAKE) byte4-dl-sweep NO_CUDA=$(NO_CUDA)

byte4-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building byte4 differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BYTE4_DL_SWEEP_SRC) $(BYTE4_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BYTE4_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BYTE4_DL_SWEEP_BIN) --help"

.PHONY: test-beanie-round-options test-beanie-cross

test-beanie-round-options: beanie-linear beanie-dl beanie-integral
	sh tests/test_beanie_round_options.sh

test-beanie-cross: directories lib $(CIPHER_LINK_DEP)
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_CIPHER_DIR)/cross_test_beanie.c $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BUILD_DIR)/cross_test_beanie -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(BUILD_DIR)/cross_test_beanie

test-beanie: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE exact self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_TEST_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running BEANIE exact self-test..."
	@$(BEANIE_TEST_BIN)

beanie-linear: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE linear-analysis tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_LINEAR_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_LINEAR_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BEANIE_LINEAR_BIN) --help"
	@$(MAKE) beanie-linear-sweep NO_CUDA=$(NO_CUDA)

beanie-linear-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_LINEAR_SWEEP_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_LINEAR_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BEANIE_LINEAR_SWEEP_BIN) --help"

beanie-dl: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE differential-linear tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_DL_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_DL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BEANIE_DL_BIN) --help"
	@$(MAKE) beanie-dl-sweep NO_CUDA=$(NO_CUDA)

beanie-dl-sweep: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE differential-linear sweep backend..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_DL_SWEEP_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_DL_SWEEP_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BEANIE_DL_SWEEP_BIN) --help"

beanie-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE U-shape cube/integral parity tool..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_INTEGRAL_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_INTEGRAL_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Run with: $(BEANIE_INTEGRAL_BIN) --help"

test-beanie-integral: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE U-shape integral self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(BEANIE_INTEGRAL_TEST_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_INTEGRAL_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running BEANIE U-shape integral self-test..."
	@$(BEANIE_INTEGRAL_TEST_BIN)

test-beanie-sweep-csv: directories lib $(CIPHER_LINK_DEP)
	@echo "Building BEANIE sweep CSV self-test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) -Wno-unused-function $(BEANIE_SWEEP_CSV_TEST_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_SWEEP_CSV_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running BEANIE sweep CSV self-test..."
	@$(BEANIE_SWEEP_CSV_TEST_BIN)

test-beanie-gpu-ushape: directories lib $(CIPHER_LINK_DEP)
ifeq ($(USE_CUDA),1)
	@echo "Building BEANIE GPU U-shape identity test..."
	$(CC) $(CFLAGS) $(CIPHER_CPPFLAGS) $(BEANIE_GPU_USHAPE_TEST_SRC) $(BEANIE_MODULE_SRC) -L$(LIB_DIR) $(CIPHER_LINK_LIB) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BEANIE_GPU_USHAPE_TEST_BIN) -Wl,-rpath,$(abspath $(LIB_DIR))
	@echo "Running BEANIE GPU U-shape identity test..."
	@$(BEANIE_GPU_USHAPE_TEST_BIN)
else
	@echo "Skipping BEANIE GPU U-shape identity test (USE_CUDA=0)."
endif

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(BUILD_DIR) $(LIB_DIR)
	rm -f $(EXAMPLE_BIN) $(EXAMPLE2_BIN) $(EXAMPLE3_BIN) $(EXAMPLE4_BIN)

# Install library (requires sudo on most systems)
install: lib
	@echo "Installing library to $(DESTDIR)$(PREFIX)..."
	install -d "$(DESTDIR)$(PREFIX)/lib"
	install -m 644 "$(STATIC_LIB)" "$(DESTDIR)$(PREFIX)/lib/"
	install -m 755 "$(SHARED_LIB)" "$(DESTDIR)$(PREFIX)/lib/"
ifeq ($(UNAME_S),Darwin)
	ln -sf $(notdir $(SHARED_LIB)) "$(DESTDIR)$(PREFIX)/lib/$(LIB_NAME).so"
endif
	install -d "$(DESTDIR)$(PREFIX)/include"
	install -m 644 "$(INCLUDE_DIR)/fwht.h" "$(INCLUDE_DIR)/fwht_cuda.h" "$(INCLUDE_DIR)/fwht_analysis.h" "$(DESTDIR)$(PREFIX)/include/"
	@if [ -f "$(CLI_BIN)" ]; then \
	  echo "Installing $(CLI_BIN) to $(DESTDIR)$(PREFIX)/bin"; \
	  install -d "$(DESTDIR)$(PREFIX)/bin"; \
	  install -m 755 "$(CLI_BIN)" "$(DESTDIR)$(PREFIX)/bin/"; \
	else \
	  echo "Skipping CLI installation, see make help."; \
	fi
	@echo "Installation complete!"

# Uninstall
uninstall:
	@echo "Uninstalling library..."
	rm -f "$(DESTDIR)$(PREFIX)/lib/$(LIB_NAME).a"
	rm -f "$(DESTDIR)$(PREFIX)/lib/$(LIB_NAME).so"
	rm -f "$(DESTDIR)$(PREFIX)/lib/$(LIB_NAME).dylib"
	rm -f "$(DESTDIR)$(PREFIX)/include/fwht.h" "$(DESTDIR)$(PREFIX)/include/fwht_cuda.h" "$(DESTDIR)$(PREFIX)/include/fwht_analysis.h"
	rm -f "$(DESTDIR)$(PREFIX)/bin/fwht_cli"
	@echo "Uninstallation complete!"

# ============================================================================
# Development Targets
# ============================================================================

# Build with debug symbols
debug: CFLAGS += -g -O0 -DDEBUG
debug: CXXFLAGS += -g -O0 -DDEBUG
debug: all

# Build with OpenMP support
openmp: CFLAGS += $(OPENMP_CFLAGS)
openmp: CXXFLAGS += $(OPENMP_CXXFLAGS)
openmp: LDFLAGS += $(OPENMP_LDFLAGS)
openmp: all

# Build with address sanitizer (debugging)
asan: CFLAGS += -fsanitize=address -g
asan: CXXFLAGS += -fsanitize=address -g
asan: LDFLAGS += -fsanitize=address
asan: all

# Format code (requires clang-format)
format:
	@echo "Formatting code..."
	clang-format -i $(SRC_DIR)/*.c $(INCLUDE_DIR)/*.h $(TEST_DIR)/*.c

# Check for memory leaks with valgrind
memcheck: test
	@echo "Running memory check..."
	valgrind --leak-check=full --show-leak-kinds=all ./$(TEST_BIN)

# Show build configuration
info:
	@echo "Build Configuration:"
	@echo "  Platform: $(UNAME_S)"
	@echo "  Compiler: $(CC)"
	@echo "  CFLAGS: $(CFLAGS)"
	@echo "  LDFLAGS: $(LDFLAGS)"
	@echo "  SIMD: $(if $(NO_SIMD),disabled (NO_SIMD=1),auto -march=native)"
	@echo "  OpenMP: $(if $(OPENMP_CFLAGS),enabled,disabled)"
	@echo "  CUDA: $(if $(USE_CUDA),enabled ($(shell which nvcc)),disabled)"

# Help target
help:
	@echo "FWHT Library Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all       - Build library (tests optional via RUN_TESTS=1)"
	@echo "  lib       - Build both static and shared libraries"
	@echo "  static    - Build static library only"
	@echo "  shared    - Build shared library only"
	@echo "  test      - Build and run correctness tests (no benchmarks)"
	@echo "  test-gpu  - Run GPU correctness tests"
	@echo "  test-cuda-contracts - Test shared-library and custom-callback CUDA contracts"
	@echo "  bench-gpu - Run GPU correctness tests followed by performance benchmarks"
	@echo "  test-speck32 - Build and run the Speck32 exact self-test"
	@echo "  test-speck32-boomerang-linear-sweep - Build and run the Speck32 boomerang-linear sweep self-test"
	@echo "  speck32-linear - Build the Speck32 exact linear-analysis tool"
	@echo "  speck32-dl - Build the Speck32 exact differential-linear tool"
	@echo "  speck32-boomerang-linear-sweep - Build the Speck32 exact boomerang-linear sweep"
	@echo "  test-chilow32 - Build and run the ChiLow-32 exact self-test"
	@echo "  chilow32-linear - Build the ChiLow-32 exact linear-analysis tool"
	@echo "  chilow32-dl - Build the ChiLow-32 exact differential-linear tool"
	@echo "  chilow32-integral - Build the ChiLow-32 exact cube/integral tool"
	@echo "  test-katan32 - Build and run the KATAN32 exact self-test"
	@echo "  katan32-linear - Build the KATAN32 exact linear-analysis tool"
	@echo "  katan32-dl - Build the KATAN32 exact differential-linear tool"
	@echo "  katan32-linear-sweep - Build the KATAN32 shared-process linear sweep backend"
	@echo "  katan32-dl-sweep - Build the KATAN32 shared-process differential-linear sweep backend"
	@echo "  katan32-integral - Build the KATAN32 exact cube/integral tool"
	@echo "  test-rc532 - Build and run the RC5-16 (32-bit block) exact self-test"
	@echo "  test-rc532-sweep-csv - Build and run the RC5-16 (32-bit block) sweep CSV self-test"
	@echo "  test-rc532-dl-pinned - Build and run the RC5-16 pinned differential-linear self-test"
	@echo "  test-rc532-integral - Build and run the RC5-16 (32-bit block) integral adapter self-test"
	@echo "  rc532-linear - Build the RC5-16 (32-bit block) exact linear-analysis tool"
	@echo "  rc532-linear-sweep - Build the RC5-16 (32-bit block) linear selector sweep"
	@echo "  rc532-dl - Build the RC5-16 (32-bit block) exact differential-linear tool"
	@echo "  rc532-dl-sweep - Build the RC5-16 (32-bit block) differential-linear selector sweep"
	@echo "  rc532-integral - Build the RC5-16 (32-bit block) exact integral-analysis tool"
	@echo "  test-simon32 - Build and run the Simon32 exact self-test"
	@echo "  test-simon32-boomerang-linear-sweep - Build and run the Simon32 boomerang-linear sweep self-test"
	@echo "  simon32-linear - Build the Simon32 exact linear-analysis tool"
	@echo "  simon32-dl - Build the Simon32 exact differential-linear tool"
	@echo "  simon32-boomerang-linear-sweep - Build the Simon32 exact boomerang-linear sweep"
	@echo "  keeloq-integral - Build the KeeLoq exact cube/integral tool"
	@echo "  test-byte2 - Build and run the byte2 exact self-test"
	@echo "  byte2-linear - Build the byte2 exact linear-analysis tool"
	@echo "  byte2-dl - Build the byte2 exact differential-linear tool"
	@echo "  test-byte4 - Build and run the byte4 exact self-test"
	@echo "  byte4-linear - Build the byte4 exact linear-analysis tool"
	@echo "  byte4-dl - Build the byte4 exact differential-linear tool"
	@echo "  test-beanie - Build and run the BEANIE exact self-test"
	@echo "  test-beanie-cross - Cross-check BEANIE and U-shape windows against reference primitives"
	@echo "  test-beanie-round-options - Check BEANIE parent-round CLI options without full-codebook runs"
	@echo "  beanie-linear - Build the BEANIE exact linear-analysis tool"
	@echo "  beanie-dl - Build the BEANIE exact differential-linear tool"
	@echo "  cli       - Build the fwht_cli command-line tool"
	@echo "  sbox-bench - Generate random S-boxes and benchmark LAT"
	@echo "  examples  - Build example programs under $(EXAMPLES_DIR)/"
	@echo "  clean     - Remove build artifacts"
	@echo "  install   - Install library to \$$(DESTDIR)\$$(PREFIX) (default to /usr/local requires sudo)"
	@echo "              To use a custom install path: make PREFIX=/My/Custom/Install/Path install"
	@echo "  uninstall - Remove installed library from \$$(DESTDIR)\$$(PREFIX) (default to /usr/local requires sudo)"
	@echo "              To remove installed library with custom path: make PREFIX=/My/Custom/Install/Path uninstall"
	@echo ""
	@echo "Development:"
	@echo "  debug     - Build with debug symbols"
	@echo "  asan      - Build with address sanitizer"
	@echo "  format    - Format source code"
	@echo "  memcheck  - Check for memory leaks"
	@echo "  info      - Show build configuration"
	@echo ""
	@echo "Options:"
	@echo "  NO_OPENMP=1  - Disable OpenMP support (enabled by default)"
	@echo "  NO_SIMD=1    - Disable auto SIMD optimization flags"
	@echo "  NO_CUDA=1    - Disable CUDA support"
	@echo "  RUN_TESTS=1  - Run full test suite as part of 'make all'"
	@echo "  TEST_VERBOSE=1 - Enable library dispatch diagnostics during tests"
	@echo "  TEST_REQUIRE_GPU=1 - Fail GPU validation when no device is available"
	@echo ""
	@echo "Examples:"
	@echo "  make                  # Build with OpenMP (default, no tests)"
	@echo "  make RUN_TESTS=1      # Build and run full test suite"
	@echo "  make bench            # Build benchmark tool"
	@echo "  make NO_OPENMP=1      # Build without OpenMP"
	@echo "  make NO_SIMD=1        # Build without auto SIMD flags"
	@echo "  make debug            # Debug build"
	@echo "  sudo make install     # Install library"

# Generated dependency files make public/private header edits rebuild consumers.
-include $(OBJS:.o=.d) $(CUDA_OBJS:.o=.d) $(CALLBACK_CUDA_OBJS:.o=.d) $(CIPHER_CPU_SUPPORT_OBJS:.o=.d) $(TEST_OBJS:.o=.d)

.PHONY: test-api-contract test-batch-allocation
test: test-api-contract test-batch-allocation

test-api-contract: lib
	$(CC) $(CFLAGS) tests/test_api_contract.c -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BUILD_DIR)/test_api_contract -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_api_contract

test-batch-allocation: lib
	$(CC) $(CFLAGS) -Dposix_memalign=fwht_test_fail_posix_memalign -c src/fwht_batch.c -o $(BUILD_DIR)/test_batch_allocator.o
	$(CC) $(CFLAGS) tests/test_batch_alloc_failure.c $(BUILD_DIR)/test_batch_allocator.o -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BUILD_DIR)/test_batch_alloc_failure -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_batch_alloc_failure

.PHONY: test-cuda-contracts callback-lib example-gpu-callbacks
ifeq ($(USE_CUDA),1)
# External callbacks and the kernels calling them must share one device link.
# Keep relocatable CUDA objects in a separate archive; the regular library stays
# usable by C/C++ host linkers and rejects non-NULL external callbacks.
$(BUILD_DIR)/callbacks/%.o: $(SRC_DIR)/%.cu $(BUILD_PLATFORM_STAMP) Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -rdc=true -DFWHT_ENABLE_CUDA_CALLBACKS -MMD -MP -c $< -o $@

$(CALLBACK_LIB): $(OBJS) $(CALLBACK_CUDA_OBJS)
	rm -f $@
	ar rcs $@ $^

callback-lib: directories $(CALLBACK_LIB)

$(BUILD_DIR)/test_cuda_contracts: tests/test_cuda_contracts.cu tests/gpu_test_availability.h include/fwht_cuda.h $(SHARED_LIB) Makefile
	$(NVCC) $(NVCCFLAGS) -UUSE_CUDA -rdc=true -Xcompiler -pthread $< -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) -Xlinker -rpath -Xlinker $(abspath $(LIB_DIR)) -o $@

$(BUILD_DIR)/test_cuda_callbacks: tests/test_cuda_contracts.cu tests/gpu_test_availability.h include/fwht_cuda.h $(CALLBACK_LIB) Makefile
	$(NVCC) $(NVCCFLAGS) -UUSE_CUDA -rdc=true -DFWHT_TEST_CALLBACKS $< $(CALLBACK_LIB) $(CUDA_LDFLAGS) $(foreach flag,$(LDFLAGS),-Xcompiler $(flag)) -lm -o $@

$(BUILD_DIR)/example_gpu_callbacks: examples/example_gpu_callbacks.cu include/fwht_cuda.h $(CALLBACK_LIB) Makefile
	$(NVCC) $(NVCCFLAGS) -UUSE_CUDA -rdc=true $< $(CALLBACK_LIB) $(CUDA_LDFLAGS) $(foreach flag,$(LDFLAGS),-Xcompiler $(flag)) -lm -o $@

example-gpu-callbacks: $(BUILD_DIR)/example_gpu_callbacks

test-cuda-contracts: lib $(BUILD_DIR)/test_cuda_contracts $(BUILD_DIR)/test_cuda_callbacks
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_cuda_contracts
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_cuda_callbacks
else
test-cuda-contracts callback-lib example-gpu-callbacks:
	@echo "This target requires a CUDA build"
	@exit 1
endif

.PHONY: test-threading
test: test-threading
test-threading: lib
	$(CC) $(CFLAGS) tests/test_threading.c -L$(LIB_DIR) -lfwht $(CUDA_LDFLAGS) $(LDFLAGS) -lm -o $(BUILD_DIR)/test_threading -Wl,-rpath,$(abspath $(LIB_DIR))
	@$(TEST_RUN_ENV) $(BUILD_DIR)/test_threading

ifeq ($(TEST_REQUIRE_GPU),1)
ifneq ($(USE_CUDA),1)
.PHONY: require-gpu-build
test test-gpu: require-gpu-build
require-gpu-build:
	@echo "GPU tests were required, but this build has no CUDA support." >&2
	@exit 1
endif
endif
