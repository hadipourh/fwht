"""Check incremental rebuilds, configuration switches and installed consumers."""
import os
from pathlib import Path
import platform
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(args, **kwargs):
    result = subprocess.run(args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, **kwargs)
    if result.returncode:
        raise RuntimeError("Command failed: {}\n{}".format(args, result.stdout))
    return result.stdout


with tempfile.TemporaryDirectory(prefix="fwht-build-") as temporary:
    temp = Path(temporary)
    build, lib = temp / "build", temp / "lib"
    flags = ["NO_CUDA=1", "BUILD_DIR=" + str(build), "LIB_DIR=" + str(lib)]
    run(["make", "lib", "NO_OPENMP=1"] + flags)
    if platform.system() == "Darwin":
        assert (lib / "libfwht.dylib").is_file()
        assert (lib / "libfwht.so").is_symlink()
        assert "@rpath/libfwht.dylib" in run(["otool", "-D", str(lib / "libfwht.dylib")])
    before = (build / "fwht_core.o").stat().st_mtime_ns
    run(["make", "lib", "NO_OPENMP=1"] + flags)
    assert (build / "fwht_core.o").stat().st_mtime_ns == before, "Unchanged build rebuilt the core"
    dry_run = run(["make", "-n", "-W", "include/fwht.h", "static", "NO_OPENMP=1"] + flags)
    assert "-c src/fwht_core.c" in dry_run, "Public header edits must rebuild consumers"
    dry_run = run(["make", "-n", "-W", "src/fwht_platform.h", "static", "NO_OPENMP=1"] + flags)
    assert "-c src/fwht_backend.c" in dry_run, "Private header edits must rebuild consumers"

    consumer = temp / "consumer.c"
    consumer.write_text('''#define FWHT_NO_LEGACY_ANALYSIS
#include <fwht.h>
#include <fwht_analysis.h>
#include <stdio.h>
int main(void) {
    int32_t values[4] = {1, 1, 1, 1};
    int32_t* out = fwht_compute_i32(values, 4);
    if (!out || out[0] != 4 || out[1] != 0) return 1;
    fwht_free(out);
    printf("%d\\n", fwht_has_openmp());
    return 0;
}
''')
    cc = shlex.split(os.environ.get("CC", "cc"))
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    executable = temp / "consumer"
    run(cc + [str(consumer), "-Iinclude", "-L" + str(lib), "-lfwht", "-pthread", "-lm",
              "-Wl,-rpath," + str(lib), "-o", str(executable)])
    assert run([str(executable)]).strip() == "0", "CPU-only build must be quiet and disable OpenMP"
    run(["make", "lib", "NO_OPENMP=0"] + flags)
    assert run([str(executable)]).strip() == "1", "Configuration switch reused stale objects"
    run(["make", "lib", "NO_OPENMP=1"] + flags)
    assert run([str(executable)]).strip() == "0", "Reverse switch reused stale objects"
    required = subprocess.run(["make", "test-gpu", "TEST_REQUIRE_GPU=1", "NO_OPENMP=1"] + flags,
                              cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert required.returncode != 0 and "no CUDA support" in required.stdout

    # Run the actual GPU test runner against failing backends, without a GPU.
    # Availability is injected only in the executable, never in the library.
    shim_header = temp / "gpu_shim.h"
    shim_header.write_text('''#include "fwht.h"
unsigned int fwht_gpu_get_block_size(void);
fwht_status_t fwht_gpu_set_block_size(unsigned int);
fwht_status_t fwht_batch_i32_cuda(int32_t*, size_t, size_t);
''')
    shim_source = temp / "gpu_shim.c"
    shim_source.write_text('''#include <stdlib.h>
#include "gpu_shim.h"
bool fwht_test_injected_has_gpu(void) { return getenv("FWHT_TEST_FAKE_GPU") != NULL; }
unsigned int fwht_gpu_get_block_size(void) { return 0; }
fwht_status_t fwht_gpu_set_block_size(unsigned int n) { (void)n; return FWHT_SUCCESS; }
fwht_status_t fwht_batch_i32_cuda(int32_t* p, size_t n, size_t b) {
    (void)p; (void)n; (void)b; return FWHT_ERROR_CUDA;
}
''')
    gpu_runner = temp / "gpu_runner"
    run(cc + ["-std=c99", "-D_POSIX_C_SOURCE=200809L",
              "-Dfwht_has_gpu=fwht_test_injected_has_gpu", "-include", str(shim_header),
              "tests/test_gpu.c", str(shim_source), "-Iinclude", "-L" + str(lib),
              "-lfwht", "-pthread", "-lm", "-Wl,-rpath," + str(lib), "-o", str(gpu_runner)])
    gpu_env = dict(os.environ, FWHT_TEST_REQUIRE_GPU="0", FWHT_LOG_DISPATCH="0")
    gpu_env.pop("FWHT_TEST_FAKE_GPU", None)
    no_gpu = run([str(gpu_runner)], env=gpu_env)
    assert "SKIPPED" in no_gpu and "Failed: 0" in no_gpu
    for env in (dict(gpu_env, FWHT_TEST_FAKE_GPU="1"),
                dict(gpu_env, FWHT_TEST_REQUIRE_GPU="1")):
        failure = subprocess.run([str(gpu_runner)], cwd=ROOT, env=env, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert failure.returncode == 1, "GPU errors or a missing required GPU must fail"
        if "FWHT_TEST_FAKE_GPU" in env:
            assert "Failed: 7" in failure.stdout, failure.stdout

    install = temp / "install"
    run(["make", "install", "NO_OPENMP=1", "PREFIX=/usr", "DESTDIR=" + str(install)] + flags)
    installed = install / "usr"
    assert (installed / "include/fwht_cuda.h").is_file()
    assert (installed / "include/fwht_analysis.h").is_file()
    # Both C99 and C++ consumers work without CUDA headers or build macros.
    for compiler, standard in [(cc, "c99"), (cxx, "c++17")]:
        language = "c" if standard == "c99" else "c++"
        run(compiler + ["-x", language, "-std=" + standard, str(consumer),
            "-I" + str(installed / "include"), "-L" + str(installed / "lib"), "-lfwht",
            "-pthread", "-lm", "-Wl,-rpath," + str(installed / "lib"), "-o", str(executable)])
        assert run([str(executable)]).strip() == "0"
    # Check the CUDA link graph on CPU-only hosts, without invoking nvcc.
    # External device callbacks cannot cross a separately linked shared library.
    cuda_build, cuda_lib = temp / "cuda-build", temp / "cuda-lib"
    cuda_flags = ["HAS_CUDA=1", "NVCC_TEST_OK=1", "NO_CUDA=", "NO_OPENMP=0",
                  "UNAME_S=Linux", "UNAME_M=x86_64", "NVCC=nvcc",
                  "CUDA_PATH=/unused/cuda", "CUDA_ARCH_LIST=80",
                  "BUILD_DIR=" + str(cuda_build), "LIB_DIR=" + str(cuda_lib)]
    cuda_plan = run(["make", "--dry-run", "-B", "test-cuda-contracts",
                     "example-gpu-callbacks"] + cuda_flags)
    commands = [shlex.split(line) for line in cuda_plan.splitlines()
                if line.startswith("nvcc ") or line.startswith("ar rcs ")]
    archive = str(cuda_lib / "libfwht_callbacks.a")
    for source in ("fwht_cuda", "fwht_cuda_lat"):
        obj = str(cuda_build / "callbacks" / (source + ".o"))
        compile_cmd = next(cmd for cmd in commands if "-c" in cmd and obj in cmd)
        assert "-rdc=true" in compile_cmd, "Callback kernels must retain relocatable device code"
        assert "-DFWHT_ENABLE_CUDA_CALLBACKS" in compile_cmd
        assert any(cmd[:2] == ["ar", "rcs"] and archive in cmd and obj in cmd
                   for cmd in commands), "Callback archive must contain the relocatable kernels"
    for name in ("test_cuda_callbacks", "example_gpu_callbacks"):
        link_cmd = next(cmd for cmd in commands
                        if str(cuda_build / name) in cmd and "-o" in cmd)
        assert "-rdc=true" in link_cmd and archive in link_cmd
        assert "-lfwht" not in link_cmd, "Callback consumers must not select the shared library"
        omp_index = link_cmd.index("-fopenmp")
        assert link_cmd[omp_index - 1] == "-Xcompiler", "NVCC must forward host OpenMP flags"
    shared_cmd = next(cmd for cmd in commands if str(cuda_build / "test_cuda_contracts") in cmd)
    assert "-lfwht" in shared_cmd, "Also test the ordinary shared library"

    # Execute the real CUDA test recipes with stand-in executables to check
    # their environment and error propagation without requiring CUDA hardware.
    cuda_build.mkdir()
    test_commands = ["make", "--no-print-directory", "test-cuda-contracts", "-o", "lib"]
    for name in ("test_cuda_contracts", "test_cuda_callbacks"):
        stub = cuda_build / name
        stub.write_text('''#!/bin/sh
printf 'test logging=%s\\n' "$FWHT_LOG_DISPATCH"
if [ "${FWHT_TEST_STUB_FAIL:-0}" = 1 ]; then
    printf 'test failure remains visible\\n' >&2
    exit 7
fi
''')
        stub.chmod(0o755)
        test_commands += ["-o", str(stub)]
    test_commands += cuda_flags
    logging_env = dict(os.environ, FWHT_LOG_DISPATCH="1", FWHT_TEST_STUB_FAIL="0")
    logging_env.pop("TEST_VERBOSE", None)
    quiet_output = run(test_commands, env=logging_env)
    assert quiet_output.count("test logging=0") == 2, "Inherited tracing must not enable test logging"
    assert "test logging=1" not in quiet_output
    verbose_output = run(test_commands + ["TEST_VERBOSE=1"], env=logging_env)
    assert verbose_output.count("test logging=1") == 2, "Explicit verbose tests must enable tracing"
    failure = subprocess.run(test_commands, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             env=dict(logging_env, FWHT_TEST_STUB_FAIL="1"))
    assert failure.returncode != 0, "Quiet mode must preserve test failures"
    assert "test failure remains visible" in failure.stdout, "Quiet mode must preserve error output"
    print("Build, installed-consumer, CUDA link-plan and test logging contracts passed")
