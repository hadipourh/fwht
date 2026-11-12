"""Build the C99 library separately and link it into the pybind11 extension."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig

from setuptools import setup
from setuptools.command.sdist import sdist
from setuptools._distutils.errors import CompileError, LinkError
from pybind11.setup_helpers import Pybind11Extension, build_ext

PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PYTHON_DIR.parent
REPO_SRC = PROJECT_ROOT / "src"
REPO_INCLUDE = PROJECT_ROOT / "include"
VENDORED = PYTHON_DIR / "pyfwht" / "_libfwht"
IN_REPO = (REPO_SRC / "fwht_core.c").is_file()
SRC_DIR = REPO_SRC if IN_REPO else VENDORED / "src"
INCLUDE_DIR = REPO_INCLUDE if IN_REPO else VENDORED / "include"
if not (SRC_DIR / "fwht_core.c").is_file() or not (INCLUDE_DIR / "fwht.h").is_file():
    raise RuntimeError("The source distribution is missing the LibFWHT C sources")


BUILD_POLICY = (PROJECT_ROOT if IN_REPO else VENDORED) / "build_config.mk"
policy = {}
for line in BUILD_POLICY.read_text().splitlines():
    if line.strip() and not line.lstrip().startswith("#"):
        key, value = line.split("=", 1)
        policy[key.strip()] = value.strip()


def enabled(name, default="auto"):
    return os.environ.get(name, default).lower() not in {"0", "no", "false", "off"}


nvcc = shutil.which("nvcc")
use_cuda = enabled("USE_CUDA") and nvcc is not None
if os.environ.get("USE_CUDA", "auto").lower() in {"1", "true", "yes", "on"} and not nvcc:
    raise RuntimeError("USE_CUDA requested, but nvcc is unavailable")
cuda_home = None
if use_cuda:
    cuda_home = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
                     or Path(nvcc).resolve().parent.parent)
    if not (cuda_home / "include" / "cuda_runtime_api.h").is_file():
        raise RuntimeError("Set CUDA_HOME to a CUDA toolkit with runtime headers")

def cuda_architectures():
    if "CUDA_ARCH_LIST" in os.environ:
        return os.environ["CUDA_ARCH_LIST"].split()
    candidates = policy["FWHT_CUDA_ARCH_CANDIDATES"].split()
    if use_cuda:
        query = subprocess.run([nvcc, "--list-gpu-arch"], text=True, capture_output=True)
        supported = query.stdout.split() if query.returncode == 0 else []
        if supported:
            return [arch for arch in candidates if "compute_" + arch in supported]
    return policy["FWHT_CUDA_ARCH_FALLBACK"].split()


cuda_archs = cuda_architectures()

# Local and distributed builds use the baseline ISA unless explicitly opted in.
if sys.platform == "darwin":
    os.environ.setdefault("ARCHFLAGS", "-arch " + platform.machine())
    target = sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET") or platform.mac_ver()[0]
    minimum = (11, 0) if platform.machine() == "arm64" else (10, 14)
    target = max(tuple(int(v) for v in target.split(".")), minimum)
    os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", ".".join(map(str, target)))
common_flags = ["-O3", "-fPIC", "-pthread"]
if enabled("FWHT_NATIVE", "0"):
    common_flags.append("-march=native")
include_dirs = [str(INCLUDE_DIR), str(SRC_DIR), str(PYTHON_DIR / "include")]
macros = []
link_args = ["-pthread"]
if use_cuda:
    macros.extend([("USE_CUDA", "1"), ("PYFWHT_HAS_DLPACK", "1")])
    include_dirs.append(str(cuda_home / "include"))
    cuda_lib = cuda_home / "lib64"
    if not cuda_lib.is_dir():
        cuda_lib = cuda_home / "lib"
    link_args.extend(["-L" + str(cuda_lib), "-lcudart"])


class BuildExt(build_ext):
    def build_extensions(self):
        temp = Path(self.build_temp).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        c_flags = common_flags + ["-std=" + policy["FWHT_C_STANDARD"]]
        omp_flags, omp_links, omp_includes = [], [], []
        if enabled("USE_OPENMP") and not enabled("NO_OPENMP", "0"):
            if sys.platform == "darwin":
                prefixes = [os.environ.get("OMP_PREFIX", ""),
                            "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"]
                prefix = next((Path(p) for p in prefixes if p and (Path(p) / "include/omp.h").is_file()), None)
                if prefix:
                    omp_flags = ["-Xpreprocessor", "-fopenmp"]
                    omp_links = ["-L" + str(prefix / "lib"), "-lomp"]
                    omp_includes = [str(prefix / "include")]
            else:
                omp_flags, omp_links = ["-fopenmp"], ["-fopenmp"]
            if omp_flags:
                probe = temp / "openmp_probe.c"
                probe.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads() < 1; }\n")
                try:
                    objects = self.compiler.compile([str(probe)], output_dir=str(temp / "probe"),
                        extra_postargs=c_flags + omp_flags, include_dirs=omp_includes)
                    self.compiler.link_executable(objects, str(temp / "openmp_probe"), extra_postargs=omp_links)
                except (CompileError, LinkError):
                    omp_flags, omp_links, omp_includes = [], [], []
            if not omp_flags and os.environ.get("USE_OPENMP", "auto").lower() in {"1", "yes", "true", "on"}:
                raise RuntimeError("USE_OPENMP requested, but the compiler/runtime probe failed")

        sources = [str(SRC_DIR / name) for name in policy["FWHT_C_SOURCES"].split()]
        headers = sorted(str(p) for folder in [SRC_DIR, INCLUDE_DIR] for p in folder.glob("*.h"))
        cuda_sources = [SRC_DIR / name for name in policy["FWHT_CUDA_SOURCES"].split()]
        cuda_headers = sorted(str(p) for p in SRC_DIR.glob("*.cuh"))
        config = json.dumps({"compiler": str(self.compiler.compiler),
            "compiler_so": str(self.compiler.compiler_so),
            "compiler_cxx": str(self.compiler.compiler_cxx),
            "linker_so": str(self.compiler.linker_so), "c_flags": c_flags,
            "omp": [omp_flags, omp_links, omp_includes], "macros": macros,
            "include_dirs": include_dirs, "archflags": os.environ.get("ARCHFLAGS"),
            "deployment_target": os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
            "nvcc": nvcc if use_cuda else None, "nvcc_flags": os.environ.get("FWHT_NVCC_FLAGS", ""),
            "cuda_archs": cuda_archs, "policy": policy}, sort_keys=True)
        stamp = temp / "fwht-build-config.json"
        changed = not stamp.exists() or stamp.read_text() != config
        if changed:
            stamp.write_text(config)
        old_force = self.compiler.force
        self.compiler.force = bool(self.force or changed)
        try:
            objects = self.compiler.compile(sources, output_dir=str(temp / "core"),
                macros=macros, include_dirs=include_dirs + omp_includes,
                extra_postargs=c_flags + omp_flags, depends=headers + [str(stamp)])
        finally:
            self.compiler.force = old_force

        if use_cuda:
            archs = cuda_archs
            if not archs or any(not a.isdigit() for a in archs):
                raise RuntimeError("CUDA_ARCH_LIST must contain numeric architectures, e.g. '80 90'")
            arch_flags = ["-gencode=arch=compute_{0},code=sm_{0}".format(a) for a in archs]
            arch_flags.append("-gencode=arch=compute_{0},code=compute_{0}".format(archs[-1]))
            for source in cuda_sources:
                obj = temp / (source.stem + ".o")
                dependencies = [source, stamp] + [Path(h) for h in headers + cuda_headers]
                if self.force or changed or not obj.exists() or any(p.stat().st_mtime > obj.stat().st_mtime for p in dependencies):
                    subprocess.run([nvcc, "-c", str(source), "-o", str(obj), "-I" + str(INCLUDE_DIR),
                        "-DUSE_CUDA=1", "-Xcompiler", "-fPIC,-pthread", "--std=" + policy["FWHT_CXX_STANDARD"], "-O3"]
                        + arch_flags + shlex.split(os.environ.get("FWHT_NVCC_FLAGS", "")), check=True)
                objects.append(str(obj))

        for ext in self.extensions:
            ext.extra_objects = list(objects)
            ext.extra_compile_args += omp_flags
            ext.extra_link_args += omp_links
            ext.include_dirs += omp_includes
            ext.depends = sources + headers + cuda_headers + [str(stamp)]
            if use_cuda:
                ext.depends += [str(p) for p in cuda_sources]
        self.force = bool(self.force or changed)
        print("LibFWHT: C99 core, OpenMP={}, CUDA={}, native ISA={}".format(
            bool(omp_flags), use_cuda, enabled("FWHT_NATIVE", "0")))
        super().build_extensions()


class SDist(sdist):
    def make_release_tree(self, base_dir, files):
        # Old egg-info caches may still list ../src from the former graft rules.
        # Never let setuptools copy those paths outside the release directory.
        files = [name for name in files
                 if not Path(name).is_absolute() and ".." not in Path(name).parts]
        self.filelist.files[:] = files
        super().make_release_tree(base_dir, files)
        # Vendor into the release tree, without changing the working checkout.
        dest = Path(base_dir) / "pyfwht" / "_libfwht"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(SRC_DIR, dest / "src", dirs_exist_ok=True)
        shutil.copy2(BUILD_POLICY, dest / "build_config.mk")
        shutil.copytree(INCLUDE_DIR, dest / "include", dirs_exist_ok=True)
        sources = Path(base_dir) / "pyfwht.egg-info" / "SOURCES.txt"
        # Release files can be hard-linked to the checkout; break that link first.
        sources.unlink(missing_ok=True)
        vendored = [str(p.relative_to(base_dir)) for p in dest.rglob("*") if p.is_file()]
        sources.write_text("\n".join(sorted(set(files + vendored))) + "\n")


setup(
    ext_modules=[Pybind11Extension("pyfwht._pyfwht", ["src/bindings.cpp"], cxx_std=int(policy["FWHT_CXX_STANDARD"][3:]),
        include_dirs=include_dirs, define_macros=macros,
        extra_compile_args=list(common_flags), extra_link_args=list(link_args))],
    cmdclass={"build_ext": BuildExt, "sdist": SDist},
    packages=["pyfwht"], package_dir={"pyfwht": "pyfwht"},
)
