#!/usr/bin/env python3
"""
Benchmark comparing pyfwht with another Hadamard transform CUDA kernel.

This benchmark compares:
    - pyfwht (CPU, GPU backends with INT32/FP16/FP32/FP64 support)
    - one PyTorch extension, chosen with --meta-module:
        fast_hadamard_transform    Dao-AILab/fast-hadamard-transform (default)
        faster_hadamard_transform  meta-pytorch/applied-ai hadamard kernel

Features:
    - Measures latency and throughput across sizes and batch counts
    - Includes warmup and multiple repeats for accurate timing
    - Optional timing of host-device copies (--include-transfer)
    - Correctness checking against the pyfwht CPU backend
    - CSV export for detailed analysis

Notes:
- Dao-AILab supports fp32/fp16/bf16, the Meta kernel only fp16/bf16 (both up to 2^15)
- pyfwht supports int32, fp64, fp32, fp16; its fp16 Tensor Core path needs
  compute capability 8.0-9.x and 256 <= n <= 32768
- The Meta kernel outputs NORMALIZED values (÷√n), Dao-AILab and pyfwht do not;
  the other library's output is rescaled to the unnormalized convention before comparison
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def _ensure_pyfwht_importable() -> None:
    """Prefer importing pyfwht from the repo/python path to use local sources.

    This avoids picking up an older site-packages install and lets us test
    the just-synced code without reinstalling the wheel.
    """
    repo = _repo_root()
    py_path = os.path.join(repo, "python")
    if py_path not in sys.path:
        sys.path.insert(0, py_path)
    try:
        import pyfwht  # noqa: F401  # type: ignore
    except Exception:
        # Fall back to environment if local import failed
        try:
            sys.path = [p for p in sys.path if p != py_path]
            import pyfwht  # noqa: F401  # type: ignore
        except Exception as e:  # pragma: no cover - informative error
            print("Warning: could not import pyfwht from repo/python or environment:", e)


def _try_import_torch() -> Optional[Any]:
    try:
        import os
        # Ensure CUDA libraries are in LD_LIBRARY_PATH before importing torch
        cuda_paths = [
            '/usr/local/cuda/lib64',
            '/usr/local/cuda-12/lib64',
            '/usr/local/cuda-12.4/lib64',
            '/usr/local/nvidia/lib64',
        ]
        existing_path = os.environ.get('LD_LIBRARY_PATH', '')
        for cuda_path in cuda_paths:
            if os.path.exists(cuda_path) and cuda_path not in existing_path:
                os.environ['LD_LIBRARY_PATH'] = f"{cuda_path}:{existing_path}"
                existing_path = os.environ['LD_LIBRARY_PATH']
        
        import torch  # type: ignore
        if os.environ.get('DEBUG_BENCH'):
            print(f"[DEBUG] torch imported successfully: {torch.__version__}")
        return torch
    except Exception as e:
        import os
        if os.environ.get('DEBUG_BENCH'):
            print(f"[DEBUG] Failed to import torch: {e}")
            import traceback
            traceback.print_exc()
        return None


def _try_import_module(name: str) -> Optional[Any]:
    try:
        __import__(name)
        mod = sys.modules[name]
        import os
        if os.environ.get('DEBUG_BENCH'):
            print(f"[DEBUG] Successfully imported {name} from {getattr(mod, '__file__', '(built-in)')}")
        return mod
    except Exception as e:
        import os
        if os.environ.get('DEBUG_BENCH'):
            import traceback
            print(f"[DEBUG] Failed to import {name}: {e}")
            print(f"[DEBUG] Exception type: {type(e).__name__}")
            traceback.print_exc()
        return None


def _cuda_available(torch: Any, want_device: str) -> bool:
    if want_device == "cpu":
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _ops_for_fwht(n: int) -> Tuple[int, int]:
    """
    Returns (butterflies, ops) where butterflies = (n/2)*log2(n) and ops = 2*butterflies
    counting one add + one sub per butterfly.
    """
    log2n = int(math.log2(n))
    butterflies = (n // 2) * log2n
    ops = 2 * butterflies
    return butterflies, ops


def _format_gops(ops: int, secs: float) -> float:
    if secs <= 0:
        return float("inf")
    return (ops / secs) / 1e9


@dataclass
class BenchResult:
    impl: str
    device: str
    n: int
    batch: int
    dtype: str
    include_transfer: bool
    repeats: int
    warmup: int
    time_ms: float
    gops: float
    max_abs_err: Optional[float]
    note: str = ""

    def to_row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["time_ms"] = f"{self.time_ms:.3f}"
        d["gops"] = f"{self.gops:.3f}"
        d["max_abs_err"] = ("" if self.max_abs_err is None else f"{self.max_abs_err:.3e}")
        return d


def _timeit(fn: Callable[[], None], sync: Optional[Callable[[], None]] = None,
            warmup: int = 3, repeats: int = 10) -> float:
    # Warmup
    for _ in range(max(0, warmup)):
        fn()
        if sync:
            sync()
    # Measure
    times: List[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times)


def _transform_row(row: Any, backend: Any) -> None:
    """Transform a 1-D int32 or float64 array in place on the given backend."""
    import numpy as np
    import pyfwht  # type: ignore

    if row.dtype == np.int32:
        pyfwht.fwht_i32_backend(row, backend)
    elif row.dtype == np.float64:
        pyfwht.fwht_f64_backend(row, backend)
    else:
        raise TypeError(f"no pyfwht transform for {row.dtype}")


def _cpu_fwht(x: Any) -> Any:
    """
    Return the CPU-backend transform of every row of a (B, N) or (N,) array.
    The input is not modified.

    The CPU kernels cover int32 and float64; float16/float32 input is
    transformed in float64 and cast back.
    """
    import numpy as np
    import pyfwht  # type: ignore

    work_dtype = np.float64 if x.dtype in (np.float16, np.float32) else x.dtype
    work = np.array(x, dtype=work_dtype, order="C")  # always a fresh copy
    for row in work.reshape(-1, work.shape[-1]):
        _transform_row(row, pyfwht.Backend.CPU)
    return work.astype(x.dtype, copy=False)


def _gpu_dlpack(tensor: Any) -> None:
    """Transform each row of a (B, N) CUDA tensor in place over DLPack."""
    import pyfwht  # type: ignore
    import torch
    from torch.utils.dlpack import to_dlpack

    kernels = {
        torch.int32: pyfwht.gpu.batch_i32_dlpack,
        torch.float64: pyfwht.gpu.batch_f64_dlpack,
        torch.float32: pyfwht.gpu.batch_f32_dlpack,
        torch.float16: pyfwht.gpu.batch_f16_dlpack,
    }
    batch, n = tensor.shape
    kernels[tensor.dtype](to_dlpack(tensor), n, batch)


def _output_scale(fn: Callable[[Any], Any], n: int, dtype: Any, device: str) -> float:
    """
    Return the factor by which fn scales the unnormalized transform: 1.0 for
    Dao-AILab, 1/sqrt(n) for the Meta kernel. It is measured on a unit vector,
    whose unnormalized transform is all ones.
    """
    import torch

    x = torch.zeros((1, n), dtype=dtype, device=device)
    x[0, 0] = 1
    y = fn(x)
    if y is None:  # in-place kernel
        y = x
    measured = float(y[0, 0])
    if measured == 0.0:
        raise ValueError("unit vector transformed to zero")
    for exact in (1.0, 1.0 / math.sqrt(n)):
        if abs(measured - exact) <= 1e-2 * exact:
            return exact
    return measured


def _numpy_reference(x: Any) -> Any:
    """
    CPU reference using pyfwht CPU backend.
    Accepts numpy array shaped (B, N) or (N,).
    Returns numpy array of same shape/dtype.

    Note: CPU backend only supports int32/float64, so fp16/fp32 are converted to fp64 for reference.
    """
    import numpy as np

    arr = x
    if isinstance(x, list):
        arr = np.asarray(x)
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)

    return _cpu_fwht(arr)


def bench_pyfwht_cpu(n: int, batch: int, dtype: str,
                     warmup: int, repeats: int) -> BenchResult:
    """
    Benchmark pyfwht CPU backend through _cpu_fwht().
    Supports int32/fp16/fp32/fp64 dtypes (fp16/fp32 run in fp64).
    """
    import numpy as np

    # Use native dtypes for CPU too
    if dtype == "int32":
        # Boolean {-1, +1} input, so no coefficient can overflow int32
        np_dtype = np.int32
        x = np.random.choice(np.array([-1, 1], dtype=np_dtype),
                             size=(batch, n) if batch > 1 else (n,))
    elif dtype == "float64":
        np_dtype = np.float64
        x = (np.random.randn(batch, n).astype(np_dtype)
             if batch > 1 else np.random.randn(n).astype(np_dtype))
    elif dtype in ("float32", "fp32"):
        np_dtype = np.float32
        x = (np.random.randn(batch, n).astype(np_dtype)
             if batch > 1 else np.random.randn(n).astype(np_dtype))
    elif dtype in ("float16", "fp16"):
        np_dtype = np.float16
        x = (np.random.randn(batch, n).astype(np_dtype)
             if batch > 1 else np.random.randn(n).astype(np_dtype))
    elif dtype == "bfloat16":
        # NumPy doesn't have bfloat16, use fp16
        np_dtype = np.float16
        x = (np.random.randn(batch, n).astype(np_dtype)
             if batch > 1 else np.random.randn(n).astype(np_dtype))
        dtype = "float16"
    else:
        np_dtype = np.float64
        x = (np.random.randn(batch, n).astype(np_dtype)
             if batch > 1 else np.random.randn(n).astype(np_dtype))

    # _cpu_fwht() transforms a copy, so every run sees the same input
    def run_once():
        _ = _cpu_fwht(x)

    mean_secs = _timeit(run_once, sync=None, warmup=warmup, repeats=repeats)
    butterflies, ops = _ops_for_fwht(n)
    gops = _format_gops(ops * batch, mean_secs)

    # Correctness against reference
    ref = _numpy_reference(x)
    out_arr = _cpu_fwht(x)
    max_err = float(np.max(np.abs(out_arr - ref))) if hasattr(out_arr, "__array__") else None

    return BenchResult(
        impl="pyfwht-cpu",
        device="cpu",
        n=n,
        batch=batch,
        dtype=dtype,
        include_transfer=False,
        repeats=repeats,
        warmup=warmup,
        time_ms=mean_secs * 1e3,
        gops=gops,
        max_abs_err=max_err,
        note="",
    )


def bench_pyfwht_gpu(n: int, batch: int, dtype: str,
                     warmup: int, repeats: int, include_transfer: bool) -> Optional[BenchResult]:
    """
    Benchmark pyfwht GPU backend using the DLPack API with torch tensors.
    Supports int32/fp16/fp32/fp64 dtypes; fp16 uses Tensor Cores where supported.
    """
    import numpy as np
    import pyfwht  # type: ignore
    import torch  # Import torch for GPU operations

    if not pyfwht.has_gpu():
        return None

    note = ""
    # Prepare host input with native dtype
    if dtype == "int32":
        # Boolean {-1, +1} input, so no coefficient can overflow int32
        np_dtype = np.int32
        host = np.random.choice(np.array([-1, 1], dtype=np_dtype), size=(n,))
    elif dtype == "float64":
        np_dtype = np.float64
        host = np.random.randn(n).astype(np_dtype)
    elif dtype in ("float32", "fp32"):
        np_dtype = np.float32
        host = np.random.randn(n).astype(np_dtype)
    elif dtype in ("float16", "fp16"):
        np_dtype = np.float16
        host = np.random.randn(n).astype(np_dtype)
        note = "Tensor Cores need CC 8.0-9.x and 256 <= n <= 32768"
    elif dtype == "bfloat16":
        # NumPy doesn't have native bfloat16, use float16 as proxy
        np_dtype = np.float16
        torch_dtype = torch.bfloat16
        host = np.random.randn(n).astype(np_dtype)
        note = "using fp16 (NumPy lacks bfloat16)"
        dtype = "float16"
    else:
        return None
    
    # Set torch dtype for other types
    if dtype == "int32":
        torch_dtype = torch.int32
    elif dtype == "float64":
        torch_dtype = torch.float64
    elif dtype in ("float32", "fp32"):
        torch_dtype = torch.float32
    elif dtype in ("float16", "fp16"):
        torch_dtype = torch.float16

    # Prepare batch input - create torch tensors directly for GPU path
    if batch == 1:
        host_batch = host.reshape(1, n)
    else:
        if dtype == "int32":
            host_batch = np.random.choice(np.array([-1, 1], dtype=np_dtype), size=(batch, n))
        else:
            host_batch = np.random.randn(batch, n).astype(np_dtype)
    
    # Use new DLPack API with torch tensors for GPU
    import torch
    
    # Create torch tensor from numpy
    host_torch = torch.from_numpy(host_batch.copy()).to(dtype=torch_dtype)
    
    def run_once_include():
        """Includes H2D and D2H transfers, as the other library's timing does"""
        work = host_torch.to(device='cuda', non_blocking=False)
        _gpu_dlpack(work)
        _ = work.to('cpu')
        torch.cuda.synchronize()

    # Pre-allocate buffers on GPU for exclude path (matches Meta's approach)
    dev_host = host_torch.to('cuda')  # Original data on GPU (read-only)
    dev_work = dev_host.clone()       # Working buffer on GPU
    
    def run_once_exclude():
        """Excludes H2D transfer - only measures kernel execution time"""
        dev_work.copy_(dev_host)  # GPU→GPU copy to reset buffer (stays on device)
        _gpu_dlpack(dev_work)
        torch.cuda.synchronize()
    
    fn = run_once_include if include_transfer else run_once_exclude
    # Use sync=None since synchronization is done inside the timed function
    mean_secs = _timeit(fn, sync=None, warmup=warmup, repeats=repeats)
    
    butterflies, ops = _ops_for_fwht(n)
    gops = _format_gops(ops * batch, mean_secs)

    # Correctness vs CPU reference
    test_input = host_batch[0].copy()
    ref = _numpy_reference(test_input)
    
    # Compute using GPU via DLPack API
    out_tensor = torch.tensor(test_input.reshape(1, -1), dtype=torch_dtype, device='cuda')
    _gpu_dlpack(out_tensor)
    out_arr = out_tensor.cpu().numpy()[0]
    
    try:
        max_err = float(np.max(np.abs(out_arr - ref)))
    except Exception:
        max_err = None

    return BenchResult(
        impl="pyfwht-gpu",
        device="gpu",
        n=n,
        batch=batch,
        dtype=dtype,
        include_transfer=include_transfer,
        repeats=repeats,
        warmup=warmup,
        time_ms=mean_secs * 1e3,
        gops=gops,
        max_abs_err=max_err,
        note=note or ("timing includes transfers" if include_transfer else ""),
    )


def bench_meta_torch(n: int, batch: int, dtype: str, device: str,
                     warmup: int, repeats: int, include_transfer: bool,
                     module_name: str, func_name: str) -> Optional[BenchResult]:
    import os
    debug = os.environ.get('DEBUG_BENCH')
    
    torch = _try_import_torch()
    if torch is None:
        if debug:
            print(f"[DEBUG] bench_meta_torch: torch is None")
        return None
    if device == "gpu" and not _cuda_available(torch, device):
        if debug:
            print(f"[DEBUG] bench_meta_torch: CUDA not available")
        return None

    mod = _try_import_module(module_name)
    if mod is None:
        if debug:
            print(f"[DEBUG] bench_meta_torch: module {module_name} is None")
        return None

    fn = getattr(mod, func_name, None)
    if not callable(fn):
        if debug:
            print(f"[DEBUG] bench_meta_torch: function {func_name} not found, trying alternatives")
        # Try a couple of common alternatives
        for alt in ("fht", "hadamard_transform", "fast_hadamard_transform"):
            fn = getattr(mod, alt, None)
            if callable(fn):
                func_name = alt
                if debug:
                    print(f"[DEBUG] bench_meta_torch: found alternative function {alt}")
                break
    if not callable(fn):
        if debug:
            print(f"[DEBUG] bench_meta_torch: no callable function found in {module_name}")
            print(f"[DEBUG] Available attributes: {dir(mod)}")
        return None

    # Prepare device tensors
    use_gpu = device == "gpu"
    if use_gpu:
        try:
            dev = torch.device("cuda")
            # Sanity: allocate once to detect arch issues early
            _ = torch.empty((1,), device=dev)
        except Exception:
            return None
    dev_str = "cuda" if use_gpu else "cpu"

    # Inputs
    # Use the requested precision if the library accepts it (Dao-AILab takes
    # fp32/fp16/bf16, the Meta kernel only fp16/bf16), else cast to fp16.
    orig_dtype = dtype
    wanted = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    names = {v: k for k, v in wanted.items()}
    dt = wanted.get(dtype, torch.float16)
    try:
        out_scale = _output_scale(fn, n, dt, dev_str)
    except Exception:
        if dt == torch.float16:
            return None
        dt = torch.float16
        try:
            out_scale = _output_scale(fn, n, dt, dev_str)
        except Exception:
            return None
    dtype = names[dt]

    host = torch.randn((batch, n), dtype=dt)

    def sync():
        if use_gpu:
            torch.cuda.synchronize()

    # The function likely expects input already on the device for fair kernel timing
    def run_once_include():
        if use_gpu:
            x = host.to("cuda", non_blocking=False)
            y = fn(x)
            y_cpu = (x if y is None else y).to("cpu")
            _ = y_cpu
        else:
            _ = fn(host)

    # Exclude transfers by keeping data on device
    if use_gpu:
        dev_host = host.to("cuda")
        dev_work = dev_host.clone()  # Pre-allocate work buffer
        
        import os
        debug = os.environ.get('DEBUG_BENCH')

        def run_once_exclude():
            dev_work.copy_(dev_host)  # Reset to original input
            if debug and run_once_exclude.counter == 0:
                print(f"[DEBUG] Calling Meta fn with shape {dev_work.shape}, dtype {dev_work.dtype}")
            result = fn(dev_work)
            if debug and run_once_exclude.counter == 0:
                print(f"[DEBUG] Meta returned: {type(result)}, is None: {result is None}")
                print(f"[DEBUG] Input modified in-place: {torch.allclose(dev_work, dev_host) if result is None else 'N/A'}")
                run_once_exclude.counter += 1
            # Fair comparison: only synchronize, no D2H transfer
            # (removed result.cpu() which added unfair overhead - Meta works in-place)
            torch.cuda.synchronize()  # Sync all streams
        
        run_once_exclude.counter = 0
    else:
        host_work = host.clone()  # Pre-allocate work buffer
        
        def run_once_exclude():
            host_work.copy_(host)  # Reset to original input
            _ = fn(host_work)

    runner = run_once_include if include_transfer else run_once_exclude

    # Run timing
    try:
        mean_secs = _timeit(runner, sync=sync, warmup=warmup, repeats=repeats)
    except Exception:
        return None

    butterflies, ops = _ops_for_fwht(n)
    gops = _format_gops(ops * batch, mean_secs)

    # Correctness vs CPU reference
    # The library's output is divided by out_scale (1/sqrt(N) for the Meta
    # kernel) to bring it to pyfwht's unnormalized convention.
    max_err = None
    try:
        import numpy as np

        # Create fresh random input
        np.random.seed(123)
        test_tensor = torch.tensor(np.random.randn(batch, n), dtype=dt, device=dev_str)

        # Compute reference with pyfwht CPU (unnormalized) on the same rounded input
        ref_out = _cpu_fwht(test_tensor.to(torch.float64).cpu().numpy())

        meta_result = fn(test_tensor)
        if meta_result is None:  # in-place kernel
            meta_result = test_tensor
        meta_out = meta_result.to(torch.float64).cpu().numpy() / out_scale

        # Compute error
        diff = np.abs(meta_out - ref_out)
        max_err = float(np.max(diff))
    except Exception:
        max_err = None

    impl_name = f"meta-{module_name}.{func_name}"
    return BenchResult(
        impl=impl_name,
        device=("gpu" if use_gpu else "cpu"),
        n=n,
        batch=batch,
        dtype=dtype,
        include_transfer=include_transfer,
        repeats=repeats,
        warmup=warmup,
        time_ms=mean_secs * 1e3,
        gops=gops,
        max_abs_err=max_err,
        note=("cast from " + orig_dtype if orig_dtype != dtype else ""),
    )


def parse_sizes(powers: List[int], sizes: List[int]) -> List[int]:
    out: List[int] = []
    out.extend([1 << p for p in powers])
    out.extend(sizes)
    out = sorted(set(out))
    # filter invalid (non power-of-two) sizes
    out = [n for n in out if n > 0 and (n & (n - 1)) == 0]
    return out


def _print_output_comparison(n: int, args, device: str) -> None:
    """Print side-by-side output comparison for visual verification."""
    import numpy as np
    import pyfwht
    
    # Create random Boolean input
    np.random.seed(42)
    x_np = np.random.randint(0, 2, n, dtype=np.int32)
    print(f"Input (Boolean 0/1): {x_np}")
    
    # pyfwht CPU (unnormalized)
    x_pyfwht = _cpu_fwht(x_np.astype(np.float64))
    print(f"\npyfwht output (unnormalized):\n{x_pyfwht}")
    
    # pyfwht normalized
    x_pyfwht_norm = x_pyfwht / np.sqrt(n)
    print(f"\npyfwht normalized (÷√{n}):\n{x_pyfwht_norm}")
    
    # Meta kernel if available
    if not args.skip_meta:
        torch = _try_import_torch()
        mod = _try_import_module(args.meta_module)
        if torch is not None and mod is not None:
            fn = getattr(mod, args.meta_func, None)
            if fn is not None:
                try:
                    dev_str = "cuda" if device == "gpu" else "cpu"
                    scale = _output_scale(fn, n, torch.float16, dev_str)
                    x_meta = torch.tensor(x_np, dtype=torch.float16, device=dev_str).unsqueeze(0)
                    y_meta = fn(x_meta)
                    if y_meta is None:  # in-place kernel
                        y_meta = x_meta
                    meta_out = y_meta.to(torch.float64).cpu().squeeze().numpy()
                    print(f"\n{args.meta_module} output (scale {scale:g}):\n{meta_out}")

                    # Compare in the library's own convention
                    expected = x_pyfwht * scale
                    diff = np.abs(expected - meta_out)
                    print(f"\nMax absolute error: {np.max(diff):.6e}")
                    print(f"Outputs match: {np.allclose(expected, meta_out, atol=1e-2)}")
                except Exception as e:
                    print(f"\nMeta kernel failed: {e}")


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_pyfwht_importable()

    parser = argparse.ArgumentParser(description="Compare pyfwht with another Hadamard transform CUDA kernel")
    parser.add_argument("--powers", type=int, nargs="*", default=[10, 11, 12],
                        help="Powers of two to test (e.g., 10 11 12 for 1k, 2k, 4k)")
    parser.add_argument("--sizes", type=int, nargs="*", default=[],
                        help="Explicit sizes to test (must be powers of two)")
    parser.add_argument("--batches", type=int, nargs="*", default=[1, 10, 100],
                        help="Batch sizes to test")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32", "float64", "int32"],
                        help="Primary dtype for the run (the Meta kernel supports only float16/bfloat16)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "gpu"],
                        help="Target device for the other kernel; pyfwht runs both CPU and GPU if available")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--include-transfer", action="store_true",
                        help="Include H2D/D2H in timing for GPU implementations")
    parser.add_argument("--csv", type=str, default=None, help="Write results to CSV file path")
    parser.add_argument("--skip-meta", action="store_true", help="Skip the other kernel")
    parser.add_argument("--skip-pyfwht-gpu", action="store_true")
    parser.add_argument("--skip-pyfwht-cpu", action="store_true")
    parser.add_argument("--meta-module", type=str, default="fast_hadamard_transform",
                        help="Module of the other kernel: fast_hadamard_transform (Dao-AILab) "
                             "or faster_hadamard_transform (Meta)")
    parser.add_argument("--meta-func", type=str, default="hadamard_transform",
                        help="Function name to call from that module")
    parser.add_argument("--print-outputs", action="store_true",
                        help="Print actual output vectors for visual comparison (only for small sizes)")

    args = parser.parse_args(argv)

    sizes = parse_sizes(args.powers, args.sizes)
    if not sizes:
        print("No valid sizes to test.")
        return 2

    results: List[BenchResult] = []

    # Determine if GPU is usable for meta kernel
    torch = _try_import_torch()
    if args.device == "auto":
        device = "gpu" if (torch is not None and _cuda_available(torch, "gpu")) else "cpu"
    else:
        device = args.device

    for n in sizes:
        for b in args.batches:
            # Print outputs if requested and size is small enough
            if args.print_outputs and n <= 20 and b == 1:
                print(f"\n{'='*70}")
                print(f"OUTPUT COMPARISON: Size={n}, Batch={b}")
                print('='*70)
                _print_output_comparison(n, args, device)
                print('='*70)
            
            # pyfwht CPU
            if not args.skip_pyfwht_cpu:
                try:
                    res = bench_pyfwht_cpu(n=n, batch=b, dtype=args.dtype,
                                           warmup=args.warmup, repeats=args.repeats)
                    results.append(res)
                    print(f"pyfwht CPU n={n} b={b}: {res.time_ms:.3f} ms, {res.gops:.2f} GOps/s")
                except Exception as e:
                    print(f"pyfwht CPU n={n} b={b} failed: {e}")

            # pyfwht GPU
            if not args.skip_pyfwht_gpu:
                try:
                    gres = bench_pyfwht_gpu(n=n, batch=b, dtype=args.dtype,
                                             warmup=args.warmup, repeats=args.repeats,
                                             include_transfer=args.include_transfer)
                    if gres is not None:
                        results.append(gres)
                        print(f"pyfwht GPU n={n} b={b}: {gres.time_ms:.3f} ms, {gres.gops:.2f} GOps/s")
                    else:
                        print(f"pyfwht GPU n={n} b={b}: skipped (unavailable)")
                except Exception as e:
                    print(f"pyfwht GPU n={n} b={b} failed: {e}")

            # The other kernel (Dao-AILab or Meta)
            if not args.skip_meta:
                try:
                    mres = bench_meta_torch(n=n, batch=b, dtype=args.dtype,
                                            device=device, warmup=args.warmup, repeats=args.repeats,
                                            include_transfer=args.include_transfer,
                                            module_name=args.meta_module, func_name=args.meta_func)
                    if mres is not None:
                        results.append(mres)
                        print(f"META {mres.device} n={n} b={b}: {mres.time_ms:.3f} ms, {mres.gops:.2f} GOps/s")
                    else:
                        print(f"META {device} n={n} b={b}: skipped (unavailable)")
                except Exception as e:
                    print(f"META {device} n={n} b={b} failed: {e}")

    # Precision comparison: Compare both implementations against reliable CPU reference
    if results:
        print(f"\n{'='*80}")
        print("PRECISION COMPARISON vs CPU REFERENCE (FP64)")
        print('='*80)
        print(f"{'Implementation':<20} {'Size':<8} {'Batch':<8} {'Max Error':<15} {'Status'}")
        print('-'*80)
        
        # Group results by (n, batch) and compare
        from collections import defaultdict
        by_config = defaultdict(list)
        for r in results:
            key = (r.n, r.batch)
            by_config[key].append(r)
        
        for (n, batch) in sorted(by_config.keys()):
            config_results = by_config[(n, batch)]
            
            # Compute CPU FP64 reference (most reliable)
            try:
                import pyfwht
                import numpy as np
                
                # Generate test input: Boolean {-1, +1} for cryptanalysis
                np.random.seed(42)  # Fixed seed for reproducibility
                test_input = np.random.choice([-1, 1], size=(batch, n)).astype(np.int32).astype(np.float64)
                
                # Compute reference using CPU FP64 (most accurate)
                ref_output = _cpu_fwht(test_input)
                
                # Now test each implementation
                for r in config_results:
                    # Shorten implementation name for readability
                    if "meta" in r.impl.lower():
                        impl_name = f"meta-{r.device}"
                    else:
                        impl_name = f"{r.impl}-{r.device}"
                    
                    try:
                        # Test the implementation
                        if "pyfwht" in r.impl:
                            
                            # Determine backend
                            if "gpu" in r.device:
                                backend = pyfwht.Backend.GPU
                                
                                # GPU fp16/fp32 require DLPack API (torch tensors)
                                if r.dtype in ("float16", "float32"):
                                    import torch
                                    if r.dtype == "float16":
                                        torch_dtype = torch.float16
                                    else:
                                        torch_dtype = torch.float32
                                    
                                    # Convert test input to torch tensor
                                    test_tensor = torch.tensor(test_input, dtype=torch_dtype, device='cuda')
                                    
                                    # Use DLPack API for batch transform
                                    _gpu_dlpack(test_tensor)
                                    
                                    # Convert back to numpy fp64 for comparison
                                    test_output = test_tensor.cpu().numpy().astype(np.float64)
                                else:
                                    # int32 or fp64: use regular API
                                    test_data = test_input.copy()
                                    if r.dtype == "int32":
                                        test_data = test_data.astype(np.int32)
                                    # else keep fp64
                                    
                                    for i in range(batch):
                                        _transform_row(test_data[i], backend)

                                    test_output = test_data.astype(np.float64)
                            else:
                                # CPU backend: only supports fp64, int32, int8
                                backend = pyfwht.Backend.CPU
                                test_data = test_input.copy()
                                
                                if r.dtype == "int32":
                                    test_data = test_data.astype(np.int32)
                                # else keep fp64 (CPU doesn't support fp16/fp32)
                                
                                for i in range(batch):
                                    _transform_row(test_data[i], backend)

                                test_output = test_data.astype(np.float64)
                            
                        elif "META" in r.impl or "meta" in r.impl:
                            # Test Meta implementation
                            torch = _try_import_torch()
                            if torch is None:
                                print(f"{'META':<20} {n:<8} {batch:<8} {'SKIP':<15} (no torch)")
                                continue
                            
                            meta_mod = _try_import_module(args.meta_module)
                            if meta_mod is None:
                                print(f"{'META':<20} {n:<8} {batch:<8} {'SKIP':<15} (no module)")
                                continue
                            
                            meta_fn = getattr(meta_mod, args.meta_func, None)
                            if meta_fn is None:
                                print(f"{'META':<20} {n:<8} {batch:<8} {'SKIP':<15} (no function)")
                                continue
                            
                            # Use the precision the benchmark ran with
                            torch_dtype = {"bfloat16": torch.bfloat16,
                                           "float32": torch.float32}.get(r.dtype, torch.float16)

                            # Meta uses 'cuda' not 'gpu' as device string
                            device_str = 'cuda' if r.device == 'gpu' else r.device
                            scale = _output_scale(meta_fn, n, torch_dtype, device_str)
                            test_tensor = torch.tensor(test_input.astype(np.float32),
                                                      dtype=torch_dtype, device=device_str)

                            # Apply Meta's transform - it returns a new tensor!
                            result_tensor = meta_fn(test_tensor)

                            # Use result if returned, otherwise assume in-place
                            if result_tensor is not None:
                                test_tensor = result_tensor

                            # Convert to fp64 in the unnormalized convention for comparison
                            test_output = test_tensor.to(torch.float64).cpu().numpy() / scale
                        else:
                            continue

                        # Compute max absolute error
                        max_error = np.max(np.abs(test_output - ref_output))

                        # For Meta: flag if the transform appears to be fundamentally
                        # different (scaling is already corrected above)
                        is_meta = "META" in r.impl or "meta" in r.impl
                        status = None
                        if (is_meta and max_error > 10.0
                                and np.std(test_output) > 0 and np.std(ref_output) > 0):
                            # Correlation test: if outputs are linearly related, correlation will be high
                            correlation = np.corrcoef(test_output.flatten(), ref_output.flatten())[0, 1]
                            if abs(correlation) < 0.5:
                                status = "⚠ DIFFERENT TRANSFORM?"
                                max_error = float('inf')  # Mark as incomparable
                        if status is None:
                            # Same grading for every implementation
                            if max_error == float('inf'):
                                status = "⚠ INCOMPARABLE"
                            elif max_error < 1e-10:
                                status = "✓ EXCELLENT"
                            elif max_error < 1.0:
                                status = "✓ GOOD"
                            elif max_error < 10.0:
                                status = "✓ ACCEPTABLE"
                            elif max_error < 100.0:
                                status = "⚠ MARGINAL"
                            else:
                                status = "✗ POOR"
                        
                        # Format max_error for display
                        if max_error == float('inf'):
                            error_str = "N/A"
                        else:
                            error_str = f"{max_error:.6f}"
                        
                        print(f"{impl_name:<20} {n:<8} {batch:<8} {error_str:<15} {status}")
                        
                    except Exception as e:
                        print(f"{impl_name:<20} {n:<8} {batch:<8} {'ERROR':<15} ({str(e)[:30]})")
                        
            except Exception as e:
                print(f"Precision test failed for n={n}, batch={batch}: {e}")
        
        print('='*80)
        print("Notes:")
        print("  - CPU FP64 used as reference (most accurate)")
        print("  - Test input: Boolean {-1, +1} values (cryptanalysis-typical)")
        print("  - The Meta kernel outputs NORMALIZED values (÷√n); they are rescaled before comparison")
        print("  - pyfwht emits unnormalized FWHT coefficients (no post-scaling)")
        print("  - pyfwht FP16 is exact for Boolean {-1, +1} input only up to n = 4096")
        print('='*80)

    if args.csv:
        fieldnames = list(BenchResult.__dataclass_fields__.keys())
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow(r.to_row())
        print(f"Wrote {len(results)} results to {args.csv}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
