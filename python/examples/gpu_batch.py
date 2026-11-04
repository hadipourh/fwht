"""
GPU batch transform example using pyfwht (if CUDA is available).

Demonstrates:
- Querying device info
- Enabling profiling and reading metrics
- Running in-place batch transforms for int32 and float64
- Using a persistent GPU context for repeated transforms
"""

import numpy as np
import pyfwht as fwht


def print_metrics(label):
    metrics = fwht.gpu.Profiling.get_last_metrics()
    if metrics["valid"]:
        print(f"{label} kernel: {metrics['kernel_ms']:.3f} ms (n={metrics['n']}, batch={metrics['batch_size']})")
    else:
        print(f"{label}: no profiling metrics recorded")


def main():
    if not fwht.has_gpu():
        print("GPU/CUDA not available. Skipping example.")
        return

    info = fwht.gpu.Info
    print("Device:", info.get_device_name())
    print("Compute capability:", info.get_compute_capability())
    print("SM count:", info.get_sm_count())
    print("SMEM banks:", info.get_smem_banks())

    # Prepare batch data (int32), one transform per row
    batch_i32 = np.random.randint(-10, 10, size=(8, 256), dtype=np.int32)
    expected_i32 = batch_i32.copy()
    for row in expected_i32:
        fwht.fwht_i32_backend(row, fwht.Backend.CPU)

    # Enable profiling
    fwht.gpu.Profiling.set_profiling(True)

    # In-place batch transform: array, n, batch_size
    fwht.gpu.batch_i32(batch_i32, 256, 8)
    print_metrics("Batch i32")
    assert np.array_equal(batch_i32, expected_i32), "GPU int32 batch differs from CPU"

    # Float64 batch
    batch_f64 = np.random.randn(4, 512).astype(np.float64)
    fwht.gpu.batch_f64(batch_f64, 512, 4)
    print_metrics("Batch f64")

    # Persistent context: buffers for up to max_batch_size transforms of max_n
    ctx = fwht.gpu.Context(max_n=512, max_batch_size=8)
    try:
        vec = np.random.randn(512).astype(np.float64)
        ctx.compute_f64(vec, 512, 1)
        print_metrics("Context f64")
    finally:
        ctx.close()

    # Reset profiling
    fwht.gpu.Profiling.set_profiling(False)


if __name__ == "__main__":
    main()
