"""
GPU-specific tests for pyfwht.

Run these tests on a machine with CUDA support:
    pytest tests/test_gpu.py -v
"""
import pytest
import numpy as np
import pyfwht as fwht


def gpu_transform(data):
    """Transform a 1-D int32 or float64 array in place on the GPU backend."""
    if data.dtype == np.int32:
        fwht.fwht_i32_backend(data, fwht.Backend.GPU)
    else:
        fwht.fwht_f64_backend(data, fwht.Backend.GPU)


def gpu_f16(data, n, batch_size):
    """Transform float16 data in place; the binding takes the raw uint16 bits."""
    fwht.gpu.batch_f16(data.view(np.uint16), n, batch_size)


class TestGPUAvailability:
    """Test GPU detection and availability."""

    @pytest.mark.skipif(not fwht.has_gpu(), reason="GPU not available")
    def test_gpu_detected(self):
        """Verify GPU is available on this system."""
        assert fwht.has_gpu(), "GPU/CUDA not detected. Ensure CUDA is installed and USE_CUDA=1 during build."
        assert hasattr(fwht, "gpu")

    def test_gpu_backend_enum(self):
        """Verify GPU backend enum exists."""
        assert hasattr(fwht.Backend, 'GPU')
        assert fwht.Backend.GPU.value == 4  # FWHT_BACKEND_GPU in fwht.h


class TestGPUTransforms:
    """Test GPU transform correctness."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip all tests in this class if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    def test_gpu_i32_basic(self):
        """Test basic int32 GPU transform."""
        data = np.array([1, -1, -1, 1], dtype=np.int32)
        gpu_transform(data)
        expected = np.array([0, 0, 0, 4], dtype=np.int32)
        np.testing.assert_array_equal(data, expected)

    def test_gpu_f64_basic(self):
        """Test basic float64 GPU transform."""
        data = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
        gpu_transform(data)
        expected = np.array([0.0, 0.0, 0.0, 4.0], dtype=np.float64)
        np.testing.assert_allclose(data, expected, rtol=1e-10)

    def test_gpu_i8_basic(self):
        """Test int8 transform - int8 has no GPU backend, so it runs on the CPU."""
        data = np.array([1, -1, -1, 1], dtype=np.int8)
        fwht.fwht_i8(data)
        expected = np.array([0, 0, 0, 4], dtype=np.int8)
        np.testing.assert_array_equal(data, expected)

    def test_gpu_involution(self):
        """Test WHT involution property on GPU: WHT(WHT(x)) = n*x."""
        n = 256
        data = np.random.randint(-100, 100, n, dtype=np.int32)
        original = data.copy()

        gpu_transform(data)
        gpu_transform(data)

        np.testing.assert_array_equal(data, n * original)

    def test_gpu_linearity(self):
        """Test WHT linearity on GPU: WHT(a*x + b*y) = a*WHT(x) + b*WHT(y)."""
        n = 128
        x = np.random.randn(n).astype(np.float64)
        y = np.random.randn(n).astype(np.float64)
        a, b = 2.5, -1.3

        # Compute WHT(a*x + b*y)
        combined = a * x + b * y
        gpu_transform(combined)

        # Compute a*WHT(x) + b*WHT(y)
        gpu_transform(x)
        gpu_transform(y)
        expected = a * x + b * y

        np.testing.assert_allclose(combined, expected, rtol=1e-10, atol=1e-12)

    def test_gpu_large_array(self):
        """Test GPU with large array (2^20 = 1M elements)."""
        n = 2**20
        data = np.random.randint(-10, 10, n, dtype=np.int32)
        original = data.copy()

        gpu_transform(data)
        gpu_transform(data)

        np.testing.assert_array_equal(data, n * original)

    def test_gpu_compute_i32(self):
        """Test GPU out-of-place transform for int32."""
        original = np.array([1, -1, -1, 1], dtype=np.int32)
        result = fwht.fwht_compute_i32_backend(original, fwht.Backend.GPU)

        # Original unchanged
        np.testing.assert_array_equal(original, [1, -1, -1, 1])
        # Result correct
        np.testing.assert_array_equal(result, [0, 0, 0, 4])

    def test_gpu_compute_f64(self):
        """Test GPU out-of-place transform for float64."""
        original = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
        result = fwht.fwht_compute_f64_backend(original, fwht.Backend.GPU)

        np.testing.assert_array_equal(original, [1.0, -1.0, -1.0, 1.0])
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0, 4.0], rtol=1e-10)

    def test_gpu_batch_i32_matches_cpu(self):
        """The host-array batch API transforms every row like the CPU backend."""
        n, batch = 512, 16
        data = np.random.randint(-100, 100, size=(batch, n), dtype=np.int32)
        expected = np.array([fwht.fwht_compute_i32(row) for row in data])

        fwht.gpu.batch_i32(data, n, batch)
        np.testing.assert_array_equal(data, expected)

    def test_gpu_context_compute(self):
        """A persistent GPU context transforms a batch in place."""
        n, batch = 256, 4
        data = np.random.randint(-100, 100, size=(batch, n), dtype=np.int32)
        expected = np.array([fwht.fwht_compute_i32(row) for row in data])

        ctx = fwht.gpu.Context(max_n=n, max_batch_size=batch)
        try:
            ctx.compute_i32(data, n, batch)
        finally:
            ctx.close()
        np.testing.assert_array_equal(data, expected)


class TestGPUvsCPU:
    """Test GPU results match CPU results."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    @pytest.mark.parametrize("size", [16, 256, 4096, 65536])
    def test_gpu_cpu_consistency_i32(self, size):
        """Test GPU and CPU give identical results for int32."""
        data = np.random.randint(-1000, 1000, size, dtype=np.int32)

        data_cpu = data.copy()
        data_gpu = data.copy()

        fwht.fwht_i32_backend(data_cpu, fwht.Backend.CPU)
        fwht.fwht_i32_backend(data_gpu, fwht.Backend.GPU)

        np.testing.assert_array_equal(data_cpu, data_gpu)

    @pytest.mark.parametrize("size", [16, 256, 4096, 65536])
    def test_gpu_cpu_consistency_f64(self, size):
        """Test GPU and CPU give identical results for float64."""
        data = np.random.randn(size).astype(np.float64)

        data_cpu = data.copy()
        data_gpu = data.copy()

        fwht.fwht_f64_backend(data_cpu, fwht.Backend.CPU)
        fwht.fwht_f64_backend(data_gpu, fwht.Backend.GPU)

        np.testing.assert_allclose(data_cpu, data_gpu, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("size", [16, 256, 4096])
    def test_gpu_openmp_consistency(self, size):
        """Test GPU and OpenMP give identical results."""
        if not fwht.has_openmp():
            pytest.skip("OpenMP not available")

        data = np.random.randint(-1000, 1000, size, dtype=np.int32)

        data_openmp = data.copy()
        data_gpu = data.copy()

        fwht.fwht_i32_backend(data_openmp, fwht.Backend.OPENMP)
        fwht.fwht_i32_backend(data_gpu, fwht.Backend.GPU)

        np.testing.assert_array_equal(data_openmp, data_gpu)


class TestGPUContext:
    """Test GPU context API."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    def test_gpu_context_basic(self):
        """Test creating and using GPU context."""
        with fwht.Context(backend=fwht.Backend.GPU) as ctx:
            data = np.array([1, -1, -1, 1], dtype=np.int32)
            ctx.transform(data)
            np.testing.assert_array_equal(data, [0, 0, 0, 4])

    def test_gpu_context_multiple_transforms(self):
        """Test GPU context with multiple transforms."""
        with fwht.Context(backend=fwht.Backend.GPU) as ctx:
            for _ in range(100):
                data = np.random.randint(-10, 10, 256, dtype=np.int32)
                original = data.copy()

                ctx.transform(data)
                ctx.transform(data)

                np.testing.assert_array_equal(data, 256 * original)

    def test_gpu_context_different_sizes(self):
        """Test GPU context with different array sizes."""
        with fwht.Context(backend=fwht.Backend.GPU) as ctx:
            for k in range(4, 12):
                n = 2**k
                data = np.random.randint(-100, 100, n, dtype=np.int32)
                original = data.copy()

                ctx.transform(data)
                ctx.transform(data)

                np.testing.assert_array_equal(data, n * original)


class TestGPUPerformance:
    """Performance-oriented tests for GPU."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    def test_gpu_very_large_array(self):
        """Test GPU with very large array (2^24 = 16M elements)."""
        n = 2**24
        print(f"\nTesting GPU with n={n:,} elements...")

        data = np.random.randint(-10, 10, n, dtype=np.int32)
        original = data.copy()

        import time
        start = time.time()
        gpu_transform(data)
        gpu_time = time.time() - start
        print(f"GPU transform time: {gpu_time:.4f}s")

        # Verify correctness with involution
        gpu_transform(data)
        np.testing.assert_array_equal(data, n * original)

    def test_gpu_batch_processing(self):
        """Test GPU batch processing performance."""
        n_arrays = 1000
        size = 1024
        print(f"\nProcessing {n_arrays} arrays of size {size} on GPU...")

        import time

        # With context (should be faster)
        start = time.time()
        with fwht.Context(backend=fwht.Backend.GPU) as ctx:
            for _ in range(n_arrays):
                data = np.random.randint(-10, 10, size, dtype=np.int32)
                ctx.transform(data)
        context_time = time.time() - start
        print(f"With context: {context_time:.4f}s ({n_arrays/context_time:.1f} transforms/s)")

        # Without context (for comparison)
        start = time.time()
        for _ in range(n_arrays):
            data = np.random.randint(-10, 10, size, dtype=np.int32)
            gpu_transform(data)
        no_context_time = time.time() - start
        print(f"Without context: {no_context_time:.4f}s ({n_arrays/no_context_time:.1f} transforms/s)")
        print(f"Speedup: {no_context_time/context_time:.2f}x")


class TestTensorCores:
    """Test Tensor Core fp16/fp32 performance."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    def test_fp16_basic_correctness(self):
        """Test fp16 transform correctness."""
        n = 1024
        data = np.random.randn(n).astype(np.float16)
        original = data.copy()

        # Double transform should give n * original (within fp16 precision)
        gpu_f16(data, n, 1)
        gpu_f16(data, n, 1)

        expected = n * original.astype(np.float64)
        # Relaxed tolerance for fp16: double transform accumulates rounding errors
        # rtol=0.2 allows 20% relative error, atol=3.0 for small values
        np.testing.assert_allclose(data, expected, rtol=0.2, atol=3.0)

    def test_fp16_boolean_exact(self):
        """Boolean ±1 input is exact in fp16 for n <= 4096."""
        n, batch = 4096, 8
        signs = np.random.choice([-1, 1], size=(batch, n)).astype(np.int32)
        expected = np.array([fwht.fwht_compute_i32(row) for row in signs])

        data = signs.astype(np.float16)
        gpu_f16(data, n, batch)
        np.testing.assert_array_equal(data.astype(np.int32), expected)

    @pytest.mark.parametrize("size", [1024, 2048, 4096])
    def test_fp16_various_sizes(self, size):
        """Test fp16 for sizes where Tensor Cores are used."""
        data = np.random.randn(size).astype(np.float16)
        original = data.copy()

        gpu_f16(data, size, 1)
        gpu_f16(data, size, 1)

        # Relaxed tolerance for fp16: larger transforms accumulate more errors
        # Scale tolerance with size: larger N → more accumulation
        rtol = 0.2  # 20% relative tolerance
        atol = 5.0 + (size / 1024)  # Base 5.0 + scaling factor
        np.testing.assert_allclose(data, size * original.astype(np.float64), rtol=rtol, atol=atol)

    def test_fp16_batch_performance(self):
        """Benchmark fp16 batch performance (Tensor Cores)."""
        import time

        n = 4096
        batch_sizes = [1, 10, 100, 1000, 10000]

        print(f"\nFP16 Tensor Core Performance (n={n}, NumPy path with transfers):")
        print(f"  Batch    Time(ms)    GOps/s")
        print(f"  ----------------------------")

        for batch_size in batch_sizes:
            data = np.random.randn(batch_size, n).astype(np.float16)

            # Warmup
            gpu_f16(data.copy(), n, batch_size)

            # Benchmark
            start = time.perf_counter()
            gpu_f16(data, n, batch_size)
            elapsed = time.perf_counter() - start

            ops = n * np.log2(n) * batch_size
            gops = ops / elapsed / 1e9

            print(f"  {batch_size:<7} {elapsed*1000:>8.2f}  {gops:>8.2f}")

        print(f"\n  Compute capability: {fwht.gpu.Info.get_compute_capability() / 10:.1f}")

        # Verify correctness of first batch with batch_size=100
        data = np.random.randn(100, n).astype(np.float16)
        result = data.copy()
        gpu_f16(result, n, 100)
        first = result[0].copy()
        gpu_f16(first, n, 1)
        # Relaxed tolerance for double transform test with large n=4096
        np.testing.assert_allclose(first, n * data[0].astype(np.float64), rtol=0.3, atol=16.0)

    def test_fp32_performance(self):
        """Benchmark fp32 performance."""
        import time

        n = 4096
        batch_sizes = [1, 10, 100, 1000, 10000]

        print(f"\nFP32 Performance (n={n}, NumPy path with transfers):")
        print(f"  Batch    Time(ms)    GOps/s")
        print(f"  ----------------------------")

        for batch_size in batch_sizes:
            data = np.random.randn(batch_size, n).astype(np.float32)

            # Warmup
            fwht.gpu.batch_f32(data.copy(), n, batch_size)

            # Benchmark
            start = time.perf_counter()
            fwht.gpu.batch_f32(data, n, batch_size)
            elapsed = time.perf_counter() - start

            ops = n * np.log2(n) * batch_size
            gops = ops / elapsed / 1e9

            print(f"  {batch_size:<7} {elapsed*1000:>8.2f}  {gops:>8.2f}")


class TestGPUBooleanFunctions:
    """Test GPU with boolean function operations."""

    @pytest.fixture(autouse=True)
    def skip_if_no_gpu(self):
        """Skip if GPU not available."""
        if not fwht.has_gpu():
            pytest.skip("GPU not available")

    def test_gpu_from_bool(self):
        """Packed Boolean input on the GPU backend matches fwht_from_bool."""
        # XOR function
        xor_table = np.array([0, 1, 1, 0], dtype=np.uint8)
        wht = fwht.fwht_from_bool(xor_table, signed_rep=True)

        # XOR has maximum correlation 1.0 with itself
        expected = np.array([0, 0, 0, 4], dtype=np.int32)
        np.testing.assert_array_equal(wht, expected)

        packed = np.array([0b0110], dtype=np.uint64)  # bit i holds f(i)
        gpu = fwht.fwht_boolean_packed_backend(packed, 4, fwht.Backend.GPU)
        np.testing.assert_array_equal(gpu, expected)

    def test_gpu_correlations(self):
        """Test correlations computation."""
        # XOR function: should have max |correlation| = 1.0
        xor_table = np.array([0, 1, 1, 0], dtype=np.uint8)
        corr = fwht.fwht_correlations(xor_table)

        max_corr = np.max(np.abs(corr))
        assert np.isclose(max_corr, 1.0, rtol=1e-10)

        # Should have exactly one coefficient with |corr| = 1.0
        assert np.sum(np.abs(corr) > 0.99) == 1


if __name__ == "__main__":
    # Quick standalone test
    print("Testing GPU availability...")
    print(f"GPU available: {fwht.has_gpu()}")

    if fwht.has_gpu():
        print("\nRunning basic GPU test...")
        data = np.array([1, -1, -1, 1], dtype=np.int32)
        print(f"Input: {data}")
        gpu_transform(data)
        print(f"Output: {data}")
        print("✓ GPU test passed!")
    else:
        print("GPU not available. Build with USE_CUDA=1 to enable.")
