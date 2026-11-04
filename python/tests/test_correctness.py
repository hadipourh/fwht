"""
Comprehensive correctness tests for pyfwht Python bindings.

Tests all CPU/correctness functionality including:
- Basic transforms (int32, float64, int8)
- Overflow detection
- Batch processing
- Boolean function API
- Out-of-place transforms
- Backend consistency

Run with: pytest tests/test_correctness.py -v
"""

import numpy as np
import pytest

try:
    import pyfwht
except ImportError:
    pytest.skip("pyfwht not installed", allow_module_level=True)


def unpack_bits(packed, n):
    """Expand uint64-packed truth-table words into a 0/1 uint8 array."""
    return np.array([(int(packed[i // 64]) >> (i % 64)) & 1 for i in range(n)], dtype=np.uint8)


class TestBasicTransforms:
    """Test basic transform functionality."""

    def test_fwht_i32_basic(self):
        """Test in-place int32 transform with fwht_i32()."""
        data = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.int32)
        pyfwht.fwht_i32(data)

        # Verify result is modified
        assert not np.array_equal(data, [1, -1, -1, 1, -1, 1, 1, -1])

        # Check involution: fwht(fwht(x)) = n*x
        pyfwht.fwht_i32(data)
        expected = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.int32) * 8
        np.testing.assert_array_equal(data, expected)

    def test_fwht_f64_basic(self):
        """Test float64 transform."""
        data = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
        pyfwht.fwht_f64(data)
        pyfwht.fwht_f64(data)
        expected = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64) * 4
        np.testing.assert_allclose(data, expected, rtol=1e-10)

    def test_fwht_i8_basic(self):
        """Test int8 transform (small arrays to avoid overflow) - CPU only."""
        data = np.array([1, -1, -1, 1], dtype=np.int8)
        pyfwht.fwht_i8(data)
        assert data.dtype == np.int8
        np.testing.assert_array_equal(data, [0, 0, 0, 4])

    def test_fwht_constant_zero(self):
        """Test constant function f(x)=0 (represented as all +1)."""
        data = np.ones(8, dtype=np.int32)
        pyfwht.fwht_i32(data)
        # WHT[0] = n, all others = 0
        assert data[0] == 8
        assert np.all(data[1:] == 0)

    def test_fwht_constant_one(self):
        """Test constant function f(x)=1 (represented as all -1)."""
        data = -np.ones(8, dtype=np.int32)
        pyfwht.fwht_i32(data)
        # WHT[0] = -n, all others = 0
        assert data[0] == -8
        assert np.all(data[1:] == 0)

    def test_fwht_linear_function(self):
        """Test linear function (single bit)."""
        # f(x) = x_0 (first bit) → alternating pattern
        data = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int32)
        pyfwht.fwht_i32(data)
        # Perfect correlation with u=1
        assert data[1] == 8
        assert data[0] == 0
        assert np.all(data[2:] == 0)


class TestOverflowDetection:
    """Test overflow detection with fwht_i32_safe()."""

    def test_overflow_addition(self):
        """Test detection of addition overflow."""
        data = np.array([2147483647, 2, 0, 0], dtype=np.int32)  # INT32_MAX + positive
        with pytest.raises(RuntimeError, match="[Oo]verflow"):
            pyfwht.fwht_i32_safe(data)

    def test_overflow_subtraction(self):
        """Test detection of subtraction overflow."""
        data = np.array([-2147483648, 2, 0, 0], dtype=np.int32)  # INT32_MIN - positive
        with pytest.raises(RuntimeError, match="[Oo]verflow"):
            pyfwht.fwht_i32_safe(data)

    def test_no_overflow_safe_values(self):
        """Test that safe values don't trigger overflow."""
        data = np.array([1000, -500, 250, -125], dtype=np.int32)
        pyfwht.fwht_i32_safe(data)  # Should not raise
        np.testing.assert_array_equal(data, pyfwht.fwht_compute_i32(
            np.array([1000, -500, 250, -125], dtype=np.int32)))


class TestBatchProcessing:
    """Test vectorized batch processing."""

    def test_vectorized_batch_i32(self):
        """Test int32 batch processing."""
        batch_size = 10
        n = 256

        # Create batch of random arrays
        batch = [np.random.randint(-100, 100, n, dtype=np.int32) for _ in range(batch_size)]
        originals = [arr.copy() for arr in batch]

        # Process batch in place
        pyfwht.fwht_i32_batch(batch, n)

        # Verify each matches individual transform
        for i, (result, original) in enumerate(zip(batch, originals)):
            expected = pyfwht.fwht_compute_i32(original)
            np.testing.assert_array_equal(result, expected,
                                         err_msg=f"Mismatch at batch index {i}")

    def test_vectorized_batch_f64(self):
        """Test float64 batch processing."""
        n = 128
        batch = [np.random.randn(n).astype(np.float64) for _ in range(5)]
        originals = [arr.copy() for arr in batch]

        # Process batch in place
        pyfwht.fwht_f64_batch(batch, n)

        for result, original in zip(batch, originals):
            expected = pyfwht.fwht_compute_f64(original)
            np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_batch_various_sizes(self):
        """Test batch with various power-of-2 sizes."""
        for size in [2, 4, 8, 16, 32, 64, 128, 256]:
            batch = [np.random.randint(-10, 10, size, dtype=np.int32) for _ in range(3)]
            originals = [arr.copy() for arr in batch]

            pyfwht.fwht_i32_batch(batch, size)

            for result, original in zip(batch, originals):
                expected = pyfwht.fwht_compute_i32(original)
                np.testing.assert_array_equal(result, expected)


class TestBooleanFunctions:
    """Test Boolean function API."""

    def test_from_bool_xor(self):
        """Test XOR function: f(x,y) = x ⊕ y."""
        # XOR truth table for 2 variables
        truth_table = np.array([0, 1, 1, 0], dtype=np.uint8)
        wht = pyfwht.fwht_from_bool(truth_table, signed_rep=True)

        assert wht.dtype == np.int32
        assert len(wht) == 4
        # XOR equals the linear function u = 3, so W(3) = n and the rest vanish
        np.testing.assert_array_equal(wht, [0, 0, 0, 4])

    def test_from_bool_constant(self):
        """Test constant Boolean functions."""
        # Constant 0
        truth_zero = np.zeros(8, dtype=np.uint8)
        wht_zero = pyfwht.fwht_from_bool(truth_zero, signed_rep=True)
        assert wht_zero[0] == 8  # All positive
        assert np.all(wht_zero[1:] == 0)

        # Constant 1
        truth_one = np.ones(8, dtype=np.uint8)
        wht_one = pyfwht.fwht_from_bool(truth_one, signed_rep=True)
        assert wht_one[0] == -8  # All negative
        assert np.all(wht_one[1:] == 0)

    def test_correlations(self):
        """Test correlation computation."""
        # XOR function
        truth_table = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
        corr = pyfwht.fwht_correlations(truth_table)

        assert corr.dtype == np.float64
        assert len(corr) == 8
        # Correlations in [-1, 1]
        assert np.all(np.abs(corr) <= 1.0)
        # Parseval: sum of squared correlations = 1
        assert abs(np.sum(corr**2) - 1.0) < 1e-10

    def test_correlations_perfect(self):
        """Test perfect correlation detection."""
        # Single-bit function (linear)
        truth_table = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
        corr = pyfwht.fwht_correlations(truth_table)

        # Should have max |correlation| = 1.0
        max_corr = np.max(np.abs(corr))
        assert np.isclose(max_corr, 1.0, rtol=1e-10)

    def test_boolean_packed_matches_unpacked(self):
        """Bit-packed input gives the same spectrum as the 0/1 truth table."""
        n = 256
        rng = np.random.default_rng(7)
        packed = rng.integers(0, 2**64, size=n // 64, dtype=np.uint64)

        wht = pyfwht.fwht_boolean_packed(packed, n)
        expected = pyfwht.fwht_from_bool(unpack_bits(packed, n), signed_rep=True)
        np.testing.assert_array_equal(wht, expected)

    def test_boolean_batch(self):
        """Test batch processing of packed Boolean functions."""
        # Create multiple packed functions
        packed_list = [
            np.array([0x96], dtype=np.uint64),  # XOR-like
            np.array([0xFF], dtype=np.uint64),  # All ones
            np.array([0x00], dtype=np.uint64),  # All zeros
        ]

        results = pyfwht.fwht_boolean_batch(packed_list, 8)

        assert len(results) == 3
        for packed, result in zip(packed_list, results):
            assert isinstance(result, np.ndarray)
            assert len(result) == 8
            assert result.dtype == np.int32
            expected = pyfwht.fwht_from_bool(unpack_bits(packed, 8), signed_rep=True)
            np.testing.assert_array_equal(result, expected)

    @pytest.mark.skipif(not pyfwht.has_gpu(), reason="GPU backend unavailable")
    def test_boolean_packed_gpu_matches_cpu(self):
        """Bit-packed Boolean GPU backend matches CPU output."""
        n = 256
        n_words = (n + 63) // 64
        rng = np.random.default_rng(1337)
        packed = rng.integers(0, 2**64, size=n_words, dtype=np.uint64)

        cpu = pyfwht.fwht_boolean_packed_backend(packed.copy(), n, pyfwht.Backend.CPU)
        gpu = pyfwht.fwht_boolean_packed_backend(packed.copy(), n, pyfwht.Backend.GPU)

        np.testing.assert_array_equal(cpu, gpu)


class TestSBoxAnalysis:
    """Test vectorial S-box analysis helpers."""

    def test_analyze_sbox_identity(self):
        """Identity 3-bit S-box should have perfect linear structures."""
        table = np.arange(8, dtype=np.uint32)
        components, spectra = pyfwht.sbox_analyze_components(
            table,
            backend=pyfwht.Backend.CPU,
            return_spectra=True,
        )

        assert components["n_bits"] == 3
        assert components["size"] == 8
        assert spectra is not None
        assert spectra.shape == (3, 8)
        assert np.max(np.abs(spectra)) == components["max_walsh"]

        lat_metrics, lat = pyfwht.sbox_analyze_lat(
            table,
            backend=pyfwht.Backend.CPU,
            return_lat=True,
        )

        assert lat is not None
        assert lat.shape == (8, 8)
        # The identity satisfies every approximation a.x = a.S(x) exactly
        np.testing.assert_array_equal(lat, 8 * np.eye(8, dtype=np.int32))
        assert lat_metrics["lat_max"] == 8
        assert np.isclose(lat_metrics["lat_max_bias"], 1.0)

    def test_analyze_sbox_components_only(self):
        """Without the return flags, no spectra or LAT buffers are returned."""
        table = np.array([6, 5, 0, 7, 2, 1, 3, 4], dtype=np.uint32)
        components, spectra = pyfwht.sbox_analyze_components(
            table,
            backend=pyfwht.Backend.CPU,
            return_spectra=False,
        )

        assert components["n_bits"] == 3
        assert spectra is None

        lat_metrics, lat = pyfwht.sbox_analyze_lat(table, backend=pyfwht.Backend.CPU)
        assert lat is None
        assert lat_metrics["lat_max"] > 0


class TestOutOfPlace:
    """Test out-of-place compute functions."""

    def test_compute_i32(self):
        """Test int32 out-of-place transform."""
        original = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.int32)
        result = pyfwht.fwht_compute_i32(original)

        # Original unchanged
        assert np.array_equal(original, [1, -1, -1, 1, -1, 1, 1, -1])

        # Result matches in-place
        expected = original.copy()
        pyfwht.fwht_i32(expected)
        assert np.array_equal(result, expected)

    def test_compute_f64(self):
        """Test float64 out-of-place transform."""
        original = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
        result = pyfwht.fwht_compute_f64(original)

        # Original unchanged
        np.testing.assert_array_equal(original, [1.0, -1.0, -1.0, 1.0])

        # Result matches
        expected = original.copy()
        pyfwht.fwht_f64(expected)
        np.testing.assert_allclose(result, expected, rtol=1e-10)


class TestBackends:
    """Test backend selection and consistency."""

    def test_cpu_backend(self):
        """Test explicit CPU backend."""
        data = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.int32)
        original = data.copy()
        pyfwht.fwht_i32_backend(data, pyfwht.Backend.CPU)
        np.testing.assert_array_equal(data, pyfwht.fwht_compute_i32(original))

    @pytest.mark.skipif(not pyfwht.has_openmp(), reason="OpenMP not available")
    def test_cpu_vs_openmp_consistency(self):
        """Test CPU and OpenMP give same results."""
        data = np.random.randn(256).astype(np.float64)

        result_cpu = data.copy()
        result_omp = data.copy()
        pyfwht.fwht_f64_backend(result_cpu, pyfwht.Backend.CPU)
        pyfwht.fwht_f64_backend(result_omp, pyfwht.Backend.OPENMP)

        np.testing.assert_allclose(result_cpu, result_omp, rtol=1e-10)

    def test_auto_backend(self):
        """Test AUTO backend selection."""
        data = np.array([1, -1, -1, 1], dtype=np.int32)
        pyfwht.fwht_i32_backend(data, pyfwht.Backend.AUTO)
        np.testing.assert_array_equal(data, [0, 0, 0, 4])

    def test_context(self):
        """A reusable context gives the same result as the one-shot call."""
        data = np.random.randint(-100, 100, 64, dtype=np.int32)
        expected = pyfwht.fwht_compute_i32(data)
        with pyfwht.Context(backend=pyfwht.Backend.CPU) as ctx:
            ctx.transform(data)
        np.testing.assert_array_equal(data, expected)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_size_1(self):
        """Test WHT of size 1 (identity)."""
        data = np.array([42], dtype=np.int32)
        pyfwht.fwht_i32(data)
        assert data[0] == 42

    def test_size_2(self):
        """Test smallest non-trivial size."""
        data = np.array([1, -1], dtype=np.int32)
        pyfwht.fwht_i32(data)
        expected = np.array([0, 2], dtype=np.int32)
        np.testing.assert_array_equal(data, expected)

    def test_large_size(self):
        """Test large array (2^16 = 65536)."""
        n = 65536
        data = np.random.randint(-10, 10, n, dtype=np.int32)
        original = data.copy()

        pyfwht.fwht_i32(data)
        pyfwht.fwht_i32(data)

        # Involution property
        np.testing.assert_array_equal(data, original * n)

    def test_invalid_size_not_power_of_2(self):
        """Test that non-power-of-2 size raises error."""
        data = np.array([1, 2, 3], dtype=np.int32)
        with pytest.raises(ValueError):
            pyfwht.fwht_i32(data)

    def test_invalid_dtype(self):
        """Test that the context rejects unsupported dtypes."""
        data = np.array([1, 2, 3, 4], dtype=np.int16)
        with pyfwht.Context() as ctx:
            with pytest.raises(TypeError):
                ctx.transform(data)

    def test_multidimensional_array(self):
        """2-D arrays go through the batch API, one transform per row."""
        data = np.array([[1, -1, -1, 1],
                        [1, 1, -1, -1]], dtype=np.int32)
        with pytest.raises(ValueError):
            pyfwht.fwht_i32(data)

        # Rows of a C-contiguous array are views, so the batch call updates data
        expected = [pyfwht.fwht_compute_i32(row) for row in data]
        pyfwht.fwht_i32_batch(list(data), 4)
        assert data.shape == (2, 4)
        np.testing.assert_array_equal(data, expected)


class TestUtilities:
    """Test utility functions."""

    def test_is_power_of_2(self):
        """Test power-of-2 check."""
        assert pyfwht.is_power_of_2(1)
        assert pyfwht.is_power_of_2(2)
        assert pyfwht.is_power_of_2(256)
        assert pyfwht.is_power_of_2(1024)

        assert not pyfwht.is_power_of_2(0)
        assert not pyfwht.is_power_of_2(3)
        assert not pyfwht.is_power_of_2(100)

    def test_log2(self):
        """Test log2 computation."""
        assert pyfwht.log2(1) == 0
        assert pyfwht.log2(2) == 1
        assert pyfwht.log2(256) == 8
        assert pyfwht.log2(1024) == 10

        # Non-power-of-2 returns -1
        assert pyfwht.log2(3) == -1

    def test_version(self):
        """Test version string."""
        ver = pyfwht.version()
        assert isinstance(ver, str)
        assert len(ver) > 0
        # Should match semver pattern
        assert '.' in ver
        assert pyfwht.__version__ == ver


class TestMathematicalProperties:
    """Test mathematical properties of WHT."""

    def test_involution(self):
        """Test WHT(WHT(x)) = n*x."""
        n = 16
        data = np.random.randint(-100, 100, n, dtype=np.int32)
        original = data.copy()

        pyfwht.fwht_i32(data)
        pyfwht.fwht_i32(data)

        np.testing.assert_array_equal(data, n * original)

    def test_linearity(self):
        """Test WHT(a*x + b*y) = a*WHT(x) + b*WHT(y)."""
        n = 8
        x = np.random.randn(n).astype(np.float64)
        y = np.random.randn(n).astype(np.float64)
        a, b = 2.5, -1.3

        # Compute WHT(a*x + b*y)
        wht_combined = pyfwht.fwht_compute_f64(a * x + b * y)

        # Compute a*WHT(x) + b*WHT(y)
        wht_x = pyfwht.fwht_compute_f64(x)
        wht_y = pyfwht.fwht_compute_f64(y)
        expected = a * wht_x + b * wht_y

        np.testing.assert_allclose(wht_combined, expected, rtol=1e-10, atol=1e-12)

    def test_orthogonality(self):
        """Test orthogonality: WHT matrix is orthogonal (up to scaling)."""
        n = 16

        # Create identity-like input (basis vector)
        for i in range(min(n, 4)):  # Test first 4 basis vectors
            data = np.zeros(n, dtype=np.float64)
            data[i] = 1.0

            result = pyfwht.fwht_compute_f64(data)

            # Energy preservation (up to scaling by n)
            energy_in = np.sum(data**2)
            energy_out = np.sum(result**2)
            assert np.isclose(energy_out, energy_in * n, rtol=1e-10)


class TestConsistency:
    """Test consistency between different dtypes."""

    def test_i32_vs_f64_consistency(self):
        """Test that int32 and float64 give equivalent results."""
        data_i32 = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.int32)
        data_f64 = data_i32.astype(np.float64)

        result_i32 = pyfwht.fwht_compute_i32(data_i32)
        result_f64 = pyfwht.fwht_compute_f64(data_f64)

        # Results should match (convert to float for comparison)
        np.testing.assert_allclose(result_i32.astype(np.float64), result_f64, rtol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
