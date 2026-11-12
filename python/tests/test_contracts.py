"""Public API boundary and ownership regressions, independent of kernel tests."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import pyfwht as fw


def reference(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    return np.array([
        sum(float(values[x]) * (-1 if bin(u & x).count("1") % 2 else 1)
            for x in range(n))
        for u in range(n)
    ])


@pytest.mark.parametrize("table,bits", [([0, 0, 0, 0], 3), ([0, 8, 1, 9], 4)])
@pytest.mark.parametrize("backend", [fw.Backend.CPU, fw.Backend.OPENMP])
def test_explicit_sbox_codomain(table, bits, backend):
    if backend == fw.Backend.OPENMP and not fw.has_openmp():
        pytest.skip("OpenMP is disabled")
    values = np.array(table, dtype=np.uint32)
    metrics, spectra = fw.sbox_analyze_components(values, backend=backend,
                                                 output_bits=bits, return_spectra=True)
    assert metrics["n_bits"] == bits
    for bit in range(bits):
        np.testing.assert_array_equal(spectra[bit], reference([1 - 2 * ((x >> bit) & 1) for x in table]))
    metrics, lat = fw.sbox_analyze_lat(values, backend=backend, output_bits=bits, return_lat=True)
    assert metrics["n_bits"] == bits
    for mask in range(1 << bits):
        np.testing.assert_array_equal(lat[:, mask], reference([1 - 2 * (bin(x & mask).count("1") % 2) for x in table]))
    with pytest.raises(ValueError):
        fw.sbox_analyze_components(values, output_bits=33)
    if max(table) > 1:
        with pytest.raises(ValueError):
            fw.sbox_analyze_lat(values, output_bits=1, return_lat=True)


@pytest.mark.parametrize("name,dtype", [
    ("fwht_i32", np.int32), ("fwht_i32_safe", np.int32),
    ("fwht_f64", np.float64), ("fwht_i8", np.int8),
])
@pytest.mark.parametrize("case", ["wrong_dtype", "stride", "reversed", "readonly", "unaligned", "list"])
def test_inplace_rejects_invalid_storage_without_writes(name, dtype, case):
    base = np.arange(16, dtype=dtype)
    if case == "wrong_dtype":
        value = np.arange(8, dtype=np.int64)
    elif case == "stride":
        value = base[::2]
    elif case == "reversed":
        value = base[7::-1]
    elif case == "readonly":
        value = base[:8]
        value.flags.writeable = False
    elif case == "unaligned":
        if np.dtype(dtype).alignment == 1:
            pytest.skip("Every address is aligned for int8")
        value = np.ndarray(8, dtype=dtype, buffer=bytearray(8 * np.dtype(dtype).itemsize + 1), offset=1)
        value[:] = np.arange(8)
    else:
        value = list(range(8))
    before = np.asarray(value).copy()
    base_before = base.copy()
    with pytest.raises((TypeError, ValueError)):
        getattr(fw, name)(value)
    np.testing.assert_array_equal(value, before)
    np.testing.assert_array_equal(base, base_before)


@pytest.mark.parametrize("dtype,name", [(np.int32, "i32"), (np.float64, "f64")])
def test_out_of_place_accepts_strides_and_preserves_input(dtype, name):
    base = np.arange(16, dtype=dtype)
    before = base.copy()
    for values in [base[::2], base[7::-1], base.astype(np.int64)[::2]]:
        values.flags.writeable = False
        result = getattr(fw, "fwht_compute_" + name)(values)
        np.testing.assert_allclose(result, reference(values))
    np.testing.assert_array_equal(base, before)


@pytest.mark.parametrize("name,dtype", [("i32", np.int32), ("f64", np.float64)])
def test_batch_validates_every_array_before_transforming(name, dtype):
    good = np.arange(8, dtype=dtype)
    bad = np.arange(16, dtype=dtype)[::2]
    before = good.copy()
    with pytest.raises(ValueError):
        getattr(fw, "fwht_" + name + "_batch")([good, bad], 8)
    np.testing.assert_array_equal(good, before)


@pytest.mark.parametrize("backend", [fw.Backend.CPU, fw.Backend.OPENMP])
def test_normalized_context_is_orthonormal(backend):
    if backend == fw.Backend.OPENMP and not fw.has_openmp():
        pytest.skip("OpenMP is disabled")
    values = np.arange(8, dtype=np.float64)
    before = values.copy()
    with fw.Context(backend=backend, normalize=True, num_threads=2) as ctx:
        ctx.transform(values)
        np.testing.assert_allclose(values, reference(before) / np.sqrt(8), atol=1e-12)
        ctx.transform(values)
    np.testing.assert_allclose(values, before, atol=1e-12)


def test_integer_normalization_is_rejected_before_writes():
    values = np.arange(8, dtype=np.int32)
    before = values.copy()
    with fw.Context(normalize=True) as ctx:
        with pytest.raises(ValueError):
            ctx.transform_i32(values)
    np.testing.assert_array_equal(values, before)


def test_closed_context_does_not_silently_fall_back_to_auto():
    ctx = fw.Context()
    ctx.close()
    ctx.close()
    values = np.arange(8, dtype=np.int32)
    with pytest.raises(RuntimeError, match="closed"):
        ctx.transform_i32(values)
    np.testing.assert_array_equal(values, np.arange(8))


def test_explicit_unavailable_backend_is_not_ignored():
    if fw.has_gpu():
        pytest.skip("A GPU is available")
    values = np.arange(8, dtype=np.int32)
    with pytest.raises(RuntimeError):
        fw.fwht_compute_i32_backend(values, fw.Backend.GPU)


def test_independent_arrays_and_shared_python_context_from_threads():
    with fw.Context(backend=fw.Backend.CPU) as ctx:
        def work(seed):
            values = np.random.default_rng(seed).integers(-10, 11, 32, dtype=np.int32)
            expected = reference(values)
            ctx.transform_i32(values)
            np.testing.assert_array_equal(values, expected)
            fw.fwht_i32(values)
            return values
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert len(list(pool.map(work, range(32)))) == 32


def test_readonly_boolean_inputs_may_have_strides():
    values = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)[::2]
    np.testing.assert_array_equal(fw.fwht_from_bool(values, True), reference(1 - 2 * values.astype(np.int32)))


@pytest.mark.parametrize("name,dtype", [("i32", np.int32), ("f64", np.float64)])
def test_batch_rejects_overlapping_arrays(name, dtype):
    storage = np.arange(12, dtype=dtype)
    before = storage.copy()
    for batch in [[storage[:8], storage[:8]], [storage[:8], storage[4:]]]:
        with pytest.raises(ValueError, match="overlap"):
            getattr(fw, "fwht_" + name + "_batch")(batch, 8)
    np.testing.assert_array_equal(storage, before)


def test_thresholds_are_explicit_and_validated():
    previous = fw.get_backend_thresholds()
    try:
        fw.set_backend_thresholds(64, 4096)
        assert fw.get_backend_thresholds() == (64, 4096)
        with pytest.raises(ValueError):
            fw.set_backend_thresholds(0, 4096)
        assert fw.get_backend_thresholds() == (64, 4096)
    finally:
        fw.set_backend_thresholds(*previous)


def test_boolean_size_is_checked_before_output_allocation():
    with pytest.raises(ValueError):
        fw.fwht_boolean_packed(np.array([0], dtype=np.uint64), 1 << 63)


def test_sbox_values_are_checked_before_lat_allocation():
    with pytest.raises(ValueError):
        fw.sbox_analyze_lat(np.array([0, 0xffffffff], dtype=np.uint32), return_lat=True)
