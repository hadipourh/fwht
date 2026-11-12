"""CUDA boundary regressions; CuPy supplies allocations, not DLPack metadata."""
import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest
import pyfwht as fw

pytestmark = pytest.mark.skipif(not fw.has_gpu(), reason="CUDA device unavailable")


class Device(ct.Structure):
    _fields_ = [("type", ct.c_int), ("id", ct.c_int)]


class DType(ct.Structure):
    _fields_ = [("code", ct.c_uint8), ("bits", ct.c_uint8), ("lanes", ct.c_uint16)]


class Tensor(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("device", Device), ("ndim", ct.c_int),
                ("dtype", DType), ("shape", ct.POINTER(ct.c_int64)),
                ("strides", ct.POINTER(ct.c_int64)), ("byte_offset", ct.c_uint64)]


class Managed(ct.Structure):
    pass


Deleter = ct.CFUNCTYPE(None, ct.POINTER(Managed))
Managed._fields_ = [("tensor", Tensor), ("manager_ctx", ct.c_void_p), ("deleter", Deleter)]


def capsule_for(array, offset=0, strides=(8, 1), lanes=1):
    state = SimpleNamespace(array=array, calls=0)
    state.shape = (ct.c_int64 * 2)(2, 8)
    state.strides = (ct.c_int64 * 2)(*strides)

    def delete(_):
        state.calls += 1

    state.deleter = Deleter(delete)
    state.managed = Managed(Tensor(array.data.ptr, Device(2, array.device.id), 2,
        DType(0, 32, lanes), state.shape, state.strides, offset), None, state.deleter)
    create = ct.pythonapi.PyCapsule_New
    create.restype = ct.py_object
    create.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
    # State owns all metadata and allocation references for the duration of a test.
    state.capsule = create(ct.addressof(state.managed), b"dltensor", None)
    return state


def test_dlpack_offset_and_single_consumption():
    cp = pytest.importorskip("cupy")
    array = cp.arange(20, dtype=cp.int32)
    state = capsule_for(array, offset=8)
    expected = np.arange(20, dtype=np.int32)
    for row in [expected[2:10], expected[10:18]]:
        fw.fwht_i32(row)
    fw.gpu.batch_i32_dlpack(state.capsule, 8, 2)
    np.testing.assert_array_equal(cp.asnumpy(array), expected)
    assert state.calls == 1
    with pytest.raises(ValueError, match="unconsumed"):
        fw.gpu.batch_i32_dlpack(state.capsule, 8, 2)
    assert state.calls == 1


@pytest.mark.parametrize("strides,lanes", [((16, 2), 1), ((8, 1), 2)])
def test_dlpack_rejects_layout_and_lanes_before_consuming(strides, lanes):
    cp = pytest.importorskip("cupy")
    array = cp.arange(32, dtype=cp.int32)
    state = capsule_for(array, strides=strides, lanes=lanes)
    with pytest.raises((ValueError, TypeError)):
        fw.gpu.batch_i32_dlpack(state.capsule, 8, 2)
    assert state.calls == 0
    np.testing.assert_array_equal(cp.asnumpy(array), np.arange(32))


def test_dlpack_selects_declared_device_and_restores_caller():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("Needs two CUDA devices")
    with cp.cuda.Device(1):
        array = cp.ones(16, dtype=cp.int32)
        state = capsule_for(array)
    with cp.cuda.Device(0):
        fw.gpu.batch_i32_dlpack(state.capsule, 8, 2)
        assert cp.cuda.runtime.getDevice() == 0
    with cp.cuda.Device(1):
        expected = np.zeros(16, dtype=np.int32)
        expected[::8] = 8
        np.testing.assert_array_equal(cp.asnumpy(array), expected)


def test_fp16_accepts_native_dtype_and_preserves_subnormals():
    data = np.array([np.nextafter(np.float16(0), np.float16(1)), 0], dtype=np.float16)
    expected = np.repeat(data[:1], 2)
    fw.gpu.batch_f16(data, 2, 1)
    np.testing.assert_array_equal(data, expected)


def test_gpu_context_validates_buffer_before_use():
    ctx = fw.gpu.Context(8, 2)
    data = np.ones(8, dtype=np.int32)
    with pytest.raises(ValueError):
        ctx.compute_i32(data, 8, 2)
    np.testing.assert_array_equal(data, np.ones(8))
    ctx.close()
    with pytest.raises(RuntimeError, match="closed"):
        ctx.compute_i32(data, 8, 1)
