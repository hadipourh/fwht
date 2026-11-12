"""Allow GPU validation jobs to require CUDA instead of silently skipping it."""
import os

import pytest


def pytest_sessionstart(session):
    if os.environ.get("FWHT_TEST_REQUIRE_GPU") != "1":
        return
    import pyfwht

    if not pyfwht.has_gpu():
        raise pytest.UsageError("FWHT_TEST_REQUIRE_GPU=1 requires a CUDA-enabled pyfwht and a visible GPU")
    try:
        import cupy  # noqa: F401 -- required by the DLPack ownership tests
    except ImportError as error:
        raise pytest.UsageError("Required GPU tests need CuPy for DLPack validation") from error
