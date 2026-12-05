import os
import numpy as np
import pytest

from cud4all import device


@pytest.fixture(params=["cpu", "opencl"])
def array(request):
    if request.param == "opencl":
        if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
            pytest.skip("OpenCL tests disabled")

    return device(request.param).array(
        np.ones((3, 4), dtype=np.float32)
    )


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("shape", (3, 4)),
        ("dtype", np.dtype(np.float32)),
        ("ndim", 2),
        ("size", 12),
        ("nbytes", 48),
    ],
)
def test_metadata_values(array, attribute, expected):
    assert getattr(array, attribute) == expected


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("shape", (1,)),
        ("dtype", np.dtype(np.float64)),
        ("ndim", 99),
        ("size", 1),
        ("nbytes", 0),
    ],
)
def test_metadata_assignment_rejected(array, attribute, value):
    original = getattr(array, attribute)

    with pytest.raises(AttributeError):
        setattr(array, attribute, value)

    assert getattr(array, attribute) == original


@pytest.mark.parametrize(
    "attribute",
    ["shape", "dtype", "ndim", "size", "nbytes"],
)
def test_metadata_deletion_rejected(array, attribute):
    original = getattr(array, attribute)

    with pytest.raises(AttributeError):
        delattr(array, attribute)

    assert getattr(array, attribute) == original
