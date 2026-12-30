import numpy as np
import pytest

from skrf.util import find_nearest, find_nearest_index


@pytest.mark.parametrize(
    ("values", "target", "index"),
    [
        (np.array([1, 9], dtype=np.uint8), np.uint8(2), 0),
        (np.array([0, 255], dtype=np.uint8), np.uint8(254), 1),
        (np.array([-128, 127], dtype=np.int8), np.int8(0), 1),
        (np.array([0, 127], dtype=np.int8), np.int8(-128), 0),
        (np.array([0, 2**64 - 1], dtype=np.uint64), 2**64 - 2, 1),
        (np.array([-2**63, 2**63 - 1], dtype=np.int64), 0, 1),
        (np.array([2**63 + 1, 2**63 + 2], dtype=np.uint64), 2**63 + 2, 1),
        (np.array([-2**63, 2**63 - 1], dtype=np.int64), np.uint64(2**63), 1),
    ],
)
def test_integer_nearest_index(values, target, index):
    before = values.copy()
    assert find_nearest_index(values, target) == index
    assert find_nearest(values, target) == values[index]
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize(
    ("values", "target", "index"),
    [
        (np.array([1, 3], dtype=np.int16), 2, 0),
        (np.array([1.5, 3.0]), 2.6, 1),
        (np.array([1+2j, 5+1j]), 2+2j, 0),
    ],
)
def test_ordinary_nearest_index(values, target, index):
    assert find_nearest_index(values, target) == index
    assert find_nearest(values, target) == values[index]
