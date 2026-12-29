import numpy as np
import pytest
from numpy.testing import assert_array_equal

from skrf.mathFunctions import complex2Scalar, scalar2Complex


@pytest.mark.parametrize('value', [3+4j, 1, 2.5, np.complex64(3-2j), np.array(-5+2j), np.array(1.5, dtype=np.float32)])
def test_complex_scalar_serialization(value):
    actual = complex2Scalar(value)
    expected = complex2Scalar(np.atleast_1d(value))
    assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert_array_equal(scalar2Complex(actual), np.atleast_1d(value))
