"""Test the zero indicator and related Neumann factor on array-likes."""

import numpy as np
import pytest

from skrf.mathFunctions import dirac_delta, neuman


@pytest.mark.parametrize("values", [
    [0, 1, -1, 0], (0, 1, -1, 0), [[0.0, 1.0], [-2.0, -0.0]], [],
    np.array([0, -1, 2, 0]), np.array([[0, 1], [-1, 0]]),
])
def test_discrete_zero_indicator_array_like(values):
    x = np.asarray(values)
    expected = np.zeros(x.shape)
    expected[x == 0] = 1
    delta = dirac_delta(values)
    factor = neuman(values)
    assert np.shape(delta) == np.shape(factor) == x.shape
    np.testing.assert_array_equal(delta, expected)
    np.testing.assert_array_equal(factor, 2 - expected)


@pytest.mark.parametrize("value", [0, 1, -1, -0.0, np.float64(0), np.array(0)])
def test_discrete_zero_indicator_scalar(value):
    expected = float(value == 0)
    assert np.ndim(dirac_delta(value)) == 0
    assert dirac_delta(value) == expected
    assert neuman(value) == 2 - expected
