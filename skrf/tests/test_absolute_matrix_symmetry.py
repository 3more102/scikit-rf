import numpy as np
import pytest

from skrf.mathFunctions import is_Hermitian, is_positive_definite, is_symmetric


@pytest.mark.parametrize("magnitude", [1., 100., 10000.])
@pytest.mark.parametrize("delta", [0., 0.0000005, 0.000002])
def test_absolute_symmetric_tolerance(magnitude, delta):
    mat = np.array([[2*magnitude, magnitude], [magnitude + delta, 2*magnitude]])
    assert bool(is_symmetric(mat, tol=1e-6)) == (delta <= 1e-6)


@pytest.mark.parametrize("magnitude", [1., 100., 10000.])
@pytest.mark.parametrize("delta", [0., 0.0000005, 0.000002])
def test_absolute_hermitian_tolerance(magnitude, delta):
    mat = np.array([[3*magnitude, magnitude+1j*magnitude], [magnitude+delta-1j*magnitude, 3*magnitude]])
    expected = delta <= 1e-6
    assert bool(is_Hermitian(mat, tol=1e-6)) == expected
    assert bool(is_positive_definite(mat, tol=1e-6)) == expected
