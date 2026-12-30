import numpy as np
import pytest

from skrf.mathFunctions import nudge_eig


@pytest.mark.parametrize("values,cond,min_eig,expected", [
    ([3, 2e-12, 1e-16], 0, 1e-14, [3, 2e-12, 1e-14]),
    ([1e-3, 1e-15, 1e-17], 1e-18, 0, [1e-3, 1e-15, 1e-17]),
    ([2, 0, -1e-19], 0, 0, [2, 0, -1e-19]),
    ([2, 1e-15, 1e-17], None, None, [2, 2e-9, 2e-9]),
])
def test_explicit_eigenvalue_thresholds(values, cond, min_eig, expected):
    matrix = np.diag(values)[None, :, :]
    result = nudge_eig(matrix, cond=cond, min_eig=min_eig)
    np.testing.assert_allclose(result, np.diag(expected)[None, :, :], rtol=1e-13, atol=0)
    np.testing.assert_array_equal(matrix, np.diag(values)[None, :, :])
