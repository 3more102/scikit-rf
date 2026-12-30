import numpy as np
import pytest

from skrf.mathFunctions import db10_2_mag, db_2_magnitude, dbdeg_2_reim, magdeg_2_reim


@pytest.mark.parametrize("make", [list, tuple, np.array])
def test_db_conversion_array_like(make):
    np.testing.assert_allclose(db_2_magnitude(make([-20, 0, 20])), [.1, 1, 10])
    np.testing.assert_allclose(db10_2_mag(make([-20, 0, 20])), [.01, 1, 100])


@pytest.mark.parametrize("make", [list, tuple, np.array])
def test_polar_array_like(make):
    np.testing.assert_allclose(magdeg_2_reim(make([1, 2]), make([0, 90])), [1, 2j], atol=1e-14)
    np.testing.assert_allclose(dbdeg_2_reim(make([0, 20]), make([0, 90])), [1, 10j], atol=1e-14)


def test_nested_phase_broadcast():
    np.testing.assert_allclose(magdeg_2_reim([[1], [2]], [0, 180]), [[1, -1], [2, -2]], atol=1e-14)
