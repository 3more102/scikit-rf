import numpy as np
import pytest

import skrf as rf
from skrf.mathFunctions import is_positive_semidefinite


@pytest.mark.parametrize("tol", [0, 2**-30, 2**-20, 2**-10])
def test_positive_semidefinite_includes_tolerance_boundary(tol):
    """Zero and exactly allowed negative eigenvalues are non-strict boundaries."""
    assert is_positive_semidefinite(np.diag([1.0, 0.0]), tol=tol)
    assert is_positive_semidefinite(np.diag([1.0, -tol]), tol=tol)
    outside = np.nextafter(-float(tol), -np.inf)
    assert not is_positive_semidefinite(np.diag([1.0, outside]), tol=tol)


@pytest.mark.parametrize("nports", [1, 2, 4])
def test_network_is_passive_includes_ideal_lossless_at_zero_tolerance(nports):
    """Passive scattering matrices can have singular dissipation matrices."""
    ideal = np.fliplr(np.eye(nports))
    s = np.stack([0.5 * ideal, ideal, -1j * ideal])
    ntwk = rf.Network(f=[1e9, 2e9, 3e9], s=s, z0=50)
    assert ntwk.is_passive(tol=0)
    ntwk.s[1] *= 1 + 2**-16
    assert not ntwk.is_passive(tol=0)
