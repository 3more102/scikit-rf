import numpy as np
import pytest

import skrf as rf
from skrf.mathFunctions import is_unitary


@pytest.mark.parametrize("tol", [1e-12, 1e-10, 1e-8])
@pytest.mark.parametrize("nports", [1, 2, 4])
def test_is_unitary_respects_absolute_tolerance(tol, nports):
    """A nonzero power deficit exceeds the documented absolute tolerance."""
    # Real symmetric orthogonal matrix: permutation with reversed ports.
    # Its Gram matrix is exactly I, so scaling creates a known diagonal
    # power deficit, independent of matrix multiplication roundoff.
    ideal = np.fliplr(np.eye(nports))
    within = np.sqrt(1 - tol / 4) * ideal
    outside = np.sqrt(1 - 4 * tol) * ideal
    assert is_unitary(ideal, tol)
    assert is_unitary(within, tol)
    assert not is_unitary(outside, tol)


@pytest.mark.parametrize("nports", [1, 2, 4])
def test_network_is_lossless_uses_tolerance_at_every_frequency(nports):
    """An otherwise ideal sweep with one lossy sample is not lossless."""
    ideal = np.fliplr(np.eye(nports)).astype(complex)
    power_deficit = 1e-6
    s = np.stack([ideal, ideal * np.sqrt(1 - power_deficit), 1j * ideal])
    ntwk = rf.Network(f=[1e9, 2e9, 3e9], s=s, z0=50)
    assert ntwk.is_passive()
    assert ntwk.is_lossless(tol=2 * power_deficit)
    assert not ntwk.is_lossless(tol=power_deficit / 2)
    assert not ntwk.is_lossless()
