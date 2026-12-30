"""Perfect reflection is a valid infinite standing-wave ratio."""
import numpy as np
import pytest

from skrf.tlineFunctions import Gamma0_2_swr


@pytest.mark.parametrize("gamma", [1.0,-1.0,1j,-1j])
def test_unity_reflection(gamma):
    with np.errstate(divide="raise"):
        assert np.isposinf(Gamma0_2_swr(gamma))

def test_mixed_reflections():
    with np.errstate(divide="raise"):
        actual = Gamma0_2_swr([0,0.5,1,-1j,2])
    np.testing.assert_allclose(actual,[1,3,np.inf,np.inf,-3])
