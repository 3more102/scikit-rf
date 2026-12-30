import numpy as np
import pytest

from skrf.mathFunctions import sqrt_phase_unwrap, unwrap_rad


@pytest.mark.parametrize("z",[1, -1, 1j, -1j, 3+4j])
def test_scalar_phase_sqrt(z):
    np.testing.assert_allclose(sqrt_phase_unwrap(z), np.sqrt(complex(z)))
    np.testing.assert_equal(unwrap_rad(np.angle(z)), np.angle(z))


@pytest.mark.parametrize("factory", [list, tuple, np.array])
def test_continuous_phase_sqrt(factory):
    angles = np.linspace(0.1, 4*np.pi, 41)
    z = factory(4*np.exp(1j*angles))
    roots = sqrt_phase_unwrap(z)
    np.testing.assert_allclose(roots, 2*np.exp(0.5j*angles), atol=1e-12)
    np.testing.assert_allclose(roots**2, np.asarray(z), atol=1e-12)


def test_nested_phase_sqrt():
    theta = np.linspace(-2, 9, 40)[:, None] + [0, .5, 1.]
    z = (9*np.exp(1j*theta)).tolist()
    np.testing.assert_allclose(sqrt_phase_unwrap(z), 3*np.exp(.5j*theta), atol=1e-12)
