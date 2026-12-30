"""Physical/electrical length conversions accept documented sequences."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.tlineFunctions import electrical_length, electrical_length_2_distance


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("degrees", [False, True])
@pytest.mark.parametrize("callable_gamma", [False, True])
def test_sequence_electrical_length_inverse(container, degrees, callable_gamma):
    fx = np.array([1e6, 2e6, 3e6])
    gammas = container([0.1 + 2j, 0.2 + 3j, 0.3 + 4j])
    d = [0.01, 0.2, 0.7]
    theta = container(electrical_length(gammas, fx, d, deg=degrees).tolist())
    gamma = (lambda _: gammas) if callable_gamma else gammas
    actual = electrical_length_2_distance(theta, gamma, fx, deg=degrees)
    assert_allclose(actual, d, rtol=1e-14, atol=0)


@pytest.mark.parametrize("degrees", [False, True])
def test_scalar_electrical_length_sequence_gamma(degrees):
    theta = (180/np.pi if degrees else 1) * (0.1 + 2j)
    gamma = [0.1 + 2j, 0.2 + 4j]
    assert_allclose(electrical_length_2_distance(theta, gamma, 1e6, deg=degrees), [1.0, 0.5])
