import numpy as np
import pytest

from skrf import Frequency, Network
from skrf.mathFunctions import is_positive_semidefinite


@pytest.mark.parametrize("diagonal", [[0.0], [0.0, 2.0], [1.0, 2.0]])
def test_positive_semidefinite_at_zero_tolerance(diagonal):
    assert is_positive_semidefinite(np.diag(diagonal), tol=0)


def test_tolerance_boundary_is_inclusive():
    tol = 0.125
    assert is_positive_semidefinite(np.diag([-tol, 1.0]), tol=tol)
    assert not is_positive_semidefinite(np.diag([-0.25, 1.0]), tol=tol)
    assert not is_positive_semidefinite(np.diag([-tol, 1.0]), tol=0)


@pytest.mark.parametrize(
    "s",
    [
        [[1.0]],
        [[-1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [0.0, 0.5]],
    ],
)
def test_exactly_passive_network_with_zero_tolerance(s):
    network = Network(frequency=Frequency(1, 1, 1, unit="ghz"), s=np.array([s]))
    assert network.is_passive(tol=0)


def test_exact_tolerance_does_not_accept_gain():
    network = Network(frequency=Frequency(1, 1, 1, unit="ghz"), s=np.array([[[1.01]]]))
    assert not network.is_passive(tol=0)
