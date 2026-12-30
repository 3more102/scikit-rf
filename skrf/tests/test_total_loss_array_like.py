"""Array-like and broadcasting contracts for terminated line loss."""
import itertools

import numpy as np
import pytest

from skrf import tlineFunctions as tl


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_terminated_loss_array_like(container):
    z0 = np.array([50., 70.])
    zl = np.array([35.+8j, 80.-11j])
    theta = np.array([.08+.5j, .2+1.1j])
    expected = tl.zl_2_total_loss(z0, zl, theta)
    for a, b, c in itertools.product([False, True], repeat=3):
        actual = tl.zl_2_total_loss(
            container(z0) if a else z0,
            container(zl) if b else zl,
            container(theta) if c else theta,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_matched_loss_scalar_broadcast(container):
    theta = np.array([.02+.5j, .4+1.2j, .7+.23j])
    actual = tl.zl_2_total_loss(container([50, 50, 50]), 50, container(theta))
    np.testing.assert_allclose(actual, np.exp(2*theta.real), rtol=1e-13)


def test_terminated_loss_nested_array_consistent_flattening():
    z0 = np.array([[30, 40], [50, 60]])
    zl = np.array([[20, 40], [60, 80]])
    theta = np.array([[.05j, .1], [.2+.15j, .1+.4j]])
    np.testing.assert_allclose(
        tl.zl_2_total_loss(z0, zl, theta),
        tl.zl_2_total_loss(z0.ravel(), zl.ravel(), theta.ravel()),
    )
