"""Regression tests for documented scalar and sequence phase inputs."""

import cmath

import numpy as np
import pytest

from skrf.mathFunctions import sqrt_phase_unwrap, unwrap_rad


@pytest.mark.parametrize("z", [4.0, -4.0, 3+4j, -3-4j, 0.0, np.array(3+4j)])
def test_sqrt_phase_unwrap_scalar(z):
    result = sqrt_phase_unwrap(z)
    assert np.ndim(result) == 0
    np.testing.assert_allclose(result, cmath.sqrt(complex(z)), atol=1e-14)


@pytest.mark.parametrize("phase", [0, 5.0, -12.0, np.array(2.0)])
def test_unwrap_rad_scalar(phase):
    result = unwrap_rad(phase)
    assert np.ndim(result) == 0
    assert result == phase


@pytest.mark.parametrize("make", [list, tuple, np.array])
def test_sqrt_phase_unwrap_sequence(make):
    phases = np.linspace(2.0, 5.0, 13)
    magnitudes = np.linspace(1.0, 4.0, len(phases))
    samples = make(magnitudes * np.exp(1j * phases))
    expected = np.sqrt(magnitudes) * np.exp(0.5j * phases)
    np.testing.assert_allclose(sqrt_phase_unwrap(samples), expected, atol=1e-14)


def test_sqrt_phase_axis_zero():
    phases = np.linspace(2.0, 9.0, 30)[:, None, None] + np.array([[[0.0, 0.5], [0.1, 0.7]]])
    samples = np.exp(1j * phases)
    np.testing.assert_allclose(sqrt_phase_unwrap(samples), np.exp(0.5j * phases), atol=1e-14)
