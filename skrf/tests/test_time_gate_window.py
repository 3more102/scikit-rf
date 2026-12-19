"""A zero frequency-window coefficient cannot be inverted after gating."""
import numpy as np
import pytest

from skrf import Frequency, Network


@pytest.fixture
def reflection():
    frequency = Frequency(0, 2, 33, unit="ghz")
    s = np.full(33, 0.25, dtype=complex)
    return Network(frequency=frequency, s=s, z0=50)


def test_bandpass_rejects_hann_zero_bin(reflection):
    with pytest.raises(ValueError, match="fft_window must have finite, nonzero weights"):
        reflection.time_gate(start=-0.5, stop=0.5, t_unit="ns", fft_window="hann")


def test_lowpass_rejects_zero_at_first_used_bin(reflection):
    def zero_at_baseband(size):
        weights = np.ones(size)
        weights[size // 2] = 0
        return weights

    with pytest.raises(ValueError, match="fft_window must have finite, nonzero weights"):
        reflection.time_gate(center=0, span=1, t_unit="ns", method="rfft", fft_window=zero_at_baseband)


def test_lowpass_ignores_zeros_in_discarded_half(reflection):
    def positive_half_only(size):
        return np.r_[np.zeros(size // 2), np.ones(size // 2)]

    result = reflection.time_gate(center=0, span=1, t_unit="ns", window="boxcar",
                                  method="rfft", fft_window=positive_half_only)
    np.testing.assert_allclose(result.s, 0.25, atol=1e-14)


@pytest.mark.parametrize("method", ["fft", "rfft"])
def test_flat_reflection_no_window_keeps_known_response(reflection, method):
    result = reflection.time_gate(center=0, span=1, t_unit="ns", window="boxcar",
                                  method=method, fft_window=None)
    np.testing.assert_allclose(result.s, 0.25, atol=1e-14)
