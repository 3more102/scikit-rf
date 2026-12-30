import numpy as np
import pytest

from skrf.frequency import Frequency


@pytest.mark.parametrize("unit,multiplier", [("Hz", 1), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9), ("THz", 1e12)])
def test_zero_dimensional_frequency(unit, multiplier):
    f = Frequency.from_f(np.array(2.5), unit=unit)
    assert f.npoints == 1
    assert f.f.shape == (1,)
    np.testing.assert_allclose(f.f, [2.5 * multiplier])
    assert f.start == f.stop


def test_vector_and_scalar_inputs_remain_equivalent():
    expected = Frequency.from_f([3], unit="Hz")
    assert Frequency.from_f(3, unit="Hz") == expected
    assert Frequency.from_f(np.int64(3), unit="Hz") == expected
    assert Frequency.from_f(np.array([3]), unit="Hz") == expected
    np.testing.assert_array_equal(Frequency.from_f([1, 2, 3], unit="Hz").f, [1, 2, 3])
