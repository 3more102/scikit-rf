"""Check SI/US length and attenuation conversion contracts."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.mathFunctions import (
    db_per_100feet_2_db_per_100meter,
    feet_2_meter,
    meter_2_feet,
)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_length_and_attenuation_array_inputs(container):
    values = container([0.0, 1.0, 12.5, -23.625])
    expected_m = [float(Fraction(x) * Fraction(381, 1250)) for x in values]
    expected_ft = [float(Fraction(x) / Fraction(381, 1250)) for x in values]
    assert_allclose(feet_2_meter(values), expected_m, rtol=1e-15, atol=0)
    assert_allclose(meter_2_feet(values), expected_ft, rtol=1e-15, atol=0)
    assert_allclose(db_per_100feet_2_db_per_100meter(values), expected_ft, rtol=1e-15, atol=0)


def test_exact_unit_roundtrip():
    values = np.array([-41.25, 0.0, 1.0, 3048.0, 100_000.0])
    assert_allclose(feet_2_meter(meter_2_feet(values)), values, rtol=1e-15, atol=0)
    assert_allclose(meter_2_feet(feet_2_meter(values)), values, rtol=1e-15, atol=0)
    assert_allclose(meter_2_feet(), float(Fraction(1250, 381)), rtol=1e-15, atol=0)


def test_finite_large_attenuation_conversion():
    value = 1e307
    with np.errstate(over="raise"):
        assert_allclose(db_per_100feet_2_db_per_100meter(value),
                        float(Fraction(value) / Fraction(381, 1250)), rtol=1e-15)
