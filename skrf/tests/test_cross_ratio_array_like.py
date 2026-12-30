import numpy as np
import pytest

from skrf.mathFunctions import cross_ratio


@pytest.mark.parametrize("factory", [list, tuple, np.array])
def test_cross_ratio_sequence_broadcasting(factory):
    a = factory([1., 2., 3.])
    b = factory([4., 5., 6.])
    c = factory([7., 8., 9.])
    d = 10.
    np.testing.assert_allclose(cross_ratio(a, b, c, d), [-1/3, -1/4, -1/7])


def test_cross_ratio_nested_broadcasting():
    a = [[1, 2], [3, 4]]
    b = [5, 6]
    np.testing.assert_allclose(cross_ratio(a, b, 7, 10),
                               [[-2/3, -1.5], [-3/7, -1.]])
