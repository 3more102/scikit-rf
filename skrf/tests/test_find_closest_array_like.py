import unittest

import numpy as np

from skrf.mathFunctions import find_closest


class TestFindClosestArrayLike(unittest.TestCase):
    def test_lists(self):
        np.testing.assert_array_equal(
            find_closest([1+2j, 2-1j], [-1-2j, -2+1j], [1+1j, -3+2j]),
            [1+2j, -2+1j],
        )

    def test_tuples(self):
        np.testing.assert_array_equal(find_closest((1, 4), (-1, -4), (2, -3)), [1, -4])

    def test_scalar_broadcast(self):
        np.testing.assert_array_equal(find_closest(1, -1, [2, -3, 0]), [1, -1, -1])

    def test_nested_broadcast(self):
        np.testing.assert_array_equal(
            find_closest([[1], [4]], [[-1], [-4]], [1, -3]),
            [[1, -1], [4, -4]],
        )

    def test_array_tie(self):
        np.testing.assert_array_equal(find_closest(np.array([1, 2]), np.array([-1, -2]), 0), [-1, -2])
