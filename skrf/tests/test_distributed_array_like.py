import unittest

import numpy as np

from skrf.tlineFunctions import (
    distributed_circuit_2_propagation_impedance,
    propagation_impedance_2_distributed_circuit,
)


class TestDistributedArrayLike(unittest.TestCase):
    def test_lists(self):
        gamma, z0 = distributed_circuit_2_propagation_impedance([0.5j, 1j], [2j, 9j])
        np.testing.assert_allclose(gamma, [1j, 3j])
        np.testing.assert_allclose(z0, [2, 3])

    def test_tuples_inverse(self):
        y, z = propagation_impedance_2_distributed_circuit((1j, 3j), (2, 3))
        np.testing.assert_allclose(y, [0.5j, 1j])
        np.testing.assert_allclose(z, [2j, 9j])

    def test_nested_broadcast(self):
        gamma, z0 = distributed_circuit_2_propagation_impedance([[0.5j], [1j]], [2j, 8j])
        np.testing.assert_allclose(gamma, [[1j, 2j], [1j*np.sqrt(2), 1j*np.sqrt(8)]])
        np.testing.assert_allclose(z0, [[2, 4], [np.sqrt(2), np.sqrt(8)]])

    def test_scalar_and_arrays(self):
        g, z0 = distributed_circuit_2_propagation_impedance(0.5j, np.array([2j, 8j]))
        y, z = propagation_impedance_2_distributed_circuit(g, z0)
        np.testing.assert_allclose(y, [0.5j, 0.5j])
        np.testing.assert_allclose(z, [2j, 8j])
