import numpy as np
import pytest

from skrf.mathFunctions import null


@pytest.mark.parametrize(
    ("matrix", "expected_dim"),
    [
        (np.array([[1.0, 2.0, 3.0]]), 2),
        (np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]), 2),
        (np.zeros((2, 5)), 5),
        (np.array([[1.0, 1j], [0.0, 0.0]]), 1),
        (np.array([[1.0, 1j, 2j]]), 2),
        (np.array([[1.0, 2.0], [0.0, 0.0], [2.0, 4.0]]), 1),
        (np.eye(3), 0),
    ],
)
def test_null_space_dimension_and_complex_right_vectors(matrix, expected_dim):
    basis = null(matrix, eps=1e-12)
    assert basis.shape == (matrix.shape[1], expected_dim)
    np.testing.assert_allclose(matrix @ basis, 0, atol=1e-12)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(expected_dim), atol=1e-12)


def test_absolute_singular_value_threshold_preserved():
    matrix = np.diag([10.0, 0.1, 0.001])
    basis = null(matrix, eps=0.01)
    assert basis.shape == (3, 1)
    np.testing.assert_allclose(basis @ basis.conj().T, np.diag([0.0, 0.0, 1.0]))
