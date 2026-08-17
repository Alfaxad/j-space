import numpy as np

from src.sparse_pursuit import nonnegative_gradient_pursuit, normalize_dictionary


def test_exact_synthetic_recovery_and_reconstruction_identity():
    dictionary = np.eye(6, dtype=np.float32)
    target = np.array([0.0, 2.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
    result = nonnegative_gradient_pursuit(dictionary, target, k=4)
    assert result.active_indices == (1, 3)
    np.testing.assert_allclose(result.coefficients, [2.0, 0.5], atol=1e-7)
    np.testing.assert_allclose(result.reconstruction, target, atol=1e-7)
    np.testing.assert_allclose(result.reconstruction + result.remainder, target, atol=1e-7)
    assert result.explained_squared_norm == 1.0


def test_zero_vector_stops_without_atoms():
    result = nonnegative_gradient_pursuit(np.eye(3), np.zeros(3), k=3)
    assert result.active_indices == ()
    assert result.coefficients.size == 0
    np.testing.assert_array_equal(result.reconstruction, np.zeros(3))


def test_duplicate_atom_tie_uses_lowest_index_and_is_deterministic():
    dictionary = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    target = np.array([1, 0], dtype=np.float32)
    first = nonnegative_gradient_pursuit(dictionary, target, k=2)
    second = nonnegative_gradient_pursuit(dictionary, target, k=2)
    assert first.active_indices == (0,)
    assert second.active_indices == first.active_indices
    np.testing.assert_array_equal(second.coefficients, first.coefficients)


def test_negative_direction_is_ineligible():
    dictionary = np.array([[1, 0], [0, 1]], dtype=np.float32)
    result = nonnegative_gradient_pursuit(dictionary, np.array([-1, 0]), k=2)
    assert result.active_indices == ()


def test_dtype_agreement_and_zero_atom_handling():
    dictionary64 = np.array([[3, 4], [0, 0], [0, 2]], dtype=np.float64)
    atoms, norms = normalize_dictionary(dictionary64)
    assert atoms.dtype == np.float32
    np.testing.assert_allclose(norms, [5, 0, 2])
    target = np.array([0.6, 1.8], dtype=np.float64)
    result64 = nonnegative_gradient_pursuit(dictionary64, target, k=2)
    result32 = nonnegative_gradient_pursuit(
        dictionary64.astype(np.float32), target.astype(np.float32), k=2
    )
    assert result64.active_indices == result32.active_indices
    np.testing.assert_allclose(result64.reconstruction, result32.reconstruction, atol=1e-6)
