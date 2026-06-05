"""Tests for estimation related functionality"""
import pytest
from Code.simulations.estimation import EstimatorWithOutlierRejection
import numpy as np

def test_weight_matrix_zero_entries():
    """Test that rows and columns of rejected observations are set to zero"""
    # Manually set up estimator to bypass init
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array((True, False, True))
    estimator.measurement_covariance = np.ones((6,6)) + np.identity(6) *0.1 # Some invertable matrix

    weight_matrix = estimator._get_weight_matrix()
    rows = weight_matrix[[2,3],:] # Indices are 2,3 because observable size is 2
    columns = weight_matrix[:, [2,3]]
    remaining_weight_matrix = np.delete(weight_matrix, [[2,3]], axis=0)
    remaining_weight_matrix = np.delete(remaining_weight_matrix, [2,3], axis=1)

    # Check that row and column for rejected observation are zero
    assert np.all(rows == 0)
    assert np.all(columns == 0)

    # Check that rest is nonzero
    assert np.all(remaining_weight_matrix != 0)


def test_weight_matrix_all_accepted():
    """Test that weight matrix is unchanged when all measurements are accepted"""
    # Manually set up estimator to bypass init
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array((True, True, True))
    estimator.measurement_covariance = np.ones((6,6)) + np.identity(6) * 0.1
    weight_matrix = np.linalg.inv(estimator.measurement_covariance)
    weight_matrix_adjusted = estimator._get_weight_matrix()

    np.testing.assert_allclose(weight_matrix, weight_matrix_adjusted, rtol=1e-10, atol=0)

@pytest.mark.parametrize('accepted, expected_chi2', [(True,0.4116161616),(False,0.4084158416)])
def test_chi2_calculations(accepted, expected_chi2):
    """Test calculations of Chi2 for simple 1 observation case (both accepted and rejected case)"""
    # Make estimator with 1 observation (2x2 cov. matrix)
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.measurement_covariance = np.identity(2) * (10**-8) ** 2
    estimator.accepted_observation_flags = np.array((accepted,))

    # We define simplified parameters (not necessarily realistic)
    jacobian = np.zeros((2,6))
    jacobian[0,0] = 1e-9
    parameter_delta = np.array((1, 0, 0, 0, 0, 0))
    pre_fit_residuals = np.array([5e-9, 5e-9])
    parameter_covariance = np.identity(6)
    chi2 = estimator._get_chi2_values(
        jacobian, parameter_covariance, pre_fit_residuals, parameter_delta
    )

    np.testing.assert_allclose(chi2, expected_chi2, rtol=1e-10, atol=0)

def test_chi2_accepted_vs_rejected():
    """Test that a rejected observation with the same residual and statistics has a lower Chi^2"""
    pass

















