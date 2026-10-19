"""Tests for estimation related functionality"""
import pytest
from simulations.outlier_rejection import EstimatorWithOutlierRejection
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from simulations.estimation import Estimation, reweight_observation_covariance
from simulations.config import EstimationConfig
from validation.utils import get_jpl_sbdb_covariance, cartesian_to_cometary_elements, covariance_cartesian_to_cometary,MU_SUN
from postprocessing.helpers import (interpolate_state_history_arrays, translate_state_history, radec_to_alac,
                                    get_alac_uncertainties)
from tudatpy.astro.time_representation import modified_julian_day_to_julian_day

def test_weight_matrix_properties():
    """Test that rejected observations have zeroed rows/columns and non-zero entries are equivalent to case of removing observation entirely"""
    # Manually set up estimator to bypass init
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array((True, False, True))
    covariance_matrix =np.ones((6,6)) + np.identity(6) *0.1 # Some invertable matrix
    estimator.measurement_covariance = covariance_matrix

    adjusted_weight_matrix = estimator._get_weight_matrix()
    rows = adjusted_weight_matrix[[2,3],:] # Indices are 2,3 because observable size is 2
    columns = adjusted_weight_matrix[:, [2,3]]
    # Check that row and column for rejected observation are zero
    assert np.all(rows == 0)
    assert np.all(columns == 0)

    # Check that non-zero entries of weight matrix correspond to those in case the observation is removed completely
    covariance_2x2 = covariance_matrix.copy()
    covariance_2x2 = np.delete(covariance_2x2, [2,3], axis=0)
    covariance_2x2 = np.delete(covariance_2x2, [2,3], axis=1)
    weight_matrix_2x2 = np.linalg.inv(covariance_2x2) # Weight matrix if second measurement was excluded entirely
    adjusted_weight_matrix_nonzero = np.delete(adjusted_weight_matrix, [[2,3]], axis=0) # Remove zeroed rows/columns
    adjusted_weight_matrix_nonzero = np.delete(adjusted_weight_matrix_nonzero, [2,3], axis=1)

    np.testing.assert_allclose(weight_matrix_2x2, adjusted_weight_matrix_nonzero, rtol=1e-10, atol=0)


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

def test_accepted_flags_update_rejection():
    """Test that observations above rejection threshold are correctly flagged as rejected"""
    # Setup estimator and bypass init
    flags_initial = np.full(100, True)
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = flags_initial.copy()
    estimator.chi2_rec = 7
    estimator.chi2_rej = 8

    # Set up chi2 values
    chi2_array = np.full(100, 1) # Filled with ones
    outliers = [0, 5, 10, 15, 20, 25]
    chi2_array[outliers] = 10 # Set these observations above threshold

    # Observations above threshold should now be rejected
    expected_flags = flags_initial.copy()
    expected_flags[outliers] = False
    estimator._update_flags(chi2_array)

    np.testing.assert_array_equal(expected_flags, estimator.accepted_observation_flags)

def test_accepted_flags_update_extreme_outlier():
    """Test that in the case of an extreme outlier, other outliers above threshold are not rejected"""
    # Setup estimator and bypass init
    flags_initial = np.full(100, True)
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = flags_initial.copy()
    estimator.chi2_rec = 7
    estimator.chi2_rej = 8

    # Set up chi2 values
    chi2_array = np.full(100, 1) # Filled with ones
    outliers = [0, 5, 10, 15, 20, 25]
    chi2_array[outliers] = 10 # Set these observations above threshold
    chi2_array[50] = 100 # Extreme outlier, should reset the threshold for rejection

    expected_flags = flags_initial.copy()
    expected_flags[50] = False
    estimator._update_flags(chi2_array)

    np.testing.assert_array_equal(expected_flags, estimator.accepted_observation_flags)

def test_accepted_flags_update_recovery():
    """Test that a rejected measurement is recovered if above threshold"""
    # Setup estimator and bypass init
    flags_initial = np.full(100, True)
    rejected = [0, 5, 10, 15, 20, 25]
    flags_initial[rejected] = False
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = flags_initial.copy()
    estimator.chi2_rec = 7
    estimator.chi2_rej = 8

    chi2_array = np.full(100, 1) # All below threshold, all observations  should be accepted after update

    # Now check if observations are recovered
    expected_flags = np.full(100, True)
    estimator._update_flags(chi2_array)

    np.testing.assert_array_equal(expected_flags, estimator.accepted_observation_flags)


def test_accepted_flags_update_prevent_too_many_rejections():
    """Test that too many rejections are prevented when more than 20% of observations are rejected at once"""
    # Setup estimator and bypass init
    flags_initial = np.full(100, True)
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = flags_initial.copy()
    estimator.chi2_rec = 7
    estimator.chi2_rej = 8

    chi2_array = np.full(100, 1)
    chi2_array[:25] = np.linspace(10, 34, 25) # First 25 measurements are rejected from least to highest residual

    # Now, all outliers should be rejected except first 5 as 20% threshold is exceeded, and they have the lowest
    # threshold violation
    expected_flags = flags_initial.copy()
    expected_flags[5:25] = False
    estimator._update_flags(chi2_array)

    np.testing.assert_array_equal(expected_flags, estimator.accepted_observation_flags)



def test_convergence_checker_c1():
    """Test convergence checker returns true when c1 has converged, and cost function calculated correctly"""
    # Some arbitrary pod output with only 2 observations
    residuals = np.array([1e-9, 1e-9])
    parameter_delta = np.array([1e-2, 1e-2])
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array([True, True])
    estimator.tolerance = 1e-8
    weight_matrix = np.array([[1,0],[0,0.1]])
    cost_function_val = 1.1e-18 / 4 # Identical to value from inputs, so change in cost function is zero
    parameter_covariance = np.identity(2) * 1e-10 # Inverse high so that C2 is false

    converged, cf_new = estimator._convergence_checker(
        residuals,
        weight_matrix,
        parameter_delta,
        parameter_covariance,
        cost_function_val
    )
    assert converged
    assert np.isclose(cf_new, cost_function_val, rtol=1e-10, atol=0)


def test_convergence_checker_c2():
    """Test convergence checker returns true when c2 has converged"""
    # Some arbitrary pod output with only 2 observations
    residuals = np.array([1e-9, 1e-9])
    parameter_delta = np.array([1e-2, 1e-2])
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array([True, True])
    estimator.tolerance = 1e-8
    cost_function_val = np.inf # Criteria c1 is not met ever
    weight_matrix = np.array([[1, 0], [0, 0.1]])
    parameter_covariance = np.identity(2) * 1e20  # Inverse gives correction norm well below threshold

    converged, _ = estimator._convergence_checker(
        residuals,
        weight_matrix,
        parameter_delta,
        parameter_covariance,
        cost_function_val
    )
    assert converged


def test_convergence_checker_no_convergence():
    """Test convergence checker returns false when no convergence"""
    # Some arbitrary pod output with only 2 observations
    residuals = np.array([1e-9, 1e-9])
    parameter_delta = np.array([1e-2, 1e-2])
    estimator = object.__new__(EstimatorWithOutlierRejection)
    estimator.accepted_observation_flags = np.array([True, True])
    estimator.tolerance = -np.inf # Tolerance will never be met
    cost_function_val = 1 # Criteria c1 is not met
    weight_matrix = np.array([[1, 0], [0, 0.1]])
    parameter_covariance = np.identity(2) * 1e10

    converged, _ = estimator._convergence_checker(
        residuals,
        weight_matrix,
        parameter_delta,
        parameter_covariance,
        cost_function_val
    )
    assert not converged


def test_reweight_observation_covariance():
    """Test K factors of each distance group, and that AL/AC (co)variances are scaled by them"""
    rng = np.random.default_rng(0)
    number_of_obs, number_of_groups, number_of_parameters = 40, 4, 6
    group_size = number_of_obs // number_of_groups

    # Made-up observations
    table = pd.DataFrame({
        'epoch': np.arange(number_of_obs, dtype=float),
        'dec': rng.uniform(-1, 1, number_of_obs),
        'position_angle_scan': rng.uniform(-np.pi, np.pi, number_of_obs),
        'ra_error_random': rng.uniform(1, 2, number_of_obs) * 1e-9,
        'dec_error_random': rng.uniform(1, 2, number_of_obs) * 1e-9,
        'ra_dec_correlation_random': rng.uniform(-0.5, 0.5, number_of_obs),
        'ra_error_systematic': np.full(number_of_obs, 1e-10),
        'dec_error_systematic': np.full(number_of_obs, 1e-10),
        'ra_dec_correlation_systematic': np.zeros(number_of_obs),
    })
    to_cov = lambda ra, dec, corr: np.array([[ra**2, ra*dec*corr], [ra*dec*corr, dec**2]])
    covariance = block_diag(*[
        to_cov(row.ra_error_random, row.dec_error_random, row.ra_dec_correlation_random)
        + to_cov(row.ra_error_systematic, row.dec_error_systematic, row.ra_dec_correlation_systematic)
        for row in table.itertuples()
    ])

    # Distances are shuffled 0..N-1, so the group of an observation is distance // group_size
    distances = rng.permutation(number_of_obs)
    groups = distances // group_size

    # Residuals of (1 + group) sigma in AL and (2 + group) sigma in AC
    scale = np.column_stack((1 + groups, 2 + groups)) * (-1) ** np.arange(number_of_obs)[:, None]
    residuals_al_ac = np.column_stack((table.epoch, scale * get_alac_uncertainties(table)[:, :2]))

    new_covariance, k_factors = reweight_observation_covariance(
        covariance, table, residuals_al_ac, distances, number_of_parameters, number_of_groups
    )

    expected_k = (np.column_stack((1 + np.arange(number_of_groups), 2 + np.arange(number_of_groups)))
                  * np.sqrt(group_size / (group_size - number_of_parameters)))
    np.testing.assert_allclose(k_factors, expected_k, rtol=1e-10, atol=0)

    # In AL/AC frame: var_AL scaled by K_AL^2, var_AC by K_AC^2 and covariance by K_AL*K_AC
    for i, row in enumerate(table.itertuples()):
        jacobian = radec_to_alac(row.position_angle_scan, row.dec)
        block = np.s_[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        cov_alac_original = jacobian @ covariance[block] @ jacobian.T
        cov_alac_reweighted = jacobian @ new_covariance[block] @ jacobian.T
        k = expected_k[groups[i]]
        np.testing.assert_allclose(cov_alac_reweighted, np.outer(k, k) * cov_alac_original, rtol=1e-8, atol=0)


@pytest.fixture(params=[321,456,779,945,3557,12104], scope='module')
def estimation_results(request):
    """Get estimation state and covariance in JPL (cometary) elements at JPL epoch"""
    mpc_number = request.param

    # Setup estimation
    estimation_config = EstimationConfig()

    estimation = Estimation(estimation_config, mpc_number)
    estimation_results = estimation.run_estimation()

    # Get epoch of JPL covariance
    epoch_jpl, _, _ = get_jpl_sbdb_covariance(mpc_number)

    # Get state at JPL epoch and convert to cometary elements
    state = interpolate_state_history_arrays(estimation_results.state_history, [epoch_jpl])
    state_heliocentric = translate_state_history(state, 'Sun')[0,1:]
    elements_estimation = cartesian_to_cometary_elements(state_heliocentric, epoch_jpl)

    # Propagate covariance to epoch and convert to cometary elements
    cov_estimation_cart = estimation.propagate_covariance([epoch_jpl], estimation_results.parameter_covariance)
    cov_estimation_cart = cov_estimation_cart[epoch_jpl]
    cov_estimation = covariance_cartesian_to_cometary(cov_estimation_cart, state_heliocentric, epoch_jpl)

    return elements_estimation, cov_estimation, mpc_number

def test_estimation_state_wrt_horizons(estimation_results):
    """Test that initial state from estimation is within 5-sigma of JPL SBDB"""
    # Retrieve results from estimation
    elements_estimation, cov_estimation,mpc_number = estimation_results

    # Get JPL data
    epoch_jpl, elements_jpl, cov_jpl = get_jpl_sbdb_covariance(mpc_number)

    # Combined covariance (assume completely uncorrelated solutions)
    combined_cov_matrix = cov_estimation + cov_jpl

    # Compute mahalanobis distance
    element_diff = elements_jpl - elements_estimation

    mahalanobis = np.sqrt(element_diff @ np.linalg.inv(combined_cov_matrix) @ element_diff)

    assert mahalanobis < 5


def test_estimation_state_wrt_grss(estimation_results):
    """Test that initial state from estimation is within 5-sigma of GRSS solution (MPC + Radar + Gaia)"""
    # Retrieve results from estimation
    elements_estimation, cov_estimation, mpc_number = estimation_results

    # Load GRSS data
    elements_grss = np.load(f'validation/grss_output/state_{mpc_number}.npy')
    # Convert MJD -> JD, angles RAD -> DEG
    elements_grss[2] = modified_julian_day_to_julian_day(elements_grss[2])
    elements_grss[3:6] = np.rad2deg(elements_grss[3:6])
    cov_grss = np.load(f'validation/grss_output/cov_{mpc_number}.npy')
    # Convert RAD -> DEG
    scaling_matrix = np.diag((1, 1, 1, 180/np.pi,180/np.pi,180/np.pi))
    cov_grss = scaling_matrix @ cov_grss @ scaling_matrix.T

    # Combined covariance (assume completely uncorrelated solutions)
    combined_cov_matrix = cov_estimation + cov_grss

    # Compute mahalanobis distance
    element_diff = elements_grss - elements_estimation

    mahalanobis = np.sqrt(element_diff @ np.linalg.inv(combined_cov_matrix) @ element_diff)

    assert mahalanobis < 5



















