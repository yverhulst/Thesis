import pandas as pd
import numpy as np
from tudatpy.astro.element_conversion import cartesian_to_keplerian as c2k

def residuals_radec_to_alac(residuals_array,
                            observation_table,
                            normalize=False,):
    """
    Convert RA/DEC residuals to AL/AC

    Args:
        residuals_array (np.ndarray): Nx3 array of time + RA,DEC residuals
        observation_table (pd.DataFrame): Table that contains observations and associated position angles
        normalize (bool, optional): Normalize by observation uncertainty

    Returns:
        np.ndarray: New Nx3 array of time + AL,AC residuals
    """
    # Input checks
    assert residuals_array.shape[1] == 3
    epochs = residuals_array[:, 0]
    temp = observation_table[observation_table['epoch'].isin(epochs)] # Match table entries with residual entries
    assert np.array_equal(epochs, temp['epoch'].values)

    residuals_array_alac = []

    # Loop over all observations
    for i, row in enumerate(temp.itertuples()):

        # Get rotation from RA/DEC to AL/AC
        pas = row.position_angle_scan
        rotation_matrix = np.array([[np.sin(pas), np.cos(pas)],[-np.cos(pas), np.sin(pas)]])

        # Rotate to AL/AC frame
        residual_radec = residuals_array[i,1:].copy()
        residual_radec[0] *= np.cos(row.dec) # Scale RA by cos(DEC) to get true angular offset
        residual_alac = rotation_matrix @ residual_radec

        # Normalize by uncertainty
        if normalize:
            # Get covariance matrix
            ra_rnd, dec_rnd, corr_rnd = row.ra_error_random, row.dec_error_random, row.ra_dec_correlation_random
            ra_sys, dec_sys, corr_sys = row.ra_error_systematic, row.dec_error_systematic, row.ra_dec_correlation_systematic
            ra_rnd *= np.cos(row.dec) # Scale RA by cos (DEC) to get true angular offset
            ra_sys *= np.cos(row.dec)
            cov_rnd = np.array([[ra_rnd ** 2, ra_rnd * dec_rnd * corr_rnd], [ra_rnd * dec_rnd * corr_rnd, dec_rnd ** 2]])
            cov_sys = np.array([[ra_sys ** 2, ra_sys * dec_sys * corr_sys], [ra_sys * dec_sys * corr_sys, dec_sys ** 2]])

            cov_radec = cov_rnd + cov_sys
            cov_alac = rotation_matrix @ cov_radec @ rotation_matrix.T
            sigma_alac = np.sqrt(np.diag(cov_alac))
            residual_alac /= sigma_alac

        residuals_array_alac.append(residual_alac)

    residuals_array_alac = np.array(residuals_array_alac)
    epochs = residuals_array[:, 0]
    residuals_array_alac = np.column_stack((epochs, residuals_array_alac))

    return residuals_array_alac

def covariance_cart_to_kepler(covariance_matrix:np.ndarray,
                              cartesian_state:np.ndarray):
    """
    Convert a covariance matrix from standard Cartesian coordinates to Kepler elements

    Args:
        covariance_matrix (np.ndarray): Cartesian covariance matrix
        cartesian_state (np.ndarray): Cartesian state vector

    Returns:
        np.ndarray: Kepler elements covariance matrix

    """
    mu = 1.32712440042e20 # Gravitational parameter of the sun

    # Get Jacobian matrix from finite-differences
    jacobian = []
    for i in range(6):
        cartesian_state_pert = cartesian_state.copy()
        h = 1e-8 * abs(cartesian_state_pert[i]) # Follow h = sqrt(eps) * |x|
        cartesian_state_pert[i] += h # f(x+h)

        element_derivative = (c2k(cartesian_state_pert,mu) - c2k(cartesian_state,mu)) / h

        jacobian.append(element_derivative)

    jacobian = np.column_stack(jacobian)
    covariance_kepler = jacobian @ covariance_matrix @ jacobian.T

    return covariance_kepler


