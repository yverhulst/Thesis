import pandas as pd
import numpy as np
from tudatpy.astro.element_conversion import cartesian_to_keplerian as c2k
from tudatpy.math.interpolators import create_one_dimensional_vector_interpolator, lagrange_interpolation
from tudatpy.interface import spice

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

def interpolate_state_history(state_history:np.ndarray,
                              epochs_output: list | np.ndarray,
                              order:int = 8):
    """
    Interpolate state history to some times

    Args:
        state_history (np.ndarray): State history to interpolate (epochs, x,y,z,vx,vy,vz)
        epochs_output (np.ndarray): Epochs at which to return new state history
        order (int): Order of interpolation

    Returns:
        np.ndarray: Interpolated state history
    """
    # Create interpolation data
    epochs = state_history[:, 0]
    if epochs[0] > epochs_output[0] or epochs[-1] < epochs_output[-1]:
        raise ValueError('Output epochs not in state history interval')
    states = state_history[:, 1:]
    states_to_interpolate = {epoch: state for epoch, state in zip(epochs, states)}

    # Get lagrange interpolator
    interpolator = create_one_dimensional_vector_interpolator(states_to_interpolate, lagrange_interpolation(order))
    states_interpolated = np.array([interpolator.interpolate(t) for t in epochs_output])

    return np.column_stack((epochs_output, states_interpolated))


def translate_state_history(state_history, body):
    """
    Translation of state history to some new reference frame centered on body

    Args:
        state_history (np.ndarray): State history WRT SSB (epochs, x,y,z,vx,vy,vz)
        body (str): Body name which state should be retrieved wrt to

    Returns:
        np.ndarray: Translated state history
    """
    # Load spice kernel to get body ephemeris
    spice.load_kernel('data/ephemerides/de440.bsp')

    # Retrieve body ephemeris and translate state history
    epochs = state_history[:, 0]
    body_ephemeris = np.array([spice.get_body_cartesian_state_at_epoch(body,'SSB','J2000','NONE',t) for t in epochs])
    state_history_translated = state_history.copy()
    state_history_translated[:, 1:] -= body_ephemeris

    return state_history_translated



