import pandas as pd
import numpy as np
from tudatpy.astro.element_conversion import cartesian_to_keplerian as c2k, cartesian_to_keplerian, \
    true_to_mean_anomaly, delta_mean_anomaly_to_elapsed_time, keplerian_to_cartesian, mean_to_true_anomaly, \
    elapsed_time_to_delta_mean_anomaly
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
from tudatpy.astro.time_representation import seconds_since_epoch_to_julian_day, julian_day_to_seconds_since_epoch
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.math.interpolators import (create_one_dimensional_vector_interpolator, lagrange_interpolation,
BoundaryInterpolationType, LagrangeInterpolatorBoundaryHandling, create_one_dimensional_scalar_interpolator)
from tudatpy.interface import spice
from tudatpy.util import result2array
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from data.gaia import GaiaAstrometry

#Constants
RAD2MAS = 206264.8 * 1000
MU = 1.32712440042e20  # Gravitational parameter of the sun

def radec_to_alac(position_angle_scan: float,
                  declination: float,) -> np.ndarray:
    """Transformation matrix RA/DEC deviation to AL/AC"""
    rotation_matrix = np.array([[np.sin(position_angle_scan), np.cos(position_angle_scan)],
                                [-np.cos(position_angle_scan), np.sin(position_angle_scan)]])
    jacobian = rotation_matrix @ np.array([[np.cos(declination), 0], [0, 1]])

    return jacobian


def residuals_radec_to_alac(residuals_array,
                            observation_table,):
    """
    Convert RA/DEC residuals to AL/AC

    Args:
        residuals_array (np.ndarray): Nx3 array of time + RA,DEC residuals
        observation_table (pd.DataFrame): Table that contains observations and associated position angles

    Returns:
        np.ndarray: New Nx3 array of time + AL,AC residuals
    """
    epochs, residuals = residuals_array[:,0], residuals_array[:,1:]
    # Check inputs
    if not residuals_array.shape[1] == 3:
        raise ValueError('Residuals array must have 3 columns')
    if not np.array_equal(epochs, observation_table.epoch.values):
        raise ValueError('Observation table entries must match residuals')

    # Extract declinations and position scan angles
    decs = observation_table.dec.values
    ps_angles = observation_table.position_angle_scan.values

    residuals_alac = np.array([radec_to_alac(psa, dec) @ res
                      for psa, dec, res in zip(ps_angles, decs, residuals)])

    return np.column_stack((epochs, residuals_alac))


def get_alac_uncertainties(astrometry_table : pd.DataFrame,) -> np.ndarray:
    """
    Get the along/across scan uncertainties and their correlation for every observation in a table.
    The RA/DEC covariance (random + systematic component) is rotated into the AL/AC frame.

    Args:
        astrometry_table (pd.DataFrame): Table that contains observations, scan angles and uncertainty

    Returns:
        np.ndarray: Nx3 array of [sig_AL, sig_AC, corr_AL_AC], in the same order as the input table
    """
    uncertainty_array = []
    for i in range(len(astrometry_table)):
        # Extract covariance for current observation
        to_cov = lambda ra, dec, corr: np.array([[ra**2, ra*dec*corr],[ra*dec*corr, dec**2]])
        astrometry_table_row = astrometry_table.iloc[i]
        cov_radec = to_cov( # Random component
            astrometry_table_row['ra_error_random'],
            astrometry_table_row['dec_error_random'],
            astrometry_table_row['ra_dec_correlation_random']
        ) + to_cov( # Systematic component
            astrometry_table_row['ra_error_systematic'],
            astrometry_table_row['dec_error_systematic'],
            astrometry_table_row['ra_dec_correlation_systematic']
        )

        # Get jacobian and rotate covariance
        jac = radec_to_alac(astrometry_table_row['position_angle_scan'],
                            astrometry_table_row['dec'])
        cov_alac = jac @ cov_radec @ jac.T

        # Save along/across scan uncertainties and their correlation
        sigma_al, sigma_ac = np.sqrt(np.diag(cov_alac))
        uncertainty_array.append(
            [sigma_al, sigma_ac, cov_alac[0,1] / (sigma_al * sigma_ac)])

    return np.array(uncertainty_array)


def normalize_residuals(residuals_array : np.ndarray,
                        astrometry_table : pd.DataFrame,) ->np.ndarray:
    """
    Normalize set of AL/AC residuals by uncertainty

    Args:
        residuals_array (np.ndarray): Nx3 array of time + AL,AC residuals
        astrometry_table (pd.DataFrame): Table that contains observations, scan angles and uncertainty

    Returns:
        np.ndarray: New Nx3 of [time, dAL/sig_AL, dAC/sig_AC]
    """
    # Check inputs
    if not residuals_array.shape[1] == 3:
        raise ValueError('Residuals array must have 3 columns')
    if not np.array_equal(residuals_array[:,0], astrometry_table.epoch.values):
        raise ValueError('Astrometry table rows do not align with residual array')

    sigma_array = get_alac_uncertainties(astrometry_table)[:,:2] # Nx2 with AL/AC sigmas

    residuals_normalized = residuals_array.copy()
    residuals_normalized[:,1:] /= sigma_array
    return residuals_normalized


def state_cart_to_kepler(
        cartesian_state: np.ndarray,
        epoch: float,
        ecliptic_frame: bool = True) -> np.ndarray:
    """Convert a SSB cartesian state vector to Heliocentric Kepler elements (in the ecliptic frame)"""
    # Translate state to sun
    sun_state = spice.get_body_cartesian_state_at_epoch(
        'Sun',
        'SSB',
        'J2000',
        'NONE',
        epoch
    )
    state_helio = cartesian_state - sun_state

    # Convert J2000 to Ecliptic frame
    if ecliptic_frame:
        to_ecliptic = lambda sv: np.concatenate((j2000_to_eclipj2000() @ sv[:3], j2000_to_eclipj2000() @ sv[3:]))
        state_helio = to_ecliptic(state_helio)

    # Convert to Kepler elements
    return c2k(state_helio, MU)

def covariance_cart_to_kepler(covariance_matrix:np.ndarray,
                              cartesian_state:np.ndarray,
                              epoch: float) -> np.ndarray:
    """
    Convert a covariance matrix from standard Cartesian coordinates to Kepler elements

    Args:
        covariance_matrix (np.ndarray): Cartesian covariance matrix
        cartesian_state (np.ndarray): Cartesian state vector

    Returns:
        np.ndarray: Kepler elements covariance matrix

    """
    # Get Jacobian matrix from central finite-differences
    # Step size scales with norm of position/velocity, so components close to zero still get a proper step
    step_scale = np.repeat([np.linalg.norm(cartesian_state[:3]), np.linalg.norm(cartesian_state[3:])], 3)
    jacobian = []
    for i in range(6):
        h = 1e-6 * step_scale[i]
        cartesian_state_plus = np.array(cartesian_state, dtype=float)
        cartesian_state_min = np.array(cartesian_state, dtype=float)
        cartesian_state_plus[i] += h # f(x+h)
        cartesian_state_min[i] -= h # f(x-h)

        element_derivative = (state_cart_to_kepler(cartesian_state_plus, epoch, True) -
                              state_cart_to_kepler(cartesian_state_min, epoch, True)) / (2 * h)

        jacobian.append(element_derivative)

    jacobian = np.column_stack(jacobian)
    covariance_kepler = jacobian @ covariance_matrix @ jacobian.T

    return covariance_kepler


def covariance_cart_to_rtn(covariance_matrix: np.ndarray,
                           cartesian_state: np.ndarray) -> np.ndarray:
    """
    Rotate a state covariance matrix from inertial Cartesian axes to the RTN axes of the given state.
    Position and velocity use the same rotation, so velocity is expressed along the instantaneous RTN axes
    (the rotation rate of the RTN frame is not included).

    Args:
        covariance_matrix (np.ndarray): 6x6 Cartesian covariance matrix
        cartesian_state (np.ndarray): Cartesian state vector, defining the RTN axes

    Returns:
        np.ndarray: 6x6 covariance matrix in RTN, ordered as [R, T, N, VR, VT, VN]

    """
    rotation_matrix = inertial_to_rsw_rotation_matrix(cartesian_state)
    jacobian = np.block([
        [rotation_matrix, np.zeros((3, 3))],
        [np.zeros((3, 3)), rotation_matrix]
    ])

    return jacobian @ covariance_matrix @ jacobian.T


def state_cart_to_cometary(cartesian_state: np.ndarray, epoch: float) -> np.ndarray:
    """
    Convert Cartesian equatorial J2000 state vector to ecliptic cometary elements (the format used by JPL SBDB)

    Parameters
    ----------
    cartesian_state : np.ndarray
        Cartesian state vector (SSB J2000)
    epoch : float
        Epoch in s since J2000

    Returns
    -------
    np.ndarray
        Ecliptic cometary elements as
        e: eccentricity
        q: Perihelion distance (AU)
        tp: Time of closest pericenter passage (JD)
        om: RAAN (deg)
        w: Argument of periapsis (deg)
        i: Inclination (deg)
    """
    # Translate to heliocentric
    sun_state = spice.get_body_cartesian_state_at_epoch(
        'Sun',
        'SSB',
        'J2000',
        'NONE',
        epoch
    )
    cartesian_state = cartesian_state - sun_state

    # Rotate state vector to ecliptic frame
    rotate_eq_to_ec = lambda state: np.concatenate((j2000_to_eclipj2000() @ state[:3], j2000_to_eclipj2000() @ state[3:]))
    state_ecliptic = rotate_eq_to_ec(cartesian_state)

    # Compute cometary elements
    a, e, i, w, om, nu = cartesian_to_keplerian(state_ecliptic, MU)
    q = a * (1 - e) / ASTRONOMICAL_UNIT # Pericenter distance in AU
    ma = true_to_mean_anomaly(e, nu)
    dt = delta_mean_anomaly_to_elapsed_time(ma,MU,a) # Seconds
    tp = seconds_since_epoch_to_julian_day(epoch - dt) # Time of closest pericenter passage in Julian days
    om = np.rad2deg(om)
    w  = np.rad2deg(w)
    i = np.rad2deg(i)

    return np.array((e, q, tp, om, w, i))

def state_cometary_to_cart(cometary_elements: np.ndarray, epoch: float) -> np.ndarray:
    """
    Convert ecliptic cometary elements (the format used by JPL SBDB) to Cartesian equatorial J2000 state vector.
    Inverse of state_cart_to_cometary.

    Parameters
    ----------
    cometary_elements : np.ndarray
        Ecliptic cometary elements as (e, q [AU], tp [JD], om [deg], w [deg], i [deg])
    epoch : float
        Epoch in s since J2000

    Returns
    -------
    np.ndarray
        Cartesian state vector (SSB J2000)
    """
    e, q, tp, om, w, i = cometary_elements

    # Compute Kepler elements
    a = q * ASTRONOMICAL_UNIT / (1 - e) # Semi-major axis in m
    dt = epoch - julian_day_to_seconds_since_epoch(tp) # Time since pericenter passage in s
    ma = elapsed_time_to_delta_mean_anomaly(dt, MU, a)
    nu = mean_to_true_anomaly(e, ma)
    kepler_elements = np.array((a, e, np.deg2rad(i), np.deg2rad(w), np.deg2rad(om), nu))
    state_ecliptic = keplerian_to_cartesian(kepler_elements, MU)

    # Rotate state vector to equatorial frame
    rotate_ec_to_eq = lambda state: np.concatenate((j2000_to_eclipj2000().T @ state[:3], j2000_to_eclipj2000().T @ state[3:]))
    state_helio = rotate_ec_to_eq(state_ecliptic)

    # Translate to SSB
    sun_state = spice.get_body_cartesian_state_at_epoch(
        'Sun',
        'SSB',
        'J2000',
        'NONE',
        epoch
    )

    return state_helio + sun_state

def covariance_cart_to_cometary(
        covariance:np.ndarray,
        cartesian_state:np.ndarray,
        epoch:float
) -> np.ndarray:
    """
    Convert parameter covariance matrix from cartesian J2000 equatorial elements to ecliptic cometary elements

    Parameters
    ----------
    covariance : np.ndarray
        Covariance matrix (cartesian J2000 SSB)
    cartesian_state : np.ndarray
        Cartesian state vector (SSB J2000)
    epoch : float
        Epoch in s since J2000

    Returns
    -------
    np.ndarray
        Covariance matrix in cometary elements
    """
    # Compute Jacobian d(jpl_elems)/d(cart_elems) with central differences
    # Step size scales with norm of position/velocity, so components close to zero still get a proper step
    step_scale = np.repeat([np.linalg.norm(cartesian_state[:3]), np.linalg.norm(cartesian_state[3:])], 3)
    jacobian = []

    for i in range(6):
        # Perturb original cartesian state
        h = 1e-6 * step_scale[i]  # Finite-difference step size
        cartesian_state_plus = np.array(cartesian_state, dtype=float)
        cartesian_state_min = np.array(cartesian_state, dtype=float)
        cartesian_state_plus[i] += h  # f(x+h)
        cartesian_state_min[i] -= h  # f(x-h)

        # Get cometary elements from Cartesian states
        jpl_elems_plus = state_cart_to_cometary(cartesian_state_plus, epoch)
        jpl_elems_min = state_cart_to_cometary(cartesian_state_min, epoch)
        partial = (jpl_elems_plus - jpl_elems_min) / (2 * h)

        jacobian.append(partial)

    jacobian = np.column_stack(jacobian)

    # Compute new covariance as C_B = J C_A J^T
    covariance_jpl_elems = jacobian @ covariance @ jacobian.T

    return covariance_jpl_elems

def covariance_cometary_to_cart(
        covariance:np.ndarray,
        cometary_elements:np.ndarray,
        epoch:float
) -> np.ndarray:
    """
    Convert parameter covariance matrix from ecliptic cometary elements (the format used by JPL SBDB)
    to cartesian J2000 equatorial elements. Inverse of covariance_cart_to_cometary.

    Parameters
    ----------
    covariance : np.ndarray
        Covariance matrix in cometary elements, ordered (e, q [AU], tp [JD], om [deg], w [deg], i [deg])
    cometary_elements : np.ndarray
        Ecliptic cometary elements as (e, q [AU], tp [JD], om [deg], w [deg], i [deg])
    epoch : float
        Epoch in s since J2000

    Returns
    -------
    np.ndarray
        Covariance matrix (cartesian J2000 SSB, in m and m/s)
    """
    # Compute Jacobian d(cart_elems)/d(jpl_elems) with central differences
    # (forward differences are too inaccurate for tp, which is a large number in JD)
    jacobian = []

    for i in range(6):
        # Perturb original cometary elements (fall back to absolute step for elements close to zero, e.g. angles)
        h = 1e-7 * max(abs(cometary_elements[i]), 1.0)  # Finite-difference step size
        cometary_elements_plus = np.array(cometary_elements, dtype=float)
        cometary_elements_min = np.array(cometary_elements, dtype=float)
        cometary_elements_plus[i] += h  # f(x+h)
        cometary_elements_min[i] -= h  # f(x-h)

        # Get Cartesian states from cometary elements
        cartesian_state_plus = state_cometary_to_cart(cometary_elements_plus, epoch)
        cartesian_state_min = state_cometary_to_cart(cometary_elements_min, epoch)
        partial = (cartesian_state_plus - cartesian_state_min) / (2 * h)

        jacobian.append(partial)

    jacobian = np.column_stack(jacobian)

    # Compute new covariance as C_B = J C_A J^T
    covariance_cartesian = jacobian @ covariance @ jacobian.T

    return covariance_cartesian

def interpolate_state_history(state_history:np.ndarray | dict,
                              epochs_output: list | np.ndarray,
                              order:int = 10,
                              allow_boundary_interpolation: bool = False,):
    """
    Interpolate state history using Lagrange interpolation.

    Parameters
    ----------
    state_history : dict
        State history
    epochs_output : list | np.ndarray
        Times to output
    order : int
        Order of interpolation

    Returns
    -------
    dict
        Interpolated state history
    """
    # Get lagrange interpolator settings
    if allow_boundary_interpolation:
        boundary_handling = LagrangeInterpolatorBoundaryHandling.lagrange_cubic_spline_boundary_interpolation
    else:
        boundary_handling = LagrangeInterpolatorBoundaryHandling.lagrange_no_boundary_interpolation
    interpolation_settings = lagrange_interpolation(
        order,
        boundary_interpolation=BoundaryInterpolationType.throw_exception_at_boundary,
        lagrange_boundary_handling=boundary_handling
    )
    interpolator = create_one_dimensional_vector_interpolator(state_history, interpolation_settings)
    states_interpolated = {t: interpolator.interpolate(t) for t in epochs_output}

    return states_interpolated

def interpolate_state_history_arrays(state_history: np.ndarray,
                                     epochs_output: list | np.ndarray,
                                     order:int = 10,
                                     allow_boundary_interpolation: bool = False,):
    """
    Interpolate state history where state histories are arrays using Lagrange interpolation

    Parameters
    ----------
    state_history : np.ndarray
        State history as array
    epochs_output : list | np.ndarray
        Times to output
    order : int
        Order of interpolation

    Returns
    -------
    np.ndarray
        Interpolated state history
    """
    epochs = state_history[:, 0]
    states = state_history[:, 1:]
    state_history = {epoch: state for epoch, state in zip(epochs, states)}

    interpolated_states = interpolate_state_history(state_history, epochs_output, order, allow_boundary_interpolation)

    return result2array(interpolated_states)


def interpolate_scalar(
        scalar_array: np.ndarray,
        output_points: np.ndarray,
        order: int = 8,
        allow_boundary_interpolation: bool = False,
) -> np.ndarray:
    """
    Interpolate scalar array using Lagrange interpolation.

    Parameters
    ----------
    scalar_array : np.ndarray
        Nx2 array with the first column the independent variable
    output_points
    order
    allow_boundary_interpolation

    Returns
    -------
    np.ndarray
    """
    assert scalar_array.shape[1] == 2

    data = {k: v for k, v in zip(scalar_array[:,0], scalar_array[:,1])}
    if allow_boundary_interpolation:
        boundary_handling = LagrangeInterpolatorBoundaryHandling.lagrange_cubic_spline_boundary_interpolation
    else:
        boundary_handling = LagrangeInterpolatorBoundaryHandling.lagrange_no_boundary_interpolation
    interpolation_settings = lagrange_interpolation(
        order,
        boundary_interpolation=BoundaryInterpolationType.throw_exception_at_boundary,
        lagrange_boundary_handling=boundary_handling
    )
    interpolator = create_one_dimensional_scalar_interpolator(data, interpolation_settings)
    interpolated_data = [(k, interpolator.interpolate(k)) for k in output_points]

    return np.vstack(interpolated_data)



def translate_state_history(state_history, body):
    """
    Translation of state history to some new reference frame centered on body

    Args:
        state_history (np.ndarray): State history WRT SSB (epochs, x,y,z,vx,vy,vz)
        body (str): Body name which state should be retrieved wrt to

    Returns:
        np.ndarray: Translated state history
    """
    # Retrieve body ephemeris and translate state history
    epochs = state_history[:, 0]
    body_ephemeris = np.array([spice.get_body_cartesian_state_at_epoch(body,'SSB','J2000','NONE',t) for t in epochs])
    state_history_translated = state_history.copy()
    state_history_translated[:, 1:] -= body_ephemeris

    return state_history_translated

def rms(residuals:np.ndarray):
    """Calculate root-mean square of residuals"""
    if residuals.ndim > 1:
        raise ValueError('Residuals array has more than 1 dimension')

    return np.sqrt(np.mean(np.square(residuals)))


def reduced_chi2(residuals_array,
                 weight_matrix,
                 number_of_obs,
                 dof = 6):
    """
    Get reduced chi^2 statistic

    Args:
        residuals_array (np.ndarray): RA/DEC residuals as [t, dRA, dDEC]
        weight_matrix (np.ndarray): Weight matrix used in estimation (MUST INCLUDE ZEROED ROWS/COLUMNS FOR OUTLIERS)
        number_of_obs (int): Number of observations accepted into the fit
        dof (float): Degrees of freedom (default = 6)

    Returns:
        float: reduced chi^2 statistic
    """
    assert residuals_array.shape[1] == 3

    residual_flattened = residuals_array[:, 1:].flatten() # Ordered RA,DEC, RA, DEC etc.
    nu = 2 * number_of_obs - dof

    return residual_flattened.T @ weight_matrix @ residual_flattened / nu

def epochs_to_years(epochs: float| np.ndarray):
    """Convert epochs since J2000 to years for plotting"""
    return epochs / (365.25 * 86400) + 2000


def get_position_diff_for_plots(
        state_history1: np.ndarray,
        state_history2: np.ndarray,
) -> pd.DataFrame:
    """Compute RSW  position differences and return in a dataframe ready for plotting"""
    assert np.array_equal(state_history1[:,0], state_history2[:,0])
    epochs = epochs_to_years(state_history1[:,0])

    rotation_matrices = [inertial_to_rsw_rotation_matrix(state) for state in state_history1[:,1:]]

    points_to_plot = []

    for i in range(len(epochs)):
        mat = rotation_matrices[i]
        position_diff = state_history2[i,1:4] - state_history1[i,1:4]
        rsw_diff = mat @ position_diff

        for diff, component in zip(rsw_diff, ('Radial', 'Along-track', 'Cross-track')):
            points_to_plot.append(
                {
                    'epochs': epochs[i],
                    'diff': diff,
                    'component': component,
                }
            )

    return pd.DataFrame(points_to_plot)



