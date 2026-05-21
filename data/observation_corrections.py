"""
Functions to correct observations by biases
"""
import numpy as np
import pandas as pd
from tudatpy.data.sbdb import SBDBquery
from tudatpy.constants import SPEED_OF_LIGHT

def _retrieve_asteroid_diameter(mpc_number):
    """
    Retrieve asteroid diameter from JPL SBDB

    Args:
        mpc_number (int): MPC number of asteroid:

    Returns:
        float: Diameter in meters
    """
    # Query SBDB
    sbdb = SBDBquery(mpc_number)

    # Option 1: diameter is in SBDB
    try:
        diameter = sbdb.diameter  # Meters

    except ValueError:

        # Option 2: approximate from H magnitude
        try:
            magnitude_absolute = sbdb.query['phys_par']['H']
            diameter = 1329000 / np.sqrt(0.125) * 10 ** (-0.2 * magnitude_absolute)  # Meters

        except ValueError: # Assume zero diameter if no data available
            diameter = 0
            print(f'No diameter for object {mpc_number}')

    return diameter


def _calculate_offset_fraction_spherical(solar_phase_angle):
    """
    Calculate photocenter offset fraction of the asteroid radius for the spherical case

    Eq. 2 from Fuentes-Munoz et al. (2024)

    Args:
        solar_phase_angle (float): Solar phase angle in rad

    Returns:
        float: Photocenter offset fraction
    """
    cot = lambda x: np.cos(x) / np.sin(x)
    num = 2 * (np.sin(solar_phase_angle) + (np.pi - solar_phase_angle) * np.cos(solar_phase_angle))
    denom = 3 * np.pi * (
            cot(solar_phase_angle / 2) - np.sin(solar_phase_angle / 2) * np.log(cot(solar_phase_angle / 4)))
    return num / denom

def _calculate_offset_vector_spherical(asteroid_wrt_gaia: np.ndarray,
                                       asteroid_wrt_sun: np.ndarray,
                                       diameter: float) -> tuple:
    """
    Calculate the photocenter offset vector in plane-of-sky

    Args:
        asteroid_wrt_gaia (np.ndarray): Vector of asteroid wrt. Gaia (vector \rho)
        asteroid_wrt_sun (np.ndarray): Vector of asteroid wrt. sun (vector r)
        diameter (float): Diameter in meters

    Returns:
        np.ndarray: Photocenter offset vector in plane-of-sky
        float: Solar phase angle in rad
    """
    unit = lambda vec: vec / np.linalg.norm(vec)
    asteroid_wrt_gaia_unit = unit(asteroid_wrt_gaia)  # rho_hat
    asteroid_wrt_sun_unit = unit(asteroid_wrt_sun)  # r_hat
    asteroid_wrt_gaia_dist = np.linalg.norm(asteroid_wrt_gaia)

    solar_phase_angle = np.arccos(
        np.dot(asteroid_wrt_gaia_unit, asteroid_wrt_sun_unit)
    )
    offset_frac = _calculate_offset_fraction_spherical(solar_phase_angle) # D_L-S/R
    offset_norm = diameter / 2 * offset_frac  # D_L-S

    offset_dir = - (asteroid_wrt_sun_unit - np.dot(asteroid_wrt_sun_unit, asteroid_wrt_gaia_unit)
                    * asteroid_wrt_gaia_unit) / np.sin(solar_phase_angle)
    offset_vec = offset_norm / asteroid_wrt_gaia_dist * offset_dir  # vector t

    return offset_vec, solar_phase_angle

def _offset_vector_to_corrections(offset_vec: np.ndarray,
                                       ra: float,
                                       dec: float):
    """
    Convert plane-of-sky offset vector to corrections in right ascension and declination.
    Corrections are to be added to the observations

    Args:
        offset_vec (np.ndarray): Offset vector in plane-of-sky (vector t)
        ra: Right ascension (rad)
        dec: Declination (rad)

    Returns:
        float: correction in right ascension
        float: correction in declination
    """
    # Directions of increasing right ascensions and declination
    dir_ra = np.array([-np.sin(ra), np.cos(ra), 0])
    dir_dec = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])

    # Corrections are negative since they are subtracted from the true observations
    ra_corr = -np.dot(offset_vec, dir_ra) / np.cos(dec)  # RA offset is \Delta RA * cos(DEC)
    dec_corr = -np.dot(offset_vec, dir_dec)

    return ra_corr, dec_corr


def photocenter_offset_spherical(mpc_number: int,
                                 table: pd.DataFrame,
                                 bodies):
    """
    Estimate the photocenter offset assuming a spherical shape with isotropic scattering properties.

    Args:
        mpc_number (int): MPC number of asteroid to calculate corrections for
        table (pd.DataFrame): observation table dataframe containing observations for mpc_number
        bodies (SystemOfBodies): bodies object which contains Gaia, asteroid and solar ephemeris
    """
    unit = lambda vec: vec / np.linalg.norm(vec)

    # Get asteroid diameter
    diameter = _retrieve_asteroid_diameter(mpc_number)

    # Take one observation per transit as geometry is approx constant over 39 sec
    table_reduced = table[table['number_mp'] == mpc_number].drop_duplicates(subset='transit_id', ignore_index=True)

    # Retrieve heliocentric positions of asteroid and Gaia (errors due to light travel time are neglected)
    asteroid_ephemeris = bodies.get(str(mpc_number)).ephemeris # WRT SSB
    sun_ephemeris = bodies.get('Sun').ephemeris # WRT SSB
    asteroid_wrt_sun = [] # Position of asteroid wrt. the sun
    gaia_wrt_sun = []
    for i, row in table_reduced.iterrows():
        asteroid_wrt_sun.append(
            asteroid_ephemeris.cartesian_position(row['epoch']) - sun_ephemeris.cartesian_position(row['epoch'])
        )
        gaia_wrt_sun.append(
            row[['x_gaia', 'y_gaia', 'z_gaia']].to_numpy() - sun_ephemeris.cartesian_position(row['epoch'])
        ) # Note: Gaia positions wrt SSB are from INPOP19a, slightly different SSB than DE441
    asteroid_wrt_sun = np.array(asteroid_wrt_sun)
    gaia_wrt_sun = np.array(gaia_wrt_sun)
    asteroid_wrt_gaia = asteroid_wrt_sun - gaia_wrt_sun

    # Corrections to RA/DEC observations
    ra_corr_list = []
    dec_corr_list = []
    solar_phase_angle_list = [] # Save for post-processing

    # Loop over the unique transit observations
    for i, row in table_reduced.iterrows():

        # Calculate plane-of-sky offset
        offset_vec, solar_phase_angle = _calculate_offset_vector_spherical(
            asteroid_wrt_gaia[i],asteroid_wrt_sun[i],diameter
        )

        # Calculate corrections
        ra_corr, dec_corr = _offset_vector_to_corrections(offset_vec, row['ra'], row['dec'])

        # Apply corrections across all obs in a transit
        transit_id = row['transit_id']
        transit_length = len(table[table['transit_id'] == transit_id])
        ra_corr_list.extend([ra_corr] * transit_length)
        dec_corr_list.extend([dec_corr] * transit_length)
        solar_phase_angle_list.extend([solar_phase_angle] * transit_length)

    return np.column_stack((ra_corr_list, dec_corr_list)), solar_phase_angle_list


def relativistic_light_deflection(table: pd.DataFrame,
                                  bodies,
                                  bodies_to_include: list = ['Sun']):
    """
    Function that calculates offset due to relativistic bending of light around massive bodies.
    Uses pre-loaded ephemerides of asteroids and major bodies to calculate deflection

    :param table: Pandas DataFrame containing observations
    :param bodies: List of bodies names to include. MUST must have pre-loaded ephemerides of asteroids and major bodies

    :return:
    """
    mpc_number = table['number_mp'].iloc[0]
    norm = np.linalg.norm

    ra_corrections = []
    dec_corrections = []

    # Retrieve asteroid ephemeris
    asteroid_ephemeris = bodies.get(str(mpc_number)).ephemeris

    # Loop over observations
    for ii in range(len(table)):
        current_epoch = table['epoch'].iloc[ii]

        # Calculate light-time from observer to asteroid (one iteration)
        gaia_state = table[['x_gaia', 'y_gaia', 'z_gaia']].iloc[ii].to_numpy() # WRT SSB
        light_time_observer_asteroid = np.linalg.norm(
            gaia_state - asteroid_ephemeris.cartesian_position(current_epoch)
        )
        light_time_observer_asteroid /= SPEED_OF_LIGHT

        # Retrieve asteroid state at time of emission
        asteroid_state = asteroid_ephemeris.cartesian_position(current_epoch - light_time_observer_asteroid)

        delta_k_pn_total = [] # Total deflection from all bodies
        # Loop over light-deflecting bodies
        for body in bodies_to_include:

            # Retrieve body environment models
            body_ephemeris = bodies.get(body).ephemeris
            mu_body = bodies.get(body).gravitational_parameter

            # Calculate reference time for light-deflecting body (one iteration)
            light_time_observer_body = np.linalg.norm(
                gaia_state - body_ephemeris.cartesian_position(current_epoch)
            )
            light_time_observer_body /= SPEED_OF_LIGHT

            # Retrieve body state at reference time
            body_state = body_ephemeris.cartesian_position(current_epoch - light_time_observer_body)

            # Define vectors
            r_upper = gaia_state - asteroid_state # R
            r_ea = asteroid_state - body_state
            r_oa = gaia_state - body_state

            # Calculate contribution of deflection from body
            factor = (2 * mu_body)/(SPEED_OF_LIGHT**2)
            num = np.cross(r_upper, np.cross(r_ea, r_oa))
            denom = norm(r_upper) * norm(r_oa) * (norm(r_ea)*norm(r_oa) + np.dot(r_oa, r_ea))
            delta_k_pn = factor * num / denom

            assert delta_k_pn.shape == (3,)
            delta_k_pn_total.append(delta_k_pn)

        # Add contributions from all bodies
        delta_k_pn_total = - np.sum(delta_k_pn_total, axis=0) # 1 x 3 vector
        assert delta_k_pn_total.shape == (3,)

        # Find corrected unit observation vector
        ra_obs, dec_obs = table[['ra', 'dec']].iloc[ii]
        observed_unit_vector = - np.array( # Minus because of Klioner sign convention
            [np.cos(ra_obs)*np.cos(dec_obs), np.sin(ra_obs)*np.cos(dec_obs), np.sin(dec_obs)])
        true_unit_vector = observed_unit_vector - delta_k_pn_total # Vector k
        true_unit_vector = -true_unit_vector/norm(true_unit_vector) # Flip sign again

        # Convert to true RA/DEC observables
        ra_true = np.arctan2(true_unit_vector[1], true_unit_vector[0])
        dec_true = np.arctan2(true_unit_vector[2], np.sqrt(true_unit_vector[0]**2 + true_unit_vector[1]**2))

        # Save differences
        ra_corrections.append(ra_true - ra_obs)
        dec_corrections.append(dec_true - dec_obs)

    return np.column_stack((ra_corrections, dec_corrections))













