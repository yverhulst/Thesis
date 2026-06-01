"""
Functions to calculate photocenter corrections to observations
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

    assert diameter >= 0, 'Diameter is negative'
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
    result = num / denom
    assert 0 <= result <= 1
    return result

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
    assert offset_vec.shape == (3,)

    return offset_vec, solar_phase_angle

def _offset_vector_to_corrections(offset_vec: np.ndarray,
                                       ra: float,
                                       dec: float):
    """
    Calculate corrections to observed right ascension and declination values from the offset vector. Note: corrections
    take into account angle wrapping at RA/DEC boundaries.

    Args:
        offset_vec (np.ndarray): Offset vector in plane-of-sky (vector t)
        ra: Right ascension (rad)
        dec: Declination (rad)

    Returns:
        float: correction in right ascension
        float: correction in declination
    """
    unit = lambda vec: vec / np.linalg.norm(vec)
    observed_dir = np.array([np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)])
    # true dir. + offset = observed dir.
    true_dir = observed_dir - offset_vec # Small angle approximation
    true_dir = unit(true_dir)

    ra_true = np.arctan2(true_dir[1], true_dir[0])
    dec_true = np.arctan2(true_dir[2], np.sqrt(true_dir[0] ** 2 + true_dir[1] ** 2))

    ra_corr = ra_true - ra
    dec_corr = dec_true - dec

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

    Returns:
        np.ndarray: RA/DEC corrections to be added to observations
    """
    unit = lambda vec: vec / np.linalg.norm(vec)

    # Get asteroid diameter
    diameter = _retrieve_asteroid_diameter(mpc_number)

    # Take one observation per transit as geometry is approx constant over 39 sec
    table_reduced = table[table['number_mp'] == mpc_number].drop_duplicates(subset='transit_id', ignore_index=True)
    assert table_reduced['epoch'].is_monotonic_increasing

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
        )
        # NOTE: Gaia positions can be slightly off from used ephemeris if geocentric is set to true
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

    corrections = np.column_stack((ra_corr_list, dec_corr_list))
    assert corrections.shape == (np.count_nonzero(table['number_mp'] == mpc_number), 2)
    return np.column_stack((ra_corr_list, dec_corr_list)), solar_phase_angle_list

