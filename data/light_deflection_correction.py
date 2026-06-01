"""
Functions to calculate light deflection corrections to observations
"""
import numpy as np
import pandas as pd
from tudatpy.data.sbdb import SBDBquery
from tudatpy.constants import SPEED_OF_LIGHT

def _calculate_light_deflection(gaia_state,
                                asteroid_state,
                                body_state,
                                mu_body):
    """
    Helper function to calculate post-Newtonian light-bending contribution from one body (\delta k_{pn})
    Returns:

    Args:
        gaia_state (np.ndarray): SSB position of Gaia at time of observation
        asteroid_state (np.ndarray): SSB position of asteroid at time of emission
        body_state (np.ndarray): SSB position of light-deflecting body at reference time
        mu_body (float): Gravitational parameter of body

    Returns:
        np.ndarray: Individual contribution to total light deflection
    """
    norm = np.linalg.norm

    # Define vectors
    r_upper = gaia_state - asteroid_state  # R
    r_ea = asteroid_state - body_state
    r_oa = gaia_state - body_state

    # Calculate contribution of deflection from body
    factor = (2 * mu_body) / (SPEED_OF_LIGHT ** 2)
    num = np.cross(r_upper, np.cross(r_ea, r_oa))
    denom = norm(r_upper) * norm(r_oa) * (norm(r_ea) * norm(r_oa) + np.dot(r_oa, r_ea))
    delta_k_pn = factor * num / denom
    assert delta_k_pn.shape == (3,)

    return delta_k_pn

def _deflection_vector_to_corrections(ra,
                                      dec,
                                      delta_k_pn):
    """
    Helper function to convert the deflection vector \delta k_{pn} to corrections in ra/dec

    Args:
        ra (float): RA in radians
        dec (float): Dec in radians
        delta_k_pn (np.ndarray): light deflection vector

    Returns:
        float: Correction to right ascension
        float: Correction to declination
    """
    unit = lambda vec: vec / np.linalg.norm(vec)

    # Find corrected unit observation vector
    observed_unit_vector = - np.array(  # Minus because of Klioner sign convention
        [np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)])
    true_unit_vector = observed_unit_vector - delta_k_pn  # Vector k
    true_unit_vector = - unit(true_unit_vector)  # Flip sign again

    # Convert asteroid vector to RA/DEC observables
    ra_true = np.arctan2(true_unit_vector[1], true_unit_vector[0])
    dec_true = np.arctan2(true_unit_vector[2], np.sqrt(true_unit_vector[0] ** 2 + true_unit_vector[1] ** 2))
    assert -np.pi <= ra_true <= np.pi
    assert -np.pi/2 <= dec_true <= np.pi/2

    # Get corrections
    ra_corr = ra_true - ra
    dec_corr = dec_true - dec

    return ra_corr, dec_corr

def relativistic_light_deflection(mpc_number,
                                  table: pd.DataFrame,
                                  bodies,
                                  bodies_to_include: list = ['Sun']):
    """
    Function that calculates offset due to relativistic bending of light around massive bodies.
    Uses pre-loaded ephemerides of asteroids and major bodies to calculate deflection

    Args:
        mpc_number (int): Asteroid to calculate corrections for
        table (pd.DataFrame): Observation table that contains asteroids observations
        bodies (SystemOfBodies): Tudat bodies object. Must have all appropriate ephemerides loaded
        bodies_to_include (list): A list of bodies that exert light bending

    Returns:
        np.ndarray: Corrections to RA and DEC, to be added to observations
    """
    table = table[table['number_mp'] == mpc_number]
    table = table.reset_index(drop=True)
    assert table['epoch'].is_monotonic_increasing
    assert not table.empty, 'Observation table contains no observations'

    ra_corrections = []
    dec_corrections = []

    # Retrieve asteroid ephemeris
    asteroid_ephemeris = bodies.get(str(mpc_number)).ephemeris

    # Loop over observations
    for i, row in table.iterrows():
        current_epoch = row['epoch']

        # Calculate light-time from observer to asteroid (one iteration)
        gaia_state = row[['x_gaia', 'y_gaia', 'z_gaia']].to_numpy()
        # NOTE: possible small offset if geocentric ephemeris is used in estimation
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

            delta_k_pn = _calculate_light_deflection(gaia_state, asteroid_state,body_state, mu_body,)
            delta_k_pn_total.append(delta_k_pn)

        # Add contributions from all bodies
        delta_k_pn_total = - np.sum(delta_k_pn_total, axis=0)
        assert delta_k_pn_total.shape == (3,)

        ra_corr, dec_corr = _deflection_vector_to_corrections(row['ra'], row['dec'], delta_k_pn_total)

        # Save differences
        ra_corrections.append(ra_corr)
        dec_corrections.append(dec_corr)

    corrections = np.column_stack((ra_corrections, dec_corrections))
    assert corrections.shape == (len(table),2)
    return corrections













