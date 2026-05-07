"""
Functions to correct observations by biases
"""
import numpy as np
import pandas as pd
from soupsieve.util import lower
from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.constants import SPEED_OF_LIGHT

def photocenter_offset_spherical(table: pd.DataFrame, ):
    """
    Estimate the photocenter offset assuming a spherical shape with isotropic scattering properties.
    State vectors to calculate the solar phase angle are retrieved from JPL Horizons

    :table: DataFrame containing the astrometry for one object only
    :return:
    """
    cot = lambda x: np.cos(x) / np.sin(x)

    # Retrieve asteroid diameter from SBDB
    mpc_number = table['number_mp'].iloc[0]
    sbdb = SBDBquery(mpc_number)

    # Get the diameter straight from SBDB
    try:
        diameter = sbdb.diameter # Meters
    # Calculate from magnitude if not available
    except ValueError:
        try:
            magnitude_absolute = sbdb.query['phys_par']['H']
            diameter = 1329000 / np.sqrt(0.125) * 10 ** (-0.2 * magnitude_absolute) # Meters
        # Assume diameter of zero (no offset)
        except ValueError:
            diameter = 0
            print(f'No diameter for object {mpc_number}')

    # Retrieve asteroid state once per transit from Horizons
    table_transit_only = table.drop_duplicates(subset=['transit_id'])

    horizons_query = HorizonsQuery(
        query_id=f'{mpc_number};',
        location=f'@SSB',  # Should be WRT sun, but difference probably small
        epoch_list=table_transit_only['epoch'].to_list(),  # Strictly speaking, you need times at emission
        extended_query=True
    )
    asteroid_ephemeris = horizons_query.cartesian(frame_orientation='J2000')  # aberrations?
    asteroid_ssb = asteroid_ephemeris[:, 1:4]  # Get cartesian position

    # Gaia barycentric states
    gaia_ssb = table_transit_only[['x_gaia', 'y_gaia', 'z_gaia']].to_numpy()  # Should be heliocentric

    # Get gaia centric asteroid states
    asteroid_gaia_centric = asteroid_ssb - gaia_ssb # Columns X, Y, Z
    asteroid_gaia_centric_unit = asteroid_gaia_centric / ( # \rho hat
        np.linalg.norm(asteroid_gaia_centric, axis=1).reshape(-1, 1))
    asteroid_ssb_unit = asteroid_ssb / np.linalg.norm(asteroid_ssb, axis=1).reshape(-1, 1) # \r hat

    # Loop over observations at the transit level
    ra_offset_list = []
    dec_offset_list = []

    for ii in range(len(table_transit_only)):
        # Calculate solar phase angle for current observations time
        solar_phase_angle = np.arccos(
            np.dot(asteroid_gaia_centric_unit[ii], asteroid_ssb_unit[ii])
        )

        # Calculate offset vector
        upper = 2 * (np.sin(solar_phase_angle) + (np.pi - solar_phase_angle) * np.cos(solar_phase_angle))
        lower = 3 * np.pi * (
                    cot(solar_phase_angle / 2) - np.sin(solar_phase_angle / 2) * np.log(cot(solar_phase_angle / 4)))
        offset_norm = diameter / 2 * upper / lower # D_L-S in paper

        offset_dir = - (asteroid_ssb_unit[ii] - np.dot(asteroid_ssb_unit[ii], asteroid_gaia_centric_unit[ii])
                        * asteroid_gaia_centric_unit[ii]) / np.sin(solar_phase_angle)
        offset_vec = offset_norm / np.linalg.norm(asteroid_gaia_centric[ii]) * offset_dir

        # Calculate corrections
        ra, dec = table_transit_only.iloc[ii][['ra', 'dec']]
        dir_ra = np.array([-np.sin(ra), np.cos(ra), 0])
        dir_dec = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])

        ra_offset = np.dot(offset_vec, dir_ra)
        dec_offset = np.dot(offset_vec, dir_dec)

        # Retrieve number of observations in the transit to create offset vectors
        transit_id = table_transit_only['transit_id'].iloc[ii]
        transit_length = len(table[table['transit_id'] == transit_id])

        ra_offset_list.extend([ra_offset] * transit_length)
        dec_offset_list.extend([dec_offset] * transit_length)

    return np.column_stack((ra_offset_list, dec_offset_list))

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













