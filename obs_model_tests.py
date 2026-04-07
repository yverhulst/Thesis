
# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.data.sbdb import SBDBquery
from tudatpy.estimation.observations_setup.observations_simulation_settings import create_observation_simulators, tabulated_simulation_settings
from tudatpy.estimation.observations_setup.observations_wrapper import simulate_observations
from tudatpy.estimation.observations import compute_residuals_and_dependent_variables

# other useful modules
import numpy as np
from datetime import datetime
import pandas as pd

import matplotlib.pyplot as plt
from tudatpy.astro import time_representation
from tudatpy.astro.time_representation import DateTime


from gaia_astrometric_data import GaiaQuery
rad_to_arcsec = 206264.8

# SPICE KERNELS
spice.load_standard_kernels()

def residuals_to_focal_plane_coords(observation_table: pd.DataFrame,
                                    residual_vector: np.ndarray)->np.ndarray:
    """
    Rotate RA/DEC residuals to along-scan (AL)/across-scan (AC)

    :param gaia_obj: GaiaQuery object to retrieve observations
    :param residual_vector: Residual vector in ra/dec
    :param mpc_number: MPC number of object
    :return:
    """
    # Retrieve position scan angles from observation table
#    table_mp = observation_table.query('number_mp == @mpc_number')
    position_angles = observation_table['position_angle_scan'].to_numpy()
    declinations = observation_table['dec'].to_numpy()

    residual_vector_focal_plane = []
    for ii in range(len(position_angles)):

        pa = position_angles[ii]
        # Rotation matrix for single (RA/DEC) observation
        rotation_matrix = np.array([[np.sin(pa), np.cos(pa)],
                                    [np.cos(pa), -np.sin(pa)]]) # Note: different from Gaia definition
        residual_radec = residual_vector[[2*ii, 2*ii+1]] * np.array([np.cos(declinations[ii]), 1])
        residual_focal_plane = rotation_matrix @ residual_radec
        residual_vector_focal_plane.append(residual_focal_plane)

    residual_vector_focal_plane = np.concatenate(residual_vector_focal_plane)

    return residual_vector_focal_plane



def residuals_from_horizons_orbit(asteroid_number:int,
                                  start_date: datetime,
                                  end_date: datetime,
                                  apply_pcb_correction: bool,
                                  write_results_to_file:bool):
    """
    Calculate residuals wrt simulated observations from Horizons orbit

    :param asteroid_number:
    :param start_date:
    :param end_date:
    :param apply_pcb_correction:
    :return:
    """
    time_buffer = 31 * 86400
    global_frame_origin = 'SSB'
    global_frame_orientation = 'J2000'

    # Load data
    gaia_data = GaiaQuery()
    gaia_data.retrieve_data([asteroid_number])
    gaia_data.filter(start_date, end_date)
    observation_table = gaia_data.observation_table
    print(observation_table['ra_error_random'])
    epoch_start_nobuffer = gaia_data.epoch_start
    epoch_end_nobuffer = gaia_data.epoch_end
    epoch_start_buffer = epoch_start_nobuffer - time_buffer
    epoch_end_buffer = epoch_end_nobuffer + time_buffer

    # Create Gaia ephemeris from Gaia tables
    gaia_ephemeris_settings = gaia_data.get_gaia_ephemeris()

    # All major planets and sun
    bodies_to_create = [
        'Sun',
        'Mercury',
        'Venus',
        'Earth',
        'Mars',
        'Jupiter',
        'Saturn',
        'Uranus',
        'Neptune',
    ]

    body_settings = environment_setup.get_default_body_settings(
        bodies_to_create, global_frame_origin, global_frame_orientation
    )

    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_ephemeris_settings

    # Add asteroid ephemeris
    body_settings.add_empty_settings(str(asteroid_number))
    step_size = int(12 * 60)  # 12 hours
    hq = HorizonsQuery(
        query_id=f'{asteroid_number};',
        location='@SSB',
        epoch_start=epoch_start_buffer,
        epoch_end=epoch_end_buffer,
        epoch_step=f"{step_size}m",
        extended_query=True
    )
    asteroid_ephemeris = hq.create_ephemeris_tabulated(
        frame_origin=global_frame_origin,
        frame_orientation=global_frame_orientation
    )
    body_settings.get(str(asteroid_number)).ephemeris_settings = asteroid_ephemeris

    bodies = environment_setup.create_system_of_bodies(body_settings)

    # Retrieve observation collection
    observation_collection = (gaia_data.to_tudat(bodies=bodies, apply_pcb_correction=apply_pcb_correction))

    # Observation model settings
    observation_settings_list = []
    link_list = list(  # Get the link definitions
        observation_collection.get_link_definitions_for_observables(
            observable_type=observable_models_setup.model_settings.angular_position_type
        )
    )

    light_time_correction_settings = observable_models_setup.light_time_corrections.approximated_second_order_relativistic_light_time_correction(
        ['Sun'])

    for link in link_list:
        observation_settings_list.append(
            observable_models_setup.model_settings.angular_position(link, bias_settings=None,
                                                                    light_time_correction_settings=[
                                                                        light_time_correction_settings])
        )

    # Simulator has observation models, defining type and link ends
    observation_simulators = create_observation_simulators(
        observation_settings_list, bodies  # Custom simulator uses ephemerides from bodies
    )

    compute_residuals_and_dependent_variables(
        observation_collection,
        observation_simulators,
        bodies
    )

    if write_results_to_file:

        pass


    return (observation_collection,
        observation_table)


def plot_residuals(observation_collection,
                   observation_table):
    """
    Plot residuals in AL/AC and RA/DEC
    :return:
    """
    residual_times = np.array(observation_collection.concatenated_times) / (86400*365.25) + 2000

    fig, axs = plt.subplots(1, 2)
    ax1, ax2 = axs

    residual_vector = observation_collection.get_concatenated_residuals()
    residual_vector_fp = residuals_to_focal_plane_coords(observation_table,
                                                         residual_vector)

    ax1.scatter(residual_times[::2],
                residual_vector[::2] * rad_to_arcsec,
                marker='+',
                s=60,
                label='RA')
    ax1.scatter(residual_times[1::2],
                residual_vector[1::2] * rad_to_arcsec,
                marker='+',
                s=60,
                label='DEC')
    ax2.scatter(residual_times[::2],
                residual_vector_fp[::2] * rad_to_arcsec,
                marker='+',
                s=60,
                label='AL')
    ax2.scatter(residual_times[1::2],
                residual_vector_fp[1::2] * rad_to_arcsec,
                marker='+',
                s=60,
                label='AC')
    for ax in axs:
        ax.legend()
        ax.grid()
        ax.set_xlabel('Time (yr)')
        ax.set_ylabel('Residual [arcsec]')

    ax1.set_title('Residuals RA/DEC')
    ax2.set_title('Residuals AL/AC')

    plt.show()


def plot_normalized_residuals(observation_collection,
                              observation_table,):
    """
    Plot residuals normalized by the uncertainties in AL/AC direction

    :param observation_collection:
    :param observation_table:
    :return:
    """
    # Retrieve uncertainties (currently in MAS)
    uncertainties = observation_table.loc[:, ['ra_error_random', 'dec_error_random']].to_numpy() +\
        observation_table.loc[:, ['ra_error_systematic', 'dec_error_systematic']].to_numpy() # MAS

    # Remove cos delta factor and convert back to radians
    uncertainties[:, 0] /= np.cos(observation_table.loc[:, 'dec'].to_numpy())
    uncertainties = uncertainties / (1000 * rad_to_arcsec) # in Radians
    uncertainties = np.ravel(uncertainties) # RA, DEC, RA, DEC etc.

    uncertainties_fp = residuals_to_focal_plane_coords(observation_table,
                                                       residual_vector=uncertainties)

    fig, axs = plt.subplots(1, 2)
    ax1, ax2 = axs

    residual_vector = observation_collection.get_concatenated_residuals()
    residual_vector_fp = residuals_to_focal_plane_coords(observation_table,
                                                         residual_vector)

    residual_vector_fp /= uncertainties_fp

    residual_times = observation_collection.concatenated_times

    ax1.hist(residual_vector_fp[::2], bins=400)
    ax2.hist(residual_vector_fp[1::2], bins=400)

    for ax in axs:
        ax.legend()
        ax.grid()
        ax.set_xlabel('Residual ratio')
        ax.set_ylabel('Frequency')

    ax1.set_title('Along scan')
    ax2.set_title('Across scan')

    plt.show()


obs_collection, obs_table = residuals_from_horizons_orbit(779,
                                                          datetime(2015, 1, 1),
                                                          datetime(2020, 1, 1),
                                                          True,
                                                          False)

plot_normalized_residuals(obs_collection, obs_table)








