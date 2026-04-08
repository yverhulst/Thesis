
# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.data.sbdb import SBDBquery
from tudatpy.estimation.observations_setup.observations_simulation_settings import create_observation_simulators, tabulated_simulation_settings
from tudatpy.estimation.observations_setup.observations_wrapper import simulate_observations
from tudatpy.estimation.observations import compute_residuals_and_dependent_variables
from tudatpy.estimation.observations.observations_processing import observation_parser
from tudatpy.estimation.observable_models_setup import links
import numpy as np
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from plotters import *
from tudatpy.astro.time_representation import DateTime
from gaia_astrometric_data import GaiaQuery, radec_to_alac

RAD_TO_ARCSEC = 206264.8

# SPICE KERNELS
spice.load_standard_kernels()


def pre_fit_analysis(asteroid_list: list,
                      start_date: datetime = datetime(2000, 1, 1),
                      end_date: datetime = datetime(2025, 1, 1),
                      apply_pcb_correction: bool = False,
                      write_results_to_file:bool=False):
    """
    Calculate residuals wrt simulated observations from Horizons orbit

    :param asteroid_number:
    :param start_date:
    :param end_date:
    :param apply_pcb_correction:
    :return:
    """
    # Basics
    time_buffer = 31 * 86400 # 1 month
    global_frame_origin = 'SSB'
    global_frame_orientation = 'J2000'

    # Load data
    gaia_batch = GaiaQuery()
    gaia_batch.retrieve_data(asteroid_list)
    gaia_batch.filter(start_date, end_date)
    gaia_batch.summary()
    print('Observations loaded...')

    epoch_start_nobuffer = gaia_batch.epoch_start
    epoch_end_nobuffer = gaia_batch.epoch_end
    epoch_start_buffer = epoch_start_nobuffer - time_buffer # Time buffer for interpolation of observation simulators
    epoch_end_buffer = epoch_end_nobuffer + time_buffer

    # Create Gaia ephemeris from Gaia tables
    gaia_ephemeris_settings = gaia_batch.get_gaia_ephemeris()
    print('Ephemeris created...')

    # All major planets and sun
    bodies_to_create = [
        'Sun',
        'Mercury',
        'Venus',
        'Earth',
        'Moon',
        'Mars',
        'Jupiter',
        'Saturn',
        'Uranus',
        'Neptune',
    ]

    body_settings = environment_setup.get_default_body_settings(
        bodies_to_create, global_frame_origin, global_frame_orientation
    )

    # Add Gaia satellite to the body settings
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_ephemeris_settings

    # Add individual asteroids
    horizons_step_size = int(24 * 60)  # 24 hours
    for asteroid_number in asteroid_list:
        print(f'Retrieving asteroid ephemeris for {asteroid_number}')
        body_settings.add_empty_settings(str(asteroid_number))
        query = HorizonsQuery(
            query_id=f'{asteroid_number};',
            location='@SSB',
            epoch_start=epoch_start_buffer,
            epoch_end=epoch_end_buffer,
            epoch_step=f"{horizons_step_size}m",
            extended_query=True
        )
        asteroid_ephemeris = query.create_ephemeris_tabulated(
            frame_origin=global_frame_origin,
            frame_orientation=global_frame_orientation
        )
        body_settings.get(str(asteroid_number)).ephemeris_settings = asteroid_ephemeris

    bodies = environment_setup.create_system_of_bodies(body_settings)

    # Retrieve observation collection
    observation_collection = gaia_batch.to_tudat(bodies=bodies, apply_pcb_correction=apply_pcb_correction)

    # Observation model settings, must match the types and links in observation collection
    observation_settings_list = []
    link_list = list(  # Get the link definitions
        observation_collection.get_link_definitions_for_observables(
            observable_type=observable_models_setup.model_settings.angular_position_type
        )
    )

    for link in link_list:
        observation_settings_list.append(
            observable_models_setup.model_settings.angular_position(link, bias_settings=None)
        )

    # Simulator has observation models, defining type and link ends
    observation_simulators = create_observation_simulators(
        observation_settings_list, bodies  # Custom simulator uses ephemerides from bodies
    )

    # Compute residuals and store in observation_collection
    compute_residuals_and_dependent_variables(
        observation_collection,
        observation_simulators,
        bodies
    )
    print('Computed residuals')

    # Loop through all asteroids in the list
    full_obs_table = gaia_batch.observation_table
    residuals_per_asteroid = []

    for asteroid_number in asteroid_list:
        # Get table of observations for current asteroid
        obs_table = full_obs_table.query('number_mp == @asteroid_number')

        # Extract times and residuals for current asteroid
        parser = observation_parser(str(asteroid_number))
        times = observation_collection.get_concatenated_observation_times(parser)
        assert np.array_equal(
            obs_table['epoch'].to_numpy(), np.array(times)
        ), 'Times in observation collection and table do not match'
        residuals = observation_collection.get_concatenated_residuals(parser)

        # Store in lists
        residuals_per_asteroid.append(residuals)

    if write_results_to_file:

        pass

    return residuals_per_asteroid, full_obs_table

# Define list of asteroids
asteroid_list = list(range(1000,1150))

# Perform pre-fit analysis
residual_list, observation_table = pre_fit_analysis(
    asteroid_list
)


# Plot AL/AC residuals
fig, axs = plt.subplots(1, 2)

residuals_alac_list = []
for ii in range(len(asteroid_list)):

    asteroid = asteroid_list[ii]
    temp = observation_table.query('number_mp == @asteroid') # Observation table for current asteroid
    residuals = residual_list[ii]
    residuals_alac = []

    # Loop over all observations
    for jj in range(len(temp)):

        residual = residuals[[(2 * jj), (2 * jj + 1)]] # Residuals are orded as RA,DEC,RA,DEC
        residual[0] *= np.cos(temp['dec'].iloc[jj]) # RA needs to be scaled by cos Dec for transformation

        rotation_matrix = temp['rotation_matrix'].iloc[jj]

        residual_alac = rotation_matrix @ residual

        residuals_alac.append(residual_alac)

    residuals_alac = np.concatenate(residuals_alac) * RAD_TO_ARCSEC
    residuals_al = residuals_alac[::2]
    residuals_ac = residuals_alac[1::2]

    plot_residual_histogram(residuals_al, ax = axs[0])
    plot_residual_histogram(residuals_ac, ax = axs[1])

plt.show()













