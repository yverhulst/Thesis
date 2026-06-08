# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.estimation.observations_setup.observations_simulation_settings import create_observation_simulators
from tudatpy.estimation.observations import compute_residuals_and_dependent_variables
from tudatpy.estimation.observations.observations_processing import observation_parser
import pickle as pkl

# other useful modules
import numpy as np
from datetime import datetime, timedelta

from Code.data.gaia_astrometry import GaiaQuery

# Constants
observation_file_path = 'SsoObservation/'
login_username = 'yverhuls'
login_password = 'YoniThesis1!'

# SPICE KERNELS
spice.load_standard_kernels()

def pre_fit_analysis(mpc_number: int,
                     start_date: datetime = datetime(2000, 1, 1),
                     end_date: datetime = datetime(2025, 1, 1),
                     correct_photocenter: bool = False,
                     light_bending_bodies: list = None,
                     write_to_file : str = None):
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
    gaia_batch.retrieve_data(mpc_number)
    gaia_batch.filter(start_date, end_date)
    gaia_batch.summary()
    print('Observations loaded...')

    # Set start and end epoch
    epoch_start_nobuffer = gaia_batch.epoch_start
    epoch_end_nobuffer = gaia_batch.epoch_end
    epoch_start_buffer = epoch_start_nobuffer - time_buffer # Time buffer for interpolation of observation simulators
    epoch_end_buffer = epoch_end_nobuffer + time_buffer

    # Create Gaia ephemeris from Gaia tables
    gaia_ephemeris_settings = gaia_batch.get_gaia_ephemeris()
    print('Ephemeris created...')

    # All planets, sun and moon in the bodies -> this matters for position of SSB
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
    horizons_step_size = int(12 * 60)  # 24 hours

    print(f'Retrieving asteroid ephemeris ')
    body_settings.add_empty_settings(str(mpc_number))
    query = HorizonsQuery(
        query_id=f'{mpc_number};',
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
    body_settings.get(str(mpc_number)).ephemeris_settings = asteroid_ephemeris

    bodies = environment_setup.create_system_of_bodies(body_settings)

    # Apply correction
    gaia_batch.correct_observations(mpc_number, bodies, light_bending_bodies, correct_photocenter)

    # Retrieve observation collection
    observation_collection = gaia_batch.to_tudat(bodies=bodies)

    # Observation model settings, must match the types and links in observation collection
    observation_settings_list = []
    link_list = list(  # Get the link definitions
        observation_collection.get_link_definitions_for_observables(
            observable_type=observable_models_setup.model_settings.angular_position_type
        )
    )

    # Create observable model settings using existing link definitions. Simulated observations will be normalized
    for link in link_list:
        observation_settings_list.append(
            observable_models_setup.model_settings.angular_position(link)
        )

    # Simulator has observation models, defining type and link ends
    observation_simulators = create_observation_simulators(
        observation_settings_list, bodies  # Custom simulator uses ephemerides from bodies
    )

    # Compute residuals and store in observation_collection.
    compute_residuals_and_dependent_variables( # Uses simulators + state of the environment and finds simulation settings to match observation collection
        observation_collection,
        observation_simulators,
        bodies
    )
    print('Computed residuals')

    # Loop through all asteroids in the list
    times_from_collection = np.array(observation_collection.get_concatenated_observation_times())
    residuals = observation_collection.get_concatenated_residuals()

    residuals_array = np.hstack(
        (times_from_collection.reshape(-1,1), residuals.reshape(-1,2))
    )


    return residuals_array, gaia_batch.observation_table
