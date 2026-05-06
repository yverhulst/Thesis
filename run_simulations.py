# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy import dynamics
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup, simulator
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, observable_models, observations_setup, observations, estimation_analysis
from tudatpy.astro.time_representation import DateTime
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.estimation.observations_setup.observations_simulation_settings import create_observation_simulators
from tudatpy.estimation.observations import compute_residuals_and_dependent_variables
from tudatpy.estimation.observations.observations_processing import observation_parser
import pickle as pkl

# other useful modules
import numpy as np
from datetime import datetime

from gaia_astrometric_data import GaiaQuery

# Constants
observation_file_path = 'SsoObservation/'
login_username = 'yverhuls'
login_password = 'YoniThesis1!'

# SPICE KERNELS
spice.load_standard_kernels()

def pre_fit_analysis(asteroid_list: list,
                     start_date: datetime = datetime(2000, 1, 1),
                     end_date: datetime = datetime(2025, 1, 1),
                     correct_photocenter: bool = False,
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
    gaia_batch = GaiaQuery(user_credentials=[login_username, login_password])
    gaia_batch.retrieve_data(asteroid_list)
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
    observation_collection = gaia_batch.to_tudat(bodies=bodies, apply_approximate_photocenter_correction=correct_photocenter)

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
            observable_models_setup.model_settings.angular_position(link, normalize_right_ascension=True)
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
    observation_table = gaia_batch.observation_table
    pre_fit_residuals = {}

    for asteroid_number in asteroid_list:
        # Get table of observations for current asteroid
        table = observation_table.query('number_mp == @asteroid_number')

        # Extract times and residuals for current asteroid
        parser = observation_parser(str(asteroid_number))
        times_from_collection = observation_collection.get_concatenated_observation_times(parser)
        assert np.array_equal(
            table['epoch'].to_numpy(), np.array(times_from_collection)
        ), 'Times in observation collection and table do not match'
        residuals = observation_collection.get_concatenated_residuals(parser)

        # Store in lists
        pre_fit_residuals[asteroid_number] = residuals

    # Save results
    results = (pre_fit_residuals, observation_table)

    if write_to_file:
        with open(write_to_file, 'wb') as f:
            pkl.dump(results, f)

    else:
        return results

def orbit_determination_analysis(asteroid_list : list,
                        start_time : datetime = datetime(2000, 1, 1),
                        end_time : datetime = datetime(2025, 1, 1),
                        correct_photocenter : bool = False,
                        write_to_file: str = None):
    # Set basics for estimation
    number_of_iterations = 6
    propagation_timestep = 24 * 3600
    time_buffer = 31 * 86400 # 1 Month
    global_frame_origin = 'SSB'
    global_frame_orientation = 'J2000'

    # Load data
    print('Loading data...')
    gaia_batch = GaiaQuery(
        user_credentials=[login_username, login_password],
    )
    gaia_batch.retrieve_data(asteroid_list)
    gaia_batch.filter(start_time, end_time)
    gaia_batch.summary()

    # Set start and end epoch
    epoch_start_nobuffer = gaia_batch.epoch_start # Earliest epoch in the whole dataset (all asteroids)
    epoch_end_nobuffer = gaia_batch.epoch_end
    epoch_start_buffer = epoch_start_nobuffer - time_buffer  # Time buffer for interpolation of observation simulators
    epoch_end_buffer = epoch_end_nobuffer + time_buffer

    # Set up bodies
    bodies_to_create = [
        "Sun",
        "Mercury",
        "Venus",
        "Earth",
        "Moon",
        "Mars",
        "Jupiter",
        "Saturn",
        "Uranus",
        "Neptune",
    ]

    body_settings = environment_setup.get_default_body_settings(
        bodies_to_create, global_frame_origin, global_frame_orientation
    )

    # Add Gaia to the bodies
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_batch.get_gaia_ephemeris(geocentric=True)

    bodies = environment_setup.create_system_of_bodies(body_settings)
    bodies_to_propagate = [str(mpc) for mpc in gaia_batch._mpc_numbers]
    central_bodies = [global_frame_origin] * len(bodies_to_propagate)

    # Observation models
    observation_collection = gaia_batch.to_tudat(bodies, apply_approximate_photocenter_correction=correct_photocenter)

    observation_settings_list = []
    link_list = list( # Retrieve link definitions for all the different asteroids
        observation_collection.get_link_definitions_for_observables(
            observable_type = observable_models_setup.model_settings.angular_position_type
        )
    )
    for link in link_list:
        observation_settings_list.append(
            observable_models_setup.model_settings.angular_position(link, normalize_right_ascension=True)
        )

    # Accelerations
    accelerations = {
        "Sun": [
            propagation_setup.acceleration.point_mass_gravity(),
            propagation_setup.acceleration.relativistic_correction(use_schwarzschild=True),
        ],
        "Mercury": [propagation_setup.acceleration.point_mass_gravity()],
        "Venus": [propagation_setup.acceleration.point_mass_gravity()],
        "Earth": [propagation_setup.acceleration.point_mass_gravity()],
        "Moon": [propagation_setup.acceleration.point_mass_gravity()],
        "Mars": [propagation_setup.acceleration.point_mass_gravity()],
        "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
        "Saturn": [propagation_setup.acceleration.point_mass_gravity()],
        "Uranus": [propagation_setup.acceleration.point_mass_gravity()],
        "Neptune": [propagation_setup.acceleration.point_mass_gravity()],
    }
    acceleration_settings = {}
    for body in bodies_to_propagate:
        acceleration_settings[body] = accelerations

    acceleration_models = propagation_setup.create_acceleration_models(
        bodies, acceleration_settings, bodies_to_propagate, central_bodies
    )

    print('Setting initial states...')
    # Initial guess for asteroids
    initial_state_combined = [] # Initial states must be in same order as bodies_to_propagate

    for body in bodies_to_propagate:
        query = HorizonsQuery(
            query_id=f'{body};',
            location='@SSB',
            epoch_list = [epoch_start_buffer]
        )
        initial_state = query.cartesian(frame_orientation='J2000')[0,1:]
        initial_state_combined.append(initial_state)

    initial_state_combined = np.concatenate(initial_state_combined)

    # Numerical integrator
    integrator_settings = propagation_setup.integrator.runge_kutta_variable_step_size(
        propagation_timestep,
        propagation_setup.integrator.CoefficientSets.rkf_78,
        propagation_timestep,
        propagation_timestep,
        1.0,
        1.0,
    ) # Fixed time-step RKF7(8)

    termination_condition = propagation_setup.propagator.time_termination(epoch_end_buffer)

    # Create propagation settings
    propagator_settings = propagation_setup.propagator.translational(
        central_bodies=central_bodies,
        acceleration_models=acceleration_models,
        bodies_to_integrate=bodies_to_propagate,
        initial_states=initial_state_combined,
        initial_time=epoch_start_buffer,
        integrator_settings=integrator_settings,
        termination_settings=termination_condition,
    )

    # Set up parameters
    parameter_settings = parameters_setup.initial_states(
        propagator_settings, bodies
    )
    parameters_to_estimate = parameters_setup.create_parameter_set(
        parameter_settings, bodies, propagator_settings
    )

    # Set up the estimator
    estimator = estimation_analysis.Estimator(
        bodies=bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=observation_settings_list,
        propagator_settings=propagator_settings,
        integrate_on_creation=True # necessary?
    )
    pod_input = estimation_analysis.EstimationInput(
        observations_and_times=observation_collection,
        convergence_checker=estimation.estimation_analysis.estimation_convergence_checker(
            maximum_iterations=number_of_iterations
        )
    )
    pod_input.define_estimation_settings(reintegrate_variational_equations=True)

    # Perform estimation
    pod_output = estimator.perform_estimation(pod_input)

    # Extract output
    final_parameters = pod_output.parameter_history[:, -1]
    assert len(final_parameters) == 6 * len(bodies_to_propagate)

    # Residuals from observation collection
    observation_table = gaia_batch.observation_table
    post_fit_residuals = {}
    for mpc in bodies_to_propagate:
        table = observation_table[observation_table['number_mp'] == int(mpc)]

        parser = observation_parser(mpc)

        times_from_collection = observation_collection.get_concatenated_observation_times(parser)

        assert np.array_equal(times_from_collection, table['epoch'].to_numpy()), 'Times do not match'

        residuals = observation_collection.get_concatenated_residuals(parser)
        post_fit_residuals[int(mpc)] = residuals

    results = (post_fit_residuals, observation_table)

    if write_to_file:
        with open(write_to_file, 'wb') as f:
            pkl.dump(results, f)

    else:
        return results












