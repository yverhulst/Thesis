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

def orbit_determination_analysis(mpc_numbers : list,
                        start_time : datetime = datetime(2015, 1, 1),
                        end_time : datetime = datetime(2025, 1, 1),
                        correct_photocenter : bool = False,
                        light_bending_bodies: list = None,
                        load_archive_from_file_path: str = None,
                        write_to_file: str = None):
    if not isinstance(mpc_numbers, list):
        mpc_numbers = [mpc_numbers]

    # Outputs
    residuals_vectors = {}
    observation_tables = {}
    parameter_vectors = {}

    # Set basics for estimation
    number_of_iterations = 5
    propagation_timestep = 24 * 3600
    horizons_step_size = int(24 * 60)  # Step size for asteroid ephemerides
    time_buffer = 31 * 86400 # 1 Month
    global_frame_origin = 'SSB'
    global_frame_orientation = 'J2000'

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

    # Pre-load ephemerides for correction calculations + perturbing accelerations
    ephemeris_start = start_time - timedelta(seconds = time_buffer)
    ephemeris_end = end_time + timedelta(seconds = time_buffer)

    asteroid_ephemeris_settings = {}
    for mpc_number in mpc_numbers:

        query = HorizonsQuery(
            query_id=f'{mpc_number};',
            location='@SSB',
            epoch_start=ephemeris_start,
            epoch_end=ephemeris_end,
            epoch_step=f"{horizons_step_size}m",
            extended_query=True
        )
        ephemeris_settings = query.create_ephemeris_tabulated(
            frame_origin=global_frame_origin,
            frame_orientation=global_frame_orientation
        )
        asteroid_ephemeris_settings[mpc_number] = ephemeris_settings

    # Perform estimation for each asteroid seperately

    for mpc_number in mpc_numbers:

        print(f'###############\n\n\nEstimation object {mpc_number}\n\n\n###############')
        # Load data
        gaia_batch = GaiaQuery(use_local_file_path=load_archive_from_file_path)
        gaia_batch.retrieve_data(mpc_number) # Must load data seperately because of .to_tudat()
        gaia_batch.filter(start_time, end_time)
       # gaia_batch.summary()

        # Set start and end epoch for the estimation
        epoch_start_nobuffer = gaia_batch.epoch_start # Earliest epoch for current asteroid
        epoch_end_nobuffer = gaia_batch.epoch_end
        epoch_start_buffer = epoch_start_nobuffer - time_buffer  # Time buffer for interpolation of observation simulators
        epoch_end_buffer = epoch_end_nobuffer + time_buffer

        # Set up SystemOfBodies
        body_settings = environment_setup.get_default_body_settings(
            bodies_to_create, global_frame_origin, global_frame_orientation
        )

        # Add Gaia to the bodies
        body_settings.add_empty_settings('Gaia')
        body_settings.get('Gaia').ephemeris_settings = gaia_batch.get_gaia_ephemeris(geocentric=True)

        # Add asteroid ephemerides to bodies purely for correction calculations
        body_settings.add_empty_settings(str(mpc_number))
        body_settings.get(str(mpc_number)).ephemeris_settings = asteroid_ephemeris_settings[mpc_number]

        bodies = environment_setup.create_system_of_bodies(body_settings)
        bodies_to_propagate = [str(mpc_number)]
        central_bodies = [global_frame_origin]

        # Apply corrections
        gaia_batch.correct_observations(
            bodies, # Must contain pre-loaded ephemerides
            light_bending_bodies, # All light-bending bodies must have ephemeris loaded
            correct_photocenter=correct_photocenter
        )

        # Observation models
        observation_collection = gaia_batch.to_tudat(bodies)

        observation_settings_list = []
        link_list = list( # Retrieve link definitions
            observation_collection.get_link_definitions_for_observables(
                observable_type = observable_models_setup.model_settings.angular_position_type
            )
        )
        light_time_correction_settings = [
            estimation.observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(
                ['Sun']
            )
        ]
        for link in link_list:
            observation_settings_list.append(
                observable_models_setup.model_settings.angular_position(link,
                                                    light_time_correction_settings=light_time_correction_settings
                                                                        )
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
        acceleration_settings = {str(mpc_number): accelerations}

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies, acceleration_settings, bodies_to_propagate, central_bodies
        )

        # Initial guess for asteroids from pre-loaded ephemeris
        initial_state_guess = bodies.get(str(mpc_number)).ephemeris.cartesian_state(epoch_start_buffer)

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
            initial_states=initial_state_guess,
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

        # Save results
        times_from_collection = observation_collection.get_concatenated_observation_times()
        residuals_from_collection = observation_collection.get_concatenated_residuals()
        observation_table = gaia_batch.observation_table
        assert len(residuals_from_collection) == 2 * len(times_from_collection)
        assert np.array_equal(
            times_from_collection, observation_table['epoch'].to_numpy()
        ), 'Data from observationCollection and observation table are not in the same order'

        residuals_vectors[mpc_number] = residuals_from_collection
        observation_tables[mpc_number] = observation_table
        parameter_vectors[mpc_number] = pod_output.final_parameters

    output = [residuals_vectors, observation_tables, parameter_vectors]
    # Write results dictionaries to a file (pickle)
    if write_to_file:
        if not write_to_file[-4:] == '.pkl':
            write_to_file += '.pkl'

        with open(write_to_file, 'wb') as f:
            pkl.dump(output, f)
    else:
        return output