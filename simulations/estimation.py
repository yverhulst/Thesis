# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
import pickle as pkl
from tudatpy.constants import ASTRONOMICAL_UNIT

# other useful modules
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from Code.data.gaia_astrometry import GaiaQuery

# Constants
observation_file_path = 'SsoObservation/'
login_username = 'yverhuls'
login_password = 'YoniThesis1!'
astrometry_local_path = 'data/SsoObservation/'

# SPICE KERNELS
sb441_asteroids = pd.read_csv('data/ephemerides/sb441gm.txt',
                              delimiter=' ',
                              names=['designation','mpc_number','spkid','gm'],
                              na_values='?')
sb441_asteroids = sb441_asteroids.sort_values(by='gm', ascending=False) # Sort highest to lowest mass
sb441_asteroids['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2 # Convert to SI
kernel_file_path = 'data/ephemerides/'
kernels_to_load = ['de440.bsp',
                   'gm_de440.tpc',
                   'jup348.bsp',
                   'mar099s.bsp',
                   'nep097.bsp',
                   'plu060.bsp',
                   'sat459.bsp',
                   'ura111xl-799.bsp',
                   'pck00011.tpc',
                   'sb441-n373.bsp']
for kernel in kernels_to_load:
    spice.load_kernel(kernel_file_path + kernel)


def perform_estimation(
        mpc_number : int,
        start_time : datetime = datetime(2015, 1, 1),
        end_time : datetime = datetime(2025, 1, 1),
        correct_photocenter: bool = True,
        relativistic_effects_body_list : list = ['Sun'],
        small_body_perturbations: int = 0,
        write_results_to_file: bool = False,):
    """
    Run an orbit estimation on a single object

    :param mpc_number: Object to perform estimation on
    :param start_time: Filter observations before this time
    :param end_time: Filter observations after this time
    :param correct_photocenter: Correct photocenter flag
    :param relativistic_effects_body_list: List of bodies that have post-newtonian perturbation
    :param small_body_perturbations: 0: none, 1: 16 most massive, 2: 373 bodies
    :return:
    """
    # Set basics for estimation
    number_of_iterations = 5
    propagation_timestep = 24 * 3600
    time_buffer = 31 * 86400 # 1 Month
    global_frame_origin = 'SSB'
    global_frame_orientation = 'J2000'

    # Load astrometry
    # try: # From astroquery
    #     gaia_batch = GaiaQuery()
    #     gaia_batch.retrieve_data(mpc_number)
    #
    # except Exception as e:  # Load local files
    gaia_batch = GaiaQuery(use_local_file_path=astrometry_local_path)
    gaia_batch.retrieve_data(mpc_number)

    gaia_batch.filter(start_time, end_time)
    print('Gaia astrometry loaded...')

    # Set start and end epoch for the estimation
    epoch_start_nobuffer = gaia_batch.epoch_start # Earliest epoch for current asteroid
    epoch_end_nobuffer = gaia_batch.epoch_end
    epoch_start_buffer = epoch_start_nobuffer - time_buffer  # Time buffer for interpolation of observation simulators
    epoch_end_buffer = epoch_end_nobuffer + time_buffer

    # Set up system of bodies
    main_bodies = [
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
        "Pluto"
    ]

    body_settings = environment_setup.get_default_body_settings(
        main_bodies, global_frame_origin, global_frame_orientation
    )
    # Reset grav. parameter to correspond with those from DE440 ephemeris
    for body in main_bodies:
        body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(
            body
        )

    # Add Gaia to the bodies
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_batch.get_gaia_ephemeris(geocentric=True)

    # Add ephemeris of estimated asteroid to bodies for correction calculations
    body_settings.add_empty_settings(str(mpc_number))
    ephemeris_start = epoch_start_nobuffer - 365.25 * 86400
    ephemeris_end = epoch_end_nobuffer + 365.25 * 86400
    if str(mpc_number) in sb441_asteroids['mpc_number']:
        spkid = sb441_asteroids.loc[sb441_asteroids['mpc_number'] == mpc_number, 'spkid']
        spice_ephemeris = environment_setup.ephemeris.direct_spice(
            global_frame_origin, global_frame_orientation, str(spkid)
        )
        ephemeris_tabulated = environment_setup.ephemeris.tabulated_from_existing(
            spice_ephemeris, ephemeris_start, ephemeris_end, propagation_timestep
        )
    else:
        horizons_step_size = 24 * 60  # 24 hours in minutes
        query = HorizonsQuery(
            query_id=f'{mpc_number};',
            location='@SSB',
            epoch_start=ephemeris_start,
            epoch_end=ephemeris_end,
            epoch_step=f'{horizons_step_size}m',
            extended_query=True
        )
        ephemeris_tabulated = query.create_ephemeris_tabulated(
            global_frame_origin, global_frame_orientation
        )
    body_settings.get(str(mpc_number)).ephemeris_settings = ephemeris_tabulated

    # Add small body perturbations body settings
    perturbing_bodies = []
    if small_body_perturbations != 0:

        # Option 1: first 16 bodies, option 2: all 373 bodies
        max_idx = 16 if small_body_perturbations == 1 else len(sb441_asteroids)

        for ii in range(max_idx):
            desig, sb_mpc, spkid, gm = sb441_asteroids.iloc[ii]
            name = sb_mpc[ii] if pd.notna(sb_mpc[ii]) else desig[ii]
            if str(name) == str(mpc_number):
                continue  # Body is being estimated
            perturbing_bodies.append(str(name))
            body_settings.add_empty_settings(str(name))

            # Add ephemeris from Spice kernels
            body_settings.get(str(name)).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                global_frame_origin, global_frame_orientation, str(spkid))

            # Add mass from SB441 dataset
            body_settings.get(str(name)).gravity_field_settings = environment_setup.gravity_field.central(
                gravitational_parameter=gm
            )

    # Create bodies
    bodies = environment_setup.create_system_of_bodies(body_settings)
    bodies_to_propagate = [str(mpc_number)]
    central_bodies = [global_frame_origin]

    # Apply corrections
    gaia_batch.correct_observations(
        bodies, # Must contain pre-loaded ephemerides
        relativistic_effects_body_list, # All light-bending bodies must have ephemeris loaded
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
        "Pluto": [propagation_setup.acceleration.point_mass_gravity()],
    }

    for body in perturbing_bodies:
        accelerations[body] = [propagation_setup.acceleration.point_mass_gravity()]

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
    times = observation_collection.get_concatenated_observation_times()
    residuals_concatenated = observation_collection.get_concatenated_residuals()
    residual_array = np.column_stack((times, residuals_concatenated[::2], residuals_concatenated[1::2]))
    observation_table = gaia_batch.observation_table

    if write_results_to_file:
        file_name = 'estimation' + str(mpc_number) + '.pkl'
        with open(file_name, 'wb') as f:
            pkl.dump((residual_array, observation_table), f)

    return residuals_concatenated, observation_table