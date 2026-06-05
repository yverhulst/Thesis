# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
import pickle as pkl
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.estimation.observations.observations_processing import observation_filter, ObservationFilterType
from tudatpy.estimation.observations import create_filtered_observation_collection, create_new_observation_collection
# other useful modules
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from Code.data.gaia_astrometry import GaiaQuery

# Constants
login_username = 'yverhuls'
login_password = 'YoniThesis1!'
astrometry_local_path = 'data/SsoObservation/'

# SPICE KERNELS
sb441_asteroids = pd.read_csv('data/ephemerides/sb441gm.txt',
                              delimiter=' ',
                              names=['designation','mpc_number','spkid','gm'],
                              na_values='?')
sb441_asteroids['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2 # Convert to SI
kernel_file_path = 'data/ephemerides/'
kernels_to_load = ['de441.bsp',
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

class EstimatorWithOutlierRejection:
    """
    Object acting as the estimator, performing outlier rejecting internally according to Carpino (2003)
    """
    def __init__(self,
                 tudat_estimator: estimation_analysis.Estimator,
                 observation_collection,
                 chi2_rec: float = 7,
                 chi2_rej: float = 8,
                 iterations: int = 15):
        """
        Object acting as the estimator, performing outlier rejecting internally according to Carpino (2003)

        Args:
            tudat_estimator (Estimator): Regular Tudat estimator object
            observation_collection: Observation collection input to the estimator
            chi2_rec (float): Chi^2 recovery threshold
            chi2_rej (float): Chi^2 rejection threshold
            iterations (int): Number of iterations to perform
        """
        # Input validation
        if chi2_rec > chi2_rej:
            raise ValueError('Chi2 recovery must be lower than Chi2 rejection')
        if iterations < 1:
            raise ValueError('Number of iterations must be greater than 0')

        # Assign properties
        self.estimator = tudat_estimator
        self.observation_collection = observation_collection
        self.chi2_rec = chi2_rec
        self.chi2_rej = chi2_rej
        self.iterations = iterations

        # Recover weight/covariance matrix from observation collection
        weight_matrix = observation_collection.get_concatenated_weight_matrix().toarray()
        covariance_matrix = np.linalg.inv(weight_matrix)
        covariance_matrix = 0.5 * (covariance_matrix + covariance_matrix.T) # Force symmetry
        self.measurement_covariance = covariance_matrix

        # Set observation acceptance flags (all true initially)
        number_of_obs = len(self.observation_collection.get_concatenated_observation_times())
        self.accepted_observation_flags = np.full(number_of_obs, True)


    def _get_weight_matrix(self):
        """
        Re-calculate the weight matrix for the included observations. The rows/columns for rejected observations are
        zeroed out. This is mathematically equivalent to excluding the observations from the estimation entirely.

        Returns:
            np.ndarray: Adjusted weight matrix
        """
        accepted_obs_indices = np.argwhere(
            np.repeat(self.accepted_observation_flags, 2)  # Repeat necessary because covariance is of size 2Nx2N
        )
        accepted_obs_indices = accepted_obs_indices.ravel()

        # Create a submatrix for the covariance of only the accepted observations
        ix = np.ix_(accepted_obs_indices, accepted_obs_indices)  # Selects rows and columns with these indices
        measurement_covariance_accepted = self.measurement_covariance[ix]

        # Get weight matrix of the accepted measurements and cast back into original 2Nx2N shape
        weight_matrix_accepted = np.linalg.inv(measurement_covariance_accepted)
        weight_matrix_new = np.zeros_like(self.measurement_covariance)
        weight_matrix_new[ix] = weight_matrix_accepted

        # Force symmetry in weight matrix
        weight_matrix_new = 0.5 * (weight_matrix_new + weight_matrix_new.T)

        return weight_matrix_new

    def _get_chi2_values(self,
                         jacobian_matrix: np.ndarray,
                         parameter_covariance: np.ndarray,
                         pre_fit_residuals: np.ndarray,
                         parameter_delta: np.ndarray,) -> np.ndarray:
        """
        Calculate Chi^2 (normalized squared residual) values of each observation

        Args:
            jacobian_matrix (np.ndarray): Jacobian (design) matrix
            parameter_covariance (np.ndarray): Parameter covariance matrix (A^TWA)
            pre_fit_residuals (np.ndarray): Pre-fit residuals (wrt the reference orbit)
            parameter_delta (np.ndarray): Least-squares update to the estimated parameters

        Returns:
            np.ndarray: Chi^2 value for each observation in same fixed order as observations
        """
        # Calculate the post-fit residuals (residuals wrt. the least-squares orbit)
        post_fit_residuals = pre_fit_residuals - jacobian_matrix @ parameter_delta # linear approximation
        post_fit_residuals = post_fit_residuals.reshape(-1, 2)

        chi2_array = []  # Store Chi^2 values for all individual observations
        for i in range(len(post_fit_residuals)):

            # Obtain the measurement covariance matrix (gamma_i)
            measurement_indices = np.array([2 * i, 2 * i + 1])
            single_measurement_covariance = self.measurement_covariance[np.ix_(measurement_indices, measurement_indices)]

            # Calculate residual covariance (gamma_chi)
            partials = jacobian_matrix[measurement_indices, :]
            if self.accepted_observation_flags[i]:  # Measurement was accepted into the fit
                residual_covariance = single_measurement_covariance - partials @ parameter_covariance @ partials.T
            else:  # Measurement was not included in fit
                residual_covariance = single_measurement_covariance + partials @ parameter_covariance @ partials.T

            # Compute normalized residual value
            residual_vector = post_fit_residuals[i]
            chi2 = residual_vector @ np.linalg.inv(residual_covariance) @ residual_vector.T
            chi2_array.append(chi2)

        chi2_array = np.array(chi2_array)
        assert np.all(chi2_array >= 0)

        return chi2_array

    def _update_flags(self,
                      chi2_array: np.ndarray,):
        """
        Compare computed chi^2 values against threshold to reject/recover observations and update accepted observations
        flags in-place.

        Args:
            chi2_array (np.ndarray): Array of computed chi^2 values
        """
        # Compute threshold values
        chi2_max = max(chi2_array[self.accepted_observation_flags])
        number_of_accepted_obs = self.accepted_observation_flags.sum()
        total_number_of_obs = len(self.accepted_observation_flags)
        fudge_term = 400 * 1.2 ** (- number_of_accepted_obs)
        thres1 = 0.25 * chi2_max + fudge_term
        thres2 = self.chi2_rej + fudge_term

        # Get update flags
        reject_observation_flags = self.accepted_observation_flags & (chi2_array > max(thres1, thres2))
        recover_observation_flags = ~self.accepted_observation_flags & (chi2_array < self.chi2_rec)

        # Limit number of rejections if larger than 20% of total number of available observations
        max_number_of_rejections = int(0.2 * total_number_of_obs)
        number_of_rejected_obs = reject_observation_flags.sum()
        if number_of_rejected_obs > max_number_of_rejections:
            # Get new observation indices to reject
            rejected_obs_chi2 = np.where(reject_observation_flags, chi2_array, -np.inf)
            chi2_indices_sorted = np.argsort(rejected_obs_chi2)[::-1] # Highest to lowest
            obs_indices_to_reject = chi2_indices_sorted[:max_number_of_rejections]
            reject_observation_flags = np.zeros_like(reject_observation_flags, dtype=bool)
            reject_observation_flags[obs_indices_to_reject] = True

        assert not np.any(reject_observation_flags & recover_observation_flags) # Check no recover & reject at same time
        self.accepted_observation_flags[reject_observation_flags] = False
        self.accepted_observation_flags[recover_observation_flags] = True


    def perform_estimation(self):
        """
        Perform estimation with outlier rejection

        Returns:
            EstimationOutput: Output object of the tudat estimator
            ObservationCollection: Observation collection of accepted observations
            ObservationCollection: Observation collection of rejected observations
        """
        # Start iterations
        converged = False
        for iter in range(self.iterations):

            # Exclude observations by adjusting weight matrix
            modified_observation_collection = create_new_observation_collection(self.observation_collection)
            weight_matrix_update = self._get_weight_matrix()
            modified_observation_collection.set_full_weight_matrix(weight_matrix_update) # Overwrite original weight matrix

            # Define estmiation input
            pod_input = estimation_analysis.EstimationInput(
                observations_and_times=modified_observation_collection,
                convergence_checker=estimation.estimation_analysis.estimation_convergence_checker(
                    maximum_iterations=1  # Iterations are handled externally
                )
            )

            # Perform estimation
            pod_output = self.estimator.perform_estimation(pod_input)

            # Check for convergence
            if iter == self.iterations - 1:
                converged = True

            if converged:  # Skip the residual calculation and exit for loop
                break

            # Calculate chi^2 values
            pre_fit_residuals = pod_output.residual_history[:,-1]
            parameter_change = pod_output.parameter_history[:, -1] - pod_output.parameter_history[:, 0]
            chi2_array = self._get_chi2_values(
                pod_output.design_matrix,
                pod_output.covariance,
                pre_fit_residuals,
                parameter_change,
            )

            # Select observations to reject
            self._update_flags(chi2_array)

        # Save results
        # Filter all rejected observations from the observationCollection for post-processing
        observation_times = np.array(self.observation_collection.get_concatenated_observation_times())
        times_to_filter = observation_times[self.accepted_observation_flags]
        filter_accepted = observation_filter(ObservationFilterType.epochs_filtering, times_to_filter,
                                             use_opposite_condition=True)
        filter_rejected = observation_filter(ObservationFilterType.epochs_filtering, times_to_filter)

        observation_collection_accepted = create_filtered_observation_collection(
            modified_observation_collection, filter_accepted # Note these are pre-fit residuals
        )
        observation_collection_rejected = create_filtered_observation_collection(
            modified_observation_collection, filter_rejected
        )
        assert (
                len(observation_collection_accepted.get_concatenated_observation_times()) +
                len(observation_collection_rejected.get_concatenated_observation_times()) ==
                len(self.observation_collection.get_concatenated_observation_times())
        )
        #observation_table['accepted_in_fit'] = accepted_observation_flags
        return pod_output, observation_collection_accepted, observation_collection_rejected


def perform_estimation(
        mpc_number : int,
        start_time : datetime = datetime(2010, 1, 1),
        end_time : datetime = datetime(2025, 1, 1),
        correct_photocenter: bool = True,
        relativistic_effects_body_list : list = ['Sun'],
        small_body_perturbations: int = 0,
        results_file_name: str = '',
        ):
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
    gaia_batch = GaiaQuery()
    try: # From astroquery
        gaia_batch.retrieve_data(mpc_number)
    except RuntimeError:  # Load local files
        print('Astroquery failed, loading local files')
        gaia_batch.retrieve_data_locally(mpc_number,file_path = astrometry_local_path)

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
    barycenters = [
        'Mercury Barycenter',
        'Venus Barycenter',
        'Mars Barycenter',
        'Jupiter Barycenter',
        'Saturn Barycenter',
        'Uranus Barycenter',
        'Neptune Barycenter',
        'Pluto Barycenter'
    ]
    body_settings = environment_setup.get_default_body_settings(
        main_bodies, global_frame_origin, global_frame_orientation
    )
    # Add barycenters of major planets to be used for propagation
    for body in barycenters:
        body_settings.add_empty_settings(body)
        body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(body)
        body_settings.get(body).ephemeris_settings = environment_setup.ephemeris.direct_spice(
            global_frame_origin,global_frame_orientation,body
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
    # Add a gravity field so that EIH formulation can be used
    body_settings.get(str(mpc_number)).gravity_field_settings = environment_setup.gravity_field.central(0)

    # Add small body perturbations body settings
    perturbing_bodies = []
    if small_body_perturbations != 0:

        # Option 1: first 16 bodies, option 2: all 373 bodies
        max_idx = 16 if small_body_perturbations == 1 else len(sb441_asteroids)

        for ii in range(max_idx):
            desig, sb_mpc, spkid, gm = sb441_asteroids.iloc[ii]
            name = int(sb_mpc) if pd.notna(sb_mpc) else desig
            if name == mpc_number:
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
        mpc_number,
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
        "Sun": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Mercury Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Venus Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Earth": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Moon": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Mars Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Jupiter Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Saturn Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Uranus Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Neptune Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
        "Pluto Barycenter": [propagation_setup.acceleration.einstein_infeld_hofmann()],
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

    # Set up and run estimator
    observation_table = gaia_batch.observation_table

    estimator = estimation_analysis.Estimator(
        bodies=bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=observation_settings_list,
        propagator_settings=propagator_settings,
    )
    estimator_with_outliers = EstimatorWithOutlierRejection(
        tudat_estimator=estimator,
        observation_collection=observation_collection,
        chi2_rej=8,
        chi2_rec=7
    )
    pod_output, accepted_obs, rejected_obs = estimator_with_outliers.perform_estimation()

    # Save results
    epochs_accepted_obs = np.array(accepted_obs.get_concatenated_observation_times())
    epochs_rejected_obs = np.array(rejected_obs.get_concatenated_observation_times())
    residuals_accepted_obs = accepted_obs.get_concatenated_residuals()
    residuals_rejected_obs = rejected_obs.get_concatenated_residuals()
    residuals_array_accepted = np.hstack((epochs_accepted_obs.reshape(-1,1), residuals_accepted_obs.reshape(-1,2)))
    residuals_array_rejected = np.hstack((epochs_rejected_obs.reshape(-1,1), residuals_rejected_obs.reshape(-1,2)))
    parameter_values = pod_output.parameter_history[:,-1]

    output = (residuals_array_accepted, residuals_array_rejected, parameter_values, observation_table)
    if len(results_file_name) != 0: # Write arrays to pickle
        dir = 'output/'
        with open(dir + results_file_name, 'wb') as f:
            pkl.dump(output, f)

    return output
