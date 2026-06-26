"""An estimation pipeline"""
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.constants import ASTRONOMICAL_UNIT
import numpy as np
import pandas as pd
from Code.data.gaia_astrometry import GaiaQuery
import os
from Code.simulations.outlier_rejection import EstimatorWithOutlierRejection
from Code.simulations.config import EstimationConfig
from Code.simulations.results import EstimationResults
from dataclasses import dataclass, asdict
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from Code.postprocessing.helpers import rms, reduced_chi2, residuals_radec_to_alac, RAD2MAS

# SPICE kernels, in order:
KERNELS_TO_LOAD = (
    'jup348.bsp',
    'mar099s.bsp',
    'naif0012.tls',
    'nep097.bsp',
    'pck00011.tpc',
    'plu060.bsp',
    'sat459.bsp',
    'sb441-n373.bsp',
    'ura111xl-799.bsp',
    'de440.bsp',
    'gm_de440.tpc'
)
KERNEL_DIRECTORY = 'data/ephemerides/'
ARCHIVE_DIRECTORY = 'data/SsoObservation/'
SUN_J2 = 2e-7 # source: Rozelot et al. 2017


class EstimationPipeline:

    def __init__(self,
                 estimation_configuration: EstimationConfig,
                 mpc_number: int,
                 custom_gaia_query: GaiaQuery = None,
                 custom_reference_ephemeris = None):
        """
        Setup the orbit estimation pipeline

        Args:
            estimation_configuration: Configuration object
            mpc_number: MPC number of asteroid to run estimation on
            custom_gaia_query: GaiaQuery object
            custom_reference_ephemeris: Ephemeris object.
        """
        self.config = estimation_configuration
        self.mpc_number = mpc_number
        self.global_frame_origin = 'SSB'
        self.global_frame_orientation = 'J2000'

        self._load_observations(custom_gaia_query)
        self.epoch_start_buffer = self.gaia_query.epoch_start - self.config.time_buffer
        self.epoch_end_buffer = self.gaia_query.epoch_end + self.config.time_buffer

        self._load_reference_ephemeris(custom_reference_ephemeris)
        self._load_kernels()
        self._load_perturber_data()

        self._state_transition_interface = None # Necessary for covariance propagation


    @property
    def observation_table(self):
        return self.gaia_query.observation_table


    # Internel helper functions to load external data
    def _load_kernels(self):
        """
        Load the JPL DE440 kernels
        """
        # Load
        for kernel in KERNELS_TO_LOAD:
            spice.load_kernel(KERNEL_DIRECTORY + kernel)

    def _load_observations(self,
                           query_object):
        """Helper function to load observations and set GaiaQuery attribute"""
        # Validate custom query object:
        if query_object is not None:
            if query_object.mpc_numbers != np.array(self.mpc_number):
                raise ValueError('Query object must contains observations for given mpc number')

        else: # Load new Gaia query object
            query_object = GaiaQuery()
            query_object.retrieve_data_locally(self.mpc_number,
                                               ARCHIVE_DIRECTORY)

        query_object.filter( # Filter by epochs
            self.config.filter_initial_epoch,
            self.config.filter_final_epoch
        )
        self.gaia_query = query_object


    def _load_reference_ephemeris(self,
                                  ephemeris_settings):
        """Helper function to load reference ephemeris settings"""
        # Validate custom reference ephemeris
        if ephemeris_settings is not None:
            pass #TODO

        else: # Load reference ephemeris from JPL Horizons
            query = HorizonsQuery(
                query_id=f'{self.mpc_number};',
                location='@SSB',
                epoch_start=self.epoch_start_buffer,
                epoch_end=self.epoch_end_buffer,
                epoch_step=f'{self.config.asteroid_ephemeris_step_size}m',
                extended_query=True
            )
            ephemeris_settings = query.create_ephemeris_tabulated(
                self.global_frame_origin, self.global_frame_orientation
            )

        self.reference_ephemeris = ephemeris_settings


    def _load_perturber_data(self):
        """
        Load perturber asteroid data including names and masses
        Returns:

        """
        # Load into dataframe
        dir = self.config.perturber_data_directory + 'sb441gm.txt'
        perturbers = pd.read_csv(dir,
                                 delimiter=' ',
                                 names=['designation', 'mpc_number', 'spkid', 'gm'],)
        perturbers['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
        self.perturber_data = perturbers

    def _bodies_setup(self):
        """
        Set up and return the SystemOfBodies object
        """
        # Planets, pluto and moon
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
        # Define planetary barycenters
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
            main_bodies, self.global_frame_origin, self.global_frame_orientation # Retrieves ephemeris from Spice
        )

        # Add barycenters of major planets to be used for propagation
        for body in barycenters:
            body_settings.add_empty_settings(body)
            body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(body)
            body_settings.get(body).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                self.global_frame_origin, self.global_frame_orientation, body
            )

        # Reset grav. parameter to correspond with those from DE440 ephemeris
        for body in main_bodies:
            body_settings.get(body).gravity_field_settings = environment_setup.gravity_field.central_spice(
                body
            )

        # Add sun J2 term
        if self.config.sun_j2:
            body_settings.get('Sun').rotation_model_settings = environment_setup.rotation_model.spice(
                self.global_frame_orientation,
                'Sun frame',
                'IAU_Sun'
            )
            sun_c20_norm = -SUN_J2 / np.sqrt(5)
            body_settings.get('Sun').gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
                spice.get_body_gravitational_parameter('Sun'),
                spice.get_average_radius('Sun'),
                normalized_cosine_coefficients = np.array((1, 0, sun_c20_norm)).reshape(-1,1),
                normalized_sine_coefficients = np.array((1, 0, 0)).reshape(-1,1),
                associated_reference_frame='Sun frame'
            )

        # Add Gaia spacecraft
        body_settings.add_empty_settings('Gaia')
        body_settings.get('Gaia').ephemeris_settings = self.gaia_query.get_gaia_ephemeris(
            geocentric = self.config.gaia_geocentric
        )

        # Add perturbers
        if self.config.small_body_perturbations != 0:

            # Option 1: first 16 bodies, option 2: all 373 bodies
            max_idx = 16 if self.config.small_body_perturbations == 1 else len(self.perturber_data)

            for i in range(max_idx):

                designation, mpc_number, spkid, gm = self.perturber_data.iloc[i]

                if int(mpc_number) == self.mpc_number:
                    continue  # Body is being estimated

                body_settings.add_empty_settings(designation)

                # Add ephemeris from Spice kernels (SB441 dataset)
                body_settings.get(designation).ephemeris_settings = environment_setup.ephemeris.direct_spice(
                    self.global_frame_origin, self.global_frame_orientation, str(spkid))

                # Add mass from SB441 dataset
                body_settings.get(designation).gravity_field_settings = environment_setup.gravity_field.central(
                    gravitational_parameter=gm
                )

        # Add ring model
        if self.config.small_body_perturbations == 3:
            body_settings.add_empty_settings('Main-belt remaining mass')
            gm = 3.4e-11 * spice.get_body_gravitational_parameter('Sun')
            radius = 3.165 * ASTRONOMICAL_UNIT
            body_settings.get('Main-belt remaining mass').gravity_field_settings = environment_setup.gravity_field.ring_model(
                gm, radius, 'Ring', True
            )
            body_settings.get('Main-belt remaining mass').rotation_model_settings = environment_setup.rotation_model.constant_rotation_model(
                'J2000',
                'Ring',
                j2000_to_eclipj2000(),
            )
            body_settings.get('Main-belt remaining mass').ephemeris_settings = environment_setup.ephemeris.constant(
                np.zeros(6), self.global_frame_origin, self.global_frame_orientation
            )


        # Add asteroids own ephemeris for computation of corrections and its initial state.
        body_settings.add_empty_settings(str(self.mpc_number))
        body_settings.get(str(self.mpc_number)).ephemeris_settings = self.reference_ephemeris
        body_settings.get(str(self.mpc_number)).gravity_field_settings = environment_setup.gravity_field.central(0)

        return environment_setup.create_system_of_bodies(body_settings)


    def _observation_models_setup(self,
                                  observation_collection):
        """
        Set up observation model settings

        Args:
            observation_collection: observation collection object containing the LinkDefinition

        Returns:
            list[ObservationModelSettings]
        """
        observation_settings_list = []

        # Retrieve link definition from observation collection
        link_list = list(
            observation_collection.get_link_definitions_for_observables(
                observable_type=observable_models_setup.model_settings.angular_position_type
            )
        )

        # Apply light time correction
        light_time_correction_settings = []
        if self.config.light_time_correction_bodies == 0:
            bodies = ['Sun']
        else:
            bodies = ['Sun','Mercury','Venus','Earth','Moon','Mars','Jupiter','Saturn','Uranus','Neptune','Pluto']

        if self.config.light_time_correction_type == 1:
            light_time_correction_settings.append(
                estimation.observable_models_setup.light_time_corrections.first_order_relativistic_light_time_correction(
                    perturbing_bodies = bodies
                )
            )
        if self.config.light_time_correction_type == 2:
            light_time_correction_settings.append(
                estimation.observable_models_setup.light_time_corrections.approximated_second_order_relativistic_light_time_correction(
                    perturbing_bodies = bodies
                )
            )

        # Create list of observation model settings
        for link in link_list:
            observation_settings_list.append(
                observable_models_setup.model_settings.angular_position(
                    link_ends = link, light_time_correction_settings=light_time_correction_settings )
            )
        return observation_settings_list


    def _parameters_setup(self,
                          propagator_settings,
                          bodies):
        """
        Set up parameter settings

        Args:
            propagator_settings: propagator settings object
            bodies: SystemOfBodies object

        Returns:
            EstimatableParameterSet
        """
        # Add initial states
        parameter_settings = parameters_setup.initial_states(
            propagator_settings, bodies
        )
        # TODO: add other estimatable parameters
        parameters_to_estimate = parameters_setup.create_parameter_set(
            parameter_settings, bodies, propagator_settings
        )
        return parameters_to_estimate

    def _propagation_settings_setup(self,
                                    bodies):
        """
        Set up propagator settings

        Args:
            bodies: SystemOfBodies object

        Returns:
            PropagatorSettings:
        """
        bodies_to_propagate= [str(self.mpc_number)]
        central_bodies = [self.config.propagation_origin]

        # Define gravitational acceleration of main bodies
        gravity_main_bodies = ['Sun',
                               'Mercury Barycenter',
                               'Venus Barycenter',
                               'Earth',
                               'Moon',
                               'Mars Barycenter',
                               'Jupiter Barycenter',
                               'Saturn Barycenter',
                               'Uranus Barycenter',
                               'Neptune Barycenter',
                               'Pluto Barycenter',]

        if self.config.relativistic_eom in (0,1): #  Point mass gravity type
            accelerations = {
                body: [propagation_setup.acceleration.point_mass_gravity()]
                for body in gravity_main_bodies
            }
            if self.config.sun_j2:
                accelerations['Sun'] = [propagation_setup.acceleration.spherical_harmonic_gravity(2,0)]

            if self.config.relativistic_eom == 1: # Schwarzschild term for sun
                accelerations['Sun'] += [propagation_setup.acceleration.relativistic_correction(
                    use_schwarzschild=True, use_de_sitter=False, use_lense_thirring=False
                )]

        else: # EIH type
            accelerations = {
                body : [propagation_setup.acceleration.einstein_infeld_hofmann()]
                for body in gravity_main_bodies
            }

        # Add gravitational perturbations from asteroid perturbers
        perturbing_bodies = list(set(self.perturber_data.designation) & set(bodies.list_of_bodies()))
        for body in perturbing_bodies:
            accelerations[body] = [propagation_setup.acceleration.point_mass_gravity()]

        if self.config.small_body_perturbations == 3:
            accelerations['Main-belt remaining mass'] = [propagation_setup.acceleration.ring_gravity()]

        # Create acceleration model
        acceleration_settings = {str(self.mpc_number): accelerations}

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies, acceleration_settings, bodies_to_propagate, central_bodies
        )

        # Estimation epoch halfway through observation arc
        estimation_epoch = (self.epoch_start_buffer + self.epoch_end_buffer) / 2

        # Retrieve initial guess from reference ephemeris
        initial_state_guess = bodies.get(str(self.mpc_number)).ephemeris.cartesian_state(estimation_epoch)
        if self.config.propagation_origin != 'SSB': # Translate to propagation origin
            origin_state = spice.get_body_cartesian_state_at_epoch(
                self.config.propagation_origin,
                'SSB',
                'J2000',
                'NONE',
                estimation_epoch,
            )
            initial_state_guess -= origin_state

        # Set up termination condition
        termination_forward = propagation_setup.propagator.time_termination(self.epoch_end_buffer)
        termination_backward = propagation_setup.propagator.time_termination(self.epoch_start_buffer)
        termination_condition = propagation_setup.propagator.non_sequential_termination(
            termination_forward, termination_backward)

        # Set up numerical integrator
        if self.config.fixed_timestep: # Use fixed Runge-Kutta
            integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
                time_step = self.config.fixed_timestep,
                coefficient_set = self.config.integrator_coefficient_set
            )
        else: # Use variable-step
            raise NotImplementedError

        # Create propagation settings
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=central_bodies,
            acceleration_models=acceleration_models,
            bodies_to_integrate=bodies_to_propagate,
            initial_states=initial_state_guess,
            initial_time=estimation_epoch,
            integrator_settings=integrator_settings,
            termination_settings=termination_condition,
        )
        return propagator_settings

    def _correct_observations(self,
                              bodies):
        """
        Apply corrections to the Gaia astrometry in-place

        Args:
            bodies: SystemOfBodies object
        """
        # Define bodies that exert gravitational light bending
        if self.config.light_bending_bodies == 0:
            light_bending_bodies = []
        elif self.config.light_bending_bodies == 1:
            light_bending_bodies = ['Sun']
        else:
            light_bending_bodies = ['Sun', 'Mercury', 'Venus', 'Earth', 'Moon', 'Mars','Jupiter','Saturn','Uranus',
                                    'Neptune','Pluto']

        self.gaia_query.correct_observations(
            mpc_numbers=[self.mpc_number],
            bodies = bodies,
            light_deflection = light_bending_bodies,
            correct_photocenter = self.config.correct_photocenter
        )

    def _get_results(self,
                     pod_output,
                     estimator) -> EstimationResults:
        """
        Build the EstimationResults object from estimation output

        Args:
            pod_output: EstimationAnalysisOutput object
            estimator: EstimatorWithOutlierRejection object
        """
        observation_epochs = self.observation_table.epoch.to_numpy()
        residuals = pod_output.residual_history[:, 0]  # is 2N x 1 since iterations are handled externally
        residuals = np.reshape(residuals, (-1, 2))  # Reshape into N x 2
        residuals = np.column_stack((observation_epochs, residuals))  # Attach epochs

        # Get state history for final iteration
        simulation_results = pod_output.simulation_results_per_iteration[0]  # SingleArcVariationalSimulationResults
        state_history = simulation_results.dynamics_results.state_history
        propagation_epochs = list(state_history.keys())
        state_history_values = list(state_history.values())
        state_history = np.column_stack((propagation_epochs, state_history_values))  # Convert to array

        # Get goodness-of-fit
        residuals_alac = residuals_radec_to_alac(residuals,self.observation_table )
        rms_al, rms_ac = rms(residuals_alac[:,1]), rms(residuals_alac[:,2])
        adjusted_weight_matrix = estimator._get_weight_matrix() # Corresponds to final iteration
        number_of_obs = estimator.number_of_accepted_obs
        red_chi2 = reduced_chi2(residuals,adjusted_weight_matrix,number_of_obs)

        # Get metadata
        metadata = {
            'mpc_number': self.mpc_number,
            'rms_al(mas)': rms_al *RAD2MAS,
            'rms_ac(mas)': rms_ac * RAD2MAS,
            'reduced_chi2': red_chi2,
            'number_of_observations': len(residuals),
            'number_of_accepted_observations': estimator.accepted_observation_flags.sum(),
            'number_of_rejected_observations': (~estimator.accepted_observation_flags).sum(),
            'initial_propagation_epoch': propagation_epochs[0],
            'final_propagation_epoch': propagation_epochs[-1],
            'estimation_converged': estimator.converged,
            'iterations_performed': estimator.iterations_performed,
        }

        results = EstimationResults(
            config=asdict(self.config), # Save config as readable dict
            metadata=metadata,
            residuals_ra_dec=residuals,
            residuals_al_ac=residuals_alac,
            state_history=state_history,
            parameter_covariance=pod_output.covariance,
            estimated_parameters=pod_output.parameter_history[:, 0], # Pre-correction parameters consistent with states and residuals
            outlier_rejection_flags=estimator.accepted_observation_flags,
            observation_table=self.observation_table,
        )
        return results

    def run_estimation(self,):
        """
        Run the estimation pipeline and save the results
        """
        # Setup bodies object
        bodies = self._bodies_setup()

        # Setup propagator settings
        propagator_settings = self._propagation_settings_setup(bodies)

        # Correct observations
        self._correct_observations(bodies)

        # Setup estimatable parameters
        parameter_settings = self._parameters_setup(propagator_settings, bodies)

        # Setup observation model
        observation_collection = self.gaia_query.to_tudat(bodies)
        observation_model_settings = self._observation_models_setup(observation_collection)

        # Perform estimation
        tudat_estimator = estimation_analysis.Estimator(
            bodies=bodies,
            estimated_parameters=parameter_settings,
            observation_settings=observation_model_settings,
            propagator_settings=propagator_settings,
        )
        estimator = EstimatorWithOutlierRejection(
            tudat_estimator = tudat_estimator,
            observation_collection=observation_collection,
            measurement_covariance_matrix=self.gaia_query._measurement_covariance[self.mpc_number],
            chi2_rej=self.config.chi2_rejection,
            chi2_rec=self.config.chi2_recovery,
            iterations=self.config.maximum_iterations,
            starting_tolerance = self.config.outlier_rejection_start_tol
        )

        pod_output = estimator.perform_estimation()

        # Save outputs
        self._state_transition_interface = estimator.estimator.state_transition_interface
        results = self._get_results(pod_output, estimator)

        return results

    def propagate_covariance(self,
                             epochs: list,
                             parameter_covariance: np.ndarray):
        """
        Propagate covariance matrix to some epoch

        Args:
            epochs (list): Output times for covariance
            parameter_covariance (np.ndarray): Covariance matrix

        Returns:
            dict: Covariance matrices
        """
        covariance_history = estimation_analysis.propagate_covariance(
            parameter_covariance,self._state_transition_interface, epochs
        )
        return covariance_history







