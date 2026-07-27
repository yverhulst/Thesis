from tudatpy.dynamics import propagation_setup, parameters_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
import numpy as np
from tudatpy.data.gaia import GaiaAstrometry
from simulations.outlier_rejection import EstimatorWithOutlierRejection
from simulations.config import EstimationConfig
from simulations.results import EstimationResults
from dataclasses import asdict
from postprocessing.helpers import rms, reduced_chi2, residuals_radec_to_alac, RAD2MAS
from simulations.helpers import DynamicsBuilder, retrieve_asteroid_diameter
from tudatpy.dynamics.environment_setup.ephemeris import tabulated,  EphemerisSettings
from pathlib import Path

ARCHIVE_DIRECTORY = Path.cwd() /'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'

class Estimation:

    def __init__(self,
                 estimation_configuration: EstimationConfig,
                 mpc_number: int,
                 custom_gaia_astrometry: GaiaAstrometry = None,
                 custom_reference_ephemeris: dict | EphemerisSettings = None,
                 custom_asteroid_diameter: float = None, ):
        """
        Wrapper for estimation logic

        Args:
            estimation_configuration: Configuration object
            mpc_number: MPC number of asteroid to run estimation on
            custom_gaia_astrometry: GaiaAstrometry object
            custom_reference_ephemeris: Custom reference ephemeris in barycentric J2000 form
            custom_asteroid_diameter: Custom asteroid diameter
        """
        self.config = estimation_configuration
        self.mpc_number = mpc_number
        self.gaia_astrometry = custom_gaia_astrometry
        self.asteroid_diameter = custom_asteroid_diameter
        if isinstance(custom_reference_ephemeris, dict):
            self.reference_ephemeris = tabulated(custom_reference_ephemeris, 'SSB', 'J2000')
        else:
            self.reference_ephemeris = custom_reference_ephemeris

        self._state_transition_interface = None # Necessary for covariance propagation

    @property
    def observation_table(self):
        """Return a copy of observations"""
        return self.gaia_astrometry.table


    def _load_asteroid_data(self):
        """Load external asteroid data not given in init"""
        # Observations
        if self.gaia_astrometry is None:
            print('Loading observations...')
            self.gaia_astrometry = GaiaAstrometry.load_from_local_archive(
                ARCHIVE_DIRECTORY, self.mpc_number
            )

        # Reference ephemeris from Horizons
        if self.reference_ephemeris is None:
            print('Retrieving reference ephemeris data from JPL Horizons...')
            step_size = 12 * 60
            buffer = 2 * 30 * 86400
            start_time = self.config.observation_start - buffer
            end_time = self.config.observation_end + buffer
            query = HorizonsQuery(
                query_id=f'{self.mpc_number};',
                location='@SSB',
                epoch_start=start_time,
                epoch_end=end_time,
                epoch_step=f'{step_size}m',
                extended_query=True
            )
            self.reference_ephemeris = query.create_ephemeris_tabulated(
                'SSB', 'J2000'
            )
        # Asteroid diameter
        if self.asteroid_diameter is None:
            print('Retrieving asteroid diameter from JPL SBDB...')
            self.asteroid_diameter = retrieve_asteroid_diameter(self.mpc_number)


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

        self.gaia_astrometry.correct_observations(
            bodies = bodies,
            diameters = {self.mpc_number : self.asteroid_diameter},
            light_deflection_bodies = light_bending_bodies,
            correct_photocenter = self.config.correct_photocenter
        )

    def _get_results(self,
                     pod_output,
                     estimator,
                     estimation_epoch) -> EstimationResults:
        """
        Build the EstimationResults object from estimation output

        Args:
            pod_output: EstimationAnalysisOutput object
            estimator: EstimatorWithOutlierRejection object
            estimation_epoch (float): Epoch at which parameters were estimated.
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
            'estimation_epoch': estimation_epoch,
            'asteroid_diameter': self.asteroid_diameter,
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

    def run_estimation(self, ) -> EstimationResults:
        """Perform estimation and return results"""
        # Load external asteroid data
        self._load_asteroid_data()
        self.gaia_astrometry.filter(
            epoch_start = self.config.observation_start,
            epoch_end = self.config.observation_end,
        )

        builder = DynamicsBuilder(self.config, self.mpc_number)

        # Setup bodies object
        bodies = builder.build_system_of_bodies(
            self.gaia_astrometry.get_gaia_ephemeris(self.config.gaia_geocentric),
            self.reference_ephemeris,
        )

        # Estimate state halfway across observational arc
        estimation_epoch = (self.config.observation_start + self.config.observation_end) / 2

        # Retrieve initial guess from reference ephemeris
        initial_state_guess = bodies.get(str(self.mpc_number)).ephemeris.cartesian_state(estimation_epoch)

        # Set up termination condition
        termination_forward = propagation_setup.propagator.time_termination(
            self.config.observation_end + self.config.buffer_time
        )
        termination_backward = propagation_setup.propagator.time_termination(
            self.config.observation_start - self.config.buffer_time
        )
        termination_condition = propagation_setup.propagator.non_sequential_termination(
            termination_forward, termination_backward)

        propagator_settings = builder.build_propagator_settings(
            bodies, initial_state_guess, estimation_epoch, termination_condition
        )

        # Setup estimatable parameters
        parameter_settings = self._parameters_setup(propagator_settings, bodies)

        # Correct observations for photocenter and relativity
        self._correct_observations(bodies)

        # Setup observation model
        observation_collection = self.gaia_astrometry.to_observation_collection(bodies)
        observation_model_settings = self._observation_models_setup(observation_collection)

        # Perform estimation
        tudat_estimator = estimation_analysis.Estimator(
            bodies=bodies,
            estimated_parameters=parameter_settings,
            observation_settings=observation_model_settings,
            propagator_settings=propagator_settings,
            integrate_on_creation=False
        )
        estimator = EstimatorWithOutlierRejection(
            tudat_estimator = tudat_estimator,
            observation_collection=observation_collection,
            measurement_covariance_matrix=self.gaia_astrometry.get_observation_covariance_matrix(self.mpc_number),
            chi2_rej=self.config.chi2_rejection,
            chi2_rec=self.config.chi2_recovery,
            iterations=self.config.maximum_iterations,
            starting_tolerance = self.config.outlier_rejection_start_tol
        )
        print('Starting estimation...\n')
        pod_output = estimator.perform_estimation()
        print('\nFinished estimation')
        # Save outputs
        self._state_transition_interface = estimator.estimator.state_transition_interface
        results = self._get_results(pod_output, estimator, estimation_epoch)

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