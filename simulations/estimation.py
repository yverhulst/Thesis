from tudatpy.estimation import estimation_analysis
import numpy as np
from simulations.outlier_rejection import EstimatorWithOutlierRejection
from simulations.config import EstimationConfig
from simulations.asteroid_data import AsteroidData
from simulations.results import EstimationResults
from simulations.setup import EstimationSetup

class Estimation:

    def __init__(self,
                 estimation_configuration: EstimationConfig,
                 asteroid: AsteroidData | int, ):
        """
        Wrapper for estimation logic

        Args
        ----
        estimation_configuration : EstimationConfig
            Configuration dataclass that contains info on how estimation should be done
        asteroid : AsteroidData | int
            Dataclass containing all information on the asteroid used in the estimation. If int, data is loaded
            for this asteroid
        """
        self.config = estimation_configuration
        if isinstance(asteroid, AsteroidData):
            self.asteroid = asteroid.copy() # AsteroidData is mutated. Copy so that it can be reused
        else:
            self.asteroid = AsteroidData(mpc_number=asteroid)

        # Initialize post-run variables
        self._state_transition_interface = None # Necessary for covariance propagation
        self.results = None

    @property
    def mpc_number(self):
        """MPC number of the estimated asteroid"""
        return self.asteroid.mpc_number


    def run_estimation(self, ) -> EstimationResults:
        """Perform estimation and return results"""
        # Build the estimation prerequisites (filters the observations to the configured arc)
        setup = EstimationSetup(self.config, self.asteroid)

        bodies = setup.build_bodies()
        propagator_settings = setup.build_propagator_settings(bodies)
        parameters_to_estimate = setup.build_parameters(propagator_settings, bodies)
        observation_collection = setup.build_observation_collection(bodies)
        observation_model_settings = setup.build_observation_models(observation_collection)

        # Perform estimation
        tudat_estimator = estimation_analysis.Estimator(
            bodies=bodies,
            estimated_parameters=parameters_to_estimate,
            observation_settings=observation_model_settings,
            propagator_settings=propagator_settings,
            integrate_on_creation=False
        )
        estimator = EstimatorWithOutlierRejection(
            tudat_estimator = tudat_estimator,
            observation_collection=observation_collection,
            measurement_covariance_matrix=self.asteroid.astrometry.get_observation_covariance_matrix(self.mpc_number),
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
        results = EstimationResults.from_estimation(
            pod_output, estimator, self.config, self.asteroid, setup.estimation_epoch
        )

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
        if self._state_transition_interface is None:
            raise RuntimeError('Cannot propagate covariance matrix, no estimation performed.')

        covariance_history = estimation_analysis.propagate_covariance(
            parameter_covariance,self._state_transition_interface, epochs
        )
        return covariance_history
