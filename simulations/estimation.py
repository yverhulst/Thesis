from tudatpy.estimation import estimation_analysis
import numpy as np
from simulations.outlier_rejection import EstimatorWithOutlierRejection
from simulations.config import EstimationConfig
from simulations.inputs import EstimationInputs
from simulations.results import EstimationResults
from simulations.setup import EstimationSetup

class Estimation:

    def __init__(self,
                 estimation_configuration: EstimationConfig,
                 estimation_inputs: EstimationInputs | int):
        """Wrapper for estimation logic.

        Parameters
        ----------
        estimation_configuration : EstimationConfig
            Settings defining how the estimation is done.
        estimation_inputs : EstimationInputs | int
            Consolidated estimation inputs. If int, data is loaded for that asteroid
        """
        self.config = estimation_configuration
        if isinstance(estimation_inputs, EstimationInputs):
            self._inputs = estimation_inputs
        else:
            self._inputs = EstimationInputs.load_defaults(estimation_inputs)

        # Initialize post-run variables
        self._state_transition_interface = None # Necessary for covariance propagation
        self.results = None


    def run_estimation(self,
                       verbose = True,
                       raise_on_non_converged_estimation = False) -> EstimationResults:
        """Performs estimation using the provided configuration and asteroid dataset. Return is an estimationResults
        object containing all relevant estimation results. The EstimationInputs object is copied upon running because
        it is mutated during setup (filtering + correcting). Corrected/filtered astrometry saved on EstimationResults.

        Parameters
        ----------
        verbose : bool, optional
            Whether to print the progress of the estimation, by default True.
        raise_on_non_converged_estimation : bool, optional
            If true, raises a runtime error if the estimation could not converge

        Returns
        -------
        EstimationResults
            Results of the estimation, also stored on this instance.
        """
        # Copy instance of estimation inputs because it is mutated during setup
        inputs = self._inputs.copy()

        print_ = print if verbose else lambda *a, **k: None

        # Build the estimation prerequisites (filters the observations to the configured arc)
        print_('Building environment, propagator settings, observation models...')
        setup = EstimationSetup(self.config, inputs)

        bodies = setup.build_system_of_bodies()
        propagator_settings = setup.build_propagator_settings(bodies)
        parameters_to_estimate = setup.build_parameters(propagator_settings, bodies)
        observation_collection = setup.build_observation_collection(bodies)
        observation_model_settings = setup.build_observation_models(observation_collection)

        mpc_number = inputs.mpc_number
        observation_covariance = inputs.astrometry.get_observation_covariance_matrix(mpc_number)

        # Perform estimation
        print_('Building estimators...')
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
            measurement_covariance_matrix=observation_covariance,
            chi2_rej=self.config.chi2_rejection,
            chi2_rec=self.config.chi2_recovery,
            iterations=self.config.maximum_iterations,
            starting_tolerance = self.config.outlier_rejection_start_tol
        )
        print_('Starting estimation...\n')
        pod_output = estimator.perform_estimation()
        print_('\nFinished estimation')

        if not estimator.converged and raise_on_non_converged_estimation:
            raise RuntimeError(f'Estimation could not converge for {inputs.mpc_number}')

        # Save outputs
        self._state_transition_interface = estimator.estimator.state_transition_interface
        self.results = EstimationResults.from_estimation(
            pod_output, estimator, self.config, inputs
        )

        return self.results

    def propagate_covariance(self,
                             epochs: list,
                             parameter_covariance: np.ndarray | None = None):
        """Propagate a covariance matrix to the given epochs.
        Must be run after calling run_estimation since a state-transition-interface must be available.

        Parameters
        ----------
        epochs : list
            Output times for the covariance.
        parameter_covariance : np.ndarray, optional
            Covariance matrix to propagate, by default the covariance of the last estimation run.

        Returns
        -------
        dict
            Covariance matrix at each epoch.
        """
        if self._state_transition_interface is None:
            raise RuntimeError('Cannot propagate covariance matrix, no estimation performed.')

        if parameter_covariance is None:
            parameter_covariance = self.results.parameter_covariance

        covariance_history = estimation_analysis.propagate_covariance(
            parameter_covariance,self._state_transition_interface, epochs
        )
        return covariance_history
