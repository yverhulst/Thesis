from tudatpy.estimation import estimation_analysis
import numpy as np
from tudatpy.estimation.estimation_analysis import EstimationOutput
import pandas as pd
from scipy.linalg import block_diag
from dataclasses import dataclass, asdict
from postprocessing.helpers import residuals_radec_to_alac, rms, RAD2MAS, radec_to_alac, get_alac_uncertainties
from simulations.outlier_rejection import EstimatorWithOutlierRejection
from simulations.config import EstimationConfig
from simulations.inputs import EstimationInputs
from simulations.results import EstimationResults
from simulations.setup import EstimationSetup


def reweight_observation_covariance(covariance: np.ndarray,
                                    astrometry_table: pd.DataFrame,
                                    residuals_al_ac: np.ndarray,
                                    distances: np.ndarray,
                                    number_of_parameters: int,
                                    number_of_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Rescale the along- and across-scan uncertainties of each distance group by its K factor (Vavilov et al. 2026).

    Parameters
    ----------
    covariance : np.ndarray
        2Nx2N RA/DEC observation covariance matrix
    astrometry_table : pd.DataFrame
        Observations in the same order as the covariance matrix
    residuals_al_ac : np.ndarray
        Nx3 array of [t, dAL, dAC] residuals of a fit without outlier rejection
    distances : np.ndarray
        Distance between asteroid and Gaia for each observation
    number_of_parameters : int
        Number of estimated parameters
    number_of_groups : int
        Number of equally sized groups, made by sorting the observations by distance

    Returns
    -------
    np.ndarray
        Reweighted 2Nx2N RA/DEC observation covariance matrix
    np.ndarray
        K factors as [K_AL, K_AC] for each group, from closest to farthest group
    """
    if len(distances) // number_of_groups <= number_of_parameters:
        raise ValueError('Too few observations per reweighting group')

    normalized_residuals = residuals_al_ac[:, 1:] / get_alac_uncertainties(astrometry_table)[:, :2]

    # K factors of each group, separately for AL and AC
    k_factors = []
    k_factors_per_observation = np.ones((len(distances), 2))
    for group_indices in np.array_split(np.argsort(distances), number_of_groups):
        k_group = np.sqrt(
            np.sum(normalized_residuals[group_indices] ** 2, axis=0) / (len(group_indices) - number_of_parameters)
        )
        k_factors.append(k_group)
        k_factors_per_observation[group_indices] = k_group

    # Scale AL/AC errors by T = J^-1 diag(K_AL, K_AC) J, with J the RA/DEC to AL/AC jacobian
    jacobians = [radec_to_alac(psa, dec) for psa, dec in astrometry_table[['position_angle_scan', 'dec']].to_numpy()]
    scaling_matrix = block_diag(
        *[np.linalg.inv(jac) @ np.diag(k) @ jac for jac, k in zip(jacobians, k_factors_per_observation)]
    )

    return scaling_matrix @ covariance @ scaling_matrix.T, np.array(k_factors)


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
            self.inputs = estimation_inputs
        else:
            self.inputs = EstimationInputs.load_defaults(estimation_inputs)

        self._state_transition_interface = None


    def propagate_covariance(self,
                             epochs: list | np.ndarray,
                             initial_covariance: np.ndarray) -> dict:
        """Propagate covariance to given epochs"""
        if self._state_transition_interface is None:
            raise RuntimeError('State transition interface not initialized')

        propagated_covariance = estimation_analysis.propagate_covariance(
            initial_covariance=initial_covariance,
            output_times=epochs,
            state_transition_interface=self._state_transition_interface
        )

        return propagated_covariance


    def run_estimation(self,
                       propagate_covariance: bool = False,
                       verbose = True,
                       raise_on_non_converged_estimation = False) -> EstimationResults:
        """Performs estimation using the provided configuration and asteroid dataset. Return is an estimationResults
        object containing all relevant estimation results. The EstimationInputs object is copied upon running because
        it is mutated during setup (filtering + correcting). Corrected/filtered astrometry saved on EstimationResults.

        Parameters
        ----------
        propagate_covariance : bool
            Propagate covariances to same epochs of estimation and store on results
        verbose : bool, optional
            Whether to print the progress of the estimation, by default True.
        raise_on_non_converged_estimation : bool, optional
            If true, raises a runtime error if the estimation could not converge

        Returns
        -------
        EstimationResults
            Results of the estimation, also stored on this instance.
        """
        print_ = print if verbose else lambda *a, **k: None

        # Build the estimation prerequisites (filters the observations to the configured arc)
        print_('Building environment, propagator settings, observation models...')
        setup = EstimationSetup(self.config, self.inputs)

        bodies = setup.build_system_of_bodies()
        propagator_settings = setup.build_propagator_settings(bodies)
        parameters_to_estimate = setup.build_parameters(propagator_settings, bodies)
        astrometry = setup.build_astrometry(bodies)
        observation_collection = astrometry.to_observation_collection(bodies)
        observation_model_settings = setup.build_observation_models(observation_collection)

        mpc_number = self.inputs.mpc_number
        observation_covariance = block_diag(*astrometry._get_observation_covariance(mpc_number))
        consider_covariance, consider_deviations = setup.build_consider_covariance()

        # Perform estimation
        print_('Building estimators...')
        tudat_estimator = estimation_analysis.Estimator(
            bodies=bodies,
            estimated_parameters=parameters_to_estimate,
            observation_settings=observation_model_settings,
            propagator_settings=propagator_settings,
            integrate_on_creation=False
        )
        estimator_settings = dict(
            tudat_estimator = tudat_estimator,
            observation_collection=observation_collection,
            chi2_rej=self.config.chi2_rejection,
            chi2_rec=self.config.chi2_recovery,
            iterations=self.config.maximum_iterations,
            starting_tolerance = self.config.outlier_rejection_start_tol,
            consider_covariance=consider_covariance,
            consider_covariance_deviations=consider_deviations,
        )

        # Reweight observations using the residuals of a fit without outlier rejection
        reweighting_factors = np.array(())
        if self.config.observation_reweighting:
            print_('Starting estimation without outlier rejection for reweighting...\n')
            first_estimator = EstimatorWithOutlierRejection(
                measurement_covariance_matrix=observation_covariance, reject_outliers=False, **estimator_settings
            )
            first_pod_output = first_estimator.perform_estimation()

            if not first_estimator.converged and raise_on_non_converged_estimation:
                raise RuntimeError(f'Estimation for reweighting could not converge for {self.inputs.mpc_number}')

            astrometry_table = astrometry.table
            epochs = astrometry_table.epoch.to_numpy()
            residuals = np.column_stack((epochs, first_pod_output.residual_history[:, 0].reshape(-1, 2)))
            distances = np.array([
                np.linalg.norm(bodies.get(str(mpc_number)).state_in_base_frame_from_ephemeris(t)[:3]
                               - bodies.get('Gaia').state_in_base_frame_from_ephemeris(t)[:3])
                for t in epochs
            ])

            observation_covariance, reweighting_factors = reweight_observation_covariance(
                covariance=observation_covariance,
                astrometry_table=astrometry_table,
                residuals_al_ac=residuals_radec_to_alac(residuals, astrometry_table),
                distances=distances,
                number_of_parameters=len(first_pod_output.parameter_history[:, 0]),
                number_of_groups=self.config.reweighting_groups,
            )
            print_(f'\nReweighting factors [K_AL, K_AC] per group (closest first):\n{reweighting_factors}\n')

        estimator = EstimatorWithOutlierRejection(
            measurement_covariance_matrix=observation_covariance, **estimator_settings
        )
        print_('Starting estimation...\n')
        pod_output = estimator.perform_estimation()
        self._state_transition_interface = tudat_estimator.state_transition_interface
        print_('\nFinished estimation')

        if not estimator.converged and raise_on_non_converged_estimation:
            raise RuntimeError(f'Estimation could not converge for {self.inputs.mpc_number}')

        # Propagate covariance at times of propagated states
        if propagate_covariance:
            state_history = pod_output.simulation_results_per_iteration[0].dynamics_results.state_history
            covariance_matrix_at_state_times = self.propagate_covariance(
                epochs = list(state_history.keys()),
                initial_covariance=pod_output.covariance,
            )
            covariance_matrix_at_state_times = np.vstack(
                [cov for cov in covariance_matrix_at_state_times.values()] # Save as 6Nx6 array
            )
        else:
            covariance_matrix_at_state_times = np.array(())

        estimation_results = self._generate_results(
            pod_output=pod_output,
            estimator=estimator,
            astrometry_table=astrometry.table,
            propagated_covariance=covariance_matrix_at_state_times,
            reweighting_factors=reweighting_factors,
        )

        return estimation_results


    def _generate_results(self,
                          pod_output: EstimationOutput,
                          estimator: EstimatorWithOutlierRejection,
                          astrometry_table: pd.DataFrame,
                          propagated_covariance: np.ndarray,
                          reweighting_factors: np.ndarray,) -> EstimationResults:
        """Generate EstimationResults object"""
        # Post-fit residuals
        residuals = pod_output.residual_history[:, 0]  # is 2N x 1 since iterations are handled externally
        residuals = np.reshape(residuals, (-1, 2))  # Reshape into N x 2
        assert np.array_equal(estimator.observation_collection.get_concatenated_observation_times(),
                              astrometry_table.epoch.to_numpy())
        residuals = np.column_stack((astrometry_table.epoch.to_numpy(), residuals))  # Attach epochs

        # Along/across-scan components
        residuals_alac = residuals_radec_to_alac(residuals, astrometry_table)
        rms_al, rms_ac = rms(residuals_alac[:, 1]), rms(residuals_alac[:, 2])

        # State history of final iteration
        simulation_results = pod_output.simulation_results_per_iteration[0]  # SingleArcVariationalSimulationResults
        state_history = simulation_results.dynamics_results.state_history
        propagation_epochs = list(state_history.keys())
        state_history_values = list(state_history.values())
        state_history = np.column_stack((propagation_epochs, state_history_values))  # Convert to array

        # Covariance including contribution of consider parameters
        if self.config.consider_covariance:
            covariance_with_consider = pod_output.covariance_with_consider_parameters
            consider_covariance_contribution = pod_output.consider_covariance_contribution
        else:
            covariance_with_consider = np.array(())
            consider_covariance_contribution = np.array(())

        # adjusted_weight_matrix = estimator._get_weight_matrix() # Corresponds to final iteration
        # red_chi2 = reduced_chi2(residuals, adjusted_weight_matrix, estimator.number_of_accepted_obs)

        # Get metadata
        metadata = {
            'mpc_number': self.inputs.mpc_number,
            'rms_al(mas)': rms_al * RAD2MAS,
            'rms_ac(mas)': rms_ac * RAD2MAS,
            #  'reduced_chi2': red_chi2,
            'number_of_observations': len(residuals),
            'number_of_accepted_observations': estimator.accepted_observation_flags.sum(),
            'number_of_rejected_observations': (~estimator.accepted_observation_flags).sum(),
            'initial_propagation_epoch': propagation_epochs[0],
            'final_propagation_epoch': propagation_epochs[-1],
            'estimation_converged': estimator.converged,
            'iterations_performed': estimator.iterations_performed,
            'estimation_epoch': self.config.estimation_epoch,
            'asteroid_diameter': self.inputs.diameter,
            'asteroid_semi_axes': self.inputs.semi_axes,
            'consider_covariance': self.config.consider_covariance,
            'number_of_consider_parameters': len(estimator.consider_covariance),
            'reweighting_factors': reweighting_factors.tolist(), # [K_AL, K_AC] per distance group (empty if off)
        }

        return EstimationResults(
            config=asdict(self.config),  # Save config as readable dict
            metadata=metadata,
            residuals_ra_dec=residuals,
            residuals_al_ac=residuals_alac,
            state_history=state_history,
            parameter_covariance=pod_output.covariance,
            estimated_parameters=pod_output.parameter_history[:, 0],# Pre-correction parameters consistent with states and residuals
            outlier_rejection_flags=estimator.accepted_observation_flags,
            astrometry_table=astrometry_table,
            parameter_covariance_over_time=propagated_covariance,
            parameter_covariance_with_consider=covariance_with_consider,
            consider_covariance_contribution=consider_covariance_contribution,
        )
