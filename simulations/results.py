from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from postprocessing.helpers import rms, reduced_chi2, residuals_radec_to_alac, RAD2MAS

@dataclass(frozen=True)
class EstimationResults:

    # Configuration used as dictionary
    config: dict

    # Auxiliary info on estimation run
    metadata: dict

    # Residuals as [t, dRA, dDEC]
    residuals_ra_dec: np.ndarray

    # Residuals as [t, dAL, dAC]
    residuals_al_ac: np.ndarray

    # State history as [t, x, y, z, vx, vy, vz]
    state_history: np.ndarray

    # Covariance of estimated parameters
    parameter_covariance: np.ndarray

    # Estimated parameter set
    estimated_parameters: np.ndarray

    # Accepted/rejected observations (true = accepted, false = rejected)
    outlier_rejection_flags: np.ndarray

    # Observation table
    observation_table: pd.DataFrame

    @classmethod
    def from_estimation(cls,
                        pod_output,
                        estimator,
                        config,
                        asteroid,
                        estimation_epoch: float):
        """
        Build the results object from the raw output of an estimation run

        Args:
            pod_output: EstimationAnalysisOutput object
            estimator (EstimatorWithOutlierRejection): Estimator that produced the output
            config (EstimationConfig): Configuration used for the estimation
            asteroid (AsteroidData): Data of the estimated asteroid, holding the observations used in the fit
            estimation_epoch (float): Epoch at which parameters were estimated
        """
        observation_table = asteroid.astrometry.table
        residuals = pod_output.residual_history[:, 0]  # is 2N x 1 since iterations are handled externally
        residuals = np.reshape(residuals, (-1, 2))  # Reshape into N x 2
        residuals = np.column_stack((observation_table.epoch.to_numpy(), residuals))  # Attach epochs

        # Get state history for final iteration
        simulation_results = pod_output.simulation_results_per_iteration[0]  # SingleArcVariationalSimulationResults
        state_history = simulation_results.dynamics_results.state_history
        propagation_epochs = list(state_history.keys())
        state_history_values = list(state_history.values())
        state_history = np.column_stack((propagation_epochs, state_history_values))  # Convert to array

        # Get goodness-of-fit
        residuals_alac = residuals_radec_to_alac(residuals, observation_table)
        rms_al, rms_ac = rms(residuals_alac[:,1]), rms(residuals_alac[:,2])
        adjusted_weight_matrix = estimator._get_weight_matrix() # Corresponds to final iteration
        red_chi2 = reduced_chi2(residuals, adjusted_weight_matrix, estimator.number_of_accepted_obs)

        # Get metadata
        metadata = {
            'mpc_number': asteroid.mpc_number,
            'rms_al(mas)': rms_al * RAD2MAS,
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
            'asteroid_diameter': asteroid.diameter,
            'asteroid_semi_axes': asteroid.semi_axes,
        }

        results = cls(
            config=asdict(config), # Save config as readable dict
            metadata=metadata,
            residuals_ra_dec=residuals,
            residuals_al_ac=residuals_alac,
            state_history=state_history,
            parameter_covariance=pod_output.covariance,
            estimated_parameters=pod_output.parameter_history[:, 0], # Pre-correction parameters consistent with states and residuals
            outlier_rejection_flags=estimator.accepted_observation_flags,
            observation_table=observation_table,
        )
        return results

    def save(self,
             dir_to_save: str | Path):
        """Save results into dir_to_save"""
        dir_to_save = Path(dir_to_save)
        dir_to_save.mkdir(parents=True, exist_ok=True) # Create directory if it does not exist yet

        #  Numerical results
        np.savez(
            dir_to_save / 'numerical.npz',
            residuals_ra_dec = self.residuals_ra_dec,
            residuals_al_ac = self.residuals_al_ac,
            parameter_covariance = self.parameter_covariance,
            estimated_parameters = self.estimated_parameters,
            outlier_rejection_flags = self.outlier_rejection_flags,
            state_history = self.state_history,
        )
        # Observations
        self.observation_table.to_parquet(dir_to_save / 'observation_table.parquet')

        # Configuration
        (dir_to_save / 'config.json').write_text(json.dumps(self.config, indent=2, default=str))

        # Metadata
        (dir_to_save / 'metadata.json').write_text(json.dumps(self.metadata, indent=2, default=str))

    @classmethod
    def load(cls,
             dir_to_load: str | Path):
        """Load results into an estimationResults object"""
        dir_to_load = Path(dir_to_load)

        numerical_results = np.load(dir_to_load / 'numerical.npz')

        results = cls(
            config = json.loads((dir_to_load / 'config.json').read_text()),
            metadata = json.loads((dir_to_load / 'metadata.json').read_text()),
            residuals_ra_dec = numerical_results['residuals_ra_dec'],
            residuals_al_ac = numerical_results['residuals_al_ac'],
            parameter_covariance = numerical_results['parameter_covariance'],
            estimated_parameters = numerical_results['estimated_parameters'],
            outlier_rejection_flags = numerical_results['outlier_rejection_flags'],
            state_history = numerical_results['state_history'],
            observation_table = pd.read_parquet(dir_to_load / 'observation_table.parquet')
        )

        return results


