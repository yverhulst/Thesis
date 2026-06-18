from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class EstimationResults:

    # Configuration used as dictionary
    config: dict

    # Auxiliary info on estimation run
    metadata: dict

    # Residuals as [t, dRA, dDEC]
    residuals_ra_dec: np.ndarray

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

    def save(self,
             dir_to_save: str | Path):
        """Save results into dir_to_save"""
        dir_to_save = Path(dir_to_save)
        dir_to_save.mkdir(parents=True, exist_ok=True) # Create directory if it does not exist yet

        #  Numerical results
        np.savez(
            dir_to_save / 'numerical.npz',
            residuals_ra_dec = self.residuals_ra_dec,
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
    def load_from_files(cls,
                        dir_to_load: str, ):
        """Load results into an estimationResults object"""
        dir_to_load = Path(dir_to_load)
        numerical_results = np.load(dir_to_load / 'numerical.npz')
        results = cls(
            config = json.loads((dir_to_load / 'config.json').read_text()),
            metadata = json.loads((dir_to_load / 'metadata.json').read_text()),
            residuals_ra_dec = numerical_results['residuals_ra_dec'],
            parameter_covariance = numerical_results['parameter_covariance'],
            estimated_parameters = numerical_results['estimated_parameters'],
            outlier_rejection_flags = numerical_results['outlier_rejection_flags'],
            state_history = numerical_results['state_history'],
            observation_table = pd.read_parquet(dir_to_load / 'observation_table.parquet')
        )
        return results

    @classmethod
    def from_pod_output(cls,
                        pod_output,
                        mpc_number: int,
                        observation_table,
                        outlier_rejection_flags,
                        converged: bool,
                        estimation_config):
        """Load from pod output"""
        observation_epochs = observation_table.epoch.to_numpy()
        residuals = pod_output.residual_history[:,0] # is 2N x 1 since iterations are handled externally
        residuals = np.reshape(residuals, (-1 ,2)) # Reshape into N x 2
        residuals = np.column_stack((observation_epochs, residuals)) # Attach epochs

        # Get state history for final iteration
        simulation_results = pod_output.simulation_results_per_iteration[0] # SingleArcVariationalSimulationResults
        state_history = simulation_results.dynamics_results.state_history
        propagation_epochs = list(state_history.keys())
        state_history_values = list(state_history.values())
        state_history = np.column_stack((propagation_epochs, state_history_values)) # Convert to array

        # Get metadata
        metadata = {
            'mpc_number': mpc_number,
            'number_of_observations': len(residuals),
            'number_of_accepted_observations': outlier_rejection_flags.sum(),
            'number_of_rejected_observations': (~outlier_rejection_flags).sum(),
            'initial_propagation_epoch': propagation_epochs[0],
            'final_propagation_epoch': propagation_epochs[-1],
            'estimation_converged': converged,
        }

        results = cls(
            config = asdict(estimation_config),
            metadata = metadata,
            residuals_ra_dec = residuals,
            state_history = state_history,
            parameter_covariance = pod_output.covariance,
            estimated_parameters = pod_output.parameter_history[:,-1], # TODO check whether this is consistent with returned residuals and cov.
            outlier_rejection_flags = outlier_rejection_flags,
            observation_table = observation_table,
        )
        return results



