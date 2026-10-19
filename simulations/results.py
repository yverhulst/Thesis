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

    # Residuals as [t, dAL, dAC]
    residuals_al_ac: np.ndarray

    # Residuals as [t, dAL/sig_AL, dAC/sig_AC], normalized by the observation covariance used in the fit
    residuals_al_ac_normalized: np.ndarray

    # State history as [t, x, y, z, vx, vy, vz]
    state_history: np.ndarray

    # Covariance of estimated parameters
    parameter_covariance: np.ndarray

    # Estimated parameter set
    estimated_parameters: np.ndarray

    # Accepted/rejected observations (true = accepted, false = rejected)
    outlier_rejection_flags: np.ndarray

    # Filtered/corrected astrometry
    astrometry_table: pd.DataFrame

    # Covariance at state history times
    parameter_covariance_over_time: np.ndarray

    # Covariance of estimated parameters including contribution of consider parameters (empty if not considered)
    parameter_covariance_with_consider: np.ndarray

    # Contribution of consider parameters to covariance of estimated parameters (empty if not considered)
    consider_covariance_contribution: np.ndarray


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
            residuals_al_ac_normalized = self.residuals_al_ac_normalized,
            parameter_covariance = self.parameter_covariance,
            estimated_parameters = self.estimated_parameters,
            outlier_rejection_flags = self.outlier_rejection_flags,
            state_history = self.state_history,
            parameter_covariance_over_time = self.parameter_covariance_over_time,
            parameter_covariance_with_consider = self.parameter_covariance_with_consider,
            consider_covariance_contribution = self.consider_covariance_contribution,
        )
        # Observations
        self.astrometry_table.to_parquet(dir_to_save / 'astrometry_table.parquet')

        # Configuration
        (dir_to_save / 'config.json').write_text(json.dumps(self.config, indent=2, default=str))

        # Metadata
        (dir_to_save / 'metadata.json').write_text(json.dumps(self.metadata, indent=2, default=str))


    @classmethod
    def load(cls,
             dir_to_load: str | Path):
        """Load results into an estimationResults object"""
        def try_loading(results, key):
            """Try loading from numerical results and return empty array if not present for compatibility reasons"""
            try:
                return results[key]
            except KeyError:
                return np.array(())

        dir_to_load = Path(dir_to_load)
        numerical_results = np.load(dir_to_load / 'numerical.npz')

        return cls(
            config = json.loads((dir_to_load / 'config.json').read_text()),
            metadata = json.loads((dir_to_load / 'metadata.json').read_text()),
            residuals_ra_dec = numerical_results['residuals_ra_dec'],
            residuals_al_ac = numerical_results['residuals_al_ac'],
            residuals_al_ac_normalized = try_loading(numerical_results, 'residuals_al_ac_normalized'),
            parameter_covariance = numerical_results['parameter_covariance'],
            estimated_parameters = numerical_results['estimated_parameters'],
            outlier_rejection_flags = numerical_results['outlier_rejection_flags'],
            state_history = numerical_results['state_history'],
            astrometry_table= pd.read_parquet(dir_to_load / 'astrometry_table.parquet'),
            parameter_covariance_over_time = try_loading(numerical_results,'parameter_covariance_over_time'),
            parameter_covariance_with_consider = try_loading(numerical_results,'parameter_covariance_with_consider'),
            consider_covariance_contribution = try_loading(numerical_results,'consider_covariance_contribution'),
        )



