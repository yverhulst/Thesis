import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from postprocessing.helpers import radec_to_alac


def per_observation_uncertainty_alac(observation_covariance: np.ndarray,
                                     astrometry_table: pd.DataFrame) -> np.ndarray:
    """Extract along and across-scan per-observation uncertainty from the observation covariance matrix.

    Parameters
    ----------
    observation_covariance : np.ndarray
        2Nx2N RA/DEC observation covariance matrix
    astrometry_table : pd.DataFrame
        Table containing observations and metadata in same order as observation covariance

    Returns
    -------
    np.ndarray
        Nx2 array of [sigma_AL, sigma_AC] in same order
        """
    jacobians = [radec_to_alac(psa, dec) for psa, dec in astrometry_table[['position_angle_scan', 'dec']].to_numpy()]
    return np.array([
        np.sqrt(np.diag(jac @ observation_covariance[2 * i:2 * i + 2, 2 * i:2 * i + 2] @ jac.T)) for i, jac in enumerate(jacobians)
    ])


def reweight_observation_covariance(observation_covariance: np.ndarray,
                                    astrometry_table: pd.DataFrame,
                                    residuals_al_ac: np.ndarray,
                                    distances: np.ndarray,
                                    number_of_parameters: int,
                                    number_of_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Rescale observation covariance (Vavilov et al. 2026).

    Computes seperate scale factors K for along and across scan observations. Divides the observations into
    N groups based on distance of the asteroid, because astrometry uncertainty is tied to magnitude (thus distance)

    Parameters
    ----------
    observation_covariance : np.ndarray
        2Nx2N RA/DEC observation covariance matrix
    astrometry_table : pd.DataFrame
        Observation and metadata in same order as observation covariance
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

    normalized_residuals = residuals_al_ac[:, 1:] / per_observation_uncertainty_alac(observation_covariance, astrometry_table)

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

    return scaling_matrix @ observation_covariance @ scaling_matrix.T, np.array(k_factors)