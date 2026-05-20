import pandas as pd
import numpy as np

def residuals_radec_to_alac(residuals_array,
                            observation_table):
    """
    Convert RA/DEC residuals to AL/AC

    Args:
        residuals_array (np.ndarray): Nx3 array of time + RA,DEC residuals
        observation_table (pd.DataFrame): Table that contains observations and associated position angles

    Returns:
        np.ndarray: New Nx3 array of time + AL,AC residuals
    """
    # Input checks
    assert residuals_array.shape[1] == 3
    epochs = residuals_array[:, 0]
    temp = observation_table[observation_table['epoch'].isin(epochs)] # Match table entries with residual entries
    assert np.array_equal(epochs, temp['epoch'].values)

    residuals_array_alac = np.zeros_like(residuals_array)
    residuals_array_alac[:,0] = residuals_array[:,0]

    # Loop over all observations
    for i, row in enumerate(residuals_array):

        # Extract ra/dec residual for current observaiton
        residual_radec = row[1:] # Remove time value

        # Get rotation from RA/DEC to AL/AC
        pas = temp['position_angle_scan'].iloc[i]
        rotation_matrix = np.array(
            [
                [np.sin(pas), np.cos(pas)],
                [-np.cos(pas), np.sin(pas)],
            ]
        )

        # calculate residual and correct RA by cosine of DEC
        cos_dec = np.cos(temp['dec'].iloc[i])
        residual_alac = rotation_matrix @ (residual_radec * np.array([cos_dec, 1]))
        residuals_array_alac[i, 1:] = residual_alac

    return residuals_array_alac