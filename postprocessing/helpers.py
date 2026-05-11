import pandas as pd
import numpy as np

def residuals_radec_to_alac(residual_vector,
                            table):
    """
    Convert RA/DEC residuals to AL/AC

    :param residual_vector: Concatenated RA/DEC residual vector to convert
    :param table: DataFrame that contains original observations in the same order as residuals
    :return:
    """
    assert len(residual_vector) == 2 * len(table)

    residual_vector_alac = []

    # Loop over all observations
    for ii in range(len(table)):

        # Extract ra/dec residual for current observaiton
        residual = residual_vector[[2*ii, 2*ii+1]] # Residuals are ordered as RA, DEC, RA DEC...

        # Multiply right ascension by cos dec for transformation
        residual[0] *= np.cos(table['dec'].iloc[ii])

        # Rotate to AL/AC frame
        residual_alac = table['rotation_matrix'].iloc[ii] @ residual
        # TODO add option to normalize by reported uncertainties
        residual_vector_alac.append(residual_alac)

    residual_vector_alac = np.concatenate(residual_vector_alac)

    return residual_vector_alac