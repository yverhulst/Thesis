from run_simulations import pre_fit_analysis
import numpy as np
import pickle as pkl
from plotters import *
RAD_TO_ARCSEC = 206264.8

def residuals_radec_to_alac(residual_vector,
                            table):
    """
    Convert RA/DEC residuals to AL/AC

    :param residual_vector: RA/DEC residual vector to convert
    :param table: DataFrame that contains original observations in the same order as residuals
    :return:
    """
    assert len(residual_vector) == 2 * len(table)

    residual_vector_alac = []

    # Loop over all observations
    for ii in range(len(table)):

        # Extract ra/dec residual for current observaiton
        residual = residual_vector[[2*ii, 2*ii+1]] # Residuals are ordered as RA, DEC, RA DEC...

        # Rotate to AL/AC frame
        residual_alac = table['rotation_matrix'].iloc[ii] @ residual
        # TODO add option to normalize by reported uncertainties
        residual_vector_alac.append(residual_alac)

    residual_vector_alac = np.concatenate(residual_vector_alac)

    return residual_vector_alac


# Run for 250 asteroids
asteroid_select = np.linspace(100, 10000, 250)
asteroid_select = [int(num) for num in asteroid_select]

#pre_fit_analysis(asteroid_select, write_to_file='pre_fit_analysis_results.pkl')
with open('pre_fit_analysis_results.pkl', 'rb') as f:
    results = pkl.load(f)

# Plot histograms of AL/AC residuals
residual_dict = results[0]
observation_table = results[1]

fig, axs = plt.subplots(1,2)
for mpc, residual_vector in residual_dict.items():

    table = observation_table[observation_table['number_mp'] == mpc]
    if len(table) == 0:
        continue

    residual_vector_alac = residuals_radec_to_alac(residual_vector, table) # RAD
    residual_vector_alac *= RAD_TO_ARCSEC * 1000
    plot_residual_histogram(residual_vector_alac[::2], title='Along-scan', ax=axs[0], bins=50)
    plot_residual_histogram(residual_vector_alac[1::2], title='Across-scan', ax=axs[1], bins=50)



# Plot residuals for one asteroid
asteroid_nr = asteroid_select[100]
residual_vector = residual_dict[asteroid_nr]
table = observation_table[observation_table['number_mp'] == asteroid_nr]
residual_vector_alac = residuals_radec_to_alac(residual_vector, table) * RAD_TO_ARCSEC * 1000
epochs = table['epoch'].to_numpy()

fig, axs = plt.subplots(1,2)
plot_residual_over_time(epochs, residual_vector_alac[::2], title='Along-scan', ax=axs[0])
plot_residual_over_time(epochs, residual_vector_alac[1::2], title='Across-scan', ax=axs[1])

plt.show()