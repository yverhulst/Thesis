from Code.simulations.estimation import orbit_determination_analysis
from postprocessing.plotters import *
from Code.postprocessing.helpers import residuals_radec_to_alac
RAD_TO_ARCSEC = 206264.8

##################################
# Generate/Load results
##################################
# asteroid_mpc_numbers = np.linspace(400, 1000, 100)
# asteroid_mpc_numbers = [int(num) for num in asteroid_mpc_numbers]
ast = 125
output = orbit_determination_analysis(
    ast,
    correct_photocenter=True,
    light_bending_bodies=['Sun', 'Earth','Mercury','Mars','Venus','Jupiter','Saturn'],
    load_archive_from_file_path='data/SsoObservation/'
)
# with open('EstimationResults400to1000_no_lightbending.pkl', 'rb') as f:
#     output = pkl.load(f)

##################################
# Plot results
##################################

residual_vectors, observation_tables, parameter_vectors = output
#
# print(f'Number of objects: {len(residual_vectors.keys())}')
#
# fig, axs = plt.subplots(1,2)
# residuals_alac_combined = [] # Long array of all residuals for all asteroids
#
# for mpc_number in asteroid_mpc_numbers:
#
#     residual_vector = residual_vectors[mpc_number]
#     table = observation_tables[mpc_number]
#
#     # if len(table) == 0:
#     #     continue
#
#     residual_vector_alac = residuals_radec_to_alac(residual_vector, table) # RAD
#     residual_vector_alac *= RAD_TO_ARCSEC * 1000
#     residuals_alac_combined.append(residual_vector_alac)
#     plot_residual_histogram(residual_vector_alac[::2], title='Along-scan', ax=axs[0], bins=50)
#     plot_residual_histogram(residual_vector_alac[1::2], title='Across-scan', ax=axs[1], bins=50)
#
# # Some statistics
# residuals_alac_combined = np.concatenate(residuals_alac_combined)
# mean_al = np.mean(residuals_alac_combined[::2])
# mean_ac = np.mean(residuals_alac_combined[1::2])
# std_al = np.std(residuals_alac_combined[::2])
# std_ac = np.std(residuals_alac_combined[1::2])
# print(f'Mean Along-scan {mean_al}; \nMean Across-scan {mean_ac}')
# print(f'STDEV Along-scan {std_al}; \nSTDEV Across-scan {std_ac}')

# Plot residuals for one asteroid
asteroid_to_plot = ast
residual_vector = residual_vectors[asteroid_to_plot]
table = observation_tables[asteroid_to_plot]
#table = observation_table[observation_table['number_mp'] == asteroid_nr]
residual_vector_alac = residuals_radec_to_alac(residual_vector, table) * RAD_TO_ARCSEC * 1000
epochs = table['epoch'].to_numpy()
epochs=table['solar_phase_angle'].to_numpy()

fig, axs = plt.subplots(1,2)
plot_residual_over_time(epochs, residual_vector_alac[::2], title='RA', ax=axs[0])
plot_residual_over_time(epochs, residual_vector_alac[1::2], title='DEC', ax=axs[1])

plt.show()