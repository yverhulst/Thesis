from Code.simulations.estimation import perform_estimation
from postprocessing.plotters import *
from Code.postprocessing.helpers import residuals_radec_to_alac
RAD_TO_ARCSEC = 206264.8

##################################
# Generate/Load results
##################################
residuals, table = perform_estimation(
    779,
    small_body_perturbations=0,
)

##################################
# Plot results
##################################

# Plot residuals for one asteroid
residual_vector_alac = residuals_radec_to_alac(residuals, table) * RAD_TO_ARCSEC * 1000
epochs = table['epoch'].to_numpy()

fig, axs = plt.subplots(1,2)
plot_residual_over_time(epochs, residual_vector_alac[::2], title='AL', ax=axs[0])
plot_residual_over_time(epochs, residual_vector_alac[1::2], title='AC', ax=axs[1])

plt.show()