from Code.simulations.config import EstimationConfig
from Code.simulations.estimation_pipeline import EstimationPipeline
import numpy as np
from Code.postprocessing.plotters import plot_residual_over_time
import matplotlib.pyplot as plt

##################################
# Generate/Load results
##################################
mpc_number = 779
config = EstimationConfig(chi2_rejection=8, chi2_recovery=7)
estimation = EstimationPipeline(config, mpc_number)

estimation.run_estimation()


##################################
# Plot results
##################################
residuals_array_accepted = np.load(f'output/config1_{mpc_number}_residuals_alac_acc.npy')
residuals_array_rejected = np.load(f'output/config1_{mpc_number}_residuals_alac_rej.npy')
number_of_accepted_obs = len(residuals_array_accepted)
number_of_rejected_obs = len(residuals_array_rejected)
print(f'Number of accepted observations {number_of_accepted_obs}')
print(f'Number of rejected observations {number_of_rejected_obs}')


# Convert units to MAS
RAD_TO_ARCSEC = 206264.8
residuals_array_accepted[:, 1:] *= RAD_TO_ARCSEC * 1e3
residuals_array_rejected[:, 1:] *= RAD_TO_ARCSEC * 1e3

# Convert time to year
epoch_to_yr = 1/(365.25*86400)
residuals_array_accepted[:, 0] *= epoch_to_yr
residuals_array_rejected[:, 0] *= epoch_to_yr
residuals_array_accepted[:,0] += 2000
residuals_array_rejected[:,0] += 2000

# Plot residuals over time
fig, ax = plt.subplots(1,2)
plot_residual_over_time(residuals_array_accepted[:, 0], residuals_array_accepted[:,1],
                        label='Accepted', marker='o', ax=ax[0], color='green',
                        facecolors='none', marker_size=30, title=f'AL residuals for asteroid {mpc_number}')
plot_residual_over_time(residuals_array_rejected[:,0], residuals_array_rejected[:,1], label='Rejected', marker='x', ax=ax[0],
                        marker_size=30, title=f'AL residuals for asteroid {mpc_number}')
plot_residual_over_time(residuals_array_accepted[:,0], residuals_array_accepted[:,2], label='Accepted', marker='o', color='green',
                        facecolors='none', marker_size=30, title=f'AC residuals for asteroid {mpc_number}', ax=ax[1])
plot_residual_over_time(residuals_array_rejected[:,0], residuals_array_rejected[:,2], label='Rejected', marker='x', ax=ax[1],
                        marker_size=30, title=f'AC for asteroid {mpc_number}')
plt.show()

