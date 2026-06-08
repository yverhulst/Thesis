from Code.simulations.estimation import perform_estimation
from postprocessing.plotters import *
from Code.postprocessing.helpers import residuals_radec_to_alac


##################################
# Generate/Load results
##################################
# Options
mpc_number = 779
correct_photocenter = True
small_body_perturbations = 1 # 16 most massive
relativistic_bodies = ['Sun','Earth','Mercury','Venus','Moon','Mars','Jupiter','Saturn','Uranus','Neptune']

# Run
output = perform_estimation(
    mpc_number=mpc_number,
    correct_photocenter=correct_photocenter,
    small_body_perturbations=small_body_perturbations,
    relativistic_effects_body_list=relativistic_bodies,
)

##################################
# Plot results
##################################
residuals_array_accepted, residuals_array_rejected, _, observation_table = output
number_of_accepted_obs = len(residuals_array_accepted)
number_of_rejected_obs = len(residuals_array_rejected)
print(f'Number of accepted observations {number_of_accepted_obs}')
print(f'Number of rejected observations {number_of_rejected_obs}')

# Convert to RA/DEC
residuals_acc_alac = residuals_radec_to_alac(residuals_array_accepted, observation_table)
residuals_rej_alac = residuals_radec_to_alac(residuals_array_rejected, observation_table)

# Convert units to MAS
RAD_TO_ARCSEC = 206264.8
residuals_acc_alac[:, 1:] *= RAD_TO_ARCSEC * 1e3
residuals_rej_alac[:, 1:] *= RAD_TO_ARCSEC * 1e3

# Convert time to year
epoch_to_yr = 1/(365.25*86400)
residuals_acc_alac[:, 0] *= epoch_to_yr
residuals_rej_alac[:, 0] *= epoch_to_yr
residuals_acc_alac[:,0] += 2000
residuals_rej_alac[:,0] += 2000

# Plot residuals over time
fig, ax = plt.subplots(1,2)
plot_residual_over_time(residuals_acc_alac[:, 0], residuals_acc_alac[:,1],
                        label='Accepted', marker='o', ax=ax[0], color='green',
                        facecolors='none', marker_size=30, title=f'AL residuals for asteroid {mpc_number}')
plot_residual_over_time(residuals_rej_alac[:,0], residuals_rej_alac[:,1], label='Rejected', marker='x', ax=ax[0],
                        marker_size=30, title=f'AL residuals for asteroid {mpc_number}')
plot_residual_over_time(residuals_acc_alac[:,0], residuals_acc_alac[:,2], label='Accepted', marker='o', color='green',
                        facecolors='none', marker_size=30, title=f'AC residuals for asteroid {mpc_number}', ax=ax[1])
plot_residual_over_time(residuals_rej_alac[:,0], residuals_rej_alac[:,2], label='Rejected', marker='x', ax=ax[1],
                        marker_size=30, title=f'AC for asteroid {mpc_number}')
plt.show()
