from Code.simulations.config import EstimationConfig
from Code.simulations.estimation_pipeline import EstimationPipeline
import numpy as np
from Code.postprocessing.plotters import plot_residuals_over_time, plot_residual_scatter, plot_position_diff
import matplotlib.pyplot as plt
import pandas as pd
from Code.validation.jpl import generate_horizons_state_history

##################################
# Generate/Load results
##################################
mpc_number = 3557
config = EstimationConfig(chi2_recovery=7, chi2_rejection=8)
estimation = EstimationPipeline(config, mpc_number)

#estimation.run_estimation()
file_id = estimation.file_id


##################################
# Plot results
##################################
residuals_acc = np.load('output/' + file_id + '_residuals_acc.npy')
residuals_rej =  np.load('output/' + file_id + '_residuals_rej.npy')
state_history = np.load('output/' + file_id + '_state_history.npy')
observation_table = pd.read_pickle('output/' + file_id + '_observation_table.pkl')

number_of_accepted_obs = len(residuals_acc)
number_of_rejected_obs = len(residuals_rej)
print(f'Number of accepted observations {number_of_accepted_obs}')
print(f'Number of rejected observations {number_of_rejected_obs}')

plot_residuals_over_time(residuals_acc, residuals_rej, al_ac=True, observation_table = observation_table)
plot_residual_scatter(residuals_acc, residuals_rej, al_ac=True, observation_table = observation_table)

jpl_state_history = generate_horizons_state_history(state_history, mpc_number)
plt.figure()
plt.plot(jpl_state_history[:,0], jpl_state_history[:,2])
plot_position_diff(state_history, jpl_state_history)

plt.show()

