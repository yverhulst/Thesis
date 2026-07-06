"""Plots for validation"""
from Code.simulations.config import EstimationConfig
from old.estimation_pipeline import EstimationPipeline
import matplotlib.pyplot as plt
from Code.validation.utils import read_jpl_table
from Code.postprocessing.helpers import interpolate_state_history
from Code.postprocessing.plotters import plot_position_diff
import numpy as np


def position_diff_wrt_horizons(
    mpc_number, horizons_file
):
    # Run estimation
    estimation_config = EstimationConfig()
    estimation = EstimationPipeline(estimation_config, mpc_number)
    estimation.run_estimation()
    #state_history = estimation.state_history
    state_history = np.load(f'output/main_belt_modeling/full373_779_state_history.npy')

    # Propagate covariance to state history times
    epochs = state_history[:,0]
    cov_history = estimation.propagate_covariance(epochs)
    estimation_uncertainty = np.array([np.sqrt(np.diag(cov)) for cov in cov_history.values()])
    estimation_uncertainty = np.column_stack((epochs, estimation_uncertainty[:,:3])) # Take only position values

    # Get JPL Horizons results
    state_history_jpl, uncertainty_jpl = read_jpl_table(f'validation/jpl_ephemeris_tables/{horizons_file}')
    state_history_jpl = interpolate_state_history(state_history_jpl, epochs)

    # Make plots
    plot_position_diff(state_history, state_history_jpl, uncertainty=uncertainty_jpl[:,:4], rtn=True)
    plt.title('Position Difference estimation-JPL (JPL uncertainty)')

    plot_position_diff(state_history, state_history_jpl, uncertainty = estimation_uncertainty, rtn=True)
    plt.title('Position Difference estimation-JPL (formal errors)')

    plot_position_diff(state_history, state_history_jpl, norm=True)

    plt.show()

position_diff_wrt_horizons(779, '779nina.txt')
