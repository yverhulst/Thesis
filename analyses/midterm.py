from pathlib import Path

from Code.simulations.estimation import Estimation
from Code.simulations.config import EstimationConfig, DynamicsConfig
from Code.postprocessing.plotters import plot_residuals_over_time, plot_residual_scatter, plot_position_diff
from Code.validation.utils import read_jpl_table
from Code.postprocessing.helpers import interpolate_state_history
from Code.data.photocenter_correction import _solar_phase_angle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from simulations.results import EstimationResults


def make_plots_light_bending(mpc_number):

    config_with_lb = EstimationConfig()
    config_without_lb = EstimationConfig(light_bending_bodies=0)

    for config in [config_with_lb, config_without_lb]:
        estimation = Estimation(config, mpc_number)
        results = estimation.run_estimation()
        print(results.metadata)
        plot_residuals_over_time(results.residuals_al_ac, results.outlier_rejection_flags)
        plot_residual_scatter(results.residuals_al_ac, results.outlier_rejection_flags)

    plt.show()


def make_plots_photocenter(mpc_number):
    config_with_pc = EstimationConfig()
    config_without_pc = EstimationConfig(correct_photocenter=False)

    for config in [config_with_pc, config_without_pc]:
        estimation = Estimation(config, mpc_number)
        results = estimation.run_estimation()
        print(results.metadata)
        plot_residual_scatter(results.residuals_al_ac, results.outlier_rejection_flags)
        plot_residuals_over_time(results.residuals_al_ac, results.outlier_rejection_flags)

    plt.show()

def make_plots_validation():
    # Estimation
    mpc_number = 779
    config = EstimationConfig()
    estimation = Estimation(config, mpc_number)
    results = estimation.run_estimation()
    state_history_est = results.state_history
    epochs = state_history_est[:,0]
    covariance_propagated = estimation.propagate_covariance(epochs,
                                                            results.parameter_covariance)
    uncertainty_est = np.array(
        [np.sqrt(np.diag(cov)) for cov in covariance_propagated.values()]
    )
    uncertainty_est = np.column_stack((epochs, uncertainty_est))
    print(results.metadata)

    # JPL
    state_history_jpl, uncertainty_jpl = read_jpl_table('validation/jpl_ephemeris_tables/779nina.txt')
    state_history_jpl_interpolated = interpolate_state_history(state_history_jpl, epochs)

    # Plot jpl uncertainty
    plot_position_diff(
        state_history_jpl_interpolated,
        state_history_est,
        rtn=True,
        uncertainty=uncertainty_jpl[:, :4],
        title='(779) Nina (JPL Horizons uncertainty)'
    )

    # Plot own uncertainty
    plot_position_diff(
        state_history_jpl_interpolated,
        state_history_est,
        rtn=True,
        uncertainty=uncertainty_est[:, :4],
        title='(779) Nina (formal uncertainty)'
    )
    plt.show()

def make_plots_sensitivity_analysis():
    output_dir = Path('output/main_belt_modeling/19192')
    config = EstimationConfig(dynamics=DynamicsConfig(small_body_perturbations=3))
    estimation = Estimation(config, 19192)
    res = estimation.run_estimation()
    epochs = res.state_history[:,0]
    propagated_covariance = estimation.propagate_covariance(
        epochs, res.parameter_covariance
    )
    uncertainty = np.array(
        [np.sqrt(np.diag(cov)) for cov in propagated_covariance.values()]
    )
    uncertainty = np.column_stack((epochs, uncertainty))
    uncertainty = uncertainty[:, :4]

    results_none = EstimationResults.load(output_dir / 'none')
    results_16 = EstimationResults.load(output_dir / '16')
    results_373 = EstimationResults.load(output_dir / '373')
    results_full = EstimationResults.load(output_dir / 'full')

    plot_position_diff(
        results_none.state_history,
        results_16.state_history,
        rtn=True,
        uncertainty=uncertainty,
        sigma_level=1,
        title='16 main-belt perturbers w.r.t. none'
    )
    plot_position_diff(
        results_16.state_history,
        results_373.state_history,
        rtn=True,
        uncertainty=uncertainty,
        sigma_level=1,
        title='373 main-belt + KB perturbers w.r.t. 16 MB'
    )
    plot_position_diff(
        results_373.state_history,
        results_full.state_history,
        rtn=True,
        uncertainty=uncertainty,
        sigma_level=1,
        title='373 main-belt + KB pertubers + ring w.r.t 373 w/o ring '
    )
    plt.show()



if __name__ == "__main__":

    # make_plots_light_bending(1232)
    # make_plots_light_bending(1592)
   # make_plots_light_bending(777)
#  33  make_plots_photocenter(1240)
   #make_plots_validation()
   make_plots_sensitivity_analysis()