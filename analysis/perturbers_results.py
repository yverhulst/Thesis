"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path

from pygments.lexers import pony
from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
import pandas as pd
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler, normalize_residuals, \
    interpolate_state_history_arrays, epochs_to_years, RAD2MAS, get_position_diff_for_plots
from postprocessing.plotters import enable_minor_grid, plot_rsw_differences
from simulations import SmallBodyPerturbations, EstimationResults
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT
import seaborn as sns
from analysis.utils import (collect_estimation_result_objects, MAJOR_ORBIT_GROUPS,
                            MAJOR_ORBIT_GROUPS, gaia_table)


# Constants / load upfront
sns.set_theme(context='paper',style='darkgrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'perturber_sensitivity'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output'

spice.load_kernel('data/ephemerides/de440.bsp') # For translating states to helio/barycentric

model_comparisons = {
    '16 MBA | None': ('none', 'most_massive_16'),
    '373 A | 16 MBA': ('most_massive_16', 'all'),
    '373 A+R | 373 A': ('all', 'all_and_ring')}
model_labels = {
    'none': 'None',
    'most_massive_16': '16 MBA',
    'all': '373 A',
    'all_and_ring': '373 A+R',
}


def get_semi_major_axis(mpc_number: int) -> float:
    """Get semi-major axis for plotting. From the gaia table, not the fits"""
    elements = gaia_table().loc[mpc_number,'orbit_elements']
    return elements[0]


def get_orbit_class(mpc_number: int, major=True) -> str:
    """Get orbit class of an asteroid"""
    if major:
        return gaia_table().loc[mpc_number, 'major_class']
    else:
        return gaia_table().loc[mpc_number, 'class']


def plot_state_biases(results_batch: dict,
                      save_bias_plot_as:str = 'perturber_position_bias.pdf',
                      save_mahalanobis_as: str = 'perturber_mahalanobis.pdf'):
    """Plot biases in initial state. Both pure position change and Mahalanobis offset"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        orbit_class = get_orbit_class(mpc_number)
        states_and_covars = {}

        # Collect results per model
        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state = results.estimated_parameters
            parameter_covariance = results.parameter_covariance
            epoch = results.config['estimation_epoch']

            states_and_covars[model.name.lower()] = {
                'state': state,
                'covariance': parameter_covariance,
                'epoch': epoch,
            }

        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            assert states_and_covars[m0]['epoch'] == states_and_covars[m1]['epoch']

            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            position_diff = np.linalg.norm(state_diff[:3])
            state_covariance = states_and_covars[m1]['covariance'] # Take better model covariance
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'position_diff': position_diff,
                    'mahalanobis': mahalanobis,
                    'semi_major_axis': semi_major_axis / ASTRONOMICAL_UNIT,
                    'orbit_class': orbit_class,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g1 = sns.relplot( # Pure position shift at estimation epoch
        points_to_plot,
        x='semi_major_axis',
        y='position_diff',
        hue='orbit_class',
        hue_order=MAJOR_ORBIT_GROUPS.keys(),
        col='model_comparison',
        facet_kws=dict(legend_out=False),
        kind='scatter',
    )

    g2 = sns.relplot(  #Mahalanobis
        points_to_plot,
        x='semi_major_axis',
        y='mahalanobis',
        hue='orbit_class',
        hue_order=MAJOR_ORBIT_GROUPS.keys(),
        col='model_comparison',
        facet_kws=dict(legend_out=False),
        kind='scatter',
    )
    g2.refline(y=2.7, color='red', linestyle='dashed')
    for g in (g1, g2): # Format plots
        enable_minor_grid(g.axes)
        enable_minor_grid(g.axes)
        sns.move_legend(g, loc='upper right', title='', fontsize='x-small')
        sns.move_legend(g, loc='upper right', title='', fontsize='x-small')
        g.set_titles(col_template='{col_name}')
        g.set_titles(col_template='{col_name}')
        g.set(yscale='log', xscale='log')
        g.set(yscale='log', xscale='log')

    g1.set_axis_labels('Semi-major axis (au)', r'$\Delta r$ (m)')
    g2.set_axis_labels('Semi-major axis (au)', r'Mahalanobis distance')

    g1.savefig(FIG_SAVE_DIR / save_bias_plot_as,dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR / save_mahalanobis_as,dpi=300, bbox_inches='tight')



def plot_residual_rms_change(results_batch: dict,
                             save_as: str = 'perturber_change_rms.pdf'):
    """Plot the change in RMS of the residuals between subsequent Perturber model options.
    Shows if residuals have improved (ratio < 1) or worsened (ratio > 1) between the different models."""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        orbit_class = get_orbit_class(mpc_number)
        residuals_rms = {}

        for model in SmallBodyPerturbations:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table) # NORMALIZE
            residual_array = residual_array[:,1] # Take AL component only
            residuals_rms[model.name.lower()] = np.sqrt(np.mean(np.square(residual_array))) # RMS of AL residuals incl. outliers

        for name, (m0, m1) in model_comparisons.items():

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residuals_rms[m1] / residuals_rms[m0], # Better model / worse model
                    'semi_major_axis': semi_major_axis / ASTRONOMICAL_UNIT,
                    'orbit_class': orbit_class,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    g = sns.relplot(
        points_to_plot,
        x='semi_major_axis',
        y='rms_change',
        hue='orbit_class',
        col='model_comparison',
        facet_kws=dict(sharey=False, legend_out=False),
        kind='scatter',
    )
    g.refline(y=1, color='red', linestyle='dashed')
    sns.move_legend(g, loc='upper right', title='', fontsize='x-small', frameon=True)
    g.set_axis_labels(
        'Semi-major axis (au)', r'$RMS (\Delta AL/\sigma_{AL})_{better} / RMS (\Delta AL/\sigma_{AL})_{worse}$')
    g.set_titles(col_template="{col_name}")
    g.set(xscale='log')
    enable_minor_grid(g.axes, which_axis='x')
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_residual_change_rms(results_batch: dict,
                             save_as: str = 'perturber_rms_of_change.pdf'):
    """This plots the RMS of the change in normalized residuals between models, showing by how much the
    residual values move around with different model options. Note: outliers are INCLUDED in the computation of the RMS"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        orbit_class = get_orbit_class(mpc_number)
        residual_arrays = {} #  residuals per model

        for model in SmallBodyPerturbations:
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)
            residual_arrays[model.name.lower()] = residual_array[:,1] # AL component only

        for name, (m0, m1) in model_comparisons.items():
            residual_diff = residual_arrays[m1] - residual_arrays[m0]
            residual_diff_rms = np.sqrt(np.mean(np.square(residual_diff))) # RMS of the CHANGE in norm. residuals

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residual_diff_rms,
                    'semi_major_axis': semi_major_axis / ASTRONOMICAL_UNIT,
                    'orbit_class': orbit_class,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g = sns.relplot(
        points_to_plot,
        x='semi_major_axis',
        y='rms_change',
        hue='orbit_class',
        col='model_comparison',
        facet_kws=dict(legend_out=False),
        kind='scatter',
    )

    sns.move_legend(g, loc='upper right', title='', fontsize='x-small', frameon=True)
    g.set_titles(col_template="{col_name}")
    g.set(xscale='log', yscale='log')
    enable_minor_grid(g.axes, which_axis='both')
    g.set_axis_labels('Semi-major axis (au)', r'RMS $\delta (\Delta AL / \sigma_{AL})$')
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_close_approach_asteroid(results_batch: dict,
                                 results_batch_long: dict):
    """Plot detailed stats of asteroid which has close approach"""
    mpc_number = 3920
    results_for_asteroid = results_batch[mpc_number]

    # Plot distance to all 16 perturbers
    spice.load_kernel('data/ephemerides/de440.bsp')
    spice.load_kernel('data/ephemerides/sb441-n373.bsp')
    perturber_gm_file = pd.read_csv(Path.cwd() / 'data' / 'ephemerides' / 'sb441gm.txt',
                                    delimiter=' ',
                                    names=['designation', 'mpc_number', 'spkid', 'gm'])
    perturber_gm_file['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
    perturber_gm_file = perturber_gm_file.iloc[:16]  # 16 most massive

    state_history = results_for_asteroid['most_massive_16'].state_history
    distances_to_plot = []

    # Compute perturber positions at every epoch using spice kernels
    for spkid, name in zip(perturber_gm_file['spkid'], perturber_gm_file['designation']):

        for epoch, state in zip(state_history[:, 0], state_history[:, 1:4]):
            perturber_state = spice.get_body_cartesian_position_at_epoch(
                str(spkid), 'SSB', 'J2000', 'NONE', epoch
            )
            distance = np.linalg.norm(perturber_state - state)  # Position difference
            distances_to_plot.append(
                {
                    'epoch': epochs_to_years(epoch),
                    'distance': distance / ASTRONOMICAL_UNIT,
                    'perturber': name,
                }
            )

    distances_to_plot = pd.DataFrame(distances_to_plot)

    fig, ax = plt.subplots(constrained_layout=True)
    sns.lineplot(
        distances_to_plot,
        x='epoch',
        y='distance',
        palette=sns.color_palette('tab20'),
        hue='perturber',
        ax=ax,
    )
    min_dist_row = distances_to_plot[distances_to_plot['distance'] == distances_to_plot['distance'].min()].iloc[0]
    min_dist_vesta_epoch = min_dist_row['epoch']
    sns.move_legend(ax, loc='upper left', frameon=True, title='', fontsize='x-small')
    ax.set(xlabel='Epoch (yr)', ylabel='Distance (au)')

    points_to_plot = []

    # Plot residuals for this asteroid, None and 16 MBA models
    for model_name in ('none', 'most_massive_16'):
        results = results_for_asteroid[model_name]
        points_to_plot.append(
            pd.DataFrame(
                {
                    'Model': model_labels[model_name],
                    'epochs': epochs_to_years(results.residuals_al_ac[:,0]),
                    'residuals': results.residuals_al_ac[:,1] * RAD2MAS, # AL component only
                    'Outliers': np.where(results.outlier_rejection_flags, 'Accepted', 'Rejected'),
                }
            )
        )

    points_to_plot = pd.concat(points_to_plot)

    fig, ax = plt.subplots(constrained_layout=True)
    sns.scatterplot(
        points_to_plot,
        x='epochs',
        y='residuals',
        hue='Model',
        style='Outliers',
        markers={'Accepted': 'o', 'Rejected': 'X'},
        ax=ax,
    )
    ax.set(xlabel='Epoch (yr)', ylabel=r'$\Delta AL$ (mas)')
    ax.axvline(x=min_dist_vesta_epoch, color='black', linestyle='-', linewidth=0.5) # Close approach epoch for reference
    sns.move_legend(ax, loc='upper right', frameon=True, title='', fontsize='x-small')

    # Plot RSW diff over propagation
    results_for_asteroid_long = results_batch_long[mpc_number]
    common_epochs = np.linspace(
        DateTime(2015, 1, 1, 0, 0, 0).epoch(),
        DateTime(2025, 1, 1, 0, 0, 0).epoch(),
        200
    )
    states_at_common_epochs = {}
    for model_name in ('none', 'most_massive_16'): # Interpolate at a set of common epochs
        results = results_for_asteroid_long[model_name]
        state_history = results.state_history
        states_at_common_epochs[model_name] = interpolate_state_history_arrays(
            state_history, common_epochs, order=8, allow_boundary_interpolation=True
        )

    rsw_to_plot = get_position_diff_for_plots(
        states_at_common_epochs['most_massive_16'],
        states_at_common_epochs['none'],
    )

    g = sns.relplot(
        rsw_to_plot,
        x='epochs',
        y='diff',
        row='component',
        kind='line',
        height=2,
        aspect=3,
        facet_kws=dict(sharey=False),
    )
    g.set_axis_labels('Epoch (yr)', r'$\Delta r$ (m)')
    g.set_titles(row_template='{row_name}')

    table = results_for_asteroid_long['none'].astrometry_table
    final_obs = epochs_to_years(table['epoch'].max())

    g.refline(x=min_dist_vesta_epoch, color='black', linewidth=0.5, linestyle='-') # Vesta close-approach epoch
    g.refline(x=final_obs, linestyle='--', color='black', linewidth=0.5)  # Time of final observation


def plot_propagation_accuracy(results_batch,
                              save_as: str = 'perturbers_propagation_accuracy.pdf',):
    """Plots firstly the divergence of solutions in the 5 year propagation (median deviation over the batch)"""
    state_diffs_to_plot = []

    epochs_interpolation = np.linspace(
        DateTime(2015, 1, 1, 0, 0, 0).epoch(),
        DateTime(2025, 1, 1, 0, 0, 0).epoch(),
        200
    )

    for mpc_number, results_for_asteroid in results_batch.items():

        orbit_class = get_orbit_class(mpc_number)
        states_at_common_epochs = {}

        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history

            states_at_common_epochs[model.name.lower()] = interpolate_state_history_arrays(
                state_history, epochs_interpolation,order=8, allow_boundary_interpolation=True
            )

        for name, (m0, m1) in model_comparisons.items():
            assert np.array_equal(states_at_common_epochs[m1][:,0], states_at_common_epochs[m0][:,0])
            # Compute position differences at the common epochs
            state_diffs = states_at_common_epochs[m1] - states_at_common_epochs[m0]
            position_diffs = np.linalg.norm(state_diffs[:,1:4], axis=1) # Absolute position difference

            state_diffs_to_plot.append(
                pd.DataFrame(
                    {
                        'orbit_class': orbit_class,
                        'epochs': epochs_to_years(epochs_interpolation),
                        'comparison': name,
                        'position_diffs': position_diffs,
                    }
                )
            )

    state_diffs_to_plot = pd.concat(state_diffs_to_plot, ignore_index=True)

    g1 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs',
        hue='orbit_class',
        hue_order=MAJOR_ORBIT_GROUPS.keys(),
        col='comparison',
        estimator='median',
        facet_kws=dict(legend_out=False),
        kind='line',
    )
    g1.set(yscale='log')
    enable_minor_grid(g1.axes, which_axis='y')
    g1.set_axis_labels('Epoch (yr)', r'$\Delta r (m)$')
    g1.set_titles(col_template='{col_name}')
    sns.move_legend(g1, loc='upper right', title='', fontsize='x-small')

    final_obs_epoch = epochs_to_years(DateTime(2020, 1, 20, 0, 0, 0).epoch()) # Final Gaia observations
    g1.refline(x=final_obs_epoch, color='black', linewidth=0.5, linestyle='--')

    g1.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    plot_propagation_accuracy(
        results_batch=collect_estimation_result_objects(
            OUTPUT_DIR / 'sbp_long'
        )
    )
    plot_close_approach_asteroid(
        results_batch=collect_estimation_result_objects(
            OUTPUT_DIR /'sbp_nom'
        ),
        results_batch_long=collect_estimation_result_objects(
            OUTPUT_DIR /'sbp_long'
        )
    )
    # plot_residual_rms_change(
    #     results_batch=collect_estimation_result_objects(
    #         OUTPUT_DIR / 'sbp_nom'
    #     )
    # )
    # plot_residual_change_rms(
    #     results_batch=collect_estimation_result_objects(
    #         OUTPUT_DIR / 'sbp_nom'
    #     ))
    #
    # plot_state_biases(results_batch=collect_estimation_result_objects(
    #     OUTPUT_DIR / 'sbp_nom'
    # ))
    plt.show()
