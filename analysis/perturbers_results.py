"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from tudatpy.interface import spice
import pandas as pd
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler, normalize_residuals
from postprocessing.plotters import RAD2MAS
from simulations import SmallBodyPerturbations
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT
import seaborn as sns
import matplotlib as mpl
from analysis.utils import (collect_estimation_result_objects, get_orbit_group,
                           MAJOR_ORBIT_GROUPS)

# Constants / load upfront
sns.set_theme(context='notebook',style='whitegrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'perturber_sensitivity'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output'

model_comparisons = {
    '16 MBA | None': ('none', 'most_massive_16'),
    '373 A | 16 MBA': ('most_massive_16', 'all'),
    '373 A+R | 373 A': ('all', 'all_and_ring')}


def _format_legend(facet_grid, ncol):
    sns.move_legend(
        facet_grid,
        loc='outside upper center',
        title='',
        frameon=True,
        ncol=ncol,
    )
    #facet_grid.figure.subplots_adjust(top=0.85)

def plot_state_biases(results_batch: dict,
                      save_sma_deviations_as: str = "sma_deviations.pdf",
                      save_mahalanobis_offsets_as: str = "mahalanobis_offsets.pdf",):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance."""
    bias_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        orbit_group = get_orbit_group(mpc_number)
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
                'kepler': state_cart_to_kepler(state, epoch),
                'covariance_kepler': covariance_cart_to_kepler(parameter_covariance, state, epoch)
            }


        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            a = states_and_covars[m1]['kepler'][0] / ASTRONOMICAL_UNIT
            orbit_element_diff = states_and_covars[m1]['kepler'] - states_and_covars[m0]['kepler']
            a_diff = abs(orbit_element_diff[0])
            covariance_kep = states_and_covars[m1]['covariance_kepler']
            sigma_a = np.sqrt(covariance_kep[0, 0])

            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            state_covariance = states_and_covars[m1]['covariance']
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            bias_to_plot.append(
                {
                    'model_comparison': name,
                    'orbit_group': orbit_group,
                    'a_diff': a_diff,
                    'sigma_a': sigma_a,
                    'a': a,
                    'mahalanobis': mahalanobis,
                }
            )

    bias_to_plot = pd.DataFrame(bias_to_plot)

    g1 = sns.relplot(
        bias_to_plot,
        x='sigma_a',
        y='a_diff',
        hue='orbit_group',
        hue_order=MAJOR_ORBIT_GROUPS,
        col='model_comparison',
        col_order=model_comparisons,
        kind='scatter',
        s=10,
        rasterized=True,
    )
    g2 = sns.relplot(
        bias_to_plot,
        x='a',
        y='mahalanobis',
        hue='orbit_group',
        hue_order=MAJOR_ORBIT_GROUPS,
        col='model_comparison',
        col_order=model_comparisons,
        facet_kws={'legend_out': False},
        kind='scatter',
        s=10,
    )
    g1.set(
        xscale='log', yscale='log', aspect='equal',
        xlabel=r'$\sigma_a$ (m)', ylabel=r'$\Delta a$ (m)',
    )
    g2.set(
        xscale='log', yscale='log',
        xlabel=r'$a$ (au)', ylabel='Mahalanobis distance',
    )

    g2.refline(y=2.7, color='red', linestyle='--')
    sns.move_legend(g2, loc='center right', frameon=True, title='', fontsize='x-small')



def plot_formal_error_consistency(results_batch_short_arc: dict,
                                  results_batch_long_arc: dict,
                                  save_as:str = "formal_error_consistency.pdf" ):
    """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
    # Make sure asteroid has both a short and long arc solution
    mpc_with_short_arc = set(results_batch_short_arc.keys())
    mpc_with_long_arc = set(results_batch_long_arc.keys())
    common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)

    normalized_a_diff_to_plot = []

    for mpc_number in common_mpc_numbers:

        results_short_arc_per_model = results_batch_short_arc[mpc_number]
        results_long_arc_per_model = results_batch_long_arc[mpc_number]
        if len(results_short_arc_per_model) !=4:
            continue
        if sorted(list(results_short_arc_per_model.keys())) != sorted(list(results_long_arc_per_model.keys())):
            continue

        # Collect results per model
        for model, model_name in zip(SmallBodyPerturbations, small_body_model_names):
            results_short_arc = results_short_arc_per_model[model.name.lower()]
            results_long_arc = results_long_arc_per_model['all_and_ring'] # Use best available model for the 'truth'

            state_short_arc = results_short_arc.estimated_parameters
            parameter_covariance_short_arc = results_short_arc.parameter_covariance
            epoch_short_arc = results_short_arc.config['estimation_epoch']
            orbit_element_covariance_short_arc = covariance_cart_to_kepler(
                parameter_covariance_short_arc, state_short_arc, epoch_short_arc
            )
            assert epoch_short_arc == results_long_arc.config['estimation_epoch']

            state_long_arc = results_long_arc.estimated_parameters

            orbit_elements_short_arc = state_cart_to_kepler(state_short_arc, epoch_short_arc)
            orbit_elements_long_arc = state_cart_to_kepler(state_long_arc, epoch_short_arc)
            orbit_element_diff = orbit_elements_short_arc - orbit_elements_long_arc
            a_diff = orbit_element_diff[0]
            sigma_a = np.sqrt(orbit_element_covariance_short_arc[0,0])
            normalized_a_diff = a_diff / sigma_a

            normalized_a_diff_to_plot.append(
                {'model': model_name, 'normalized_a_diff': normalized_a_diff}
            )

    # Plot histogram of the short/long arc deviations per model
    normalized_a_diff_to_plot = pd.DataFrame(normalized_a_diff_to_plot)
    normalized_a_diff_to_plot = normalized_a_diff_to_plot.dropna()
    normalized_a_diff_to_plot = normalized_a_diff_to_plot[
        normalized_a_diff_to_plot['normalized_a_diff'].abs() < 6
    ]  # Exclude beyond 6-sigma, likely not enough data
    for model_name in small_body_model_names:
        normalized_a_diff_ = normalized_a_diff_to_plot.loc[
            normalized_a_diff_to_plot['model'] == model_name,
            'normalized_a_diff',
        ]

        print(f'Model: {model_name}')
        print(f'Mean: {np.mean(normalized_a_diff_)}')
        print(f'Std: {np.std(normalized_a_diff_)}')

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.histplot(
        data=normalized_a_diff_to_plot,
        x='normalized_a_diff',
        hue='model',
        hue_order=small_body_model_names,
        element='step',
        fill=False,
        bins='auto',
        stat='density',
        common_norm=False,
        common_bins=False,
        ax=ax,
    )
    x = np.linspace(-10, 10, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x ** 2)
    sns.lineplot(x=x, y=pdf, label='N(0,1)', linestyle='--', color='red', ax=ax)
    ax.set_xlim(left=-6,right=6)
    ax.set_xlabel(r'$(a_{short} - a_{long}) / \sigma_{a,short}$')
    ax.set_ylabel('Probability density')

    fig.savefig(FIG_SAVE_DIR/save_as)


def plot_normalized_residual_histograms(results_batch:dict,
                                        save_as: str = 'normalized_residuals.pdf',):
    """Plot normalized residuals of the fits"""
    residuals_to_plot = []

    # Collect residuals per model
    for mpc_number, results_for_asteroid in results_batch.items():

        major_orbit_group = get_orbit_group(mpc_number)

        for model, model_name in zip(SmallBodyPerturbations, small_body_model_names):
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags]

            residuals_to_plot.append(
                pd.DataFrame({
                    'model': model_name,
                    'orbit_group': major_orbit_group,
                    'residual': residual_array[:, 1],
                })
            )

    # Plot histogram
    residuals_to_plot = pd.concat(residuals_to_plot, ignore_index=True)
    grid = sns.displot(
        data=residuals_to_plot,
        x='residual',
        hue='orbit_group',
        hue_order=MAJOR_ORBIT_GROUPS,
        col='model',
        col_order=small_body_model_names,
        col_wrap=2,
        kind='hist',
        element='step',
        fill=False,
        bins='auto',
        stat='density',
        common_norm=False,
        common_bins=False,
        height=2,
        aspect=1.5,
        facet_kws={'sharex': True, 'sharey': True},
    )
    x_normal = np.linspace(-10,10, 100)
    y_normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_normal**2)
    for ax in grid.axes.flat:
        sns.lineplot(x=x_normal, y=y_normal, color='red', linewidth=.5, ax=ax)
    grid.set(xlim=(-5, 5), xlabel='Normalized residuals', ylabel='Probability density')
    grid.set_titles('{col_name}')
    grid.savefig(FIG_SAVE_DIR / save_as)


def plot_residual_rms_changes(results_batch:dict,
                              save_as: str = 'residual_rms_changes.pdf',):
    """Plot the RMS of change in residual per asteroid with each model"""
    rms_changes_to_plot = []

    # Loop over asteroids in results
    for mpc_number, results_for_asteroid in results_batch.items():

        major_orbit_group = get_orbit_group(mpc_number)

        results_per_model = [results_for_asteroid[model.name.lower()] for model in SmallBodyPerturbations]

        for i, model_comparison in enumerate(model_comparisons):
            results_lower = results_per_model[i]
            results_higher = results_per_model[i+1]

            # Compute diff between lower and higher order model residuals
            residuals_lower = results_lower.residuals_al_ac
            residuals_higher = results_higher.residuals_al_ac
            residual_diff = residuals_lower[:,1] - residuals_higher[:,1]
            residual_diff_rms = np.sqrt(np.mean(np.square(residual_diff)))

            rms_changes_to_plot.append(
                {
                    'model_comparison': model_comparison,
                    'orbit_group': major_orbit_group,
                    'rms_change': residual_diff_rms * RAD2MAS,
                }
            )

    rms_changes_to_plot = pd.DataFrame(rms_changes_to_plot)
    grid = sns.displot(
        data=rms_changes_to_plot,
        x='rms_change',
        hue='orbit_group',
        hue_order=MAJOR_ORBIT_GROUPS,
        col='model_comparison',
        col_order=model_comparisons,
        kind='ecdf',
        height=3,
        aspect=2 / 3,
    )
    grid.set(xscale='log', xlabel='RMS change (mas)', ylabel='Proportion')
    grid.set_titles('{col_name}')
    grid.savefig(FIG_SAVE_DIR / save_as)


def plot_worst_asteroid_residuals_over_time(results_batch: dict,
                                            save_as: str = 'worst_asteroid_residuals.pdf'):
    """Plot the residuals over time of the most affected asteroid"""
    worst_asteroid = 50669 # Has highest residual RMS change between 0 -> 16 MBA (about 10 mas)
    # Plot residuals
    results_per_model = results_batch[worst_asteroid]
    model_names = ('none', 'most_massive_16')
    label_names = ('None', '16 MBA')
    residuals_to_plot = []
    for model_name, label_name in zip(model_names, label_names):
        results_object = results_per_model[model_name]
        outlier_rejection_flags = results_object.outlier_rejection_flags
        residual_array = results_object.residuals_al_ac[outlier_rejection_flags] # Filter outliers

        residuals_to_plot.append(
            pd.DataFrame({
                'epoch': residual_array[:, 0] / (365.25 * 86400) + 2000,
                'residual': residual_array[:, 1] * RAD2MAS,
                'model': label_name,
            })
        )

    residuals_to_plot = pd.concat(residuals_to_plot, ignore_index=True)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5,2.5))
    sns.scatterplot(
        data=residuals_to_plot,
        x='epoch',
        y='residual',
        hue='model',
        alpha=0.7,
        ax=ax,
    )
    ax.set(xlabel='Epochs (yr)', ylabel='Residual (mas)')

    fig.savefig(FIG_SAVE_DIR/save_as)

def plot_worst_asteroid_distance_to_perturbers(results_batch: dict,
                                               save_as: str = 'worst_asteroid_perturber_distance.pdf'):
    worst_asteroid = 50669
    results_per_model = results_batch[worst_asteroid]

    # Plot distance to perturbers
    perturber_kernel_file = Path.cwd() / 'data' / 'ephemerides' / 'sb441-n373s.bsp'
    spice.load_kernel('data/ephemerides/de440.bsp')
    spice.load_kernel(str(perturber_kernel_file))
    perturber_gm_file = pd.read_csv(Path.cwd()/'data'/'ephemerides'/'sb441gm.txt',
                                 delimiter=' ',
                                 names=['designation', 'mpc_number', 'spkid', 'gm'])
    perturber_gm_file['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
    perturber_gm_file = perturber_gm_file.iloc[:16] # 16 most massive

    state_history = results_per_model['most_massive_16'].state_history
    epochs_in_years = lambda epoch: epoch / (365.25*86400) + 2000

    distances_to_plot = []
    for spkid, name in zip(perturber_gm_file['spkid'], perturber_gm_file['designation']):
        for epoch, state in zip(state_history[:,0], state_history[:,1:4]):
            perturber_state = spice.get_body_cartesian_position_at_epoch(
                str(spkid), 'SSB', 'J2000', 'NONE', epoch
            )
            distances_to_plot.append(
                {
                    'epoch': epochs_in_years(epoch),
                    'distance': np.linalg.norm(perturber_state - state) / ASTRONOMICAL_UNIT,
                    'perturber': name,
                }
            )

    distances_to_plot = pd.DataFrame(distances_to_plot)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5,2.5))
    sns.lineplot(
        data=distances_to_plot,
        x='epoch',
        y='distance',
        hue='perturber',
        palette=mpl.color_sequences['tab20'][:len(perturber_gm_file)],
        ax=ax,
    )
    ax.set(xlabel='Epochs (yr)', ylabel='Distance (AU)')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside right center', ncol=1, fontsize='x-small')

    fig.savefig(FIG_SAVE_DIR/save_as)

def plot_out_of_sample_rmse(results_batch: dict,
                            save_as: str = 'out_of_sample_rmse.pdf'):
    """Plot a boxplots of out-of-sample RMSEs"""
    rmse_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        assert results_for_asteroid['none'].config['maximum_iterations'] == 1, 'Not a pre-fit run'

        orbit_group = get_orbit_group(mpc_number)

        rmse_per_model = []

        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            residuals_array = results.residuals_al_ac
            epochs = residuals_array[:,0]
            span_split = results.config['estimation_epoch'] # Note this may not always be the case

            residuals_al_out_of_span = residuals_array[epochs > span_split, 1]
            rmse_per_model.append(
                np.sqrt(np.mean(np.square(residuals_al_out_of_span)))
            )
        for i, comparison in enumerate(model_comparisons):
            rmse_to_plot.append(
                {'Comparison': comparison,
                 'RMSE_change': rmse_per_model[i+1] / rmse_per_model[i],
                 'Orbit group': orbit_group}
            )

    rmse_to_plot = pd.DataFrame(rmse_to_plot)
    grid = sns.catplot(
        rmse_to_plot,
        x='Orbit group',
        y='RMSE_change',
        col='Comparison',
        kind='box'
    )
    grid.set(ylim=(0.5,1.5),
             ylabel=r'$RMSE_{higher} / RMSE_{lower}$')

    grid.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')



def plot_propagation_difference_after_5_yr(results_batch: dict,
                                           ecdf_save_as: str = 'long_propagation_rms_position_change.pdf',
                                           mahalanobis_save_as: str = 'long_propagation_mahalanobis.pdf'):

    """Plot the difference in propagation after 5 yrs, per orbit group
    ECDF of absolute position changes after 5 yrs per group + Mahalanobis distance between two solutions"""
    points_to_plot = []
    def _is_long_propagation(result):
        return (
            result.config['propagation_end'] - result.config['propagation_start'] > 10 * 86400 * 365
        )

    for mpc_number, results_for_asteroid in results_batch.items():

        assert _is_long_propagation(results_for_asteroid['none'])
        orbit_group = get_orbit_group(mpc_number)
        covariance_per_model = []
        state_per_model = [] # epoch + state vector

        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history
            propagated_covariance = results.parameter_covariance_over_time

            # Save final components
            state_per_model.append(state_history[-1])
            covariance_per_model.append(propagated_covariance[-6:, :])

        for i, comparison in enumerate(model_comparisons):
            assert state_per_model[i+1][0] == state_per_model[i][0], 'Epoch mismatch'

            kepler_elements = state_cart_to_kepler(cartesian_state=state_per_model[i + 1][1:],
                                                   epoch=state_per_model[i + 1][0],
                                                   ecliptic_frame=True)
            a = kepler_elements[0]
            state_diff = (state_per_model[i+1] - state_per_model[i])[1:]
            mahalanobis_distance = np.sqrt(state_diff.T @ np.linalg.inv(covariance_per_model[i + 1]) @ state_diff)
            points_to_plot.append(
                {'comparison': comparison,
                 'position_diff': np.linalg.norm(state_diff[:3]),
                 'orbit_group': orbit_group,
                 'a': a / ASTRONOMICAL_UNIT,
                 'mahalanobis_distance': mahalanobis_distance,}
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g1 = sns.displot(
        points_to_plot,
        x='position_diff',
        kind='ecdf',
        hue='orbit_group',
        col='comparison',
    )
    g2 = sns.relplot(
        points_to_plot,
        x='a',
        y='mahalanobis_distance',
        hue='orbit_group',
        kind='scatter',
        col='comparison',
        s=10
    )
    g1.set(xscale='log', xlabel='Position change after 5 yr')
    g2.set(yscale='log', xlabel='Semi-major axis (au)', ylabel='Mahalanobis distance', xlim=(0,6))
    g2.refline(y=2.7, color="red", linestyle="--", linewidth=1.5)

    g1.savefig(FIG_SAVE_DIR/ecdf_save_as, dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR/mahalanobis_save_as, dpi=300, bbox_inches='tight')


if __name__ == '__main__':

    # plot_residual_rms_changes(
    #     results_batch=load_results_batch(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    # )

    plot_state_biases(
        results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    )

    # plot_normalized_residual_histograms(
    #     results_batch=load_results_batch(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    # )

    # plot_formal_error_consistency(
    #     results_batch_long_arc=load_results_batch(OUTPUT_DIR / 'perturber_sensitivity_fpr_span'),
    #     results_batch_short_arc=load_results_batch(OUTPUT_DIR / 'perturber_sensitivity_dr3_span'),
    # )

    # plot_out_of_sample_rmse(
    #     results_batch=collect_estimation_result_objects(
    #         OUTPUT_DIR / 'perturber_sensitivity_prefit'
    #     )
    # )
    # plot_out_of_sample_rmse(
    #     results_batch=collect_estimation_result_objects(OUTPUT_DIR /'perturber_sensitivity_prefit')
    # )
    plot_propagation_difference_after_5_yr(
        results_batch = collect_estimation_result_objects(OUTPUT_DIR / 'perturber_sensitivity_10yr')
    )
   # collect_estimation_result_objects(OUTPUT_DIR / 'perturber_sensitivity_fpr_span', 4, True)
    plt.show()
