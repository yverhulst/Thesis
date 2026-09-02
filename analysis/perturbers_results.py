"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from tudatpy.interface import spice
import pandas as pd
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler, normalize_residuals
from postprocessing.plotters import plot_residual_histogram, RAD2MAS, scatter_residuals_over_time
from simulations import SmallBodyPerturbations
import numpy as np
from collections import defaultdict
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

small_body_model_names = ('None', '16 MBA', '373 A', '373 A+R')
model_comparisons = ('16 MBA | None', '373 A | 16 MBA', '373 A+R | 373 A')


def plot_state_biases(results_batch: dict,
                      save_sma_deviations_as: str = "sma_deviations.pdf",
                      save_mahalanobis_offsets_as: str = "mahalanobis_offsets.pdf",):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance."""
    fig1, ax1 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3)) # Semi major axis deviations
    fig2, ax2 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3)) # Full state deviations

    bias_to_plot = defaultdict(list) # Points to plot

    for mpc_number, results_for_asteroid in results_batch.items():

        orbit_group = get_orbit_group(mpc_number)

        orbit_elements_list = []
        orbit_elements_covariance_list = []
        state_elements_list = []
        state_elements_covariance_list = []

        # Collect results per model
        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state = results.estimated_parameters
            parameter_covariance = results.parameter_covariance
            epoch = results.config['estimation_epoch']

            orbit_elements_list.append(state_cart_to_kepler(state, epoch, ecliptic_frame=True))
            orbit_elements_covariance_list.append(covariance_cart_to_kepler(parameter_covariance, state, epoch))
            state_elements_list.append(state)
            state_elements_covariance_list.append(parameter_covariance)

        # Compute bias between model choices for this asteroid
        for i, model_comparison in enumerate(model_comparisons):
            a = orbit_elements_list[i][0] / ASTRONOMICAL_UNIT
            orbit_element_diff = orbit_elements_list[i + 1] - orbit_elements_list[i]
            a_diff = abs(orbit_element_diff[0])
            orbit_element_cov = orbit_elements_covariance_list[i+1] # Use covariance of the better model
            sigma_a = np.sqrt(orbit_element_cov[0, 0])

            state_diff = state_elements_list[i+1] - state_elements_list[i]
            state_covariance = state_elements_covariance_list[i+1]
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            bias_to_plot[(model_comparison, orbit_group)].append(
                (a_diff, sigma_a, a, mahalanobis)
            )

    # Plot results for this orbit class
    for i, model_comparison in enumerate(model_comparisons):

        for orbit_group in MAJOR_ORBIT_GROUPS:

            bias_ = bias_to_plot[(model_comparison, orbit_group)]
            a_diff_, sigma_a_, a_, mahalanobis_ = np.array(bias_).T

            ax1[i].scatter(sigma_a_,
                        a_diff_,
                        label=orbit_group,
                        s=1,
                        rasterized=True,)

            ax2[i].scatter(a_,
                        mahalanobis_,
                        label=orbit_group,
                        s=1,
                        rasterized=True,)

        # Plot threshold lines
        ax1[i].axline((0, 0), slope=1, color='red', linestyle='--', label=r'$\sigma_a = a$')
        ax2[i].axhline(y=3, color='red', linestyle='--', label='MHD = 3')

    # Format plots
    for i in range(3):
        ax1[i].set_xscale('log')
        ax1[i].set_yscale('log')
        ax2[i].set_yscale('log')
        #ax2[i].set_xlim(left=0, right=6)
        ax2[i].set_xscale('log')
        ax1[i].set_aspect('equal')
        ax1[i].set_title(model_comparisons[i])
        ax2[i].set_title(model_comparisons[i])

    fig1.supxlabel(r'$\sigma_a$ (m)')
    fig1.supylabel(r'$\Delta a$ (m)')
    fig2.supxlabel(r'$a$ (au)')
    fig2.supylabel(r'Mahalanobis distance')

    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels,loc='outside upper center', ncol=len(labels), fontsize='x-small')

    for fig, file_name in [(fig1,save_sma_deviations_as), (fig2, save_mahalanobis_offsets_as)]:
        fig.savefig(FIG_SAVE_DIR / file_name, dpi=300)


def plot_formal_error_consistency(results_batch_short_arc: dict,
                                  results_batch_long_arc: dict,
                                  save_as:str = "formal_error_consistency.pdf" ):
    """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
    fig,ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))

    # Make sure asteroid has both a short and long arc solution
    mpc_with_short_arc = set(results_batch_short_arc.keys())
    mpc_with_long_arc = set(results_batch_long_arc.keys())
    common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)

    normalized_a_diff_to_plot = defaultdict(list) # Points to plot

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

            normalized_a_diff_to_plot[model_name].append(normalized_a_diff)

    # Plot histogram of the short/long arc deviations per model
    for model_name, normalized_a_diff_ in normalized_a_diff_to_plot.items():
        normalized_a_diff_ = np.array(normalized_a_diff_)
        normalized_a_diff_ = normalized_a_diff_[~np.isnan(normalized_a_diff_)]
        normalized_a_diff_ = normalized_a_diff_[np.abs(normalized_a_diff_) < 6] # Exclude beyond 6-sigma, likely not enough data
        ax.hist(
            normalized_a_diff_,
            label=model_name,
            histtype='step',
            bins='auto',
            density=True,)

        print(f'Model: {model_name}')
        print(f'Mean: {np.mean(normalized_a_diff_)}')
        print(f'Std: {np.std(normalized_a_diff_)}')

    x = np.linspace(-10, 10, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x ** 2)
    ax.plot(x, pdf, label='N(0,1)', linestyle='--', color='red')
    ax.legend(fontsize='x-small')
    ax.set_xlim(left=-6,right=6)
    ax.set_xlabel(r'$(a_{short} - a_{long}) / \sigma_{a,short}$')
    ax.set_ylabel('Probability density')

    fig.savefig(FIG_SAVE_DIR/save_as)


def plot_normalized_residual_histograms(results_batch:dict,
                                        save_as: str = 'normalized_residuals.pdf',):
    """Plot normalized residuals of the fits"""
    fig, ax = plt.subplots(2, 2, sharex= True,sharey=True, constrained_layout=True, figsize=(6,4))
    residuals_to_plot = defaultdict(list)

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

            residuals_to_plot[(model_name, major_orbit_group)].append(
                residual_array[:,1]) # Only along-scan component

    # Plot histogram
    x_normal = np.linspace(-10,10, 100)
    y_normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_normal**2)

    for ax_, model_name in zip(ax.flatten(), small_body_model_names):

        for group in MAJOR_ORBIT_GROUPS:
            residuals = np.concatenate(residuals_to_plot[(model_name, group)])
            plot_residual_histogram(
                residuals,
                normalized=True,
                ax=ax_,
                bins='auto',
                histtype='step',
                density=True,
                label=group,
            )

        ax_.set_title(model_name)
        ax_.set_xlim(left=-5,right=5)
        ax_.plot(x_normal, y_normal, label='N(0,1)', color='red', linewidth=.5)

    fig.supxlabel('Normalized residuals')
    fig.supylabel('Probability density')
    handles, labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=len(labels), fontsize='x-small')

    fig.savefig(FIG_SAVE_DIR / save_as)


def plot_residual_rms_changes(results_batch:dict,
                              save_as: str = 'residual_rms_changes.pdf',):
    """Plot the RMS of change in residual per asteroid with each model"""
    fig, ax = plt.subplots(1, 3, sharey=True, constrained_layout=True, figsize=(6,3))

    rms_changes_to_plot = defaultdict(list) # Keyed by (model_comparison, orbit_group)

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

            rms_changes_to_plot[(model_comparison, major_orbit_group)].append(
                residual_diff_rms * RAD2MAS
            )

    for ax_, model_comparison in zip(ax, model_comparisons):

        for orbit_group in MAJOR_ORBIT_GROUPS:
            ax_.ecdf(
                rms_changes_to_plot[(model_comparison, orbit_group)],
                label=orbit_group,
            )

        ax_.set_xscale('log')
        ax_.set_title(model_comparison)

    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=len(labels), fontsize='x-small')
    fig.supxlabel('RMS change (mas)')
    fig.supylabel('Proportion')

    fig.savefig(FIG_SAVE_DIR / save_as)


def plot_worst_asteroid_residuals_over_time(results_batch: dict,
                                            save_as: str = 'worst_asteroid_residuals.pdf'):
    """Plot the residuals over time of the most affected asteroid"""
    worst_asteroid = 50669 # Has highest residual RMS change between 0 -> 16 MBA (about 10 mas)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5,2.5))

    # Plot residuals
    results_per_model = results_batch[worst_asteroid]
    model_names = ('none', 'most_massive_16')
    label_names = ('None', '16 MBA')
    for model_name, label_name in zip(model_names, label_names):
        results_object = results_per_model[model_name]
        outlier_rejection_flags = results_object.outlier_rejection_flags
        residual_array = results_object.residuals_al_ac[outlier_rejection_flags] # Filter outliers

        scatter_residuals_over_time(
            epochs=residual_array[:,0],
            residuals_to_plot=residual_array[:,1],
            ax=ax,
            label=label_name,
            alpha=0.7
        )

    ax.set_xlabel('Epochs (yr)')
    ax.set_ylabel('Residual (mas)')
    ax.legend()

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

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5,2.5))
    colors = mpl.color_sequences['tab20']
    for spkid, name, color in zip(perturber_gm_file['spkid'], perturber_gm_file['designation'], colors):
        epochs = []
        perturber_asteroid_distances = []
        for epoch, state in zip(state_history[:,0], state_history[:,1:4]):
            perturber_state = spice.get_body_cartesian_position_at_epoch(
                str(spkid), 'SSB', 'J2000', 'NONE', epoch
            )
            perturber_asteroid_distances.append(
                np.linalg.norm(perturber_state - state)
            )
            epochs.append(epochs_in_years(epoch))

        ax.plot(epochs, np.array(perturber_asteroid_distances) / ASTRONOMICAL_UNIT, label=name, color=color)

    ax.set_xlabel('Epochs (yr)')
    ax.set_ylabel('Distance (AU)')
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

    # plot_state_biases(
    #     results_batch=load_results_batch(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    # )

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
