from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pygments.lexers import pony
from tudatpy.constants import ASTRONOMICAL_UNIT
from data.jpl import load_diameter
from postprocessing.helpers import RAD2MAS, covariance_cart_to_kepler, state_cart_to_kepler, normalize_residuals
from analysis.utils import collect_estimation_result_objects
from postprocessing.plotters import plot_residual_histogram
from simulations import EstimationResults
from simulations.config import PhotocenterModel
import seaborn as sns
from collections import defaultdict
import pandas as pd

OUTPUT_DIR = Path.cwd() / 'output'
sns.set_theme(context='notebook', style='whitegrid')
FIG_SAVE_DIR = Path.cwd() / 'output'/'figures'/'photocenter_analysis'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)

photocenter_model_names = {'none': 'None', 'spherical': 'Spherical', 'ellipsoidal': 'Ellipsoidal'}
model_comparisons = ['None | Spherical', 'Spherical | Ellipsoidal']
diameter_groups = ['0-10 KM', '10-50 KM', '50-100+ KM']

def _get_diameter_group(diameter: float) -> str:
    """Get diameter category"""
    if diameter < 1e4:
        return diameter_groups[0]
    elif 1e4 < diameter < 5e4:
        return diameter_groups[1]
    else:
        return diameter_groups[2]

def _get_axial_ratio(results: EstimationResults) -> float:
    """Get a/b axial ratio from a results object"""
    semi_axes = list(results.metadata['asteroid_semi_axes'])
    return semi_axes[0] / semi_axes[1]


def plot_photocenter_offset_magnitudes(results_batch: dict,
                                       absolute_plot_save_as: str = 'correction_magnitudes_absolute.pdf',
                                       relative_plot_save_as: str = 'correction_magnitudes_relative.pdf',):
    """Plot the (RMS) magnitudes of the spherical and ellipsoidal photocenter offset corrections, colored by axial ratio"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        axial_ratio = _get_axial_ratio(results_for_asteroid['ellipsoidal'])
        diameter = load_diameter(mpc_number)

        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            astrometry_table = results.astrometry_table
            ra_corr = astrometry_table['photocenter_corr_ra']
            dec_corr = astrometry_table['photocenter_corr_dec']
            cos_dec = np.cos(astrometry_table['dec'])
            total_corr = np.sqrt((ra_corr * cos_dec) **2 + dec_corr**2)
            total_corr_rms = np.sqrt(np.mean(np.square(total_corr)))

            points_to_plot.append(
                {
                    'model': model.name.lower(),
                    'rms_corr': total_corr_rms * RAD2MAS,
                    'axial_ratio': axial_ratio,
                    'diameter': diameter / 1e3,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot).pivot(
        index=['diameter', 'axial_ratio'],
        columns='model',
        values='rms_corr',
    ).reset_index()
    points_to_plot['corr_ratio'] = points_to_plot['ellipsoidal'] / points_to_plot['spherical']

    fig, ax = plt.subplots()
    norm = plt.Normalize(points_to_plot["diameter"].min(), 250)#points_to_plot["diameter"].max())
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Diameter")

    sns.scatterplot(
        points_to_plot,
        x='spherical',
        y='ellipsoidal',
        hue='diameter',
        hue_norm=norm,
        palette='viridis',
        legend=False,
        ax=ax,
        s=10
    )
    ax.axline((0, 0), slope=1, color="red", linestyle="--", linewidth=1, zorder=0)
    ax.set_xlabel('Spherical corrections (RMS)')
    ax.set_ylabel('Ellipsoidal corrections (RMS)')
    fig.savefig(FIG_SAVE_DIR/absolute_plot_save_as,dpi=300, bbox_inches='tight')

    fig, ax = plt.subplots()
    norm = plt.Normalize(points_to_plot["axial_ratio"].min(), 1.5)  # points_to_plot["diameter"].max())
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Axial ratio (a/b)")
    sns.scatterplot(
        points_to_plot,
        x='diameter',
        y='corr_ratio',
        hue='axial_ratio',
        palette='viridis',
        hue_norm=norm,
        legend=False,
        ax=ax,
        s=10
    )
    ax.set_xlabel('Diameter (km)')
    ax.set_ylabel(r'$RMS_{corr,ell} / RMS_{corr,sph}$')
    ax.set_ylim(0.5, 1.5)
    ax.set_xlim(0, 100)

    ax.axhline(y=1, linestyle='--', color='red', zorder=0, linewidth=1)
    fig.savefig(FIG_SAVE_DIR/relative_plot_save_as,dpi=300, bbox_inches='tight')



def plot_normalized_residuals(results_batch: dict,
                              save_as: str = 'residuals_vs_diameter.pdf'):
    """Scatterplot of the change in per-asteroid normalized residual RMS w.r.t. the uncorrected model, vs diameter"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = _get_diameter_group(load_diameter(mpc_number))

        for model in PhotocenterModel:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags]

            points_to_plot.append(
                pd.DataFrame(
                    {'diameter_group': diameter_group,
                     'residuals': residual_array[:,1],
                     'model': model.name.lower()}
                )
            )

    points_to_plot = pd.concat(points_to_plot)
    g = sns.displot(
        points_to_plot,
        x='residuals',
        hue='diameter_group',
        col='model',
        kind='hist'
    )
    g.legend.set_title('')
    g.savefig(FIG_SAVE_DIR/save_as,dpi=300, bbox_inches='tight')



def plot_out_of_sample_rmse():
    pass

def plot_rms_residual_changes():
    pass

def plot_worst_asteroid_residuals():
    """Plot residuals over time and with correction size"""
    pass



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
        diameter_group = _get_diameter_group(results_short_arc_per_model['none'])
        if diameter_group != '10-50 KM':
            continue

        # Collect results per model
        for model, model_name in zip(PhotocenterModel, photocenter_model_names):
            results_short_arc = results_short_arc_per_model[model.name.lower()]
            results_long_arc = results_long_arc_per_model['ellipsoidal'] # Use best available model for the 'truth'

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

def plot_state_biases(results_batch: dict,
                      save_sma_deviations_as: str = "sma_deviations.pdf",
                      save_mahalanobis_offsets_as: str = "mahalanobis_offsets.pdf",):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance."""
    fig1, ax1 = plt.subplots(1,2, sharey=True,constrained_layout=True, figsize=(6,3)) # Semi major axis deviations
    fig2, ax2 = plt.subplots(1,2, sharey=True,constrained_layout=True, figsize=(6,3)) # Full state deviations

    bias_to_plot = defaultdict(list) # Points to plot

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = _get_diameter_group(results_for_asteroid['none'])
        diameter = load_diameter(mpc_number)

        orbit_elements_list = []
        orbit_elements_covariance_list = []
        state_elements_list = []
        state_elements_covariance_list = []

        # Collect results per model
        for model in PhotocenterModel:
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
           # a = orbit_elements_list[i][0] / ASTRONOMICAL_UNIT
            orbit_element_diff = orbit_elements_list[i + 1] - orbit_elements_list[i]
            a_diff = abs(orbit_element_diff[0])
            orbit_element_cov = orbit_elements_covariance_list[i+1] # Use covariance of the better model
            sigma_a = np.sqrt(orbit_element_cov[0, 0])

            state_diff = state_elements_list[i+1] - state_elements_list[i]
            state_covariance = state_elements_covariance_list[i+1]
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            bias_to_plot[(model_comparison, diameter_group)].append(
                (a_diff, sigma_a, diameter, mahalanobis)
            )

    # Plot results for this orbit class
    for i, model_comparison in enumerate(model_comparisons):

        for group in diameter_groups:

            bias_ = bias_to_plot[(model_comparison, group)]
            a_diff_, sigma_a_, d_, mahalanobis_ = np.array(bias_).T

            ax1[i].scatter(sigma_a_,
                        a_diff_,
                        label=group,
                        s=1,
                        rasterized=True,)

            ax2[i].scatter(d_,
                        mahalanobis_,
                        label=group,
                        s=1,
                        rasterized=True,)

        # Plot threshold lines
        ax1[i].axline((0, 0), slope=1, color='red', linestyle='--', label=r'$\sigma_a = a$')
        ax2[i].axhline(y=3, color='red', linestyle='--', label='MHD = 3')

    # Format plots
    for i in range(2):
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
    fig2.supxlabel(r'Diameter (m)')
    fig2.supylabel(r'Mahalanobis distance')

    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels,loc='outside upper center', ncol=len(labels), fontsize='x-small')

    for fig, file_name in [(fig1,save_sma_deviations_as), (fig2, save_mahalanobis_offsets_as)]:
        fig.savefig(FIG_SAVE_DIR / file_name, dpi=300)

def plot_normalized_residual_histogram2d(results_batch:dict):
    """Plot Normalized residuals vs. diameter"""
    fig, ax = plt.subplots(constrained_layout=True, figsize=(6, 4))
    residuals_to_plot = []

    # Collect residuals per model
    for mpc_number, results_for_asteroid in results_batch.items():

        #diameter_group = _get_diameter_group(results_for_asteroid['none'])
        diameter = load_diameter(mpc_number)

        for model in PhotocenterModel:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags]

            residuals_to_plot.append(
                pd.DataFrame({
                    'diameter': diameter,
                    'residuals': residual_array[:,1],
                })
            )

    residuals_to_plot = pd.concat(residuals_to_plot)

    # Plot histogram
    sns.histplot(
        residuals_to_plot,
        x='diameter',
        y='residuals',
        ax=ax,
        cbar=True,
        cbar_kws={'label': 'count'}
    )



def plot_normalized_residual_histograms(results_batch:dict,
                                        save_as: str = 'normalized_residuals.pdf',):
    """Plot normalized residuals of the fits"""
    fig, ax = plt.subplots(1, 3,sharey=True, constrained_layout=True, figsize=(6,4))
    residuals_to_plot = defaultdict(list)

    # Collect residuals per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = _get_diameter_group(results_for_asteroid['none'])

        for model, model_name in zip(PhotocenterModel, photocenter_model_names):
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags]

            residuals_to_plot[(model_name, diameter_group)].append(
                residual_array[:,1]) # Only along-scan component

    # Plot histogram
    x_normal = np.linspace(-10,10, 100)
    y_normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_normal**2)

    for ax_, model_name in zip(ax.flatten(), photocenter_model_names):

        for group in diameter_groups:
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
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=len(labels), fontsize='x-small')

    fig.savefig(FIG_SAVE_DIR / save_as)


def plot_propagation_difference_after_5_yr(results_batch: dict,
                                           save_as: str = 'propagation_diff_after_5_yr.pdf'):
    """Plot the difference in propagation after 5 yrs, per orbit group
    ECDF of absolute position changes after 5 yrs per group + Mahalanobis distance between two solutions"""
    position_changes_to_plot = defaultdict(list)
    mahalanobis_to_plot = defaultdict(list)
    fig1, ax1 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6, 3.5))
    fig2, ax2 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6, 3.5))

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        diameter_group = _get_diameter_group(results_for_asteroid['none'])
        covariance_per_model = []
        state_per_model = [] # epoch + state vector

        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history
            propagated_covariance = results.parameter_covariance_over_time

            # Save final components
            state_per_model.append(state_history[-1])
            covariance_per_model.append(propagated_covariance[-6:, :])

        for i, comparison in enumerate(model_comparisons):

            assert state_per_model[i+1][0] == state_per_model[i][0], 'Epoch mismatch'

            state_diff = (state_per_model[i+1] - state_per_model[i])[1:]
            position_changes_to_plot[(comparison, diameter_group)].append(
                np.linalg.norm(state_diff[:3],)
            )
            kepler_elements = state_cart_to_kepler(cartesian_state=state_per_model[i+1][1:],
                                                   epoch = state_per_model[i+1][0],
                                                   ecliptic_frame=True)
            a = kepler_elements[0]
            mahalanobis_distance = np.sqrt(state_diff.T @ np.linalg.inv(covariance_per_model[i+1]) @ state_diff)
            mahalanobis_to_plot[(comparison, diameter_group)].append(
                (diameter, mahalanobis_distance)
            )

    for i, comparison in enumerate(model_comparisons):
        for group in diameter_groups:
            ax1[i].ecdf(
                position_changes_to_plot[(comparison, group)],
                label=group,
            )
            d, mahalanobis =np.array(mahalanobis_to_plot[(comparison, group)]).T
            ax2[i].scatter(
                d,
                mahalanobis,
                label=group,
                s=3
            )

        ax1[i].legend()
        ax1[i].set_xscale('log')
        ax2[i].set_yscale('log')
        ax2[i].set_xscale('log')
        ax2[i].legend()

if __name__ == '__main__':
    nominal_results = collect_estimation_result_objects(
        output_dir=OUTPUT_DIR / 'photocenter_analysis_nominal',
    )
    plot_normalized_residuals(nominal_results)
    #plot_normalized_residual_histogram2d(nominal_results)
    plot_photocenter_offset_magnitudes(
        results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_nominal')
    )

    # plot_formal_error_consistency(
    #     results_batch_long_arc=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_nominal'),
    #     results_batch_short_arc=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_dr3_span'),
    # )
    # plot_propagation_difference_after_5_yr(
    #     results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_10yr')
    # )
    # plot_normalized_residual_histograms(
    #     results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_nominal')
    # )
    #
    # plot_state_biases(
    #     results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_nominal')
    # )
    plt.show()
    pass
