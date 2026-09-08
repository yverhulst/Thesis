from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tudatpy.constants import ASTRONOMICAL_UNIT
from data.jpl import load_diameter
from postprocessing.helpers import RAD2MAS, covariance_cart_to_kepler, state_cart_to_kepler, normalize_residuals, \
    interpolate_state_history_arrays
from analysis.utils import collect_estimation_result_objects, gaia_table
from simulations import EstimationResults
from simulations.config import PhotocenterModel
import seaborn as sns
import pandas as pd
from scipy.stats import norm
from tudatpy.astro.time_representation import DateTime

OUTPUT_DIR = Path.cwd() / 'output'
sns.set_theme(context='paper', style='darkgrid')
FIG_SAVE_DIR = Path.cwd() / 'output'/'figures'/'photocenter_analysis'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)

photocenter_model_names = {'none': 'None', 'spherical': 'Spherical', 'ellipsoidal': 'Ellipsoidal'}
model_comparisons = {
    'Spherical | None': ('none', 'spherical'),
    'Ellipsoidal | Spherical' : ('spherical', 'ellipsoidal'),}
blue_cmap = sns.color_palette('crest', as_cmap=True)
diameter_group_order = ['0-25 KM', '25-50 KM', '50-75 KM', '75-100 KM', '100+ KM']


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

        # Get asteroid shape params
        axial_ratio = _get_axial_ratio(results_for_asteroid['ellipsoidal']) # Same for every model
        diameter = load_diameter(mpc_number)

        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            astrometry_table = results.astrometry_table
            ra_corr = astrometry_table['photocenter_corr_ra'] # RAD
            dec_corr = astrometry_table['photocenter_corr_dec']
            cos_dec = np.cos(astrometry_table['dec'])
            total_corr = np.sqrt((ra_corr * cos_dec) **2 + dec_corr**2) # Total correction all observations
            total_corr_rms = np.sqrt(np.mean(np.square(total_corr))) # RMS of correction size for this asteroid

            points_to_plot.append(
                {
                    'model': model.name.lower(),
                    'rms_corr': total_corr_rms * RAD2MAS, # 0 for model none
                    'axial_ratio': axial_ratio,
                    'diameter': diameter / 1e3, # km
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot).pivot(
        index=['diameter', 'axial_ratio'],
        columns='model',
        values='rms_corr',
    ).reset_index()
    points_to_plot['corr_ratio'] = points_to_plot['ellipsoidal'] / points_to_plot['spherical']

    fig, ax = plt.subplots(figsize=(4,2.5),constrained_layout=True)
    norm = plt.Normalize(points_to_plot["diameter"].min(), 250) # Shows diameter up to 250 km
    sm = plt.cm.ScalarMappable(cmap=blue_cmap, norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=ax, extend='max')
    cbar.set_label("Diameter (km)")

    sns.scatterplot( # Plot spherical vs ellipsoidal correction colored by diameter
        points_to_plot,
        x='spherical',
        y='ellipsoidal',
        hue='diameter',
        hue_norm=norm,
        palette=blue_cmap,
        legend=False,
        ax=ax,
        s=10
    )
    ax.axline((0, 0), slope=1, color="red", linestyle="--", linewidth=1, zorder=0)
    ax.set(xlabel=r'$RMS_{corr,sph}$ (mas)', ylabel=r'$RMS_{corr,ell}$ (mas)')
    fig.savefig(FIG_SAVE_DIR/absolute_plot_save_as,dpi=300, bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(4,2.5),constrained_layout=True)
    norm = plt.Normalize(points_to_plot["axial_ratio"].min(), 1.5) # Cut-off at 1.5 axial ratio
    sm = plt.cm.ScalarMappable(cmap=blue_cmap, norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=ax, extend='max')
    cbar.set_label(r"Axial ratio ($a/b$)")
    sns.scatterplot( # Plot comparing spherical and ellipsoid correction sizes
        points_to_plot,
        x='diameter',
        y='corr_ratio',
        hue='axial_ratio',
        palette=blue_cmap,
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


def plot_residual_rms_change(results_batch: dict,):
    """Plot the change in RMS of the residuals between subsequent photocenter model options"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        residuals_rms = {}

        for model in PhotocenterModel:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags,1] # Take AL component only

            residuals_rms[model.name.lower()] = np.sqrt(np.mean(np.square(residual_array)))

        for name, (m0, m1) in model_comparisons.items():

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residuals_rms[m1] / residuals_rms[m0], # Better model / worse model
                    'diameter_group': diameter_group,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    g = sns.catplot(
        points_to_plot,
        x='diameter_group',
        y='rms_change',
        order=diameter_group_order,
        col='model_comparison',
        kind='box',
    )
    g.set(xlabel='Diameter (km)',ylabel=r'$RMS (\Delta AL / \sigma_{AL})_{+} / RMS (\Delta AL / \sigma_{AL})_{-}$')
    g.refline(y=1, linestyle='--', color='red', linewidth=1)
    g.set_titles(col_template="{col_name}")


def plot_residual_change_rms(results_batch: dict,):
    """This plots the RMS of the change in residuals between models, showing by how much residuals move"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        residual_arrays = {} # Normalized residuals per model

        for model in PhotocenterModel:
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            normalized_residual_array = normalize_residuals(residual_array, results_object.astrometry_table)
            residual_arrays[model.name.lower()] = normalized_residual_array[:,1] # AL component only

        for name, (m0, m1) in model_comparisons.items():
            residual_diff = residual_arrays[m1] - residual_arrays[m0]
            residual_diff_rms = np.sqrt(np.mean(np.square(residual_diff))) # RMS of the CHANGE in norm. residuals

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residual_diff_rms,
                    'diameter_group': diameter_group,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g = sns.displot(
        points_to_plot,
        x='rms_change',
        hue='diameter_group',
        col='model_comparison',
        kind='ecdf',
    )
    g.set(xscale='log', xlabel=r'$RMS$ $\delta (\Delta AL / \sigma_{AL}))$')
    sns.move_legend(g, loc='center right', title='', frameon=True)
    g.set_titles(col_template="{col_name}")


def plot_residual_hist(results_batch: dict,):
    """Plot Histogram of residuals (spherical correction only)"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']

        results = results_for_asteroid['spherical']
        outlier_flags = results.outlier_rejection_flags
        norm_residuals = normalize_residuals(
            results.residuals_al_ac, results.astrometry_table
        )
        residuals_al = norm_residuals[outlier_flags,1] # Filter outliers, keep AL component

        points_to_plot.append(
            pd.DataFrame(
                {
                    'residuals': residuals_al,
                    'diameter_group': diameter_group,
                }
            )
        )

    points_to_plot = pd.concat(points_to_plot)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.histplot(
        points_to_plot,
        x='residuals',
        element='step',
        fill=False,
        hue='diameter_group',
        ax=ax,
        stat='density',
        common_norm=False,
    )
    norm_x = np.linspace(-5, 5, 200)
    norm_y = norm.pdf(norm_x, loc=0, scale=1)
    ax.plot(
        norm_x,
        norm_y,
        linestyle='dashed',
        color='red',
        linewidth=1
    )
    ax.set(xlabel=r'$\Delta AL / \sigma_{AL}$')
    sns.move_legend(ax, loc='center right', title='', frameon=True, fontsize='x-small')


def plot_state_biases(results_batch: dict,
                      save_sma_deviations_as: str = "sma_deviations.pdf",
                      save_mahalanobis_offsets_as: str = "mahalanobis_offsets.pdf",):
    """Plot biases in initial state. Both pure position change (semi-major axis) and Mahalanobis offset"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        axial_ratio = _get_axial_ratio(results_for_asteroid['none']) # Same for all models
        states_and_covars = {}

        # Collect results per model
        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            state = results.estimated_parameters
            parameter_covariance = results.parameter_covariance
            epoch = results.config['estimation_epoch']
            kepler_elems = state_cart_to_kepler(state, epoch, True)
            kepler_covariance = covariance_cart_to_kepler(parameter_covariance, state, epoch)

            states_and_covars[model.name.lower()] = {
                'state': state,
                'kepler': kepler_elems,
                'covariance_kepler': kepler_covariance,
                'covariance': parameter_covariance,
                'epoch': epoch,
            }


        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            kepler_diff = states_and_covars[m1]['kepler'] - states_and_covars[m0]['kepler']
            kepler_covariance = states_and_covars[m1]['covariance_kepler']
            sigma_a = np.sqrt(kepler_covariance[0,0]) # sqrt(sigma_a^2)
            state_covariance = states_and_covars[m1]['covariance']
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'diameter_group': diameter_group,
                    'a_diff': abs(kepler_diff[0]),
                    'sigma_a': sigma_a,
                    'diameter': diameter,
                    'mahalanobis': mahalanobis,
                    'axial_ratio': axial_ratio,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g1 = sns.relplot( # semi-major axis uncertainty vs change
        points_to_plot,
        x='sigma_a',
        y='a_diff',
        hue='diameter_group',
        col='model_comparison',
        facet_kws={'legend_out': False},
        kind='scatter',
        s=10,
        rasterized=True,
    )

    # Colorbar for the axial ratios
    norm = plt.Normalize(points_to_plot["axial_ratio"].min(), 2)
    sm = plt.cm.ScalarMappable(cmap=blue_cmap, norm=norm)
    sm.set_array([])

    g2 = sns.relplot( # Mahalanobis distance between solutions vs diameter
        points_to_plot,
        x='diameter',
        y='mahalanobis',
        hue='axial_ratio',
        hue_norm = norm,
        palette=blue_cmap,
        col='model_comparison',
        col_order=list(model_comparisons.keys()),
        legend=False,
        kind='scatter',
        rasterized=True,
        s=10,
    )
    cbar = plt.colorbar(sm, ax=g2.axes.flat[1], extend='max')
    cbar.set_label("Axial ratio (a/b)")

    for ax in g1.axes.flat:
        ax.axline((1,1), slope=1, color='red', linestyle='--', linewidth=1)
    g2.refline(y=2.7, color='red', linestyle='--')

    g1.set(
        xscale='log',yscale='log', xlabel=r'$\sigma_a$ (m)', ylabel=r'$\Delta a$ (m)'
    )
    g2.set(
        xscale='log', yscale='log',
        xlabel=r'Diameter (m)', ylabel='Mahalanobis distance',
    )

    g1.set_titles(col_template='{col_name}')
    g2.set_titles(col_template='{col_name}')
    sns.move_legend(g1, loc='center right', frameon=True, title='', fontsize='x-small')


def plot_propagation_accuracy(results_batch):
    """Plots firstly the divergence of solutions in the 5 year propagation (median deviation over the batch) and also
    the mahalanobis distance between solutions at the end of the propagation."""
    mahalanobis_to_plot = []
    state_diffs_to_plot = []

    epochs_interpolation = np.linspace(
        DateTime(2020, 1, 1, 0, 0, 0).epoch(),
        DateTime(2024, 12, 1, 0, 0, 0).epoch(),
        100
    )

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        final_states = {}
        final_covars = {}
        states_at_common_epochs = {}

        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history
            propagated_covariance = results.parameter_covariance_over_time

            final_states[model.name.lower()] = state_history[-1] # Epoch + state vector
            final_covars[model.name.lower()] = propagated_covariance[-6:, :] # 6x6
            states_at_common_epochs[model.name.lower()] = interpolate_state_history_arrays(
                state_history, epochs_interpolation, allow_boundary_interpolation=True
            )


        for name, (m0, m1) in model_comparisons.items():
            assert final_states[m1][0] == final_states[m0][0], 'epoch mismatch'
            assert final_states[m1][0] == DateTime(2025, 1, 1, 0,0, 0).epoch()

            # Compute Mahalanobis distance between two solutions at the end of the propagation (on 1 jan 2025)
            final_state_diff = (final_states[m1] - final_states[m0])[1:]
            mahalanobis_distance = np.sqrt(final_state_diff.T @ np.linalg.inv(final_covars[m1]) @ final_state_diff)

            mahalanobis_to_plot.append(
                {'comparison': name,
                 'diameter': diameter,
                 'mahalanobis_distance': mahalanobis_distance, }
            )

            # Compute position differences at the common epochs
            state_diffs = states_at_common_epochs[m1] - states_at_common_epochs[m0]
            position_diffs = np.linalg.norm(state_diffs[:,1:4], axis=1) # Absolute position difference

            state_diffs_to_plot.append(
                pd.DataFrame(
                    {
                        'diameter_group':diameter_group,
                        'epochs': epochs_interpolation,
                        'comparison': name,
                        'position_diffs': position_diffs,
                    }
                )
            )

    mahalanobis_to_plot = pd.DataFrame(mahalanobis_to_plot)
    state_diffs_to_plot = pd.concat(state_diffs_to_plot)

    g1 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs',
        hue='diameter_group',
        col='comparison',
        facet_kws=dict(sharey=False, legend_out=False),
        kind='line',
    )
    g2 = sns.relplot(
        mahalanobis_to_plot,
        x='diameter',
        y='mahalanobis_distance',
        kind='scatter',
        col='comparison',
        s=10
    )
    g1.set( xlabel='Epoch',ylabel=r'$\Delta r (m)$')
    g2.set(yscale='log', xlabel='Diameter (m)',ylabel='Mahalanobis distance')
    sns.move_legend(g1, loc='upper left', bbox_to_anchor=(0.05,.95), frameon=True, title='', fontsize='x-small')



if __name__ == '__main__':
    plot_residual_rms_change(
        results_batch=collect_estimation_result_objects(
            output_dir=OUTPUT_DIR /'pca_nom'
        )
    )
    plot_residual_change_rms(
        results_batch=collect_estimation_result_objects(
            output_dir=OUTPUT_DIR /'pca_nom'
        )
    )
    # plot_state_biases(nominal_results)
    # plt.show()
    # plot_residual_hist(
    #     results_batch=collect_estimation_result_objects(
    #         output_dir=OUTPUT_DIR / 'pca_nom'
    #     )
    # )
    # plot_deviation_after_5yrs(
    #     results_batch=collect_estimation_result_objects(
    #         OUTPUT_DIR / 'pca_long'
    #     )
    # )
    # plot_state_biases(
    #     results_batch=collect_estimation_result_objects(
    #         output_dir=OUTPUT_DIR /'pca_nom'
    #     )
    # )
    plt.show()
    pass
