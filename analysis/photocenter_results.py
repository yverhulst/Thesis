from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tudatpy.constants import ASTRONOMICAL_UNIT
from data.jpl import load_diameter
from postprocessing.helpers import RAD2MAS, covariance_cart_to_kepler, state_cart_to_kepler, normalize_residuals, \
    interpolate_state_history_arrays, epochs_to_years
from analysis.utils import collect_estimation_result_objects, gaia_table
from simulations import EstimationResults, PhotocenterModel
import matplotlib as mpl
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
blue_cmap = sns.color_palette('mako_r', as_cmap=True)
diameter_group_order = ['0-25 KM', '25-50 KM', '50-75 KM', '75-100 KM', '100+ KM']


def _get_axial_ratio(results: EstimationResults) -> float:
    """Get  axial ratio from a results object"""
    semi_axes = list(results.metadata['asteroid_semi_axes'])
    ratio = max(semi_axes) / min(semi_axes)
    assert ratio >= 1

    return ratio


def plot_photocenter_offset_magnitudes(results_batch: dict,
                                       absolute_plot_save_as: str = 'correction_magnitudes_absolute.pdf',
                                       relative_plot_save_as: str = 'correction_magnitudes_relative.pdf',):
    """Plot the RMS of the photocenter offset magnitudes for both spherical and ellipsoidal models.
    First the absolute sizes of the  corrections, compared with diameter. Then the relative size, compared with
    diameter and axial ratio"""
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

    fig, ax = plt.subplots(figsize=(5,3),constrained_layout=True)
    norm = plt.Normalize(points_to_plot["diameter"].min(), 250) # Shows diameter up to 250 km

    sns.scatterplot( # Plot spherical vs ellipsoidal correction colored by diameter
        points_to_plot,
        x='spherical',
        y='ellipsoidal',
        hue='diameter',
        hue_norm=norm,
        palette=blue_cmap,
        legend=False,
        ax=ax,
    )
    fig.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                norm=norm,
                cmap=blue_cmap,
            )
        ),
        ax=ax,
        extend='max',
        label='Diameter (km)'
    )
    ax.axline((0, 0), slope=1, color="red", linestyle="--", linewidth=1, zorder=0)
    ax.set(xlabel=r'RMS $\Delta_{total, sph.}$ (mas)', ylabel=r'RMS $\Delta_{total, ell.}$ (mas)')
    fig.savefig(FIG_SAVE_DIR/absolute_plot_save_as,dpi=300, bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(5,3),constrained_layout=True)
    norm = plt.Normalize(points_to_plot["axial_ratio"].min(), 2.5) # Cut-off at 2 axial ratio

    sns.scatterplot( # Plot comparing spherical and ellipsoid correction sizes
        points_to_plot,
        x='diameter',
        y='corr_ratio',
        hue='axial_ratio',
        palette=blue_cmap,
        hue_norm=norm,
        legend=False,
        ax=ax,
    )
    fig.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                norm=norm,
                cmap=blue_cmap,
            )
        ),
        ax=ax,
        extend='max',
        label=r'Axial ratio'
    )
    ax.set(xlabel='Diameter (km)', ylabel=r'RMS $\Delta_{total, ell.}$ / RMS $\Delta_{total, sph.}$',
           ylim=(0.5,1.5), )
    ax.axhline(y=1, linestyle='--', color='red', zorder=0, linewidth=1)
    fig.savefig(FIG_SAVE_DIR/relative_plot_save_as,dpi=300, bbox_inches='tight')


def plot_residual_rms_change(results_batch: dict,
                             save_as: str = 'photocenter_change_rms.pdf'):
    """Plot the change in RMS of the residuals between subsequent photocenter model options.
    Shows if residuals have improved (ratio < 1) or worsened (ratio > 1) between the different models."""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        diameter = load_diameter(mpc_number)
        axial_ratio = _get_axial_ratio(results_for_asteroid['none'])
        residuals_rms = {}

        for model in PhotocenterModel:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table) # Normalize
            residual_array = residual_array[:,1] # Take AL component only

            residuals_rms[model.name.lower()] = np.sqrt(np.mean(np.square(residual_array)))

        for name, (m0, m1) in model_comparisons.items():

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residuals_rms[m1] / residuals_rms[m0], # Better model / worse model
                    'diameter_group': diameter_group,
                    'diameter': diameter / 1e3,
                    'axial_ratio': axial_ratio,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    g = sns.lmplot(
        points_to_plot,
        x='diameter',
        y='rms_change',
        col='model_comparison',
        facet_kws=dict(sharey=False),
        scatter_kws=dict(s=10),
        lowess=True
    )
    for ax in g.axes.flat:
        ax.axhline(y=1, linestyle='--', color='red')

    g.set_axis_labels(
        'Diameter (km)', r'$RMS (\Delta AL/\sigma_{AL})_{better} / RMS (\Delta AL/\sigma_{AL})_{worse}$')
    g.set_titles(col_template="{col_name}")
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_outlier_count(results_batch: dict,
                       save_as: str = 'photocenter_outlier_count.pdf'):
    """Plot the number of outliers between the photocenter model  options"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        outlier_counts = {}

        for model in PhotocenterModel:
            results_object = results_for_asteroid[model.name.lower()]
            outlier_flags = results_object.outlier_rejection_flags
            outlier_counts[model.name.lower()] = np.sum(~outlier_flags)

        for name, (m0, m1) in model_comparisons.items():
            points_to_plot.append(
                {
                    'model_comparison': name,
                    'outlier_count_better': outlier_counts[m1],
                    'outlier_count_worse': outlier_counts[m0],
                    'diameter': diameter / 1e3,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    norm = plt.Normalize(points_to_plot['diameter'].min(), 200)
    g = sns.relplot(
        points_to_plot,
        x='outlier_count_worse',
        y='outlier_count_better',
        hue='diameter',
        hue_norm=norm,
        palette=blue_cmap,
        legend=False,
        kind='scatter',
        col='model_comparison',
    )
    for ax in g.axes.flat:
        ax.axline((0,0), slope=1, linestyle='--', color='red', linewidth=1)
    g.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=blue_cmap,
                norm=norm
            )
        ),
        label='Diameter (km)',
        extend='max',
        ax=g.axes
    )
    g.set_axis_labels('Outlier count (worse model)', 'Outlier count (better model)')
    g.set_titles(col_template="{col_name}")
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_residual_change_rms(results_batch: dict,
                             save_as: str = 'photocenter_rms_of_change.pdf'):
    """This plots the RMS of the change in normalized residuals between models, showing by how much the
    residual values move around with different model options. Note: outliers are INCLUDED in the computation of the RMS"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        axial_ratio = _get_axial_ratio(results_for_asteroid['none'])
        diameter = load_diameter(mpc_number)
        residual_arrays = {} #  residuals per model

        for model in PhotocenterModel:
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
                    'diameter': diameter / 1e3, # to KM
                    'axial_ratio': axial_ratio,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    norm = plt.Normalize(points_to_plot['axial_ratio'].min(), 2.5)

    g = sns.relplot(
        points_to_plot,
        x='diameter',
        y='rms_change',
        hue='axial_ratio',
        hue_norm=norm,
        legend=False,
        palette=blue_cmap,
        col='model_comparison',
        facet_kws=dict(sharey=False),
        kind='scatter',
    )
    for ax, model_comparison in zip(g.axes.flatten(), model_comparisons.keys()):
        sns.regplot(
            points_to_plot[points_to_plot['model_comparison'] == model_comparison],
            x='diameter',
            y='rms_change',
            ax=ax,
            color='black',
            scatter=False,
            lowess=True,
        )

    g.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=blue_cmap,
                norm=norm
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g.axes
    )

    g.set_titles(col_template="{col_name}")
    g.set_axis_labels('Diameter (km)', r'$RMS \delta (\Delta AL / \sigma_{AL})$')
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_residual_hist(results_batch: dict,
                       save_as: str = 'photocenter_residuals_hist.pdf'):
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

    fig, ax = plt.subplots(constrained_layout=True, figsize=(5,3))
    sns.histplot(
        points_to_plot,
        x='residuals',
        element='step',
        fill=False,
        hue='diameter_group',
        hue_order = diameter_group_order,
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
    fig.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_state_biases(results_batch: dict,
                      save_bias_plot_as:str = 'photocenter_position_bias.pdf',
                      save_mahalanobis_as: str = 'photocenter_mahalanobis.pdf'):
    """Plot biases in initial state. Both pure position change and Mahalanobis offset"""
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

            states_and_covars[model.name.lower()] = {
                'state': state,
                'covariance': parameter_covariance,
                'epoch': epoch,
            }

        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            position_diff = np.linalg.norm(state_diff[:3])
            state_covariance = states_and_covars[m1]['covariance'] # Take better model covariance
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'diameter_group': diameter_group,
                    'position_diff': position_diff,
                    'diameter': diameter / 1e3, # to KM
                    'mahalanobis': mahalanobis,
                    'axial_ratio': axial_ratio,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    norm = plt.Normalize(points_to_plot['axial_ratio'].min(), 2.5)

    g1 = sns.relplot( # Pure position shift at estimation epoch
        points_to_plot,
        x='diameter',
        y='position_diff',
        col='model_comparison',
        hue='axial_ratio',
        palette=blue_cmap,
        hue_norm=norm,
        legend=False,
        facet_kws=dict(sharey=False),
        kind='scatter',
    )
    for ax, model_comparison in zip(g1.axes.flatten(), model_comparisons.keys()):
        sns.regplot(
            points_to_plot[points_to_plot['model_comparison'] == model_comparison],
            x='diameter',
            y='position_diff',
            ax=ax,
            color='black',
            scatter=False,
            lowess=True,
        )
    g1.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=blue_cmap,
                norm=norm,
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g1.axes,
    )

    g2 = sns.relplot(  #Mahalanobis
        points_to_plot,
        x='diameter',
        y='mahalanobis',
        col='model_comparison',
        hue='axial_ratio',
        palette=blue_cmap,
        hue_norm=norm,
        legend=False,
        facet_kws=dict(sharey=False),
        kind='scatter',
    )
    g2.refline(y=2.7, color='red', linestyle='dashed')

    for ax, model_comparison in zip(g2.axes.flatten(), model_comparisons.keys()):
        sns.regplot(
            points_to_plot[points_to_plot['model_comparison'] == model_comparison],
            x='diameter',
            y='mahalanobis',
            ax=ax,
            color='black',
            scatter=False,
            lowess=True,
        )
    g2.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=blue_cmap,
                norm=norm,
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g2.axes,
    )
    g1.set_axis_labels('Diameter (km)', r'$\Delta r$ (m)')
    g2.set_axis_labels('Diameter (km)', r'Mahalanobis distance')
    g1.set_titles(col_template='{col_name}')
    g2.set_titles(col_template='{col_name}')
    g1.set(yscale='log')
    g2.set(yscale='log')

    g1.savefig(FIG_SAVE_DIR / save_bias_plot_as,dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR / save_mahalanobis_as,dpi=300, bbox_inches='tight')


def plot_propagation_accuracy(results_batch,
                              save_as: str = 'photocenter_propagation_accuracy.pdf',):
    """Plots firstly the divergence of solutions in the 5 year propagation (median deviation over the batch) and also
    the mahalanobis distance between solutions at the end of the propagation."""
    mahalanobis_to_plot = []
    state_diffs_to_plot = []

    epochs_interpolation = np.linspace(
        DateTime(2015, 1, 1, 0, 0, 0).epoch(),
        DateTime(2025, 1, 1, 0, 0, 0).epoch(),
        200
    )
    epochs_to_years = lambda epoch: (epoch / (365.25*86400)) + 2000

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        axial_ratio = _get_axial_ratio(results_for_asteroid['none'])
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
                state_history, epochs_interpolation,order=8, allow_boundary_interpolation=True
            )


        for name, (m0, m1) in model_comparisons.items():
            assert final_states[m1][0] == final_states[m0][0], 'epoch mismatch'
            assert final_states[m1][0] == DateTime(2025, 1, 1, 0,0, 0).epoch()

            # Compute Mahalanobis distance between two solutions at the end of the propagation (on 1 jan 2025)
            final_state_diff = (final_states[m1] - final_states[m0])[1:]
            mahalanobis_distance = np.sqrt(final_state_diff.T @ np.linalg.inv(final_covars[m1]) @ final_state_diff)

            mahalanobis_to_plot.append(
                {'comparison': name,
                 'diameter': diameter / 1e3, # to KM
                 'diameter_group': diameter_group,
                 'mahalanobis_distance': mahalanobis_distance,
                 'axial_ratio': axial_ratio,}
            )

            # Compute position differences at the common epochs
            state_diffs = states_at_common_epochs[m1] - states_at_common_epochs[m0]
            position_diffs = np.linalg.norm(state_diffs[:,1:4], axis=1) # Absolute position difference

            state_diffs_to_plot.append(
                pd.DataFrame(
                    {
                        'diameter_group':diameter_group,
                        'epochs': epochs_to_years(epochs_interpolation),
                        'comparison': name,
                        'position_diffs': position_diffs,
                    }
                )
            )

    #mahalanobis_to_plot = pd.DataFrame(mahalanobis_to_plot)
    state_diffs_to_plot = pd.concat(state_diffs_to_plot)

    g1 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs',
        hue='diameter_group',
        hue_order=diameter_group_order,
        col='comparison',
        estimator='median',
        facet_kws=dict(sharey=False, legend_out=False),
        kind='line',
    )
    g1.set_axis_labels('Epoch (yr)', r'$\Delta r (m)$')
    g1.set_titles(col_template='{col_name}')
    sns.move_legend(g1, loc='upper left', bbox_to_anchor=(0.08, .92), frameon=True, title='', fontsize='x-small')

    g1.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_eros_fit_comparison(save_residuals_as: str = 'eros_residuals.pdf',
                             save_propagation_as: str = 'eros_propagation.pdf',):
    """Plot spherical/ellipsoid fits for 433 EROS"""
    output_dir = OUTPUT_DIR / 'pca_eros'

    residuals_to_plot = []
    states_to_plot = []

    interpolation_epochs = np.linspace(
        DateTime(2015,1,1,0,0,0).epoch(),
        DateTime(2025,1,1,0,0,0).epoch(),
        200
    )
    state_estimates = {} # Estimated state per model
    interpolated_states = {} # Array of states at interpolation epoch per model
    for model in PhotocenterModel:

        results = EstimationResults.load(output_dir / model.name.lower()) # Regular propagation
        results_long = EstimationResults.load(output_dir / (model.name.lower() + '_long')) # Long propagation
        state_estimates[model.name.lower()] = results.estimated_parameters # Half-way observational arc approx.

        residuals_to_plot.append(
            pd.DataFrame(
                {
                    'model': model.name.title(),
                    'epochs': epochs_to_years(results.residuals_al_ac[:, 0]),
                    'residuals': results.residuals_al_ac[:, 1] * RAD2MAS, # AL component only
                    'outlier_flags': np.where(results.outlier_rejection_flags, 'Accepted', 'Rejected'),
                }
            )
        )

        interpolated_states[model.name.lower()] = interpolate_state_history_arrays(
            results_long.state_history,
            interpolation_epochs,
            order=8,
            allow_boundary_interpolation=True
        )


    for name, (m0, m1) in model_comparisons.items():

        bias = state_estimates[m1] - state_estimates[m0]
        position_diff = np.linalg.norm(bias[:3])
        velocity_diff = np.linalg.norm(bias[3:])
        print(f'Model comparison {name}')
        print(f'Bias: {bias} (m, m/s)')
        print(f'Position Diff: {position_diff} m')
        print(f'Velocity Diff: {velocity_diff} m/s \n')

        interp_states_better = interpolated_states[m1]
        interp_states_worse = interpolated_states[m0]
        assert np.array_equal(interp_states_worse[:,0], interp_states_better[:,0])
        propagation_diff = np.linalg.norm(
            (interp_states_better[:,1:4] - interp_states_worse[:,1:4]), # Position difference between two propagations
            axis=1
        )
        states_to_plot.append(
            pd.DataFrame(
                {
                    'model_comparison': name,
                    'epochs': epochs_to_years(interp_states_better[:, 0]),
                    'position_diff': propagation_diff,
                }
            )
        )


    # Plot residuals per model vs epochs
    residuals_to_plot = pd.concat(residuals_to_plot)
    states_to_plot = pd.concat(states_to_plot)

    g = sns.relplot(
        residuals_to_plot,
        x='epochs',
        y='residuals',
        style='outlier_flags',
        hue='outlier_flags',
        col='model',
        kind='scatter',
        markers={'Accepted': 'o', 'Rejected': 'X'},
    )
    g.set_titles(col_template='{col_name}')
    g.set_axis_labels('Epochs (yr)', r'$\Delta AL$ (mas)')
    sns.move_legend(g, loc='upper right', bbox_to_anchor=(.92, .92), frameon=True, title='', fontsize='x-small')

    # Add residual standard deviation and mean (includes outliers)
    for ax, model in zip(g.axes.flatten(), photocenter_model_names.values()):
        residuals = residuals_to_plot[residuals_to_plot['model'] == model]
        mean = residuals['residuals'].mean()
        std = residuals['residuals'].std()
        ax.text(
            0.15,
            0.95,
            f'Mean: {mean:.3f}\nStdev: {std:.3f}',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize='x-small',
            bbox={'boxstyle': 'square', 'facecolor': 'white'}
        )
    g.savefig(FIG_SAVE_DIR / save_residuals_as, dpi=300, bbox_inches='tight')

    # Plot divergence over time of states
    fig, ax = plt.subplots(constrained_layout=True, figsize = (5, 3))
    sns.lineplot(
        states_to_plot,
        x='epochs',
        y='position_diff',
        hue='model_comparison',
        ax=ax,
    )
    ax.set(xlabel='Epochs (yr)', ylabel=r'$\Delta r$ (m)')
    sns.move_legend(ax, title='', fontsize='x-small', frameon=True, loc='upper left')

    fig.savefig(FIG_SAVE_DIR/save_propagation_as, dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    nominal_results = collect_estimation_result_objects(
        output_dir=OUTPUT_DIR / 'pca_nom'
    )
    plot_outlier_count(nominal_results)
    plot_photocenter_offset_magnitudes(
        nominal_results
    )

    plot_residual_rms_change(
        nominal_results
    )
    plot_residual_change_rms(
        results_batch=collect_estimation_result_objects(
            output_dir=OUTPUT_DIR /'pca_nom'
        )
    )
    plot_residual_hist(
        nominal_results
    )
    plot_state_biases(
        nominal_results
    )
    plot_propagation_accuracy(
        results_batch=collect_estimation_result_objects(
            OUTPUT_DIR / 'pca_long'
        )
    )

    plot_eros_fit_comparison()
    plt.show()
    pass
