from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pygments.lexers import pony
from tudatpy.constants import ASTRONOMICAL_UNIT
from data.jpl import load_diameter
from postprocessing.helpers import RAD2MAS, covariance_cart_to_kepler, state_cart_to_kepler, normalize_residuals
from analysis.utils import collect_estimation_result_objects
from simulations import EstimationResults
from simulations.config import PhotocenterModel
import seaborn as sns
import pandas as pd
from scipy.stats import norm

OUTPUT_DIR = Path.cwd() / 'output'
sns.set_theme(context='paper', style='darkgrid')
FIG_SAVE_DIR = Path.cwd() / 'output'/'figures'/'photocenter_analysis'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)

photocenter_model_names = {'none': 'None', 'spherical': 'Spherical', 'ellipsoidal': 'Ellipsoidal'}
model_comparisons = {
    'Spherical | None': ('none', 'spherical'),
    'Ellipsoidal | Spherical' : ('spherical', 'ellipsoidal'),}
diameter_groups = ['0-10 KM', '10-50 KM', '50-100+ KM']
blue_cmap = sns.color_palette('crest', as_cmap=True)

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

        diameter_group = _get_diameter_group(
            load_diameter(mpc_number))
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
    g = sns.displot(
        points_to_plot,
        x='rms_change',
        hue='diameter_group',
        col='model_comparison',
        kind='kde',
        common_norm=False,
        facet_kws=(dict(sharey=False, legend_out=False))
    )
    g.set(xlabel=r'$RMS (\Delta AL / \sigma_{AL})_{+} / RMS (\Delta AL / \sigma_{AL})_{-}$', xlim=(0.9,1.1))
    sns.move_legend(g, loc='center right', title='', frameon=True)
    g.set_titles(col_template="{col_name}")


def plot_residual_change_rms(results_batch: dict,):
    """This plots the RMS of the change in residuals between models, showing by how much residuals move"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        diameter_group = _get_diameter_group(
            load_diameter(mpc_number))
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

        diameter_group = _get_diameter_group(
            load_diameter(mpc_number)
        )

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



# def plot_normalized_residuals(results_batch: dict,
#                               save_as: str = 'photocenter_norm_residuals_hist.pdf'):
#     """Plot histogram of normalized residual values (along-scan), per-model"""
#     points_to_plot = []
#
#     # Collect residual RMS per asteroid, per model
#     for mpc_number, results_for_asteroid in results_batch.items():
#
#         diameter_group = _get_diameter_group(load_diameter(mpc_number))
#
#         for model in PhotocenterModel:
#
#             results_object = results_for_asteroid[model.name.lower()]
#             residual_array = results_object.residuals_al_ac
#             outlier_rejection_flags = results_object.outlier_rejection_flags
#
#             # Normalize by uncertainty
#             residual_array = normalize_residuals(residual_array, results_object.astrometry_table)
#
#             # Filter out rejected outliers
#             residual_array = residual_array[outlier_rejection_flags]
#
#             points_to_plot.append(
#                 pd.DataFrame(
#                     {'diameter_group': diameter_group,
#                      'residuals': residual_array[:,1], # AL component only
#                      'model': model.name.lower()}
#                 )
#             )
#
#     points_to_plot = pd.concat(points_to_plot)
#     g = sns.displot(
#         points_to_plot,
#         x='residuals',
#         hue='diameter_group',
#         col='model',
#         stat='density',
#         common_norm=False,
#         kind='hist',
#         facet_kws=dict(legend_out=False),
#     )
#
#     g.set(xlabel=r'$\Delta AL / \sigma_{AL}$')
#     g.set_titles('{col_name}')
#     sns.move_legend(g, loc='center right', frameon=True, title='')
#     g.savefig(FIG_SAVE_DIR/save_as,dpi=300, bbox_inches='tight')


def plot_out_of_sample_rmse():
    pass

def plot_rms_residual_changes():
    pass

def plot_worst_asteroid_residuals():
    """Plot residuals over time and with correction size"""
    pass



# def plot_formal_error_consistency(results_batch_short_arc: dict,
#                                   results_batch_long_arc: dict,
#                                   save_as:str = "formal_error_consistency.pdf" ):
#     """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
#     # Make sure asteroid has both a short and long arc solution
#     mpc_with_short_arc = set(results_batch_short_arc.keys())
#     mpc_with_long_arc = set(results_batch_long_arc.keys())
#     common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)
#
#     normalized_a_diff_to_plot = []
#
#     for mpc_number in common_mpc_numbers:
#
#         results_short_arc_per_model = results_batch_short_arc[mpc_number]
#         results_long_arc_per_model = results_batch_long_arc[mpc_number]
#         diameter_group = _get_diameter_group(results_short_arc_per_model['none'])
#         if diameter_group != '10-50 KM':
#             continue
#
#         # Collect results per model
#         for model, model_name in zip(PhotocenterModel, photocenter_model_names):
#             results_short_arc = results_short_arc_per_model[model.name.lower()]
#             results_long_arc = results_long_arc_per_model['ellipsoidal'] # Use best available model for the 'truth'
#
#             state_short_arc = results_short_arc.estimated_parameters
#             parameter_covariance_short_arc = results_short_arc.parameter_covariance
#             epoch_short_arc = results_short_arc.config['estimation_epoch']
#             orbit_element_covariance_short_arc = covariance_cart_to_kepler(
#                 parameter_covariance_short_arc, state_short_arc, epoch_short_arc
#             )
#             assert epoch_short_arc == results_long_arc.config['estimation_epoch']
#
#             state_long_arc = results_long_arc.estimated_parameters
#
#             orbit_elements_short_arc = state_cart_to_kepler(state_short_arc, epoch_short_arc)
#             orbit_elements_long_arc = state_cart_to_kepler(state_long_arc, epoch_short_arc)
#             orbit_element_diff = orbit_elements_short_arc - orbit_elements_long_arc
#             a_diff = orbit_element_diff[0]
#             sigma_a = np.sqrt(orbit_element_covariance_short_arc[0,0])
#             normalized_a_diff = a_diff / sigma_a
#
#             normalized_a_diff_to_plot.append(
#                 {'model': model_name, 'normalized_a_diff': normalized_a_diff}
#             )
#
#     # Plot histogram of the short/long arc deviations per model
#     normalized_a_diff_to_plot = pd.DataFrame(normalized_a_diff_to_plot)
#     normalized_a_diff_to_plot = normalized_a_diff_to_plot.dropna()
#     normalized_a_diff_to_plot = normalized_a_diff_to_plot[
#         normalized_a_diff_to_plot['normalized_a_diff'].abs() < 6
#     ]  # Exclude beyond 6-sigma, likely not enough data
#     for model_name in photocenter_model_names:
#         normalized_a_diff_ = normalized_a_diff_to_plot.loc[
#             normalized_a_diff_to_plot['model'] == model_name,
#             'normalized_a_diff',
#         ]
#
#         print(f'Model: {model_name}')
#         print(f'Mean: {np.mean(normalized_a_diff_)}')
#         print(f'Std: {np.std(normalized_a_diff_)}')
#
#     fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
#     sns.histplot(
#         data=normalized_a_diff_to_plot,
#         x='normalized_a_diff',
#         hue='model',
#         hue_order=photocenter_model_names,
#         element='step',
#         fill=False,
#         bins='auto',
#         stat='density',
#         common_norm=False,
#         common_bins=False,
#         ax=ax,
#     )
#     x = np.linspace(-10, 10, 500)
#     pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x ** 2)
#     sns.lineplot(x=x, y=pdf, label='N(0,1)', linestyle='--', color='red', ax=ax)
#     ax.set_xlim(left=-6,right=6)
#     ax.set_xlabel(r'$(a_{short} - a_{long}) / \sigma_{a,short}$')
#     ax.set_ylabel('Probability density')
#
#     fig.savefig(FIG_SAVE_DIR/save_as)

def plot_state_biases(results_batch: dict,
                      save_sma_deviations_as: str = "sma_deviations.pdf",
                      save_mahalanobis_offsets_as: str = "mahalanobis_offsets.pdf",):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance."""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        diameter_group = _get_diameter_group(
            diameter
        )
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
                'kepler': state_cart_to_kepler(state, epoch),
                'covariance_kepler': covariance_cart_to_kepler(parameter_covariance, state, epoch)
            }


        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():

            orbit_element_diff = states_and_covars[m1]['kepler'] - states_and_covars[m0]['kepler']
            a_diff = abs(orbit_element_diff[0])
            covariance_kep = states_and_covars[m1]['covariance_kepler']
            sigma_a = np.sqrt(covariance_kep[0, 0])

            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            state_covariance = states_and_covars[m1]['covariance']
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'diameter_group': diameter_group,
                    'a_diff': a_diff,
                    'sigma_a': sigma_a,
                    'diameter': diameter,
                    'mahalanobis': mahalanobis,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)

    g1 = sns.relplot(
        points_to_plot,
        x='sigma_a',
        y='a_diff',
        hue='diameter_group',
        hue_order=diameter_groups,
        col='model_comparison',
        col_order=list(model_comparisons.keys()),
        facet_kws={'legend_out': False},
        kind='scatter',
        s=10,
        rasterized=True,
    )
    g2 = sns.relplot(
        points_to_plot,
        x='diameter',
        y='mahalanobis',
        hue='diameter_group',
        hue_order=diameter_groups,
        col='model_comparison',
        col_order=list(model_comparisons.keys()),
        facet_kws={'legend_out': False},
        kind='scatter',
        rasterized=True,
        s=10,
    )
    g1.set(
        xscale='log', yscale='log', aspect='equal',
        xlabel=r'$\sigma_a$ (m)', ylabel=r'$\Delta a$ (m)',
    )
    g2.set(
        xscale='log', yscale='log',
        xlabel=r'Diameter (m)', ylabel='Mahalanobis distance',
    )
    g2.refline(y=2.7, color='red', linestyle='--')
    sns.move_legend(g1, loc='center right', frameon=True, title='', fontsize='x-small')
    sns.move_legend(g2, loc='center right', frameon=True, title='', fontsize='x-small')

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
    residuals_to_plot = []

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

            residuals_to_plot.append(
                pd.DataFrame({
                    'model': model_name,
                    'diameter_group': diameter_group,
                    'residual': residual_array[:, 1],
                })
            )

    # Plot histogram
    residuals_to_plot = pd.concat(residuals_to_plot, ignore_index=True)
    grid = sns.displot(
        data=residuals_to_plot,
        x='residual',
        hue='diameter_group',
        hue_order=diameter_groups,
        col='model',
        col_order=photocenter_model_names,
        kind='hist',
        element='step',
        fill=False,
        bins='auto',
        stat='density',
        common_norm=False,
        common_bins=False,
        height=4,
        aspect=0.5,
        facet_kws={'sharex': True, 'sharey': True},
    )
    x_normal = np.linspace(-10,10, 100)
    y_normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_normal**2)
    for ax in grid.axes.flat:
        sns.lineplot(x=x_normal, y=y_normal, color='red', linewidth=.5, ax=ax)
    grid.set(xlim=(-5, 5), xlabel='Normalized residuals', ylabel='Probability density')
    grid.set_titles('{col_name}')
    grid.savefig(FIG_SAVE_DIR / save_as)


def plot_propagation_difference_after_5_yr(results_batch: dict,
                                           save_as: str = 'propagation_diff_after_5_yr.pdf'):
    """Plot the difference in propagation after 5 yrs, per orbit group
    ECDF of absolute position changes after 5 yrs per group + Mahalanobis distance between two solutions"""
    points_to_plot = []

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
            position_change = np.linalg.norm(state_diff[:3],)
            kepler_elements = state_cart_to_kepler(cartesian_state=state_per_model[i+1][1:],
                                                   epoch = state_per_model[i+1][0],
                                                   ecliptic_frame=True)
            a = kepler_elements[0]
            mahalanobis_distance = np.sqrt(state_diff.T @ np.linalg.inv(covariance_per_model[i+1]) @ state_diff)
            points_to_plot.append(
                {
                    'comparison': comparison,
                    'diameter_group': diameter_group,
                    'position_change': position_change,
                    'diameter': diameter,
                    'mahalanobis': mahalanobis_distance,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    ecdf_grid = sns.displot(
        data=points_to_plot,
        x='position_change',
        hue='diameter_group',
        hue_order=diameter_groups,
        col='comparison',
        col_order=model_comparisons,
        kind='ecdf',
    )
    mahalanobis_grid = sns.relplot(
        data=points_to_plot,
        x='diameter',
        y='mahalanobis',
        hue='diameter_group',
        hue_order=diameter_groups,
        col='comparison',
        col_order=model_comparisons,
        kind='scatter',
        s=10,
    )
    ecdf_grid.set(xscale='log')
    mahalanobis_grid.set(xscale='log', yscale='log')

if __name__ == '__main__':
    nominal_results = collect_estimation_result_objects(
        output_dir=OUTPUT_DIR / 'photocenter_analysis_nominal',
    )
    #plot_photocenter_offset_magnitudes(nominal_results)
    plot_residual_rms_change(nominal_results)
    plot_residual_change_rms(nominal_results)
    plot_residual_hist(nominal_results)
    #plot_propagation_difference_after_5_yr(nominal_results)
    #plot_propagation_difference_after_5_yr(nominal_results)
    #plot_normalized_residuals(nominal_results)
    # #plot_normalized_residual_histogram2d(nominal_results)
    # plot_photocenter_offset_magnitudes(
    #     results_batch=collect_estimation_result_objects(OUTPUT_DIR / 'photocenter_analysis_nominal')
    # )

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
