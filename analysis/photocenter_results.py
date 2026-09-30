from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tudatpy.constants import ASTRONOMICAL_UNIT
from data.damit import DamitModel
from data.jpl import load_diameter
from postprocessing.helpers import RAD2MAS, covariance_cart_to_kepler, state_cart_to_kepler, normalize_residuals, \
    interpolate_state_history_arrays, epochs_to_years, get_position_diff_for_plots, get_alac_uncertainties, \
    radec_to_alac
from analysis.utils import collect_estimation_result_objects, gaia_table
from postprocessing.plotters import enable_minor_grid
from simulations import EstimationResults, PhotocenterModel
import matplotlib as mpl
import seaborn as sns
import pandas as pd
from scipy.stats import norm
from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice

OUTPUT_DIR = Path.cwd() / 'output' / 'photocenter'
sns.set_theme(context='paper', style='darkgrid')
FIG_SAVE_DIR = Path.cwd() / 'output'/'figures'/'photocenter_analysis'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)

photocenter_model_names = {'none': 'None', 'spherical': 'Spherical', 'ellipsoidal': 'Ellipsoidal'}
model_comparisons = {
    'Spherical | None': ('none', 'spherical'),
    'Ellipsoidal | Spherical' : ('spherical', 'ellipsoidal'),}
palette = sns.color_palette('viridis_r', as_cmap=True)
diameter_group_order = ['0-25 KM', '25-50 KM', '50-75 KM', '75-100 KM', '100+ KM']


def get_axial_ratio(results: EstimationResults) -> float:
    """Get  axial ratio from a results object"""
    semi_axes = list(results.metadata['asteroid_semi_axes'])
    ratio = max(semi_axes) / min(semi_axes)
    assert ratio >= 1

    return ratio

def plot_sample(results_batch: dict,
                save_as: str = 'photocenter_sample.pdf',):
    """Plot the sample (semi-major axis vs diameter with axial ratio colorbar)"""
    points_to_plot = []
    fig, ax = plt.subplots(figsize=(4,2.5),constrained_layout=True)

    for mpc_number, results_for_asteroid in results_batch.items():

        points_to_plot.append(
            {
                'semi_major_axis': gaia_table().loc[
                    mpc_number,'orbit_elements'][0] / ASTRONOMICAL_UNIT,
                'diameter': gaia_table().loc[mpc_number, 'diameter'] / 1e3, # Meter
                'axial_ratio': get_axial_ratio(results_for_asteroid['ellipsoidal']),
            }
        )

    points_to_plot = pd.DataFrame(points_to_plot)

    norm = plt.Normalize(points_to_plot["axial_ratio"].min(), 2.5)
    sns.scatterplot(
        points_to_plot,
        x='semi_major_axis',
        y='diameter',
        hue='axial_ratio',
        hue_norm = norm,
        palette=palette,
        legend=False,
        ax=ax
    )

    fig.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                norm=norm,
                cmap=palette
            )
        ),
        ax=ax,
        extend='max',
        label='Axial ratio'
    )

    ax.set(xlabel='Semi-major axis (au)', ylabel='Diameter (km)')

    fig.savefig(FIG_SAVE_DIR / save_as, bbox_inches='tight', dpi=300)



def plot_photocenter_offset_magnitudes(results_batch: dict,
                                       relative_plot_save_as: str = 'correction_magnitudes_relative.pdf',
                                       comparison_plot_save_as: str = 'correction_magnitudes_comparison.pdf'):
    """This function plots firstly the relative correction magnitude (along-scan components only, RMS) between
    the spherical and ellipsoidal approximations of the photocenter model. It also plots the sizes of the corrections
    normalized by the observation uncertainty"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        # Get asteroid shape params
        axial_ratio = get_axial_ratio(results_for_asteroid['ellipsoidal']) # Same for every model
        diameter = load_diameter(mpc_number)

        for model in PhotocenterModel:

            if model == PhotocenterModel.NONE:
                continue # No photocenter information for this model

            # Retrieve corrections
            results = results_for_asteroid[model.name.lower()]
            astrometry_table = results.astrometry_table
            ra_dec_corrections = astrometry_table[['photocenter_corr_ra', 'photocenter_corr_dec']].to_numpy()

            # Rotate corrections to AL/AC
            rotation_matrices = [radec_to_alac(pa, dec)
                        for pa, dec in zip(astrometry_table['position_angle_scan'],astrometry_table['dec'])]
            al_ac_corr = np.array([mat @ radec_corr for mat, radec_corr in
                       zip(rotation_matrices, ra_dec_corrections)])

            # Retrieve observation uncertainties
            alac_uncertainty = get_alac_uncertainties(astrometry_table)

            # Get Along-scan correction divided by uncertainty, RMS
            al_corr_norm = np.sqrt(
                np.mean(
                    np.square(
                        al_ac_corr[:,0] / alac_uncertainty[:,0]
                    )
                )
            )
            al_corr = np.sqrt(
                np.mean(
                    np.square(al_ac_corr[:,0]) # unnormalized
                )
            )

            points_to_plot.append(
                {
                    'model': model.name.lower(),
                    'axial_ratio': axial_ratio,
                    'diameter': diameter / 1e3, # km
                    'al_corr_norm': al_corr_norm,
                    'al_corr': al_corr * RAD2MAS, # mas
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    pivot = points_to_plot.pivot( # Make the different models columns in the pivot
        index=['diameter', 'axial_ratio'],
        columns='model',
        values='al_corr',
    ).reset_index()
    pivot['corr_ratio'] = pivot['ellipsoidal'] / pivot['spherical']

    fig, ax = plt.subplots(figsize=(4,2.5),constrained_layout=True)
    norm = plt.Normalize(pivot["axial_ratio"].min(), 2.5) # Cut-off at 2 axial ratio

    sns.scatterplot( # Plot comparing spherical and ellipsoid correction sizes
        pivot,
        x='diameter',
        y='corr_ratio',
        hue='axial_ratio',
        palette=palette,
        hue_norm=norm,
        legend=False,
        ax=ax,
    )
    fig.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                norm=norm,
                cmap=palette,
            )
        ),
        ax=ax,
        extend='max',
        label=r'Axial ratio'
    )
    ax.set(xlabel='Equivalent diameter (km)', ylabel=r'RMS $\delta AL_{pc,ell}$ / RMS $\delta AL_{pc,sph}$')
    ax.axhline(y=1, linestyle='--', color='red',  linewidth=1)
    fig.savefig(FIG_SAVE_DIR/relative_plot_save_as,dpi=300, bbox_inches='tight')

    # Plot showing normalized along-scan corrections (div by uncertainty), log-scale
    fig, ax = plt.subplots(figsize=(4,2.5),constrained_layout=True)

    sns.scatterplot(
        points_to_plot[points_to_plot['model'] == 'spherical'],
        x='diameter',
        y='al_corr_norm',
        ax=ax,
    )

    ax.set(xlabel='Equivalent diameter (km)', ylabel=r'RMS $\delta AL_{pc} / \sigma_{AL}$',yscale='log',xscale='log')
    ax.axhline(y=1, linestyle='--', color='red',linewidth=1)
    enable_minor_grid(ax)

    fig.savefig(FIG_SAVE_DIR / comparison_plot_save_as,dpi=300, bbox_inches='tight')


def plot_residual_rms_change(results_batch: dict,
                             save_as: str = 'photocenter_change_rms.pdf'):
    """Plot the change in RMS of the residuals between subsequent photocenter model options.
    Shows if residuals have improved (ratio < 1) or worsened (ratio > 1) between the different models."""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():
        diameter = load_diameter(mpc_number)
        axial_ratio = get_axial_ratio(results_for_asteroid['none'])
        residuals_rms = {} # RMS per model for this asteroid

        for model in PhotocenterModel:

            # Collect RMS of AL residuals
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            residual_array = normalize_residuals(residual_array, results_object.astrometry_table) # Normalize
            residual_array = residual_array[:,1] # Take AL component only

            residuals_rms[model.name.lower()] = np.sqrt(np.mean(np.square(residual_array)))

        # Compute ratios of RMS
        for name, (m0, m1) in model_comparisons.items():

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': residuals_rms[m1] / residuals_rms[m0], # Better model / worse model
                    'diameter': diameter / 1e3,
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
        palette=palette,
        col='model_comparison',
        legend=False,
        facet_kws=dict(sharey=False),
        kind='scatter',
        height=4,
        aspect=1,
    )
    g.refline(y=1, linestyle='--', color='red')
    g.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                norm=norm,
                cmap=palette,
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g.axes,
    )

    g.set_axis_labels(
        'Diameter (km)', r'$RMS (\Delta AL/\sigma_{AL})_{better} / RMS (\Delta AL/\sigma_{AL})_{worse}$')
    g.set_titles(col_template="{col_name}")
    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')

    second_comparison = points_to_plot[points_to_plot['model_comparison'] == 'Ellipsoidal | Spherical']
    print(
        'Fraction of improved asteroids spherical/ellipsoid comparison',
        np.count_nonzero(second_comparison['rms_change'] < 1) / len(second_comparison)
    )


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
        palette=palette,
        legend=False,
        kind='scatter',
        col='model_comparison',
        height=4,
        aspect=1,
    )
    for ax in g.axes.flat:
        ax.axline((0,0), slope=1, linestyle='--', color='red', linewidth=1)
    g.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=palette,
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

    second_comparison = points_to_plot[points_to_plot['model_comparison'] == 'Ellipsoidal | Spherical']
    print(
        'Fraction with less outliers in ellipsoidal model',
        np.count_nonzero(second_comparison['outlier_count_better'] <
                         second_comparison['outlier_count_worse']) / len(second_comparison)
    )
    print(
        'Fraction with equal outliers in spherical and ellipsoidal model',
        np.count_nonzero(second_comparison['outlier_count_better'] ==
                         second_comparison['outlier_count_worse']) / len(second_comparison)
    )


def plot_residual_change_rms(results_batch: dict,
                             save_as: str = 'photocenter_rms_of_change.pdf'):
    """This plots the RMS of the change in normalized residuals between models, showing by how much the
    residual values move around with different model options. Note: outliers are INCLUDED in the computation of the RMS"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():
        axial_ratio = get_axial_ratio(results_for_asteroid['none'])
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
        palette=palette,
        col='model_comparison',
        kind='scatter',
        height=4,
        aspect=1,
    )

    g.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=palette,
                norm=norm
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g.axes
    )
    g.set_axis_labels('Diameter (km)', r'RMS $\delta (\Delta AL / \sigma_{AL})$')
    g.set(yscale='log', xscale='log')
    enable_minor_grid(g.axes)
    g.set_titles(col_template="{col_name}")

    g.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_residual_hist(results_batch: dict,
                       normalized_save_as: str = 'photocenter_residuals_hist_normalized.pdf',
                       unnormalized_save_as: str = 'photocenter_residuals_hist_unnormalized.pdf'):
    """Plot Histogram of residuals (spherical correction only, no outliers)"""
    points_to_plot = []

    for mpc_number, results_for_asteroid in results_batch.items():

        # Retrieve results for fit with spherical model only
        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']

        results = results_for_asteroid['spherical']
        outlier_flags = results.outlier_rejection_flags
        norm_residuals = normalize_residuals(
            results.residuals_al_ac, results.astrometry_table
        )
        residuals_al_norm = norm_residuals[outlier_flags,1] # Filter outliers, keep AL component
        residuals_al = results.residuals_al_ac[outlier_flags,1]

        points_to_plot.append(
            pd.DataFrame(
                {
                    'residuals_norm': residuals_al_norm,
                    'residuals': residuals_al * RAD2MAS, # mas units
                    'diameter_group': diameter_group,
                }
            )
        )

    points_to_plot = pd.concat(points_to_plot)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.histplot(
        points_to_plot,
        x='residuals_norm',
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
    fig.savefig(FIG_SAVE_DIR/normalized_save_as, dpi=300, bbox_inches='tight')

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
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
    ax.set(xlim=(-10,10), xlabel=r'$\Delta AL$ (mas)')
    sns.move_legend(ax, loc='center right', title='', frameon=True, fontsize='x-small')
    fig.savefig(FIG_SAVE_DIR/unnormalized_save_as, dpi=300, bbox_inches='tight')


def plot_state_biases(results_batch: dict,
                      save_bias_plot_as:str = 'photocenter_element_bias.pdf',
                      save_mahalanobis_as: str = 'photocenter_mahalanobis.pdf'):
    """Plot biases in initial state. Both kepler parameter change and Mahalanobis."""
    spice.load_standard_kernels() # To convert to Kepler elements
    mahalanobis_to_plot = []
    kepler_to_plot = []
    elements = ['$a$', '$e$', '$i$', r'$\omega$', r'$\Omega$', r'$\theta$']

    for mpc_number, results_for_asteroid in results_batch.items():

        diameter = load_diameter(mpc_number)
        axial_ratio = get_axial_ratio(results_for_asteroid['none']) # Same for all models
        states_and_covars = {} # Collect states/kepler params/covariance per model for one asteroid

        # Collect results per model
        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            state = results.estimated_parameters
            parameter_covariance = results.parameter_covariance
            epoch = results.config['estimation_epoch']
            kepler_params = state_cart_to_kepler(state, epoch, ecliptic_frame=True)
            kepler_covariance = covariance_cart_to_kepler(parameter_covariance, state,epoch)

            states_and_covars[model.name.lower()] = {
                'state': state,
                'covariance': parameter_covariance,
                'epoch': epoch,
                'kepler_params': kepler_params,
                'kepler_covariance': kepler_covariance,
            }

        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            assert states_and_covars[m1]['epoch'] == states_and_covars[m0]['epoch']

            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            state_covariance = states_and_covars[m1]['covariance'] # Take better model covariance
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)
            kepler_diff = states_and_covars[m1]['kepler_params'] - states_and_covars[m0]['kepler_params']
            kepler_covariance = states_and_covars[m1]['kepler_covariance']
            kepler_diff[3:] = (kepler_diff[3:]+ np.pi) % (2*np.pi) - np.pi # Wrap difference in angles
            kepler_diff /= np.sqrt(np.diag(kepler_covariance)) # Bias normalized by uncertainty in the elements

            # Gather points to plot
            mahalanobis_to_plot.append(
                {
                    'model_comparison': name,
                    'diameter': diameter / 1e3, # to KM
                    'mahalanobis': mahalanobis,
                    'axial_ratio': axial_ratio,
                }
            )
            for el, b in zip(elements, kepler_diff):
                kepler_to_plot.append(
                    dict(
                        model_comparison=name,
                        diameter = diameter / 1e3,
                        element = el,
                        bias = b
                    )
                )

    mahalanobis_to_plot = pd.DataFrame(mahalanobis_to_plot)
    kepler_to_plot = pd.DataFrame(kepler_to_plot)

    norm_ax = plt.Normalize(mahalanobis_to_plot['axial_ratio'].min(), 2.5)
    norm_diameter = plt.Normalize(kepler_to_plot['diameter'].min(), 200)

    # Box/strip plot of bias in elements
    g1 = sns.catplot(
        kepler_to_plot,
        x='element',
        y='bias',
        col='model_comparison',
        kind='strip',
        hue='diameter',
        hue_norm=norm_diameter,
        palette=palette,
        sharey=False,
        jitter=.2,
        legend=False,
        height=4,
        aspect=1,
        size=2
    )
    g1.refline(y=0, color='red', linestyle='dashed')

    for ax, comp in zip(g1.axes.flatten(),model_comparisons.keys()):
        sns.boxplot(
            kepler_to_plot[kepler_to_plot['model_comparison'] == comp],
            x='element',
            y='bias',
            ax=ax,
            color='white',
            showfliers=False,

        )
    g1.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=palette,
                norm=norm_diameter
            )
        ),
        label='Diameter (km)',
        extend='max',
        ax=g1.axes
    )

    g2 = sns.relplot(  #Mahalanobis
        mahalanobis_to_plot,
        x='diameter',
        y='mahalanobis',
        col='model_comparison',
        hue='axial_ratio',
        palette=palette,
        hue_norm=norm_ax,
        legend=False,
        kind='scatter',
        height=4,
        aspect=1
    )

    g2.refline(y=2.7, color='red', linestyle='dashed', linewidth=.5)

    g2.figure.colorbar(
        mpl.colorizer.ColorizingArtist(
            mpl.colorizer.Colorizer(
                cmap=palette,
                norm=norm_ax,
            )
        ),
        label='Axial ratio',
        extend='max',
        ax=g2.axes,
    )

    g2.set_axis_labels('Diameter (km)', r'Mahalanobis distance')
    g1.set_titles(col_template='{col_name}')
    g2.set_titles(col_template='{col_name}')
    g2.set(yscale='log', xscale='log')
    g1.set_axis_labels('',r'$\Delta \oe/\sigma_{\oe}$')
    enable_minor_grid(g2.axes)

    g1.savefig(FIG_SAVE_DIR / save_bias_plot_as,dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR / save_mahalanobis_as,dpi=300, bbox_inches='tight')


def plot_propagation_accuracy(results_batch,
                              save_position_diff_as: str = 'photocenter_propagation_accuracy.pdf',
                              save_relative_diff_as: str = 'photocenter_propagation_accuracy_relative.pdf',):
    """Plots firstly the divergence of solutions in the 5 year propagation (median deviation over the batch) and also
    the mahalanobis distance between solutions at the end of the propagation."""
    state_diffs_to_plot = []

    epochs_interpolation = np.linspace(
        DateTime(2015, 1, 1, 0, 0, 0).epoch(),
        DateTime(2025, 1, 1, 0, 0, 0).epoch(),
        200
    )

    for mpc_number, results_for_asteroid in results_batch.items():
        diameter = load_diameter(mpc_number)
        diameter_group = gaia_table().loc[mpc_number, 'diameter_group']
        states_at_common_epochs = {}

        for model in PhotocenterModel:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history

            states_at_common_epochs[model.name.lower()] = interpolate_state_history_arrays(
                state_history, epochs_interpolation,order=8, allow_boundary_interpolation=True
            )

        for name, (m0, m1) in model_comparisons.items():
            assert np.array_equal(states_at_common_epochs[m0][:,0], states_at_common_epochs[m1][:,0])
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
                        'position_diffs_normalized': position_diffs / diameter,
                    }
                )
            )

    state_diffs_to_plot = pd.concat(state_diffs_to_plot, ignore_index=True)

    # Plot pure position difference
    g = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs',
        hue='diameter_group',
        hue_order=diameter_group_order,
        col='comparison',
        estimator='median',
        facet_kws=dict(legend_out=False, sharey=False),
        kind='line',
        errorbar=('pi', 50), # 25 and 75th percentile
        height=4,
        aspect=1
    )
    end_of_obs = epochs_to_years(DateTime(2020, 1, 20, 0, 0, 0).epoch())
    g.refline(
        x=end_of_obs,  # Signal end of observations
        linestyle='--',
        color='black',
        linewidth=.5
    )
    g.set_axis_labels('Epoch (yr)', r'$\Delta r (m)$')
    g.set_titles(col_template='{col_name}')
    sns.move_legend(g, loc='upper right', frameon=True, title='', fontsize='x-small')

    # Plot position difference normalized by object diameter
    g2 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs_normalized',
        hue='diameter_group',
        hue_order=diameter_group_order,
        col='comparison',
        estimator='median',
        facet_kws=dict(legend_out=False, sharey=False),
        kind='line',
        errorbar=('pi', 50),
        height=4,
        aspect=1
    )
    g2.refline(x=end_of_obs, linestyle='--', color='black', linewidth=0.5)
    g2.set_axis_labels('Epoch (yr)', r'$\Delta r / D$')
    g2.set_titles(col_template='{col_name}')
    sns.move_legend(g2, loc='upper right', frameon=True, title='', fontsize='x-small')

    g.savefig(FIG_SAVE_DIR/save_position_diff_as, dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR/save_relative_diff_as, dpi=300, bbox_inches='tight')


def plot_eros_shape_model(save_as: str = 'eros_shape_model.pdf'):
    """Plot shape model of Eros"""
    eros_mpc = 433
    model = DamitModel(eros_mpc)

    with sns.axes_style('white'):
        fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
        model.plot(ax=ax, sphere=True, sphere_diameter=load_diameter(eros_mpc)/1000)
       # fig.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')


def plot_eros_fit_comparison(save_residuals_as: str = 'eros_residuals.pdf',
                             save_propagation_as: str = 'eros_propagation.pdf',
                             save_correction_sizes_as: str = 'eros_corrections.pdf',):
    """Plot spherical/ellipsoid fits for 433 EROS"""
    output_dir = OUTPUT_DIR / 'pca_eros'

    points_to_plot = []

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

        # Get AL component of correction
        table = results.astrometry_table
        ra_dec_corrections = table[['photocenter_corr_ra', 'photocenter_corr_dec']].to_numpy()
        rotation_matrices = [radec_to_alac(pa, dec)
                             for pa, dec in zip(table['position_angle_scan'], table['dec'])]
        al_ac_corr = np.array([mat @ radec_corr for mat, radec_corr in
                               zip(rotation_matrices, ra_dec_corrections)])

        points_to_plot.append(
            pd.DataFrame(
                {
                    'model': model.name.title(),
                    'epochs': epochs_to_years(results.residuals_al_ac[:, 0]),
                    'residuals': results.residuals_al_ac[:, 1] * RAD2MAS, # AL component only
                    'outlier_flags': np.where(results.outlier_rejection_flags, 'Accepted', 'Rejected'),
                    'corr_al':al_ac_corr[:,0] * RAD2MAS,
                }
            )
        )

        interpolated_states[model.name.lower()] = interpolate_state_history_arrays(
            results_long.state_history,
            interpolation_epochs,
            order=8,
            allow_boundary_interpolation=True
        )

    points_to_plot = pd.concat(points_to_plot, ignore_index=True)

    # Plot residuals per model vs epochs
    g = sns.relplot(
        points_to_plot,
        x='epochs',
        y='residuals',
        style='outlier_flags',
        hue='outlier_flags',
        col='model',
        kind='scatter',
        markers={'Accepted': 'o', 'Rejected': 'X'},
        facet_kws=dict(legend_out=False),
        height=4,
        aspect=.8
    )
    g.set_titles(col_template='{col_name}')
    g.set_axis_labels('Epochs (yr)', r'$\Delta AL$ (mas)')
    sns.move_legend(g, loc='upper right', frameon=True, title='', fontsize='x-small')

    # Add residual standard deviation and mean (includes outliers)
    for ax, model in zip(g.axes.flatten(), photocenter_model_names.values()):
        residuals = points_to_plot[points_to_plot['model'] == model]
        mean = residuals['residuals'].mean()
        std = residuals['residuals'].std()
        number_of_outliers = (residuals['outlier_flags']=='Rejected').sum()
        ax.text(
            0.25,
            0.95,
            f'Mean: {mean:.3f}\nStdev: {std:.3f}\nOutliers: {number_of_outliers}',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize='x-small',
            bbox={'boxstyle': 'square', 'facecolor': 'white'}
        )
    g.savefig(FIG_SAVE_DIR / save_residuals_as, dpi=300, bbox_inches='tight')

    # Plot RSW differences
    rsw_to_plot = pd.concat(
        (
            get_position_diff_for_plots(interpolated_states['none'], interpolated_states['spherical']).assign(
                comparison='Spherical | None'
            ),
            get_position_diff_for_plots(interpolated_states['spherical'], interpolated_states['ellipsoidal']).assign(
                comparison='Ellipsoidal | Spherical'
            )
        ),
        ignore_index=True
    )
    g2 = sns.relplot(
        rsw_to_plot,
        x='epochs',
        y='diff',
        row='component',
        hue='comparison',
        kind='line',
        height=2,
        aspect=3,
        facet_kws=dict(legend_out=False, sharey=False)
    )
    g2.refline(x=points_to_plot['epochs'].max(), linestyle='--', color='black', linewidth=.5)
    sns.move_legend(g2, loc='upper right', frameon=True, title='', fontsize='x-small')
    g2.set_titles(row_template='{row_name}')
    g2.set_axis_labels('Epochs (yr)', r'$\Delta r$ (m)')
    g2.savefig(FIG_SAVE_DIR/save_propagation_as, dpi=300, bbox_inches='tight')

    # Plot correction sizes
    corrections_to_plot = points_to_plot.pivot(
        columns='model',index='epochs',values='corr_al'
    ).assign(
        corr_ratio = lambda df: df['Ellipsoidal'] / df['Spherical']
    )
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.scatterplot(
        corrections_to_plot,
        x='epochs',
        y='corr_ratio',
        ax=ax,
    )
    ax.axhline(1, color='red', linestyle='--', linewidth=.5)
    ax.set(xlabel='Epochs (yr)', ylabel=r'$\delta AL_{pc,ell} / \delta AL_{pc,sph}$')
    fig.savefig(FIG_SAVE_DIR/save_correction_sizes_as, dpi=300, bbox_inches='tight')


if __name__ == '__main__':

    nominal_results = collect_estimation_result_objects(
        output_dir=OUTPUT_DIR / 'nominal'
    )
    # plot_sample(nominal_results)
    # plot_outlier_count(nominal_results)
    # plot_photocenter_offset_magnitudes(
    #     nominal_results
    # )
    # plot_residual_hist(nominal_results)
    # plot_residual_rms_change(
    #     nominal_results
    # )
    # plot_residual_change_rms(
    #     nominal_results
    # )
    # # plot_residual_hist(
    # #     nominal_results
    # # )
    # plot_state_biases(
    #     nominal_results
    # )
    plot_propagation_accuracy(
        results_batch=collect_estimation_result_objects(
            OUTPUT_DIR / 'long'
        )
    )
    #
    # plot_eros_fit_comparison()
    # plot_eros_shape_model()
    plt.show()
    pass
