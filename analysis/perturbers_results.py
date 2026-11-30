"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
import pandas as pd
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler, normalize_residuals, \
    interpolate_state_history_arrays, epochs_to_years, RAD2MAS, get_position_diff_for_plots, interpolate_scalar
from postprocessing.plotters import enable_minor_grid, plot_rsw_differences
from simulations import SmallBodyPerturbations, EstimationResults
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT, GRAVITATIONAL_CONSTANT
import seaborn as sns
from analysis.utils import (collect_estimation_result_objects, MAJOR_ORBIT_GROUPS,
                            MAJOR_ORBIT_GROUPS, gaia_table)
from scipy.stats import norm
from data.jpl import sbdb_local

# Constants / load upfront
sns.set_theme(context='paper',style='darkgrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'perturber_sensitivity'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output' / 'small_body_perturbers'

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
                      save_as1: str = 'perturber_mahalanobis.pdf',
                      save_as2: str = 'perturber_element_bias.pdf',):
    """Plot biases in initial state as the Mahalanobis offset (deviation measured in sigma's)"""
    points_to_plot = []
    kepler_differences = []
    element_names = ['$a$', '$e$', '$i$', r'$\omega$', r'$\Omega$', r'$\theta$']

    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        major_class = get_orbit_class(mpc_number,major=True)
        minor_class = get_orbit_class(mpc_number,major=False)
        if minor_class == 'IEO':continue
        states_and_covars = {}

        # Collect results per model
        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state = results.estimated_parameters
            parameter_covariance = results.parameter_covariance
            epoch = results.config['estimation_epoch']
            kepler_elements = state_cart_to_kepler(state, epoch)
            kepler_covariance = covariance_cart_to_kepler(parameter_covariance, state, epoch)

            states_and_covars[model.name.lower()] = {
                'state': state,
                'covariance': parameter_covariance,
                'epoch': epoch,
                'kepler_elements': kepler_elements,
                'kepler_covariance': kepler_covariance,
            }

        # Compute bias between model choices for this asteroid
        for name, (m0, m1) in model_comparisons.items():
            assert states_and_covars[m0]['epoch'] == states_and_covars[m1]['epoch']

            # Compute Mahalanobis offset
            state_diff = states_and_covars[m1]['state'] - states_and_covars[m0]['state']
            state_covariance = states_and_covars[m1]['covariance'] # Take better model covariance
            mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'mahalanobis': mahalanobis,
                    'semi_major_axis': semi_major_axis / ASTRONOMICAL_UNIT,
                    'major_class': major_class,
                    'minor_class': minor_class,
                }
            )

            # Compute Kepler difference
            kepler_diff = states_and_covars[m1]['kepler_elements'] - states_and_covars[m0]['kepler_elements']
            kepler_covariance = states_and_covars[m1]['kepler_covariance']
            kepler_diff[3:] = (kepler_diff[3:] + np.pi) % (2 * np.pi) - np.pi  # Wrap difference in angles
            kepler_diff /= np.sqrt(np.diag(kepler_covariance))  # Bias normalized by uncertainty in the elements

            for el, diff in zip(element_names, kepler_diff):
                kepler_differences.append(
                    {
                        'element': el,
                        'element_diff': diff,
                        'minor_class': minor_class,
                        'model_comparison': name,
                    }
                )


    points_to_plot = pd.DataFrame(points_to_plot)
    g1 = sns.displot(
        points_to_plot,
        x='mahalanobis',
        hue='minor_class',
        hue_order=sorted(pd.unique(points_to_plot['minor_class'])),
        kind='ecdf',
        row='model_comparison',
        height=2,
        aspect=3,
    )

    g1.set(xscale='log')
    g1.set_axis_labels('Mahalanobis offset')
    g1.set_titles(row_template='{row_name}')
    enable_minor_grid(g1.axes, 'x')
    g1.refline(x=3.55, linestyle='--', color='red')
    sns.move_legend(g1, frameon=True,title='', loc='center right')

    worst_classes = ['IMB','MBA','OMB','MCA']
    points_to_plot = pd.DataFrame(kepler_differences)
    points_to_plot = points_to_plot[
        (points_to_plot['minor_class'].isin(worst_classes))
        & (points_to_plot['model_comparison'] != '373 A+R | 373 A')
    ]
    g2 = sns.catplot(
        points_to_plot,
        x='element',
        y='element_diff',
        col='model_comparison',
        kind='box',
        hue='minor_class',
        height=4,
        aspect=1,
        sharey=False,
        showfliers=False,
        legend_out=False
    )
    g2.set_titles(col_template='{col_name}')
    g2.set_axis_labels('', r'$\Delta \oe / \sigma_{\oe}$')
    sns.move_legend(g2, loc='upper right', bbox_to_anchor=(.97,.9), fontsize='x-small',frameon=True,title='')

    g1.savefig(FIG_SAVE_DIR/save_as1, bbox_inches='tight', dpi=300)
    g2.savefig(FIG_SAVE_DIR/save_as2, bbox_inches='tight', dpi=300)


def plot_residual_rms_change(results_batch: dict,
                             save_as: str = 'perturber_change_rms.pdf'):
    """Plot the change in RMS of the residuals between subsequent Perturber model options.
    Shows if residuals have improved (ratio < 1) or worsened (ratio > 1) between the different models."""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        orbit_class = get_orbit_class(mpc_number, major=False)
        if orbit_class == 'IEO': # Has only one asteroid
            continue
        residuals_rms = {}

        for model in SmallBodyPerturbations:

            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac
            residual_array = residual_array[:,1] # Take AL component only
            residuals_rms[model.name.lower()] = np.sqrt(np.mean(np.square(residual_array))) # RMS of AL residuals incl. outliers

        for name, (m0, m1) in model_comparisons.items():

            points_to_plot.append(
                {
                    'model_comparison': name,
                    'rms_change': (residuals_rms[m1] / residuals_rms[m0] - 1) * 100, # Better model / worse model in %
                    'semi_major_axis': semi_major_axis / ASTRONOMICAL_UNIT,
                    'orbit_class': orbit_class,
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    # Draw stripplot
    g = sns.catplot(
        points_to_plot,
        x='rms_change',
        y='orbit_class',
        order=sorted(np.unique(points_to_plot['orbit_class'])),
        kind='strip',
        col='model_comparison',
        height=3.5,
        aspect=.8,
        jitter=.2,
        sharex=False,
    )
    g.refline(x=0, color='red', linestyle='dashed')

    # Draw boxplot
    for ax, mc in zip(g.axes.flat, model_comparisons.keys()):
        sns.boxplot(
            points_to_plot[points_to_plot['model_comparison'] == mc],
            x='rms_change',
            y='orbit_class',
            order=sorted(np.unique(points_to_plot['orbit_class'])),
            ax=ax,
            color='white',
            showfliers=False,
            zorder=0
        )

    g.set_titles(col_template="{col_name}")
    for ax in g.axes.flat:
        ax.set_xscale('symlog', linthresh=.01)
    g.set_axis_labels(r'Change in $\Delta AL_{RMS}$ (%)', '')

    g.savefig(FIG_SAVE_DIR / save_as,dpi=300, bbox_inches='tight')

def plot_residual_change_rms(results_batch: dict,
                             save_as: str = 'perturber_rms_of_change.pdf'):
    """This plots the RMS of the change in normalized residuals between models, showing by how much the
    residual values move around with different model options. Note: outliers are INCLUDED in the computation of the RMS"""
    points_to_plot = []

    # Collect residual RMS per asteroid, per model
    for mpc_number, results_for_asteroid in results_batch.items():

        semi_major_axis = get_semi_major_axis(mpc_number)
        orbit_class = get_orbit_class(mpc_number, major=False)
        if orbit_class == 'IEO': continue
        residual_arrays = {} #  residuals per model

        for model in SmallBodyPerturbations:
            results_object = results_for_asteroid[model.name.lower()]
            residual_array = results_object.residuals_al_ac_normalized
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

    g = sns.displot(
        points_to_plot,
        x='rms_change',
        hue='orbit_class',
        hue_order=sorted(np.unique(points_to_plot['orbit_class'])),
        row='model_comparison',
        kind='ecdf',
        height=2,
        aspect=3
    )
    g.refline(x=1, color='red', linestyle='dashed')
    g.set(xscale='log')
    g.set_axis_labels(r'RMS $\delta (\Delta AL / \sigma_{AL})$')
    enable_minor_grid(g.axes, 'x')
    g.set_titles(row_template='{row_name}')
    sns.move_legend(g, loc='center right', title='', fontsize='small', frameon=True)

    g.savefig(FIG_SAVE_DIR/save_as,dpi=300, bbox_inches='tight')


def print_outlier_count(results_batch: dict):
    """Plot the number of outliers between the perturber model  options"""
    outlier_counts = []

    for mpc_number, results_for_asteroid in results_batch.items():

        orbit_class = get_orbit_class(mpc_number, major=False)
        for model in SmallBodyPerturbations:
            results_object = results_for_asteroid[model.name.lower()]
            outlier_flags = results_object.outlier_rejection_flags
            outlier_counts.append(
                {
                    'class': orbit_class,
                    'model': model.name.lower(),
                    'outlier_count': np.sum(~outlier_flags),

                }
            )

    outlier_counts = pd.DataFrame(outlier_counts)

    for c in sorted(pd.unique(outlier_counts['class'])):
        for name, (m0,m1) in model_comparisons.items():

            # Get total count for this all asteroids within this class for this model
            total_count0 = outlier_counts.loc[
                (outlier_counts['class'] == c)
                & (outlier_counts['model'] == m0),
                'outlier_count'
            ].sum()
            total_count1 = outlier_counts.loc[
                (outlier_counts['class'] == c)
                & (outlier_counts['model'] == m1),
                'outlier_count'
            ].sum()

            percent_change = (total_count1 - total_count0) / total_count0 * 100
            print(f'{c}, {name}, {percent_change:.2f}%')


# def plot_residual_histograms(results_batch: dict,):
#     """Plot residual histograms"""
#     points_to_plot = []
#
#     for mpc_number, results_for_asteroid in results_batch.items():
#         orbit_class = get_orbit_class(mpc_number)
#
#         for model in SmallBodyPerturbations:
#             results = results_for_asteroid[model.name.lower()]
#             residuals = results.residuals_al_ac
#             outlier_flags = results.outlier_rejection_flags
#             residuals_normalized = normalize_residuals(residuals, results.astrometry_table)
#
#             points_to_plot.append(
#                 pd.DataFrame(
#                 {
#                     'orbit_class': orbit_class,
#                     'residuals': residuals_normalized[outlier_flags,1], # Take accepted AL components
#                     'model': model_labels[model.name.lower()],
#                 }
#                 )
#             )
#
#     points_to_plot = pd.concat(points_to_plot)
#
#     g = sns.displot(
#         points_to_plot,
#         x='residuals',
#         hue='orbit_class',
#         hue_order = MAJOR_ORBIT_GROUPS.keys(),
#         stat='density',
#         common_norm=False,
#         element='step',
#         kind='hist',
#         col = 'model',
#         fill=False,
#         col_wrap=2,
#         height=3,
#         aspect=1.3,
#         binwidth=.1,
#         facet_kws=dict(legend_out=False),
#     )
#
#     # Plot normal distribution
#     x = np.linspace(-5, 5, 100)
#     y = norm.pdf(x, loc=0, scale=1)
#     for ax in g.axes.flat:
#         ax.plot(x, y, linestyle='--', color='red')
#
#     g.set_axis_labels(r'$\Delta AL / \sigma_{AL}$', 'Density')
#     sns.move_legend(g, loc='upper right', title='', fontsize='x-small', frameon=True)
#     g.set_titles(col_template="{col_name}")
#
#     # Print statistics
#     for orbit_class in MAJOR_ORBIT_GROUPS.keys():
#         print(orbit_class)
#         for model in model_labels.values():
#             print(model)
#             data = points_to_plot[
#                 (points_to_plot['orbit_class'] == orbit_class)
#                 & (points_to_plot['model'] == model)]
#             print(f'Mean {data['residuals'].mean():.3f}')
#             print(f'Std {data['residuals'].std():.3f}')


def plot_close_approach_asteroid(results_dir: Path,):
    """Plot detailed stats of asteroid which has close approach"""
    ####################################
    # Plot distance to all 16 perturbers
    ####################################
    spice.load_kernel('data/ephemerides/de440.bsp')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')
    spice.load_kernel('data/ephemerides/sb441-n373.bsp')
    perturber_gm_file = pd.read_csv(Path.cwd() / 'data' / 'ephemerides' / 'sb441gm.txt',
                                    delimiter=' ',
                                    names=['designation', 'mpc_number', 'spkid', 'gm'])
    perturber_gm_file['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
    perturber_gm_file = perturber_gm_file.iloc[:16]  # 16 most massive
    perturber_gm_file = perturber_gm_file.set_index('designation', drop=False)

    state_history = EstimationResults.load(results_dir / '3920_most_massive_16').state_history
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

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5, 3))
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
    sns.move_legend(ax, loc='center left', frameon=True, title='', fontsize='x-small', bbox_to_anchor=(1, 0.5))
    ax.set(xlabel='Epoch (yr)', ylabel='Distance (au)', xlim=(2015, 2020))
    fig.savefig(FIG_SAVE_DIR/'3920_distances.pdf', dpi=300, bbox_inches='tight')

    ######################
    # Plot gravitational accelerations to main bodies (barycenters)
    ######################
    points_to_plot = []
    main_bodies = ['Sun','Mercury','Venus','Earth','Mars','Jupiter','Saturn','Uranus','Neptune']
    bodies = [body if body == 'Sun' else f'{body} Barycenter' for body in main_bodies]
    bodies = bodies + ['Vesta']
    for body in bodies:
        for epoch, state in zip(state_history[:, 0], state_history[:, 1:4]):
            body_state = spice.get_body_cartesian_position_at_epoch(
                body, 'SSB', 'J2000', 'NONE', epoch
            )
            distance = np.linalg.norm(body_state - state)
            if body == 'Vesta':
                mu = perturber_gm_file.loc[body, 'gm']
            else:
                mu = spice.get_body_gravitational_parameter(body)
            acceleration = mu / (distance ** 2)

            points_to_plot.append(
                {
                'epochs': epochs_to_years(epoch),
                'acceleration': acceleration,
                'body': body
                }
            )

    points_to_plot = pd.DataFrame(points_to_plot)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5, 3))
    sns.lineplot(
        points_to_plot,
        x='epochs',
        y='acceleration',
        hue='body',
        ax=ax,
    )
    ax.set(yscale='log', xlabel='Epochs (yr)', ylabel='Acceleration ($m/s^2$)', xlim=(2015, 2020))
    handles, labels = ax.get_legend_handles_labels()
    labels = [l.removesuffix(' Barycenter') for l in labels]
    ax.legend(handles=handles, labels=labels, loc='center left', fontsize='x-small', bbox_to_anchor=(1, 0.5))
    fig.savefig(FIG_SAVE_DIR/'3920_accelerations.pdf', dpi=300, bbox_inches='tight')

    ######################
    # Plot residuals
    ######################
    points_to_plot = []

    # Plot residuals for this asteroid, None and 16 MBA models
    results_objects = {}
    for model_name in ('none', 'most_massive_16'):
        results = EstimationResults.load(results_dir / f'3920_{model_name}')
        results_objects[model_name] = results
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

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5, 3))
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
    fig.savefig(FIG_SAVE_DIR / '3920_residuals.pdf', dpi=300, bbox_inches='tight')

    for model in ('None','16 MBA'):
        print(
            f'Number of outliers model {model}',
            len(points_to_plot[
                (points_to_plot['Model'] == model) &
                (points_to_plot['Outliers'] == 'Rejected')
            ]), 'total', len(points_to_plot[points_to_plot['Model'] == model])
        )

    # Plot RSW diff over propagation
    ax = plot_rsw_differences(
        results_objects["most_massive_16"].state_history,
        results_objects["none"].state_history,
        label=rf"$\Delta r$",
        absolute=True,
        state_covariance = results_objects["most_massive_16"].parameter_covariance_over_time,
    )
    for ax_ in ax:
        ax_.axvline(x=points_to_plot["epochs"].max(), color='black', linestyle='--', linewidth=0.5)
        ax_.axvline(x=min_dist_vesta_epoch, color='black', linewidth=0.5)
    plt.savefig(FIG_SAVE_DIR/"3920_RSW.pdf", dpi=300, bbox_inches='tight')


def plot_propagation_accuracy(results_batch: dict,
                              save_as1: str = 'perturbers_propagation_absolute.pdf',
                              save_as2: str = 'perturbers_propagation_relative.pdf',):
    """Plot median difference in position over the batch with 5 yr propagation"""
    state_diffs_to_plot = []

    epochs_interpolation = np.linspace(
        DateTime(2015, 1, 1, 0, 0, 0).epoch(),
        DateTime(2025, 1, 1, 0, 0, 0).epoch(),
        200
    )

    for mpc_number, results_for_asteroid in results_batch.items():

        orbit_class = get_orbit_class(mpc_number,major=False)
        if orbit_class == 'IEO': continue
        states_at_common_epochs = {}
        sigma_at_common_epochs = {}

        # Load results per model
        for model in SmallBodyPerturbations:
            results = results_for_asteroid[model.name.lower()]
            state_history = results.state_history
            covariance = results.parameter_covariance_over_time

            # Compute sigma_r
            var_x, var_y, var_z = covariance[::6, 0], covariance[1::6, 1], covariance[2::6, 2]
            sigma_pos = np.sqrt(var_x + var_y + var_z)
            sigma_array = np.column_stack((state_history[:,0], sigma_pos))

            # Interpolate to common epochs
            states_at_common_epochs[model.name.lower()] = interpolate_state_history_arrays(
                state_history, epochs_interpolation,order=8, allow_boundary_interpolation=True
            )
            sigma_at_common_epochs[model.name.lower()] = interpolate_scalar(
                sigma_array, epochs_interpolation, allow_boundary_interpolation=True
            )
        for name, (m0, m1) in model_comparisons.items():
            assert np.array_equal(states_at_common_epochs[m1][:,0], states_at_common_epochs[m0][:,0])

            # Compute position differences at the common epochs
            state_diffs = states_at_common_epochs[m1] - states_at_common_epochs[m0]
            position_diffs = np.linalg.norm(state_diffs[:,1:4], axis=1) # Absolute position difference
            sigma_r = sigma_at_common_epochs[m1][:,1]
            normalized_diffs = position_diffs / sigma_r

            state_diffs_to_plot.append(
                pd.DataFrame(
                    {
                        'orbit_class': orbit_class,
                        'epochs': epochs_to_years(epochs_interpolation),
                        'comparison': name,
                        'position_diffs': position_diffs,
                        'normalized_diffs': normalized_diffs,
                    }
                )
            )

    state_diffs_to_plot = pd.concat(state_diffs_to_plot, ignore_index=True)

    # Position differences
    common = dict(
        hue='orbit_class',
        hue_order=sorted(state_diffs_to_plot['orbit_class'].unique()),
        col='comparison',
        estimator='median',
        errorbar=('pi', 50),
        facet_kws=dict(legend_out=False),
        kind='line',
        height=3.5,
        aspect=.8
    )
    g1 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='position_diffs',
        **common
    )

    # Normalized differences
    g2 = sns.relplot(
        state_diffs_to_plot,
        x='epochs',
        y='normalized_diffs',
        **common
    )
    g2.refline(y=1, color='red', linestyle='dashed')

    for g in (g1, g2):
        g.set(yscale='log')
        enable_minor_grid(g.axes, 'y')
        g.set_titles(col_template='{col_name}')
        sns.move_legend(g, loc='upper right', title='', fontsize='x-small', ncol=2, bbox_to_anchor=(.99, .92))
        final_obs_epoch = epochs_to_years(DateTime(2020, 1, 20, 0, 0, 0).epoch())  # Final Gaia observations
        g.refline(x=final_obs_epoch, color='black', linewidth=0.5, linestyle='--')

    g1.set_axis_labels('Epoch (yr)', r'$\Delta r$ (m)')
    g2.set_axis_labels('Epoch (yr)', r'$\Delta r / \sigma_r$')

    g1.savefig(FIG_SAVE_DIR/save_as1, dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR/save_as2, dpi=300, bbox_inches='tight')

def plot_consider_results(results_dir: Path,
                          save_as: str = 'perturbers_consider_results.pdf',):
    """Plot consider analysis results"""
    # Load results
    results_batch = {}

    for dir in results_dir.iterdir():
        if not dir.is_dir():
            continue
        results_batch[int(dir.name)] = EstimationResults.load(dir) # Key by MPC

    points_to_plot = []
    for mpc, results in results_batch.items():
        orbit_class = get_orbit_class(mpc, major=False)
        if orbit_class == 'IEO': continue
        epoch = results.config['estimation_epoch']
        state = results.estimated_parameters
        covariance = results.parameter_covariance
        consider_component = results.consider_covariance_contribution

        covariance_kepler = covariance_cart_to_kepler(
            covariance, state, epoch
        )
        consider_component_kepler = covariance_cart_to_kepler(
            consider_component, state, epoch
        )
        consider_sma = np.sqrt(consider_component_kepler[0,0]) / np.sqrt(covariance_kepler[0,0])

        points_to_plot.append(
            {
                'orbit_class': get_orbit_class(mpc,major=False),
                'consider_sma': consider_sma,
                'semi_major_axis': get_semi_major_axis(mpc) / ASTRONOMICAL_UNIT
            }
        )
    points_to_plot = pd.DataFrame(points_to_plot)
    label=r'$\sigma_{a,consider} / \sigma_a$'

    # Scatter plot semi-major axis vs consider component
    fig, ax = plt.subplots(constrained_layout=True, figsize=(5,3))
    sns.scatterplot(
        points_to_plot,
        x='semi_major_axis',
        y='consider_sma',
        hue='orbit_class',
        hue_order=sorted(points_to_plot['orbit_class'].unique()),
        ax=ax,
    )
    ax.set(xscale='log', yscale='log', ylabel=label, xlabel='Semi-major axis (au)')
    enable_minor_grid(ax)
    sns.move_legend(ax, loc='upper right', title='', fontsize='x-small')

    # ECDF plot of consider component
    fig, ax = plt.subplots(constrained_layout=True, figsize=(5,3))
    sns.ecdfplot(
        points_to_plot,
        x='consider_sma',
        hue='orbit_class',
        hue_order=sorted(points_to_plot['orbit_class'].unique()),
        ax=ax,
    )
    ax.set(xscale='log', xlabel=label)
    enable_minor_grid(ax, which_axis='x')
    sns.move_legend(ax, loc='center left', title='', fontsize='x-small', bbox_to_anchor=(1, .5))

    fig.savefig(FIG_SAVE_DIR/save_as, dpi=300, bbox_inches='tight')

def plot_perturber_mass_distribution(save_as: str = 'perturber_mass_distribution.pdf'):
    """Plots ranked masses and associated uncertainty"""
    # Same matching as the consider covariance analysis: masses from sb441gm, uncertainty from SiMDA,
    # 50% of the sb441gm mass if the object is not in SiMDA
    simda_catalog = pd.read_csv(Path.cwd() / 'data' / 'ephemerides' / 'SiMDA_261007.csv')
    jpl_catalog = pd.read_csv(
        Path.cwd() / 'data' / 'ephemerides' / 'sb441gm.txt',
        sep=' ',
        names=['DESIGNATION', 'NUMBER', 'SPKID', 'GM']
    )
    jpl_catalog['MASS'] = jpl_catalog['GM'] * ASTRONOMICAL_UNIT ** 3 / 86400 ** 2 / GRAVITATIONAL_CONSTANT
    # Orbit class from the local SBDB copy. It only has numbered objects; the 5 unnumbered perturbers are all TNOs
    jpl_catalog['CLASS'] = sbdb_local()['class'].reindex(jpl_catalog['NUMBER']).fillna('TNO').to_numpy()
    masses = pd.merge(
        simda_catalog[['DESIGNATION', 'M.E', 'DYN']],
        jpl_catalog,
        on='DESIGNATION',
        how='right'
    )
    masses['M.E'] = masses['M.E'].fillna(0.5 * masses['MASS'])
    masses = masses.sort_values('MASS', ascending=False).reset_index(drop=True)
    masses['rank'] = np.arange(1, len(masses) + 1)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(5, 3))
    for group in sorted(masses['CLASS'].unique()):
        subset = masses['CLASS'] == group
        ax.errorbar(
            masses.loc[subset, 'rank'],
            masses.loc[subset, 'MASS'],
            yerr=masses.loc[subset, 'M.E'],
            label=group,
            fmt='o',
            markersize=1,
            elinewidth=.5
        )
    ax.set(yscale='log', xlabel='Rank by mass', ylabel='Mass (kg)')
    enable_minor_grid(ax, which_axis='y')
    ax.legend(loc='upper right')

    fig.savefig(FIG_SAVE_DIR / save_as, dpi=300, bbox_inches='tight')


def plot_residual_histograms(results_batch, save_as:str="perturber_histogram_per_class.pdf"):
    """Plot residual batch per orbit class"""
    points_to_plot = []
    for mpc_number, results_for_asteroid in results_batch.items():
        orbit_class = get_orbit_class(mpc_number, major=False)
        if orbit_class == 'IEO': continue
        results = results_for_asteroid["all"]
        flags = results.outlier_rejection_flags
        residuals = results.residuals_al_ac_normalized[flags]
        points_to_plot.append(
            pd.DataFrame(
                {
                    "orbit_class": orbit_class,
                    "norm_residuals": residuals[:,1],
                    "mpc_number": mpc_number,
                }
            )
        )

    points_to_plot = pd.concat(points_to_plot, ignore_index=True)
    print(
        f"Mean {np.mean(points_to_plot["norm_residuals"])},"
        f"std {np.std(points_to_plot["norm_residuals"])},"
    )
    order = sorted(points_to_plot["orbit_class"].unique())
    g = sns.displot(
        points_to_plot,
        x="norm_residuals",
        col="orbit_class",
        col_order=order,
        col_wrap=3,
        stat="density",
        common_norm=False,
        kind="hist",
        height=2,
        aspect=1.5
    )
    g.set_titles(col_template="{col_name}")
    g.set_axis_labels(r"$\Delta AL / \sigma_{AL}$")
    x = np.linspace(-5, 5, 100)
    y = norm.pdf(x, loc=0, scale=1)
    for ax, group in zip(g.axes.flat, order):
        group_residuals = points_to_plot[points_to_plot["orbit_class"] == group]
        mean, std = np.mean(group_residuals["norm_residuals"]), np.std(group_residuals["norm_residuals"])
        number = group_residuals["mpc_number"].nunique()
        ax.text(
            0.03,
            0.97,
            s=f'Mean: {mean:.3f}\nStd: {std:.3f}\nNumber: {number}',
            ha='left',
            va='top',
            transform=ax.transAxes,
            fontsize='x-small',
            bbox={'boxstyle': 'square', 'facecolor': 'white'}
        )
        ax.plot(x, y, linestyle="--", color="red")
    g.savefig(FIG_SAVE_DIR / save_as, dpi=300, bbox_inches='tight')


if __name__ == '__main__':

    results_batch = collect_estimation_result_objects(
        Path.cwd()/'output'/'small_body_perturbers'/'nominal'
    )
   # plot_residual_change_rms(results_batch)
    #plot_state_biases(results_batch)
    #plot_propagation_accuracy(collect_estimation_result_objects(OUTPUT_DIR/'long'))
    # results_batch_long = collect_estimation_result_objects(
    #     Path.cwd()/'output'/'small_body_perturbers'/'long_old'
    # )
    # plot_close_approach_asteroid(
    #     OUTPUT_DIR / '3920' / 'nominal_old',
    #     OUTPUT_DIR / '3920' / 'long_old',
    # )

    #print_outlier_count(results_batch)
    #plot_state_biases(results_batch)
    #plot_propagation_accuracy(results_batch_long)
    #plot_consider_results(Path.cwd()/'output'/'small_body_perturbers'/'consider_covariance')
   # plot_close_approach_asteroid(OUTPUT_DIR/'3920')
   # plot_residual_rms_change(results_batch)
   # plot_close_approach_asteroid(OUTPUT_DIR/"3920")
    #plot_perturber_mass_distribution()
    plot_residual_histograms(results_batch)
    # plot_residual_change_rms(results_batch)

    plt.show()
