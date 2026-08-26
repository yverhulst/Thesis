"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from dataclasses import replace

from matplotlib import pyplot as plt
from pathlib import Path
from data.gaia import GaiaAsteroids, GaiaAstrometry
from tudatpy.interface import spice
import pandas as pd
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler, normalize_residuals
from postprocessing.plotters import plot_residual_histogram, RAD2MAS, scatter_residuals_over_time
import time
from simulations import (EstimationConfig,
                         SmallBodyPerturbations,
                         SmallBodyEphemerisType, DynamicsConfig, EstimationResults, Propagation, EstimationInputs)
from analyses.utils import setup_worker_logging, get_sample_high_accuracy_data, \
    collect_estimation_input_objects, do_estimation, collect_estimation_result_objects, do_estimation_half_span, \
    do_pre_fit
import multiprocessing
import numpy as np
from scipy.stats import chi
from tudatpy.constants import ASTRONOMICAL_UNIT
import seaborn as sns
import matplotlib as mpl

sns.set_theme(context='paper',style='whitegrid')
FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'perturber_sensitivity'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output'

def plot_state_deviation_wrt_formal_errors(results_collection: dict,
                                           gaia_asteroids: GaiaAsteroids,
                                           fig_save_dir: Path | None = FIG_SAVE_DIR,):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance.
    GaiaAsteroids needed to get orbit class of asteroids"""
    asteroid_table = gaia_asteroids.table
    fig1, ax1 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3.5)) # Semi major axis deviations
    fig2, ax2 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3)) # Full state deviations
    # colors = mpl.color_sequences['tab20']
    orbit_classes = ['Aten', 'Apollo', 'Amor', 'MCA', # Atira skipped because theres only one asteroid
                  'IMB', 'MB', 'OMB', 'Trojan', 'Centaur', 'TNO']
    # color_dict = dict(zip(orbit_classes, colors))
    boxplot_positions = dict(zip(orbit_classes, range(len(orbit_classes))))

    all_mpc_numbers = np.asarray(list(results_collection.keys()), dtype=int)
    asteroid_table_rows = asteroid_table[asteroid_table['number_mp'].isin(all_mpc_numbers)]

    # Collect results by orbit class for plotting calls
    for orbit_class, orbit_class_asteroids in asteroid_table_rows.groupby('orbit_class'):

        if orbit_class == 'Atira':
            continue

        a_diff_to_plot = [[],[],[]]
        sigma_a_to_plot = [[],[],[]]
        a_to_plot = [[],[],[]]
        mahalanobis_to_plot = [[],[],[]]

        for mpc_number in orbit_class_asteroids['number_mp']:

            results_for_asteroid = results_collection[mpc_number]
            if len(results_for_asteroid) != 4:
                continue # If estimation not present for any of the models, skip this asteroid

            orbit_elements_list = []
            orbit_elements_covariance_list = []
            state_elements_list = []
            state_elements_covariance_list = []

            # Collect results per model
            for model in SmallBodyPerturbations:
                model_name = model.name.lower()
                results = results_for_asteroid[model_name]
                state = results.estimated_parameters
                parameter_covariance = results.parameter_covariance
                epoch = results.config['estimation_epoch']

                orbit_elements_list.append(state_cart_to_kepler(state, epoch, ecliptic_frame=True))
                orbit_elements_covariance_list.append(covariance_cart_to_kepler(parameter_covariance, state, epoch))
                state_elements_list.append(state)
                state_elements_covariance_list.append(parameter_covariance)

            # Compute state deviations
            for i in range(3):
                a = orbit_elements_list[i][0]
                orbit_element_diff = orbit_elements_list[i + 1] - orbit_elements_list[i]
                a_diff = abs(orbit_element_diff[0])
                orbit_element_cov = orbit_elements_covariance_list[i]
                sigma_a = np.sqrt(orbit_element_cov[0, 0])

                state_diff = state_elements_list[i+1] - state_elements_list[i]
                state_covariance = state_elements_covariance_list[i]
                mahalanobis = np.sqrt(state_diff.T @ np.linalg.inv(state_covariance) @ state_diff)

                a_diff_to_plot[i].append(a_diff)
                sigma_a_to_plot[i].append(sigma_a)
                a_to_plot[i].append(a / ASTRONOMICAL_UNIT)
                mahalanobis_to_plot[i].append(mahalanobis)

        # Plot results for this orbit class
        for i in range(3):
            # Scatter plot, plotting the semi major axis deviation between two models against uncertainty
            ax1[i].scatter(sigma_a_to_plot[i],
                           a_diff_to_plot[i],
                           label=orbit_class,
                           s=3,)
            # Box plot, plotting the distribution of the Mahalanobis distance between orbit solutions
            ax2[i].boxplot(mahalanobis_to_plot[i],
                           positions=[boxplot_positions[orbit_class]],
                           tick_labels=[orbit_class],
                           widths=.8,
                           flierprops=dict(marker='o', markersize=3, markerfacecolor='none'))

    # Plot thresholds
    for i in range(3):
        ax1[i].axline((0,0), slope=1, color='red', linestyle='--', label=r'$\sigma_a = \Delta a$')
        ax2[i].axhline(y=2.7, color='red', linestyle='--', label='MHD = 2.7')

    plot_titles = ['16 MBA | None', '373 A | 16 MBA', '373 A+R | 373 A']
    for ax in [ax1, ax2]:
        for i in range(3):
            ax[i].set_title(plot_titles[i])

    for i in range(3):
        ax1[i].set_xscale('log')
        ax1[i].set_yscale('log')
        ax2[i].set_yscale('log')
       # ax2[i].set_xscale('log')
        ax1[i].set_aspect('equal')
        ax2[i].tick_params("x", rotation=45, rotation_mode="xtick")

    fig1.supxlabel(r'$\sigma_a$ (m)')
    fig1.supylabel(r'$\Delta a$ (m)')
    fig2.supylabel(r'Mahalanobis distance')

    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels,loc='outside upper center', ncol=len(labels) // 2 + 1, fontsize='small')

    if fig_save_dir is not None:
        for fig, file_name in [(fig1,'sma_deviations.pdf'), (fig2, 'mahalanobis_offsets.pdf')]:
            fig.savefig(fig_save_dir / file_name)


# def plot_distance_to_closest_perturber(results_object: EstimationResults):
#     """Compute and plot the distance from asteroid to closest perturber"""
#     state_history = results_object.state_history
#     perturber_kernel_file = Path.cwd() / 'data' / 'ephemerides' / 'sb441-n373s.bsp'
#     spice.load_kernel('data/ephemerides/de440.bsp')
#     spice.load_kernel(str(perturber_kernel_file))
#     perturber_gm_file = pd.read_csv(Path.cwd()/'data'/'ephemerides'/'sb441gm.txt',
#                                  delimiter=' ',
#                                  names=['designation', 'mpc_number', 'spkid', 'gm'],)
#     perturber_gm_file['gm'] *= ASTRONOMICAL_UNIT ** 3 / 86400 ** 2  # Convert to SI
#     spice_ids = perturber_gm_file['spkid'].to_list()
#
#     # Find perturber that had closest approach to asteroid throughout propagation
#     min_distance = np.inf
#     closest_perturber = ''
#     for epoch, asteroid_state in zip(state_history[:,0], state_history[:,1:4]):
#
#         for spice_id in spice_ids:
#
#             perturber_state = spice.get_body_cartesian_position_at_epoch(
#                 str(spice_id), 'SSB','J2000','NONE', epoch
#             )
#             asteroid_perturber_distance = np.linalg.norm(asteroid_state - perturber_state)
#
#             if asteroid_perturber_distance < min_distance:
#                 min_distance = asteroid_perturber_distance
#                 closest_perturber = spice_id
#
#     closest_perturber_mpc = perturber_gm_file.loc[perturber_gm_file['spkid'] == closest_perturber,'mpc_number'].item()
#     print(f'Closest perturbers MPC number: {closest_perturber_mpc}')
#
#     # Plot distance between asteroid and perturber
#     distance_list = []
#     for epoch, asteroid_state in zip(state_history[:,0], state_history[:,1:4]):
#
#         perturber_state = spice.get_body_cartesian_position_at_epoch(
#             str(closest_perturber), 'SSB', 'J2000','NONE', epoch
#         )
#         distance_list.append(np.linalg.norm(asteroid_state - perturber_state))
#
#     fig, ax = plt.subplots()
#     epoch_in_yrs = lambda epoch: epoch / (365.25 * 86400) + 2000
#     ax.plot(epoch_in_yrs(state_history[:,0]),
#             distance_list,)
#     ax.set_xlabel('Epoch (y)')
#     ax.set_ylabel('Distance (m)')


def plot_short_arc_long_arc_differences(results_collection_short_arc: dict,
                                        results_collection_long_arc: dict,
                                        fig_save_dir: Path | None = FIG_SAVE_DIR,):
    """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
    fig,ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))

    mpc_with_short_arc = set(results_collection_short_arc.keys())
    mpc_with_long_arc = set(results_collection_long_arc.keys())
    common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)

    normalized_a_diff_to_plot = [[],[],[],[]]

    for mpc_number in common_mpc_numbers:

        results_short_arc_per_model = results_collection_short_arc[mpc_number]
        results_long_arc_per_model = results_collection_long_arc[mpc_number]
        if len(results_short_arc_per_model) !=4:
            continue
        if sorted(list(results_short_arc_per_model.keys())) != sorted(list(results_long_arc_per_model.keys())):
            continue

        # Collect results per model
        for i, model in enumerate(SmallBodyPerturbations):
            model_name = model.name.lower()
            results_short_arc = results_short_arc_per_model[model_name]
            results_long_arc = results_long_arc_per_model[model_name]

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

            normalized_a_diff_to_plot[i].append(normalized_a_diff)

    # Plot histogram of the short/long arc deviations per model
    for i,model in enumerate(SmallBodyPerturbations):
        normalized_a_diff_ = np.array(normalized_a_diff_to_plot[i])
        normalized_a_diff_ = normalized_a_diff_[~np.isnan(normalized_a_diff_)]
        normalized_a_diff_ = normalized_a_diff_[np.abs(normalized_a_diff_) < 6] # Exclude beyond 6-sigma, likely not enough data
        ax.hist(
            normalized_a_diff_,
            label=model.name.lower(),
            histtype='step',
            bins='auto',
            density=True,)

        print(f'Model: {model.name}')
        print(f'Mean: {np.mean(normalized_a_diff_)}')
        print(f'Std: {np.std(normalized_a_diff_)}')

    x = np.linspace(-10, 10, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x ** 2)
    ax.plot(x, pdf, label='N(0,1)', linestyle='--', color='red')
    ax.legend(fontsize='x-small')
    ax.set_xlim(left=-6,right=6)
    ax.set_xlabel(r'$(a_{short} - a_{long}) / \sigma_{a,short}$')
    ax.set_ylabel('Probability density')

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir/'prediction_tests.pdf')


def plot_residual_histograms_full_span(results_collection:dict,
                                       normalized: bool = False,
                                       fig_save_dir: Path | None = FIG_SAVE_DIR):
    """Plot residuals for a full-span estimation"""
    fig, ax  = plt.subplots(2, 2, sharex= True,sharey=True, constrained_layout=True, figsize=(6,4))
    model_names = [model.name.lower() for model in SmallBodyPerturbations]
    residuals = {name: [] for name in model_names}

    # Collect residuals per model
    for results_for_asteroid in results_collection.values():
        if len(results_for_asteroid) != 4: # If any of the 4 models did not converge, skip the asteroid
            continue

        for model_name in model_names:
            results_object = results_for_asteroid[model_name]
            residual_array = results_object.residuals_al_ac
            outlier_rejection_flags = results_object.outlier_rejection_flags

            # Normalize by uncertainty
            if normalized:
                residual_array = normalize_residuals(residual_array, results_object.astrometry_table)

            # Filter out rejected outliers
            residual_array = residual_array[outlier_rejection_flags]

            residuals[model_name].append(residual_array[:,1]) # Select only along-scan residuals

    # Plot histogram
    x_normal = np.linspace(-10,10, 100)
    y_normal = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_normal**2)

    titles = ['None', '16 MBA', '373 A', '373 A+R']
    subplot_locations = [(0,0), (0,1), (1,0), (1,1)]
    for i, model in enumerate(model_names):
        ax_handle = ax[subplot_locations[i]]
        residuals_to_plot = np.concatenate(residuals[model])
        plot_residual_histogram(
            residuals_to_plot,
            ax=ax_handle,
            normalized=normalized,
            show_stats=True,
            range=(-5,5),
            density=True,
            label='Data',
            bins=50)
        ax_handle.set_title(titles[i])
        ax_handle.set_xlim(left=-5,right=5)

        if normalized:
            ax_handle.plot(x_normal, y_normal, label='N(0,1)', color='red')

    fig.supxlabel('Residual (mas)')
    fig.supylabel('Probability density')
    handles, labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2)

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir / 'perturber_residual_histogram.pdf')

def plot_rms_residual_delta(results_collection: dict,
                            fig_save_dir: Path | None = FIG_SAVE_DIR):
    """Plot the RMS of the residual change"""
    fig, ax = plt.subplots(1,3, figsize=(6,3.5),constrained_layout=True)

    model_names = [model.name.lower() for model in SmallBodyPerturbations]
    residual_change_rms = [[],[],[]]

    for results_for_asteroid in results_collection.values():
        if len(results_for_asteroid) != 4:
            continue

        residual_array_per_model = []
        for model_name in model_names:
            results_object = results_for_asteroid[model_name]
            residual_array_per_model.append( results_object.residuals_al_ac * RAD2MAS )

        for i in range(3):
            residual_change = residual_array_per_model[i+1] - residual_array_per_model[i]
            residual_change_rms[i].append(
                np.sqrt(np.mean(np.square(residual_change)))
            )

    titles = ['16 MBA | None', '373 A | 16 MBA', '373 A+R | 373 A']
    for i in range(3):
        x_range = (0, max(residual_change_rms[i]))
        ax[i].hist(
            residual_change_rms[i],
            bins=50,
            range=x_range,
          #  density=True
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlim(left=x_range[0], right=x_range[1])
        ax[i].text(
            0.97,
            0.97,
            f'Median: {np.median(residual_change_rms[i]):.3f} mas',
            transform=ax[i].transAxes,
            ha='right',
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            fontsize='x-small'
        )

    fig.supxlabel('Residual change RMS (mas)')
    fig.supylabel('Frequency')

    print(f"Stats:")
    for i in range(3):
        print(f'Median: {np.median(residual_change_rms[i]):.3f} mas')
        print(f'Mean: {np.mean(residual_change_rms[i]):.3f} mas')
        print(f'Max: {np.max(residual_change_rms[i]):.3f} mas')

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir / 'residual_rms_change_histogram.pdf')


def plot_worst_asteroid_residuals_over_time(results_collection: dict,
                                            fig_save_dir: Path | None = FIG_SAVE_DIR):
    """Plot the residuals over time of the most affected asteroid"""
    worst_asteroid = 50669 # Has highest residual RMS change between 0 -> 16 MBA (about 10 mas)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(4.5,2.5))

    # Plot residuals
    results_per_model = results_collection[worst_asteroid]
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

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir/'worst_asteroid_residuals.pdf')

def plot_worst_asteroid_distance_to_perturbers(results_collection: dict,
                                               fig_save_dir: Path | None = FIG_SAVE_DIR):
    worst_asteroid = 50669
    results_per_model = results_collection[worst_asteroid]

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

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir/'worst_asteroid_perturber_distance.pdf')

def plot_propagation_accuracy(results_collection: dict,):
    """Compute out-of-span RMSE of residuals"""
    fig, ax = plt.subplots(1,3, sharey=True, constrained_layout=True)

    model_names = [model.name.lower() for model in SmallBodyPerturbations]
    residuals_rms_out_of_span = {name: [] for name in model_names}

    for results_for_asteroid in results_collection.values():
        if len(results_for_asteroid) != 4:
            continue

        for model_name in model_names:
            results_object = results_for_asteroid[model_name]
            residual_array = results_object.residuals_al_ac

            epochs = residual_array[:,0]
            span_split = results_object.config['estimation_epoch'] # This may not always be the case!
            residuals_al_out_of_span = residual_array[epochs > span_split, 1]
            rms_residual_out_of_span = np.sqrt(np.mean(np.square(residuals_al_out_of_span)))
            residuals_rms_out_of_span[model_name].append(rms_residual_out_of_span * RAD2MAS)

    titles = ['None', '16 MBA', '373 A']
    for i, model in enumerate(model_names[:-1]):
        ax[i].hist(residuals_rms_out_of_span[model],
                   density=True,
                   range=(0,200),
                   bins=50)




def run_estimation_process(output_dir: Path, estimation_function):
    """Code to run the estimation and store results"""
    # Set up output directory
    assert output_dir != Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=False)

    print('Loading orbit data from Gaia archive...')
    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)

    print('Selecting test cases...')
    test_cases = get_sample_high_accuracy_data(number_per_class=100, gaia_asteroids=gaia_asteroids, show_scatter=True)

    print('Fetching estimation input data...')
    estimation_inputs_dict = collect_estimation_input_objects(
        test_cases,
        gaia_asteroids
    )

    inputs = []
    for mpc in test_cases:
        for small_body_model in SmallBodyPerturbations:
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            inputs += [
                (EstimationConfig(dynamics=dynamics_config),estimation_inputs_dict[mpc])
            ]

    number_of_estimations = len(inputs)
    print(f'Number of estimations to run: {number_of_estimations}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    counter = 0
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(estimation_function, inputs):

            if output is None:
                continue

            model_name = output.config['dynamics']['small_body_perturbations'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)
            counter += 1
            print(f'{counter} / {number_of_estimations}')

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')


def run_prefit_process(output_dir: Path, results_collection: dict):
    """Code to load in existing results and use those to perform prefit runs"""
    # Set up output directory
    output_dir.mkdir(parents=True, exist_ok=False)

    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    asteroids_with_results = [mpc for mpc, res in results_collection.items() if len(res) == 4]
    estimation_inputs_per_mpc = collect_estimation_input_objects(
        asteroids_with_results,
        GaiaAsteroids.load_from_local_archive(archive_path)
    )

    # Adjust initial states of the estimation inputs for all asteroids and models
    estimation_inputs_per_mpc_per_model = {mpc: {} for mpc in estimation_inputs_per_mpc.keys()}

    for mpc_number in asteroids_with_results:
        inputs = estimation_inputs_per_mpc[mpc_number]

        # Adjust the initial state to correspond to the estimated parameters for each model
        for small_body_model in SmallBodyPerturbations:

            model_name = small_body_model.name.lower()
            results_object = results_collection[mpc_number][model_name]

            estimation_inputs_per_mpc_per_model[mpc_number][small_body_model] = replace(
                inputs,
                initial_time = results_object.config['estimation_epoch'],
                initial_state = results_object.estimated_parameters
            )


    inputs = []
    for mpc in asteroids_with_results:
        for small_body_model in SmallBodyPerturbations:
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            inputs += [
                (EstimationConfig(dynamics=dynamics_config),
                 estimation_inputs_per_mpc_per_model[mpc][small_body_model])
            ]

    number_of_estimations = len(inputs)
    print(f'Number of estimations to run: {number_of_estimations}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    counter = 0
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(do_pre_fit, inputs):

            if output is None:
                continue

            model_name = output.config['dynamics']['small_body_perturbations'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)
            counter += 1
            print(f'{counter} / {number_of_estimations}')

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')

def plot_results():
    """Code to plot results"""
    # results_collection = collect_estimation_result_objects(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    # gaia_asteroid_archive = GaiaAsteroids.load_from_local_archive(
    #     Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    # )
    # plot_state_deviation_wrt_formal_errors(
    #     results_collection, gaia_asteroid_archive,
    # )
    # plt.show()


    #plot_residual_histograms_in_span_out_of_span(results_collection)
    #plt.show()
    # plot_distance_to_closest_perturber(results_collection[17206]['all'])
    # plt.show()
    results_collection_short_arc = collect_estimation_result_objects(
        Path.cwd() / 'output' / 'perturber_sensitivity_dr3_span'
    )
    results_collection_long_arc = collect_estimation_result_objects(
        Path.cwd() / 'output' / 'perturber_sensitivity_fpr_span'
    )
    plot_short_arc_long_arc_differences(results_collection_short_arc, results_collection_long_arc)

    plt.show()
    # results_collection = collect_estimation_result_objects(
    #     Path.cwd() / 'output' / 'perturber_sensitivity_fpr_span'
    # )
    # plot_worst_asteroid_residuals_over_time(results_collection)
    # plot_worst_asteroid_distance_to_perturbers(results_collection)
    # plot_rms_residual_delta(results_collection)
    # plot_residual_histograms_full_span(results_collection,True)
    # plt.show()

    # results_collection = collect_estimation_result_objects( OUTPUT_DIR / 'perturber_sensitivity_prefit' )
    # plot_propagation_accuracy(results_collection)
    # plt.show()

if __name__ == "__main__":
    # run_estimation_process(output_dir =Path.cwd() / 'output' / 'perturber_sensitivity_fpr_span2',
    #                        estimation_function = do_estimation)
    # results_collection = collect_estimation_result_objects(Path.cwd() / 'output'/'perturber_sensitivity_dr3_span')
    # run_prefit_process(Path.cwd()/'output'/'perturber_sensitivity_prefit',results_collection)
    plot_results()



