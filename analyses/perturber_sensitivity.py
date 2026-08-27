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
from collections import defaultdict
from tudatpy.constants import ASTRONOMICAL_UNIT
import seaborn as sns
import matplotlib as mpl

# Constants / load upfront
sns.set_theme(context='paper',style='whitegrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'perturber_sensitivity'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output'

gaia_catalog = GaiaAsteroids.load_from_local_archive( # Catalog containing asteroid info
    Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
).table
minor_orbit_group_lookup = gaia_catalog.set_index('number_mp')['orbit_class'].to_dict() # Keyed by MPC number
major_orbit_groups = {
    'NEO': ['Atira', 'Aten', 'Amor', 'Apollo'],
    'MCA': ['MCA'],
    'Main-belt': ['IMB','MB','OMB'],
    'Trojan': ['Trojan'],
    'Outer Solar System': ['Centaur', 'TNO']
}
major_orbit_group_lookup = { # Keyed by minor orbit group
    minor: major
    for major, minors in major_orbit_groups.items()
    for minor in minors
}
small_body_model_names = ('None', '16 MBA', '373 A', '373 A+R')
model_comparisons = ('16 MBA | None', '373 A | 16 MBA', '373 A+R | 373 A')

def plot_state_biases(results_collection: dict,
                      fig_save_dir: Path | None = FIG_SAVE_DIR,):
    """Plot deviation in state against formal error. Semi-major axis against uncertainty and full Mahalanobis distance
    between solutions, taking into account full covariance."""
    fig1, ax1 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3.5)) # Semi major axis deviations
    fig2, ax2 = plt.subplots(1,3, sharey=True,constrained_layout=True, figsize=(6,3)) # Full state deviations

    bias_to_plot = defaultdict(list) # Points to plot

    for mpc_number, results_for_asteroid in results_collection.items():

        if len(results_for_asteroid) != 4:
            print(f'Insufficient results for {mpc_number}')
            continue # If estimation not present for any of the models, skip this asteroid

        minor_orbit_group = minor_orbit_group_lookup[mpc_number]
        orbit_group = major_orbit_group_lookup[minor_orbit_group]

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

        for orbit_group in major_orbit_groups.keys():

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
        ax1[i].set_title(model_comparison)
        ax2[i].set_title(model_comparison)

    fig1.supxlabel(r'$\sigma_a$ (m)')
    fig1.supylabel(r'$\Delta a$ (m)')
    fig2.supxlabel(r'$a$ (au)')
    fig2.supylabel(r'Mahalanobis distance')

    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels,loc='outside upper center', ncol=len(labels), fontsize='x-small')

    if fig_save_dir is not None:
        for fig, file_name in [(fig1,'sma_deviations.pdf'), (fig2, 'mahalanobis_offsets.pdf')]:
            fig.savefig(fig_save_dir / file_name, dpi=300)


def plot_short_arc_long_arc_differences(results_collection_short_arc: dict,
                                        results_collection_long_arc: dict,
                                        fig_save_dir: Path | None = FIG_SAVE_DIR,):
    """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
    fig,ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))

    # Make sure asteroid has both a short and long arc solution
    mpc_with_short_arc = set(results_collection_short_arc.keys())
    mpc_with_long_arc = set(results_collection_long_arc.keys())
    common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)

    normalized_a_diff_to_plot = defaultdict(list) # Points to plot

    for mpc_number in common_mpc_numbers:

        results_short_arc_per_model = results_collection_short_arc[mpc_number]
        results_long_arc_per_model = results_collection_long_arc[mpc_number]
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

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir/'prediction_tests.pdf')


def plot_normalized_residual_histograms(results_collection:dict,
                                        fig_save_dir: Path | None = FIG_SAVE_DIR):
    """Plot normalized residuals of the fits"""
    fig, ax = plt.subplots(2, 2, sharex= True,sharey=True, constrained_layout=True, figsize=(6,4))
    residuals_to_plot = defaultdict(list)

    # Collect residuals per model
    for mpc_number, results_for_asteroid in results_collection.items():

        if len(results_for_asteroid) != 4: # If any of the 4 models did not converge, skip the asteroid
            print(f'Non-converged estimations for {mpc_number}')
            continue

        # Get orbit group of asteroid
        minor_orbit_group = minor_orbit_group_lookup[mpc_number]
        major_orbit_group = major_orbit_group_lookup[minor_orbit_group]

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

        for group in major_orbit_groups.keys():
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
        ax_.plot(x_normal, y_normal, label='N(0,1)', color='red', linewidth=1)

    fig.supxlabel('Normalized residuals')
    fig.supylabel('Probability density')
    handles, labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=len(labels), fontsize='x-small')

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir / 'perturber_residual_histogram.pdf')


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
    # plot_state_deviation_wrt_formal_errors(
    #     results_collection=collect_estimation_result_objects(OUTPUT_DIR / 'perturber_sensitivity_fpr_span')
    # )

    plot_state_biases(
        results_collection=collect_estimation_result_objects(
            OUTPUT_DIR / 'perturber_sensitivity_fpr_span'
        )
    )
    plot_normalized_residual_histograms(
        results_collection=collect_estimation_result_objects(
            OUTPUT_DIR/'perturber_sensitivity_fpr_span')
    )

    plot_short_arc_long_arc_differences(
        results_collection_long_arc=collect_estimation_result_objects(
            OUTPUT_DIR/'perturber_sensitivity_fpr_span'
        ),
        results_collection_short_arc=collect_estimation_result_objects(
            OUTPUT_DIR/'perturber_sensitivity_dr3_span'
        )
    )

    plt.show()


if __name__ == "__main__":
    # run_estimation_process(output_dir =Path.cwd() / 'output' / 'perturber_sensitivity_fpr_span2',
    #                        estimation_function = do_estimation)
    # results_collection = collect_estimation_result_objects(Path.cwd() / 'output'/'perturber_sensitivity_dr3_span')
    # run_prefit_process(Path.cwd()/'output'/'perturber_sensitivity_prefit',results_collection)
    plot_results()



