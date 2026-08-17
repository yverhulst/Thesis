"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from tudatpy.data.gaia import GaiaAsteroids
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler
from postprocessing.plotters import prettify_plots
import time
from simulations import (EstimationConfig,
                         SmallBodyPerturbations,
                         SmallBodyEphemerisType, DynamicsConfig, EstimationResults)
from analyses.utils import setup_worker_logging, get_sample_high_accuracy_data, \
    collect_estimation_input_objects, do_estimation, collect_estimation_result_objects
import multiprocessing
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT
import matplotlib as mpl

prettify_plots()


def plot_state_deviation_wrt_formal_errors(results_collection: dict,
                                           gaia_asteroids: GaiaAsteroids,
                                           fig_save_dir: Path  |None = None,):
    """Plot semi-major axis difference vs sigma_a per model comparison, coloured by orbit class.
    GaiaAsteroids needed to get orbit class"""
    asteroid_table = gaia_asteroids.table
    fig1, ax1 = plt.subplots(1,3, sharey=True) # Semi major axis deviations
    fig2, ax2 = plt.subplots(1,3, sharey=True) # Full state deviations
    colors = mpl.color_sequences['tab20']
    orbit_classes = ['Atira', 'Aten', 'Apollo', 'Amor', 'MCA',
                  'IMB', 'MB', 'OMB', 'Trojan', 'Centaur', 'TNO']
    color_dict = dict(zip(orbit_classes, colors))

    all_mpc_numbers = np.asarray(list(results_collection.keys()), dtype=int)
    asteroid_table_rows = asteroid_table[asteroid_table['number_mp'].isin(all_mpc_numbers)]

    # Collect results by orbit class for plotting calls
    for orbit_class, orbit_class_asteroids in asteroid_table_rows.groupby('orbit_class'):

        a_diff_to_plot = [[],[],[]]
        sigma_a_to_plot = [[],[],[]]
        a_to_plot = [[],[],[]]
        mahalanobis_to_plot = [[],[],[]]

        for mpc_number in orbit_class_asteroids['number_mp']:

            results_for_asteroid = results_collection[mpc_number]
            orbit_elements_list = []
            orbit_elements_covariance_list = []
            # Collect results per model
            for model in SmallBodyPerturbations:
                model_name = model.name.lower()
                results = results_for_asteroid[model_name]
                state = results.estimated_parameters
                parameter_covariance = results.parameter_covariance
                epoch = results.config['estimation_epoch']

                orbit_elements_list.append(state_cart_to_kepler(state, epoch, ecliptic_frame=True))
                orbit_elements_covariance_list.append(covariance_cart_to_kepler(parameter_covariance, state, epoch))
            # Compute state deviations
            for i in range(3):
                a = orbit_elements_list[i][0]
                orbit_element_diff = orbit_elements_list[i + 1] - orbit_elements_list[i]
                a_diff = orbit_element_diff[0]
                orbit_element_cov = orbit_elements_covariance_list[i]
                sigma_a = np.sqrt(orbit_element_cov[0, 0])
                mahalanobis = np.sqrt(orbit_element_diff.T @ np.linalg.inv(orbit_element_cov) @ orbit_element_diff)

                a_diff_to_plot[i].append(a_diff)
                sigma_a_to_plot[i].append(sigma_a)
                a_to_plot[i].append(a / ASTRONOMICAL_UNIT)
                mahalanobis_to_plot[i].append(mahalanobis)

        # Plot results for this orbit class
        for i in range(3):
            ax1[i].scatter(sigma_a_to_plot[i],
                           a_diff_to_plot[i],
                           label=orbit_class,
                           color=color_dict[orbit_class],
                           s=10)
            ax2[i].scatter(a_to_plot[i],
                           mahalanobis_to_plot[i],
                           label=orbit_class,
                           color=color_dict[orbit_class],
                           s=10)

    # Plot thresholds
    for i in range(3):
        ax1[i].axline((0,0), slope=1, color='red', linestyle='--', label=r'$\sigma_a = a$')
        ax2[i].axhline(y=3, color='red', linestyle='--', label='MHD = 3')

    plot_titles = ['16 MBA | None', '373 A | 16 MBA', '373 A+R | 373 A']
    for ax in [ax1, ax2]:
        for i in range(3):
            ax[i].set_title(plot_titles[i])

    for i in range(3):
        ax1[i].set_xscale('log')
        ax1[i].set_yscale('log')
        ax2[i].set_yscale('log')
        ax1[i].set_aspect('equal')

    fig1.supxlabel(r'$\sigma_a$ (m)')
    fig1.supylabel(r'$\Delta_a$ (m)')
    fig2.supxlabel(r'$a$ (AU)')
    fig2.supylabel(r'Mahalanobis distance')

    handles, labels = ax1[0].get_legend_handles_labels()

    for fig in [fig1, fig2]:
        fig.legend(handles, labels,loc='outside upper center', ncol=len(labels) // 2 + 1, fontsize='small')

    if fig_save_dir is not None:
        for fig, file_name in [(fig1,'sma_deviations.pdf'), (fig2, 'mahalanobis_offsets.pdf')]:
            fig.savefig(fig_save_dir / file_name)


def run_analysis():
    """Code to generate results"""
    # Set up output directory
    output_dir = Path.cwd() / 'output' / 'perturber_sensitivity_nominal'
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

    print(f'Number of estimations to run: {len(inputs)}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(do_estimation, inputs):

            if output is None:
                continue

            model_name = output.config['dynamics']['small_body_perturbations'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')

def plot_results():
    """Code to plot results"""
    results_collection = collect_estimation_result_objects(Path.cwd() / 'output' / 'perturber_sensitivity')
    gaia_asteroid_archive = GaiaAsteroids.load_from_local_archive(
        Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    )
    plot_state_deviation_wrt_formal_errors(
        results_collection, gaia_asteroid_archive,
    )
    plt.show()

if __name__ == "__main__":
   # run_analysis()
    plot_results()




