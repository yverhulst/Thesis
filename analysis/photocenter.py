import multiprocessing
from data.damit import find_best_models, MAP_DAMIT_TO_MPC
from postprocessing.helpers import covariance_cart_to_kepler, state_cart_to_kepler
from simulations.config import EstimationConfig, PhotocenterModel
from pathlib import Path
from data.gaia import GaiaAsteroids
import seaborn as sns
import matplotlib.pyplot as plt
import time
from analysis.utils import (collect_estimation_input_objects,
                            get_sample_high_accuracy_data,
                            do_estimation_half_span,
                            do_estimation,
                            setup_worker_logging, collect_estimation_result_objects)
import numpy as np

sns.set_theme(context='paper', style='whitegrid')
FIG_SAVE_DIR = Path.cwd() / 'output'/'figures'/'photocenter_analysis'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path.cwd() / 'output'

def input_asteroids_and_models_best_damit():
    """Load best models from DAMIT"""
    best_models = find_best_models()
    mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in best_models.asteroid_id]

    model_ids = {mpc: model_id for mpc, model_id in zip(mpc_numbers, best_models.id)}

    return mpc_numbers, model_ids


def input_asteroids_and_models_best_gaia_data(
    gaia_asteroids: GaiaAsteroids, ):
    """Load input sample from Best (most accurate) Gaia asteroids"""
    # Select samples of accurate astrometry asteroids
    samples = get_sample_high_accuracy_data(number_per_class= 1000, gaia_asteroids=gaia_asteroids)

    # Find which ones are in DAMIT
    damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    damit_mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in damit_models.asteroid_id]

    mpc_numbers_with_models = list(set(samples) & set(damit_mpc_numbers))
    models = {mpc: id_ for mpc, id_ in zip(damit_mpc_numbers, damit_models.id) if mpc in mpc_numbers_with_models}

    return mpc_numbers_with_models, models

def input_asteroids_and_models_first_1000():
    """Get samples for asteroid numbered 1 to 1000, for which DAMIT model is available"""
    damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    damit_mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in damit_models.asteroid_id]

    mpc_numbers_with_models = list(set(range(1, 1000)) & set(damit_mpc_numbers))
    models = {mpc: id_ for mpc, id_ in zip(damit_mpc_numbers, damit_models.id) if mpc in mpc_numbers_with_models}

    return mpc_numbers_with_models, models


# def plot_residual_histograms_in_span_out_of_span(results_collection: dict):
#     """Plot in-span and out-of-span residuals
#     Results_collection contains the results for the pre-fit run with the short span states loaded"""
#     fig, ax = plt.subplots(3, 2, figsize=(6.3,5.5))
#
#     model_names = [model.name.lower() for model in PhotocenterModel]
#     residuals_in_span = {name: [] for name in model_names}
#     residuals_out_of_span = {name: [] for name in model_names}
#
#     for results_for_asteroid in results_collection.values():
#         if len(results_for_asteroid) != 3:
#             continue
#
#         for model_name in model_names:
#
#             results_object = results_for_asteroid[model_name]
#             residual_array = results_object.residuals_al_ac
#             epochs = residual_array[:,0]
#             span_split = results_object.config['estimation_epoch'] # This may not always be the case!
#             residuals_al_inspan = residual_array[epochs <= span_split, 1]
#             residuals_al_outspan = residual_array[epochs > span_split, 1]
#
#             residuals_in_span[model_name].append(residuals_al_inspan)
#             residuals_out_of_span[model_name].append(residuals_al_outspan)
#
#     for i, model in enumerate(model_names):
#         plot_along_scan_residual_histogram(
#             np.concatenate(residuals_in_span[model]),
#             ax=ax[i, 0])
#         plot_along_scan_residual_histogram(
#             np.concatenate(residuals_out_of_span[model]),
#         ax=ax[i, 1])


def plot_photocenter_offset_magnitudes(results_collection: dict,
                                       fig_save_dir: Path | None = FIG_SAVE_DIR):
    """Plot the magnitudes of the spherical and ellipsoidal photocenter offset corrections"""
    magnitudes_to_plot = [[],[]]
    fig, ax = plt.subplots(figsize=(4,2.5), constrained_layout=True)

    for mpc_number, results_for_asteroid in results_collection.items():

        if len(results_for_asteroid) != 3: # If incomplete estimations
            continue

        for i,model in enumerate([PhotocenterModel.SPHERICAL, PhotocenterModel.ELLIPSOIDAL]):

            results = results_for_asteroid[model.name.lower()]
            astrometry_table = results.astrometry_table
            ra_corr = astrometry_table['photocenter_corr_ra']
            dec_corr = astrometry_table['photocenter_corr_dec']
            cos_dec = np.cos(astrometry_table['dec'])
            total_corr = np.sqrt((ra_corr * cos_dec) **2 + dec_corr**2)

            magnitudes_to_plot[i].append(total_corr)

    RAD2MAS = 206264.8 * 1000
    spherical_corrections = np.concatenate(magnitudes_to_plot[0]) * RAD2MAS
    ellipsoidal_corrections = np.concatenate(magnitudes_to_plot[1]) * RAD2MAS
    ax.axline((0,0), slope=1, color='red', linestyle='--',alpha=0.5)
    ax.scatter(spherical_corrections, ellipsoidal_corrections, s=5, rasterized=True)
    ax.set_xlabel('Spherical correction (mas)')
    ax.set_ylabel('Ellipsoidal correction (mas)')
    ax.set_aspect('equal')

    if fig_save_dir is not None:
        fig.savefig(fig_save_dir / 'correction_magnitudes.pdf', dpi=300, bbox_inches='tight')


def plot_short_arc_long_arc_differences(results_collection_short_arc: dict,
                                        results_collection_long_arc: dict,):
    """Plot difference between short and long arc solutions normalized by short arc uncertainty"""
    fig,ax = plt.subplots(figsize=(4,2.5), constrained_layout=True)

    mpc_with_short_arc = set(results_collection_short_arc.keys())
    mpc_with_long_arc = set(results_collection_long_arc.keys())
    common_mpc_numbers = list(mpc_with_long_arc & mpc_with_short_arc)

    normalized_a_diff_to_plot = [[],[],[],[]]

    for mpc_number in common_mpc_numbers:

        results_short_arc_per_model = results_collection_short_arc[mpc_number]
        results_long_arc_per_model = results_collection_long_arc[mpc_number]
        if len(results_short_arc_per_model) != 3:
            continue
        if sorted(list(results_short_arc_per_model.keys())) != sorted(list(results_long_arc_per_model.keys())):
            continue

        # Collect results per model
        for i, model in enumerate(PhotocenterModel):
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

    for i,model in enumerate(PhotocenterModel):
        normalized_a_diff_ = np.array(normalized_a_diff_to_plot[i])
        normalized_a_diff_ = normalized_a_diff_[~np.isnan(normalized_a_diff_)]
        normalized_a_diff_ = normalized_a_diff_[normalized_a_diff_ < 6]
        ax.hist(normalized_a_diff_,
                   label=model.name.lower(),
                   histtype='step',
                   bins='auto',
                   density=True)


    # Plot normal distribution
    x = np.linspace(-10, 10, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x ** 2)

    ax.plot(x, pdf, label='N(0,1)', linestyle='--', color='red')
    ax.legend(fontsize='x-small')
    ax.set_xlim(left=-6,right=6)
    ax.set_xlabel(r'$(a_{short} - a_{long}) / \sigma_{a,short}$')
    ax.set_ylabel('Probability density')

def run_analysis(output_dir: Path,
                 estimation_function):
    """Run the multiprocessing analysis"""
    # Set up output directory
    assert output_dir != Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=False)

    print('Loading orbit data from Gaia archive...')
    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)

    print('Selecting test cases...')

    test_cases, damit_models = input_asteroids_and_models_first_1000()
    print(f'N.o. test cases: {len(test_cases)}')

    print('Fetching estimation input data...')
    estimation_inputs_dict = collect_estimation_input_objects(
        test_cases,
        gaia_asteroids,
        load_shape_models=damit_models
    )

    inputs = []
    for mpc in test_cases:

        for photocenter_model in PhotocenterModel:
            inputs += [(
                EstimationConfig(photocenter_model=photocenter_model),
                estimation_inputs_dict[mpc],
            )]

    print(f'Number of estimations to run: {len(inputs)}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()
    counter = 0
    multiprocessing.set_start_method('spawn')
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(estimation_function, inputs):

            if output is None: # Estimation failed
                continue

            model_name = output.config['photocenter_model'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)
            print(counter)
            counter += 1

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')


def plot_results():

    #plot_residual_histograms('output/photocenter_analysis', only_accepted=False)
    # results_collection_long_arc = collect_estimation_result_objects(
    #     Path.cwd() / 'output' / 'photocenter_fpr_span_first_1000',
    # )
    # results_collection_short_arc = collect_estimation_result_objects(
    #     Path.cwd() / 'output' / 'photocenter_dr3_span_first_1000',
    # )
    results_collection = collect_estimation_result_objects(
        Path.cwd()/'output'/'photocenter_fpr_span_first_1000'
    )
    plot_photocenter_offset_magnitudes(results_collection)
    #plot_short_arc_long_arc_differences(results_collection_short_arc, results_collection_long_arc)
    #plot_in_span_out_of_span_residuals(Path('output/photocenter_analysis_half_span'))
    plt.show()


if __name__ == "__main__":
    # output_dir = Path.cwd() / 'output' / 'photocenter_dr3_span_first_1000'
    # run_analysis(output_dir, do_estimation_half_span)
    plot_results()
