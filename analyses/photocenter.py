import multiprocessing
from data.damit import DamitModel, find_best_models, MAP_DAMIT_TO_MPC
from simulations.estimation import Estimation
from simulations.config import EstimationConfig, DynamicsConfig
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry, GaiaAsteroids
from simulations.results import EstimationResults
from postprocessing.plotters import plot_residual_histogram
import matplotlib.pyplot as plt
import time
from analyses.utils import (collect_estimation_input_objects,
                            get_sample_high_accuracy_data,
                            do_estimation_half_span,
                            do_estimation,
                            setup_worker_logging)
import numpy as np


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
    samples = get_sample_high_accuracy_data(number = 1000,gaia_asteroids=gaia_asteroids)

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


def plot_residual_histograms(
        output_dir: str | Path = Path.cwd() / 'output' / 'photocenter_analysis',
        bins: int = 200,
        residual_range: tuple[float, float] = (-10, 10),
        only_accepted: bool = False,
):
    """Plot AL residual histograms and plot mean/stdeviation

    Parameters
    ----------
    output_dir : str | Path
        Directory with the saved estimation results
    bins : int
        Number of histogram bins, spread over residual_range
    residual_range : tuple[float, float]
        Residual range (mas) that is binned and shown on the x-axis
    only_accepted : bool
        Only use observations that survived outlier rejection
    """
    output_dir = Path(output_dir)
    model_names = ('None', 'spherical', 'ellipsoidal')
    residuals_by_model = {name: [] for name in model_names}
    flags_by_model = {name: [] for name in model_names}

    for result_dir in sorted(output_dir.iterdir()):
        if not result_dir.is_dir():
            continue

        model = result_dir.name.rsplit('_', maxsplit=1)[-1]
        result = EstimationResults.load(result_dir)
        # Store AL components
        residuals_by_model[model].append(np.asarray(result.residuals_al_ac)[:, 1])
        flags_by_model[model].append(np.asarray(result.outlier_rejection_flags, dtype=bool))

    fig, axes = plt.subplots(
        nrows=len(model_names),
        ncols=1,
        figsize=(8, 12),
        squeeze=False,
    )

    for row, model in enumerate(model_names):
        plot_residual_histogram(
            np.concatenate(residuals_by_model[model]),
            outlier_rejection_flags=np.concatenate(flags_by_model[model]) if only_accepted else None,
            bins=bins,
            residual_range=residual_range,
            title=f'{model} — AL',
            ax=axes[row, 0],
        )

    title = 'Photocenter residual distributions'
    if only_accepted:
        title += ' (accepted observations only)'
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig, axes


def plot_in_span_out_of_span_residuals(
        output_dir,
        bins: int = 200,
        residual_range: tuple[float, float] = (-10, 10),
):
    """Function to plot residual histogram of residuals in-span (included in estimation) and residuals out-of-span
    (not included in estimation)"""
    output_dir = Path(output_dir)
    model_names = ('None', 'spherical', 'ellipsoidal')
    residuals_in_span_by_model = {name: [] for name in model_names}
    residuals_out_of_span_by_model = {name: [] for name in model_names}

    for result_dir in sorted(output_dir.iterdir()):
        if not result_dir.is_dir():
            continue

        model = result_dir.name.rsplit('_', maxsplit=1)[-1]
        result = EstimationResults.load(result_dir)
        residuals = result.residuals_al_ac

        span_split = result.metadata['estimation_epoch'] # This is set as the halfway point in the observation arc

        # Store AL components
        residuals_in_span_by_model[model].append(
            residuals[residuals[:,0] < span_split, 1]
        )
        residuals_out_of_span_by_model[model].append(
            residuals[residuals[:,0] > span_split, 1]
        )

    fig, axes = plt.subplots(
        nrows=len(model_names),
        ncols=2,
        figsize=(8, 12),
        squeeze=False,
    )

    for row, model in enumerate(model_names):
        plot_residual_histogram(
            np.concatenate(residuals_in_span_by_model[model]),
            bins=bins,
            residual_range=residual_range,
            title=f'{model} — AL',
            ax=axes[row, 0],
        )
        plot_residual_histogram(
            np.concatenate(residuals_out_of_span_by_model[model]),
            bins=bins,
            residual_range=residual_range,
            title=f'{model} -- AL',
            ax=axes[row, 1],
        )

    title = 'Photocenter residual distributions in and out of span'

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig, axes

def run_analysis():
    """Run the multiprocessing analysis"""
    # Set up output directory
    output_dir = Path.cwd() / 'output' / 'photocenter_analysis_half_span_'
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

        for photocenter_model in [None, 'spherical', 'ellipsoidal']:
            inputs += [(
                EstimationConfig(photocenter_model=photocenter_model),
                estimation_inputs_dict[mpc],
            )]

    print(f'Number of estimations to run: {len(inputs)}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(do_estimation_half_span, inputs):

            if output is None:
                continue

            file_name = str(output.metadata['mpc_number']) + '_' + str(output.config['photocenter_model'])

            output.save(output_dir / file_name)

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')


def plot_results():

    #plot_residual_histograms('output/photocenter_analysis_1000', only_accepted=False)
    plot_in_span_out_of_span_residuals(Path('output/photocenter_analysis_half_span'))
    plt.show()


if __name__ == "__main__":

    run_analysis()
    # plot_results()
