import multiprocessing
from data.damit import DamitModel, find_best_models, MAP_DAMIT_TO_MPC
from simulations.estimation import Estimation
from simulations.config import EstimationConfig, DynamicsConfig
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry, GaiaAsteroids
from simulations.results import EstimationResults
from postprocessing.helpers import RAD2MAS
import matplotlib.pyplot as plt
import time
from analyses.utils import collect_asteroid_data_objects, get_sample_high_accuracy_data
import numpy as np

def do_estimation(inputs):
    """Main function to run estimation"""
    try:
        config, asteroid = inputs
        estimation = Estimation(config, asteroid)
        results = estimation.run_estimation()
        file_name = f'{asteroid.mpc_number}_{config.photocenter_model}'

    except RuntimeError:
        return None

    return results, file_name


def get_damit_best_models():
    """Load best models from DAMIT"""
    best_models = find_best_models()
    mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in best_models.asteroid_id]

    model_ids = {mpc: model_id for mpc, model_id in zip(mpc_numbers, best_models.id)}

    return mpc_numbers, model_ids


def get_test_cases_random_sample(
    gaia_asteroids: GaiaAsteroids, ):
    """Use a random sample of asteroids instead of the best DAMIT models"""
    # Select samples of accurate astrometry asteroids
    samples = get_sample_high_accuracy_data(number = 1000,gaia_asteroids=gaia_asteroids)

    # Find which ones are in DAMIT
    damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    damit_mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in damit_models.asteroid_id]

    mpc_numbers_with_models = list(set(samples) & set(damit_mpc_numbers))
    models = {mpc: id_ for mpc, id_ in zip(damit_mpc_numbers, damit_models.id) if mpc in mpc_numbers_with_models}

    return mpc_numbers_with_models, models

def get_test_cases_first_1000():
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

    for result_dir in sorted(output_dir.iterdir()):
        if not result_dir.is_dir():
            continue

        model = result_dir.name.rsplit('_', maxsplit=1)[-1]
        result = EstimationResults.load(result_dir)
        residuals_al_ac = np.asarray(result.residuals_al_ac)
        if only_accepted:
            residuals_al_ac = residuals_al_ac[np.asarray(result.outlier_rejection_flags, dtype=bool)]
        # Store AL components
        residuals_by_model[model].append(residuals_al_ac[:, 1] * RAD2MAS)

    residuals_by_model = {
        model: np.concatenate(residuals)
        for model, residuals in residuals_by_model.items()
    }

    fig, axes = plt.subplots(
        nrows=len(model_names),
        ncols=1,
        figsize=(8, 12),
        squeeze=False,
    )

    for row, model in enumerate(model_names):
        ax = axes[row, 0]
        residuals = residuals_by_model[model]
        ax.hist(residuals, bins=bins, range=residual_range, color='tab:blue')
        ax.text(
            0.97,
            0.97,
            f'Mean: {np.mean(residuals):.3f} mas\n'
            f'Std: {np.std(residuals):.3f} mas',
            transform=ax.transAxes,
            ha='right',
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        )

        ax.set_title(f'{model} — AL')
        ax.set_xlabel('Residual (mas)')
        ax.set_ylabel('Count')
        ax.set_xlim(residual_range)
        ax.grid(axis='y', alpha=0.3)

    title = 'Photocenter residual distributions'
    if only_accepted:
        title += ' (accepted observations only)'
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig, axes


if __name__ == "__main__":

    # plot_residual_histograms('output/photocenter_analysis_1000', only_accepted=False)
    # plt.show()
    #Load Gaia reference orbit data

    # Set up output directory
    output_dir = Path.cwd() / 'output' / 'photocenter_analysis_10000'
    output_dir.mkdir(parents=True, exist_ok=True)
    dir_not_empty = len([f for f in output_dir.iterdir()]) > 0
    if dir_not_empty:
        raise RuntimeError('Output directory contains files')

    print('Loading orbit data from Gaia archive...')
    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)

    print('Selecting test cases...')
    # damit_models = get_damit_best_models(gaia_asteroids)
    # test_cases = list(damit_models.keys())
    # test_cases, damit_models = get_test_cases_random_sample(gaia_asteroids)
    test_cases, damit_models = get_test_cases_first_1000()
    print(f'N.o. test cases: {len(test_cases)}')

    print('Fetching estimation input data...')
    asteroid_data = collect_asteroid_data_objects(
        test_cases,
        gaia_asteroids,
        load_shape_models=damit_models
    )

    inputs = []
    for mpc in test_cases:

        for photocenter_model in [None, 'spherical', 'ellipsoidal']:
            inputs += [(
                EstimationConfig(photocenter_model=photocenter_model),
                asteroid_data[mpc],
        )]


    print(f'Number of estimations to run: {len(inputs)}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    with multiprocessing.Pool(processes=num_cores) as pool:

        for output in pool.imap_unordered(do_estimation, inputs):

            if output is None:
                continue

            results, file_name = output

            results.save(output_dir / file_name)

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')
