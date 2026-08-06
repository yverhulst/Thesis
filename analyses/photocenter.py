import multiprocessing
from data.damit import DamitModel, find_best_models, MAP_DAMIT_TO_MPC
from simulations.estimation import Estimation
from simulations.config import EstimationConfig, DynamicsConfig
from simulations.asteroid_data import AsteroidData
from simulations.propagation import generate_reference_ephemeris_from_propagation
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry, GaiaAsteroids
from data.jpl import load_asteroid_diameter
from simulations.results import EstimationResults
from postprocessing.helpers import RAD2MAS
import matplotlib.pyplot as plt
import time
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


def get_damit_best_models(gaia_asteroids: GaiaAsteroids):
    """Load best models from DAMIT"""
    best_models = find_best_models()
    mpc_numbers = [MAP_DAMIT_TO_MPC[id_] for id_ in best_models.asteroid_id]

    # Filter out objects not in gaia catalog
    mpcs_in_catalog = np.unique(gaia_asteroids.table['number_mp'])
    model_ids = {mpc: model_id for mpc, model_id in zip(mpc_numbers, best_models.id) if mpc in mpcs_in_catalog}

    return model_ids

def get_astrometry_objects(mpc_numbers: list,
                           archive_file_path: Path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'):
    """Get astrometry objects for given mpc number of asteroids"""
    gaia_astro = GaiaAstrometry.load_from_local_archive(
        archive_file_path, mpc_numbers
    )

    # Each asteroid gets own astrometry object to be passed to estimation object
    astro_objects = {mpc: gaia_astro.copy_for_mpc(mpc) for mpc in gaia_astro.mpc_numbers}

    return astro_objects


def get_asteroid_data(mpc_numbers: list,
                      model_ids: dict,
                      gaia_asteroids: GaiaAsteroids) -> dict:
    """Pre-load all external asteroid data, so it is loaded once instead of per estimation"""
    astro_objects = get_astrometry_objects(mpc_numbers)
    reference_ephemerides = get_reference_ephemerides_from_gaia_orbits(mpc_numbers, gaia_asteroids)
    ellipsoid_parameters = get_ellipsoid_parameters_from_damit(model_ids)
    diameters = get_asteroid_diameters_from_jpl(mpc_numbers)
    data_objects = {}

    for mpc in mpc_numbers:
        data_objects[mpc] = AsteroidData(
            mpc_number=mpc,
            astrometry=astro_objects[mpc],
            reference_ephemeris=reference_ephemerides[mpc],
            diameter=diameters[mpc],
            **ellipsoid_parameters[mpc]
        )

    return data_objects


def get_reference_ephemerides_from_gaia_orbits(mpc_numbers: list, gaia_asteroids):
    """Get reference ephemerides for asteroids from Gaia-derived orbit data"""

    config = DynamicsConfig() # Default config used

    ref_ephemeris = {} # Keys are mpc numbers of asteroids, values are ephemeris as dicts

    for mpc in mpc_numbers:
        ref_epoch, ref_state = gaia_asteroids.get_state_for_mpc(mpc)
        ref_ephemeris[mpc] = generate_reference_ephemeris_from_propagation(
            config,
            mpc,
            ref_epoch,
            ref_state,
        )

    return ref_ephemeris

def get_asteroid_diameters_from_jpl(mpc_numbers: list):
    """Load asteroid diameters from JPL SBDB"""
    # Retrieve with sleep in between to avoid overloading server
    def retrieve_with_sleep(mpc, sleep_time):
        time.sleep(sleep_time)
        return load_asteroid_diameter(mpc)

    return {mpc: retrieve_with_sleep(mpc, 1) for mpc in mpc_numbers}


def get_ellipsoid_parameters_from_damit(model_ids: dict):
    """Load ellipsoid parameters from Damit"""
    ellipsoid_parameters = {}
    for mpc, model in model_ids.items():
        model = DamitModel(mpc_number=mpc, model_id=model)
        ellipsoid_parameters[mpc] = model.params()

    return ellipsoid_parameters


def plot_residual_histograms(
        output_dir: str | Path = Path.cwd() / 'output' / 'photocenter_analysis',
        bins: int = 10000,
):
    """Plot AL residual histograms and plot mean/stdeviation
    """
    output_dir = Path(output_dir)
    model_names = ('None', 'spherical', 'ellipsoidal')
    residuals_by_model = {name: [] for name in model_names}

    for result_dir in sorted(output_dir.iterdir()):

        model = result_dir.name.rsplit('_', maxsplit=1)[-1]
        result = EstimationResults.load(result_dir)
        residuals_al_ac = np.asarray(result.residuals_al_ac)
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
        ax.hist(residuals, bins=bins, color='tab:blue')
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
        ax.set_xlim(left = -10, right = 10)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Photocenter residual distributions', fontsize=14)
    fig.tight_layout()
    return fig, axes


if __name__ == "__main__":

    plot_residual_histograms()
    plt.show()
    # # Load Gaia reference orbit data
    # print('Loading orbit data from Gaia archive...')
    # archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    # gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)
    #
    # print('Selecting test cases...')
    # damit_models = get_damit_best_models(gaia_asteroids)
    # test_cases = list(damit_models.keys())
    # print(f'Test cases: {test_cases}')
    #
    # print('Fetching estimation input data...')
    # asteroid_data = get_asteroid_data(test_cases, damit_models, gaia_asteroids)
    #
    # inputs = []
    # for mpc in test_cases:
    #
    #     for photocenter_model in [None, 'spherical', 'ellipsoidal']:
    #         inputs += [(
    #             EstimationConfig(photocenter_model=photocenter_model),
    #             asteroid_data[mpc],
    #     )]
    #
    #
    # print(f'Number of estimations to run: {len(inputs)}')
    #
    # # Set up output directory
    # output_dir = Path.cwd() / 'output' / 'photocenter_analysis'
    # output_dir.mkdir(parents=True, exist_ok=True)
    # dir_not_empty = len([f for f in output_dir.iterdir()]) > 0
    # if dir_not_empty:
    #     raise RuntimeError('Output directory contains files')
    #
    # num_cores = multiprocessing.cpu_count() - 2
    #
    # print('Starting multiprocessing')
    # start_time = time.time()
    #
    # multiprocessing.set_start_method('spawn')
    # with multiprocessing.Pool(processes=num_cores) as pool:
    #
    #     for output in pool.imap_unordered(do_estimation, inputs):
    #
    #         if output is None:
    #             continue
    #
    #         results, file_name = output
    #
    #         results.save(output_dir / file_name)
    #
    # end_time = time.time()
    # print(f'Total elapsed time {end_time - start_time} seconds')
