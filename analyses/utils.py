import logging
import numpy as np
from tudatpy.data.gaia import GaiaAsteroids, GaiaAstrometry
from pathlib import Path
from data.damit import DamitModel
from data.jpl import load_diameter
from simulations import EstimationInputs, EstimationResults
import matplotlib.pyplot as plt
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.interface import spice
from dataclasses import replace
from simulations.estimation import Estimation

archive_file_path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'
kernel_file_path = Path.cwd()/'data'/'ephemerides'/'de440.bsp'


def heliocentric_to_barycentric(epoch: float,
                                state: np.ndarray) -> np.ndarray:
    """Shift a heliocentric state vector (J2000), as given by the Gaia archive, to the barycentric frame

    Parameters
    ----------
    epoch : float
        Epoch of the state vector (s since J2000 TDB)
    state : np.ndarray
        State vector (heliocentric J2000)

    Returns
    -------
    np.ndarray
        State vector (barycentric J2000)
    """
    spice.load_kernel(str(kernel_file_path))
    sun_state_vector = spice.get_body_cartesian_state_at_epoch(
        'Sun', 'SSB', 'J2000', 'NONE', epoch
    )
    return state + sun_state_vector


def collect_estimation_result_objects(output_dir: Path) -> dict:
    """Collect the EstimationResults objects in a dict keyed by MPC number"""
    results_collection = {}

    for dir in output_dir.iterdir():
        if not dir.is_dir():
            continue

        dir_name = dir.name
        mpc_number, estimation_type = dir_name.split('_', maxsplit=1)
        results_object = EstimationResults.load(dir)

        results_for_asteroid = results_collection.get(int(mpc_number), {})
        results_for_asteroid[estimation_type] = results_object
        results_collection[int(mpc_number)] = results_for_asteroid

    return results_collection


def collect_estimation_input_objects(
        mpc_numbers: list,
        gaia_asteroids: GaiaAsteroids,
        load_shape_models: dict | None = None,
):
    """
    For some list of MPC numbers collect all input objects and store in a dict. This is done so that initial states
    and astrometry can be loaded up front and passed to each estimation input, instead of loading them from scratch
    every time.

    Parameters
    ----------
    mpc_numbers : list
        MPC numbers of asteroids
    gaia_asteroids : GaiaAsteroids
        GaiaAsteroids object with all data loaded
    load_shape_models : dict
        dict as {mpc: model_id} to load ellipsoid parameters into the asteroid data

    Returns
    -------
    dict
    """
    # Gaia astrometry load upfront
    gaia_astrometry_all = GaiaAstrometry.load_from_local_archive(
        archive_file_path, mpc_numbers
    )

    inputs_collection = {} # Keys are MPC, value is EstimationInput object
    for mpc in mpc_numbers.copy():

        try:
            # Gaia astrometry
            gaia_astrometry = gaia_astrometry_all.copy_for_mpc(mpc)

            # Initial state from the Gaia-derived orbit
            initial_time, initial_state = gaia_asteroids.get_state_for_mpc(mpc)
            initial_state = heliocentric_to_barycentric(initial_time, initial_state)

            # Diameter from JPL
            diameter = load_diameter(mpc)

            # Ellipsoid data
            if load_shape_models:
                model_id = load_shape_models[mpc]
                ellipsoid_params = DamitModel(mpc, model_id=model_id, diameter=diameter).params()
            else:
                ellipsoid_params = {}

            inputs = EstimationInputs(
                mpc_number=mpc,
                astrometry=gaia_astrometry,
                initial_state=initial_state,
                initial_time=initial_time,
                diameter=diameter,
                **ellipsoid_params
            )
            inputs_collection[mpc] = inputs

        except Exception as e:
            print(f'Could not load data for {mpc}, removing. Reason: {e}')
            mpc_numbers.remove(mpc)

    return inputs_collection



def get_sample_high_accuracy_data(number_per_class: int,
                                  gaia_asteroids: GaiaAsteroids,
                                  show_scatter=False) -> list[int]:
    """From each major orbit class, choose N asteroids that have a \sigma_a / a below the median of that class.
    This randomly selects a sample of asteroids which have the most accurate orbit data in the catalog. Returns
    a list of MPC numbers"""
    # Load in gaia-derived orbit data
    all_data = gaia_asteroids.table

    # Compute orbit accuracy metric
    all_data = all_data.assign(
        a=lambda x: np.vstack(x['orbital_elements'])[:,0]
    )
    all_data = all_data.assign(
        sigma_a = lambda x: np.sqrt(
            np.vstack(x['orbital_elements_var_covar_matrix'])[::6, 0]
        )
    )
    all_data = all_data.assign( # Measure for accuracy (how constrained an orbit is)
        orbit_accuracy=lambda x: x.sigma_a / x.a
    )
    all_data = all_data.dropna()

    test_cases = [] # MPC numbers of selected test-case asteroids
    rng = np.random.default_rng(42)

    for orbit_class, data in all_data.groupby('orbit_class'):
        if orbit_class == 'unknown':
            continue # Skip asteroids which don't belong in any orbit class

        threshold = np.median(data['orbit_accuracy'])
        candidate_mpc_numbers = data.loc[data['orbit_accuracy'] <= threshold, 'number_mp'].to_numpy()
        number_per_class_ = min(number_per_class, len(candidate_mpc_numbers))

        test_cases += list(rng.choice(candidate_mpc_numbers, size=number_per_class_, replace=False))

    if show_scatter:
        fig, ax = plt.subplots()
        test_case_data = all_data[all_data['number_mp'].isin(test_cases)]
        ax.scatter(all_data['a'] / ASTRONOMICAL_UNIT, all_data['orbit_accuracy'], label='Gaia FPR data', s=30)
        ax.scatter(test_case_data['a'] / ASTRONOMICAL_UNIT, test_case_data['orbit_accuracy'], label='Test cases', s=30)
        ax.set_yscale('log')
        ax.set_xlabel('a (au)')
        ax.set_ylabel(r'$\sigma_a$/$a$')
        ax.legend()
        plt.show()

    return test_cases


def setup_worker_logging(log_file: Path):
    """Pool initializer, makes each worker write its log messages to the given file"""
    logging.basicConfig(
        filename=log_file,
        level=logging.ERROR,
        format='%(asctime)s [pid %(process)d] %(message)s',
    )


def do_estimation(inputs):
    """Function to pass to workers
    Does a regular estimation using the provided inputs and configuration. Returns the EstimationResults object
    """
    try:
        config, asteroid = inputs
        estimation = Estimation(config, asteroid)
        results = estimation.run_estimation(raise_on_non_converged_estimation=True)

    except Exception as e:
        logging.exception(f'Estimation failed for {inputs[1].mpc_number}: {e}')
        return None

    return results


def do_estimation_half_span(inputs):
    """Function to pass to workers
    Adjusts the observation arc in the config to do the estimation only over the first half of the original span.
    Then, the result from the half-arc estimation is used to compute residuals over the full arc, where the second half
    of the arc will be out-of-sample residuals"""

    try:
        config, est_inputs = inputs

        # First we do the estimation over half the observation arc. We need to adjust the arc in the configs
        observation_end = (config.observation_start + config.observation_end) / 2
        estimation_epoch = (config.observation_start + observation_end) / 2
        config_half_span = replace(config, observation_end=observation_end, estimation_epoch=estimation_epoch)

        estimation_half_span = Estimation(config_half_span, est_inputs)
        results_half_span = estimation_half_span.run_estimation(raise_on_non_converged_estimation=True)
        initial_epoch, initial_state = config_half_span.estimation_epoch, results_half_span.estimated_parameters

        # Take the estimated state from the half-arc estimation, and use as inputs for the full arc estimation
        # The inputs must be adjusted for the new initial state, and we do only one iteration (no estimation)
        config_full_span_one_iter = replace(config, maximum_iterations=1)
        est_inputs_full_span_one_iter = replace(est_inputs, initial_time=initial_epoch, initial_state=initial_state)
        estimation_full = Estimation(config_full_span_one_iter, est_inputs_full_span_one_iter)
        results_full_span = estimation_full.run_estimation()


    except Exception as e:
        logging.exception(f'Estimation failed for {inputs[1].mpc_number}: {e}')
        return None

    return results_full_span


