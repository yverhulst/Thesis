import logging
import pickle
from functools import cache
from data.gaia import GaiaAsteroids, GaiaAstrometry
from pathlib import Path
from data.damit import DamitModel
from data.jpl import load_diameter
from simulations import EstimationInputs, EstimationResults
from tudatpy.interface import spice
import pandas as pd
from collections import defaultdict


archive_file_path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'
kernel_file_path = Path.cwd()/'data'/'ephemerides'/'de440.bsp'
catalog_file_path = Path.cwd()/'data'/'SsoSource'/'gaia_source.parquet'

MAJOR_ORBIT_GROUPS = { # Keyed by major orbit group, values are the minor groups it contains
    'NEO': ['Atira', 'Aten', 'Amor', 'Apollo'],
    'MCA': ['MCA'],
    'Main-belt': ['IMB','MB','OMB'],
    'Trojan': ['Trojan'],
    'Outer Solar System': ['Centaur', 'TNO']
}


@cache
def gaia_catalog() -> GaiaAsteroids:
    """Gaia catalog with asteroid orbit data, loaded once and cached"""
    return GaiaAsteroids.load_from_local_archive(catalog_file_path)


@cache
def gaia_table() -> pd.DataFrame:
    """Table attribute of gaia_catalog, indexed by MPC number and with the major orbit group added, cached"""
    minor_to_major = {minor: major for major, minors in MAJOR_ORBIT_GROUPS.items() for minor in minors}
    table = gaia_catalog().table.set_index('number_mp')

    return table.assign(major_orbit_group=table['orbit_class'].map(minor_to_major))


def get_orbit_group(mpc_number: int) -> str:
    """Retrieve the orbit group of an asteroid queried by MPC"""
    return gaia_table()['major_orbit_group'].get(mpc_number)



def collect_estimation_result_objects(output_dir: Path,
                                      number_of_model_variations: int | None = None,
                                      to_pickle: bool = False) -> dict[int, dict[str, EstimationResults]]:
    """Collect the EstimationResults objects in a dict keyed by MPC number. It is assumed directories
    are named as <mpc_number>_<model_variation>"""
    results_batch = defaultdict(dict)

    # Collect results
    for dir in output_dir.iterdir():
        if not dir.is_dir():
            continue

        dir_name = dir.name
        mpc_number, model_variation = dir_name.split('_', maxsplit=1)
        results_object = EstimationResults.load(dir)

        results_batch[int(mpc_number)][str(model_variation)] = results_object

    # Remove asteroids which have missing runs (e.g. failed estimation), as they can't be used for comparison
    if number_of_model_variations:
        results_batch = {k: v for k, v in results_batch.items() if len(v) == number_of_model_variations}

    if to_pickle:
        (output_dir / 'results_batch.pkl').write_bytes(pickle.dumps(results_batch))

    return dict(results_batch)


def load_results_batch(output_dir: Path) -> dict[int, dict[str, EstimationResults]]:
    """Load a results batch that was pickled by collect_estimation_result_objects"""
    return pickle.loads((output_dir / 'results_batch.pkl').read_bytes())


def collect_estimation_input_objects(
        mpc_numbers: list,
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
    load_shape_models : dict
        dict as {mpc: model_id} to load ellipsoid parameters into the asteroid data

    Returns
    -------
    dict
    """
    spice.load_kernel(str(kernel_file_path)) # To convert states to heliocentric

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
            initial_time, initial_state = gaia_catalog().get_state_for_mpc(mpc)
            initial_state = initial_state + spice.get_body_cartesian_state_at_epoch(
                'Sun', 'SSB', 'J2000', 'NONE', initial_time # Translate to barycentric
            )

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



def setup_worker_logging(log_file: Path):
    """Pool initializer, makes each worker write its log messages to the given file"""
    logging.basicConfig(
        filename=log_file,
        level=logging.ERROR,
        format='%(asctime)s [pid %(process)d] %(message)s',
    )
