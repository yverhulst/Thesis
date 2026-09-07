import logging
import pickle
from functools import cache
from data.gaia import GaiaAstrometry, gaia_object_catalog, get_state_from_gaia_archive
from pathlib import Path
from data.damit import DamitModel
from data.jpl import load_diameter, sbdb_local
from simulations import EstimationInputs, EstimationResults
from tudatpy.interface import spice
import pandas as pd
from collections import defaultdict


archive_file_path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'
kernel_file_path = Path.cwd()/'data'/'ephemerides'/'de440.bsp'
catalog_file_path = Path.cwd()/'data'/'SsoSource'/'gaia_source_archive.parquet'

MAJOR_ORBIT_GROUPS = { # Keyed by major orbit group, values are the minor groups it contains
    'NEO': ['IEO', 'ATE', 'AMO', 'APO'],
    'MCA': ['MCA'],
    'Main-belt': ['IMB','MBA','OMB'],
    'Trojan': ['TJN'],
    'Outer Solar System': ['CEN', 'TNO']
}


@cache
def gaia_catalog() -> pd.DataFrame:
    """Gaia catalog with asteroid orbit data, loaded once and cached"""
    return gaia_object_catalog(catalog_file_path)


@cache
def gaia_table() -> pd.DataFrame:
    """Table attribute of gaia_catalog, indexed by MPC number and with the major orbit group added, cached"""
    minor_to_major = {minor: major for major, minors in MAJOR_ORBIT_GROUPS.items() for minor in minors}
    table = gaia_catalog().join(sbdb_local()['class'].rename('orbit_class'))

    return table.assign(major_orbit_group=table['orbit_class'].map(minor_to_major))


def get_orbit_group(mpc_number: int) -> str:
    """Retrieve the orbit group of an asteroid queried by MPC"""
    return gaia_table()['major_orbit_group'].get(mpc_number)



def collect_estimation_result_objects(output_dir: Path,) -> dict[int, dict[str, EstimationResults]]:
    """Collect the EstimationResults objects in a dict keyed by MPC number. It is assumed directories
    are named as <mpc_number>_<model_variation>. Removes entries which have fewer results in output_dir than the others"""
    # Try loading cached result
    cached_path = output_dir / 'results_batch.pkl'
    if cached_path.exists():
        with open(cached_path, 'rb') as f:
            results_batch = pickle.load(f)

    # Collect everything into one dict
    else:
        results_batch = defaultdict(dict)

        # Collect results
        for dir in output_dir.iterdir():
            if not dir.is_dir():
                continue

            mpc_number, model_variation = dir.name.split('_', maxsplit=1)
            results_object = EstimationResults.load(dir)

            results_batch[int(mpc_number)][str(model_variation)] = results_object

        # If an object has less results than the others, some estimation has failed, and it cant be used for comparisons
        number_of_model_variations = max(len(v) for v in results_batch.values())
        results_batch = {k: v for k, v in results_batch.items() if len(v) == number_of_model_variations}

        # Cache to pkl
        with open(cached_path, 'wb') as f:
            pickle.dump(results_batch, f)

    return results_batch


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
            gaia_astrometry = gaia_astrometry_all.copy()
            gaia_astrometry.apply_filters(exclude_poor_observations=False, mpc_numbers=mpc)

            # Initial state from the Gaia-derived orbit
            initial_time, initial_state = get_state_from_gaia_archive(
                mpc, catalog_file_path, frame_origin='SSB'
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
