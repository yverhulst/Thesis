import logging
import pickle
from functools import cache

import numpy as np
from tudatpy.astro.element_conversion import cartesian_to_keplerian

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
def gaia_table() -> pd.DataFrame:
    """Load Gaia object table and save in cache for faster loading.
    Also adds orbit elements (heliocentric J2000), converted from state vector + diameter from SBDB +
    constrained-ness factor sigma_a / a"""
    #Load complete table
    table = gaia_object_catalog(catalog_file_path)

    # Add diameter from SBDB
    table['diameter'] = table['number_mp'].map(
        lambda n: load_diameter(n, magnitude_fallback=True) # in meter. Use fallback if no diameter available
    )

    table = table.assign( # Diameter groups
        diameter_group=pd.cut(
            table['diameter'],
            bins=[0, 25000, 50000, 75000, 100000, 1000000], # Meter
            labels=['0-25 KM', '25-50 KM', '50-75 KM', '75-100 KM', '100+ KM'],
        )
    )

    # Add constrained-ness factor from Gaia data
    orbit_elements = table['h_state_vector'].map(
        lambda state: cartesian_to_keplerian(state, 1.32712440042e20))
    a = orbit_elements.map(
        lambda x: x[0]
    )
    sigma_a = table['orbital_elements_var_covar_matrix'].map(
        lambda x: np.sqrt(x[0, 0])
    )
    table = table.assign(constr=sigma_a / a)
    table = table.assign(orbit_elements=orbit_elements)

    # Add JPL SBDB orbit class and major classes
    table = table.join(sbdb_local()[['class']])  # Joined on index
    minor_to_major = {minor: major for major, minors in MAJOR_ORBIT_GROUPS.items() for minor in minors}
    table = table.assign(major_class=table['class'].map(minor_to_major))

    return table.dropna()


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
    Collect EstimationInputs objects and store in dict keyed by MPC number. (to prevent duplicate loading for every
    estimation, and RAM overloads)

    Parameters
    ----------
    mpc_numbers : list
        MPC numbers of asteroids
    load_shape_models : dict
        dict as {mpc: model_id} to load ellipsoid parameters into the asteroid data. Always uses the JPL diameter
        instead of the Damit size!!

    Returns
    -------
    dict
        Input collection keyed by MPC number
    """
    spice.load_kernel(str(kernel_file_path)) # To convert states to barycentric

    inputs_collection = {} # Keys are MPC, value is EstimationInput object
    for mpc in mpc_numbers:

        try:
            # Gaia astrometry
            gaia_astrometry = GaiaAstrometry.load_from_local_archive(
                archive_file_path, mpc
            )

            # Initial state from the Gaia-derived orbit
            initial_time, initial_state = get_state_from_gaia_archive(
                mpc, catalog_file_path, frame_origin='SSB'
            )

            # Diameter from JPL, or estimated diameter if no diameter is present
            diameter = load_diameter(mpc, magnitude_fallback=True, raise_on_missing_data=True)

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
            print(f'Could not load data for {mpc}, skipping. Reason: {e}')
            continue

    return inputs_collection
