import numpy as np
from tudatpy.data.gaia import GaiaAsteroids, GaiaAstrometry
from pathlib import Path
from data.damit import DamitModel
from data.jpl import load_asteroid_diameter
from simulations import AsteroidData
from simulations.propagation import generate_reference_ephemeris_from_propagation
from simulations.config import DynamicsConfig
import matplotlib.pyplot as plt
from tudatpy.constants import ASTRONOMICAL_UNIT
import time

archive_file_path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'

def collect_asteroid_data_objects(
        mpc_numbers: list,
        gaia_asteroids: GaiaAsteroids,
        load_shape_models: dict,
        propagation_config: DynamicsConfig = DynamicsConfig(),
):
    """
    For some list of MPC numbers collect all asteroid data and organize in dicts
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
    # Check if all asteroids have astrometry
    available_mpcs = np.unique(gaia_asteroids.table['number_mp'])
    for mpc in mpc_numbers.copy():

        if mpc not in available_mpcs:
            print(f'Asteroid {mpc} not in archive, removing from list')

            mpc_numbers.remove(mpc)

    # Gaia astrometry load upfront
    gaia_astrometry_all = GaiaAstrometry.load_from_local_archive(
        archive_file_path, mpc_numbers
    )

    data_containers = {}
    for mpc in mpc_numbers.copy():

        try:
            # Gaia astrometry
            gaia_astrometry = gaia_astrometry_all.copy_for_mpc(mpc)

            # Reference ephemeris
            ref_epoch, ref_state = gaia_asteroids.get_state_for_mpc(mpc)
            reference_ephemeris = generate_reference_ephemeris_from_propagation(
                propagation_config,
                mpc,
                ref_epoch,
                ref_state,
            )

            # Diameter from JPL
            try:
                diameter = load_asteroid_diameter(mpc, raise_on_missing_data=True)
            except Exception: # Server timeout
                time.sleep(5)
                diameter = load_asteroid_diameter(mpc, raise_on_missing_data=True)

            # Ellipsoid data
            if load_shape_models:
                model_id = load_shape_models[mpc]
                ellipsoid_params = DamitModel(mpc, model_id=model_id, diameter=diameter).params()
            else:
                ellipsoid_params = {}

            asteroid_data = AsteroidData(
                mpc_number=mpc,
                astrometry=gaia_astrometry,
                reference_ephemeris=reference_ephemeris,
                diameter=diameter,
                **ellipsoid_params
            )
            data_containers[mpc] = asteroid_data

        except RuntimeError as e:
            print(f'Could not load data for {mpc}, removing. Reason: {e}')
            mpc_numbers.remove(mpc)

    return data_containers



def get_sample_high_accuracy_data(number: int,
                                  gaia_asteroids: GaiaAsteroids,
                                  show_scatter=False) -> list[int]:
    """Randomly select test-case asteroids for the analyses and plot selection of chosen asteroids"""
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
        if orbit_class == 'none' or orbit_class == 'unknown':
            continue
        # Select candidates per orbit class that are below orbit accuracy threshold (median of orbit class)
        threshold = np.median(data['orbit_accuracy'])
        candidate_mpc = data.loc[data['orbit_accuracy'] < threshold, 'number_mp'].to_numpy()
        n = min(number, len(candidate_mpc))

        test_cases += list(rng.choice(candidate_mpc, size=n, replace=False))

    if show_scatter:
        fig, ax = plt.subplots()
        test_case_data = all_data[all_data['number_mp'].isin(test_cases)]
        ax.scatter(all_data['a'] / ASTRONOMICAL_UNIT, all_data['orbit_accuracy'], label='Gaia FPR data', s=30)
        ax.scatter(test_case_data['a'] / ASTRONOMICAL_UNIT, test_case_data['orbit_accuracy'], label='Test cases', s=30)
        ax.set_yscale('log')
        ax.set_xlabel('a (au)')
        ax.set_ylabel(r'$\sigma_a$/$a$')
        ax.grid()
        ax.legend()
        plt.show()

    return test_cases

