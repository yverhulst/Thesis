"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler
from simulations import EstimationResults
import time
from simulations.estimation import Estimation
from simulations.propagation import generate_reference_ephemeris_from_propagation
from simulations.config import EstimationConfig
from simulations.inputs import EstimationInputs
from tudatpy.data.gaia import GaiaAsteroids, GaiaAstrometry
from data.jpl import load_asteroid_diameter
import multiprocessing
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT
from simulations.config import DynamicsConfig
from collections import defaultdict


def do_estimation(inputs):
    """Main function to run estimation"""
    config, asteroid = inputs

    estimation = Estimation(config, asteroid)
    results = estimation.run_estimation()
    file_name = f'{asteroid.mpc_number}_{config.dynamics.small_body_perturbations}'

    return results, file_name


def get_astrometry_objects(mpc_numbers: list,
                           archive_file_path: Path = Path.cwd()/'data'/'SsoObservation'/'gaia_astrometry_archive.parquet'):
    """Get astrometry objects for given mpc number of asteroids"""
    gaia_astro = GaiaAstrometry.load_from_local_archive(
        archive_file_path, mpc_numbers
    )
    # Each asteroid gets own astrometry object to be passed to estimation object
    astro_objects = {mpc: gaia_astro.copy_for_mpc(mpc) for mpc in mpc_numbers}

    return astro_objects


def get_asteroid_data(mpc_numbers: list,
                      gaia_asteroids: GaiaAsteroids) -> dict:
    """Pre-load all external asteroid data, so it is loaded once instead of per estimation"""
    astro_objects = get_astrometry_objects(mpc_numbers)
    reference_ephemerides = get_reference_ephemerides_from_gaia_orbits(mpc_numbers, gaia_asteroids)
    diameters = get_asteroid_diameters_from_jpl(mpc_numbers)

    return {
        mpc: EstimationInputs(
            mpc_number=mpc,
            astrometry=astro_objects[mpc],
            reference_ephemeris=reference_ephemerides[mpc],
            diameter=diameters[mpc],
        )
        for mpc in mpc_numbers
    }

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



def get_test_cases(number: int,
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



def _collect_results(output_dir: Path, gaia_asteroids: GaiaAsteroids) -> dict:
    """Collect results from sensitivity analysis for plotting"""
    # Find asteroids for which there is data
    mpc_numbers = list({int(r.name.split('_')[0]) for r in output_dir.iterdir()})
    orbit_table = gaia_asteroids.table

    results = defaultdict(dict) # Keys are orbit classes, values are dicts with keys mpc numbers and values results

    for mpc_number in mpc_numbers:
        orbit_class = orbit_table.loc[
            orbit_table['number_mp'] == mpc_number, 'orbit_class'
        ].iloc[0]
        # if orbit_class == 'none':
        #     continue

        orbit_elements, covariance_kepler, chi2 = [], [], []
        # Each asteroid estimated with 4 model fidelities for small-body pertubers
        for model_fidelity in range(4):
            res = EstimationResults.load(output_dir / f'{mpc_number}_{model_fidelity}')
            state = res.estimated_parameters
            epoch = res.metadata['estimation_epoch']
            orbit_elements.append(state_cart_to_kepler(state, epoch))
            covariance_kepler.append(covariance_cart_to_kepler(res.parameter_covariance, state, epoch))
            chi2.append(res.metadata['reduced_chi2'])

        a_diff, sigma_a, mahalanobis = [], [], []
        for i in range(3):
            delta_oe = orbit_elements[i + 1] - orbit_elements[i] # Change from less to more accurate model
            a_diff.append(abs(delta_oe[0]))
            sigma_a.append(np.sqrt(covariance_kepler[i + 1][0, 0]))
            mahalanobis.append(np.sqrt(delta_oe.T @ np.linalg.inv(covariance_kepler[i + 1]) @ delta_oe))

        results[orbit_class][mpc_number] = {
            'a': orbit_elements[-1][0],
            'a_diff': a_diff,
            'sigma_a': sigma_a,
            'chi2': chi2,
            'mahalanobis': mahalanobis,
        }

    return results


def plot_sma_differences(results: dict):
    """Plot semi-major axis difference vs sigma_a per model comparison, coloured by orbit class"""
    labels = ['16 MBA vs none', '373 Asteroids vs 16 MBA', '373 Asteroids + Ring vs w/o Ring']
    fig, ax = plt.subplots(1, 3)

    for i in range(3):
        for orbit_class, asteroids in results.items():
            sigma_a = [a['sigma_a'][i] for a in asteroids.values()]
            a_diff = [a['a_diff'][i] for a in asteroids.values()]
            ax[i].scatter(sigma_a, a_diff,  label=orbit_class)
        ax[i].plot([0, 1e7], [0, 1e7], linestyle='--', color='r', label=r'$\sigma_a$=$\Delta a$')
        ax[i].set_xscale('log')
        ax[i].set_yscale('log')
        ax[i].set_title(labels[i])
        ax[i].set_xlabel(r'$\sigma_a$ (m)')
        ax[i].set_ylabel(r'$\Delta a$ (m)')
        ax[i].grid()
        ax[i].legend()


def plot_chi2(results: dict):
    """Plot reduced chi2 vs model fidelity, one line per asteroid, coloured by orbit class"""
    fig, ax = plt.subplots()

    for orbit_class, asteroids in results.items():
        for data in asteroids.values():
            ax.plot(range(4), data['chi2'], linestyle='--', )
            ax.scatter(range(4), data['chi2'],)

    handles = [plt.Line2D([], [], linestyle='--', label=c) for c in results]
    ax.legend(handles=handles)
    ax.grid()
    ax.set_xlabel('Model fidelity')
    ax.set_ylabel(r'Reduced $\chi^2$')


def plot_mahalanobis_offsets(results: dict):
    """Plot Mahalanobis offset vs a per model comparison, coloured by orbit class"""
    labels = ['16 MBA vs none', '373 Asteroids vs 16 MBA', '373 Asteroids + Ring vs w/o Ring']
    fig, ax = plt.subplots(1, 3)

    for i in range(3):
        for orbit_class, asteroids in results.items():
            a = [data['a'] / ASTRONOMICAL_UNIT for data in asteroids.values()]
            offset = [data['mahalanobis'][i] for data in asteroids.values()]
            ax[i].scatter(a, offset, label=orbit_class)
        ax[i].axhline(y=3, linestyle='--', color='red', label='MHD = 3')
        ax[i].set_yscale('log')
        ax[i].set_title(labels[i])
        ax[i].set_xlabel('a (au)')
        ax[i].set_ylabel('Mahalanobis offset')
        ax[i].grid()
        ax[i].legend()



if __name__ == "__main__":

    # Load Gaia reference orbit data
    print('Loading orbit data from Gaia archive...')
    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)
    #
    # print('Selecting test cases...')
    # test_cases = get_test_cases(number = 100, gaia_asteroids=gaia_asteroids, show_scatter=False)
    #
    # print('Fetching estimation input data...')
    # asteroid_data = get_asteroid_data(test_cases, gaia_asteroids)
    #
    # inputs = []
    # for mpc in test_cases:
    #     for model_fidelity in [0,1,2,3]: # Run estimation for every asteroid with three different models for small-bodies
    #         inputs += [(
    #             EstimationConfig(dynamics=DynamicsConfig(small_body_perturbations=model_fidelity,
    #                                                      small_body_ephemeris_type=1)),
    #             asteroid_data[mpc],
    #         )]
    #
    # print(f'Number of estimations to run: {len(inputs)}')
    #
    # # Set up output directory
    # output_dir = Path.cwd() / 'output' / 'perturber_sensitivity_analysis100'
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
    #         results, file_name = output
    #
    #         results.save(output_dir / file_name)
    #
    # end_time = time.time()
    # print(f'Total elapsed time {end_time - start_time} seconds')

    results = _collect_results(
        Path.cwd() / 'output' / 'perturber_sensitivity_analysis100',
        gaia_asteroids
    )

    plot_sma_differences(results)
    plot_mahalanobis_offsets(results)
    plt.show()




