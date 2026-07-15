"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler
from simulations import EstimationResults
import time
import pandas as pd
from simulations.estimation import Estimation
from simulations.propagation import generate_reference_ephemeris_from_propagation
from simulations.config import EstimationConfig
from data import GaiaQuery, GaiaOrbits
from data.photocenter_correction import retrieve_asteroid_diameter
import multiprocessing
import numpy as np
from tudatpy.constants import ASTRONOMICAL_UNIT
from simulations.config import DynamicsConfig


def do_estimation(inputs):
    """Main function to run estimation"""
    config, mpc_number, observations, reference_ephemeris, diameter = inputs

    estimation = Estimation(
        config,
        mpc_number,
        observations,
        reference_ephemeris,
        diameter,
    )
    results = estimation.run_estimation()
    file_name = f'{mpc_number}_{config.small_body_perturbations}'

    return results, file_name


def get_individual_query_objects(mpc_numbers: list):
    """Load the gaia archive and return querys per mpc number"""
    gaia_query = GaiaQuery()
    gaia_query.retrieve_data_locally(
        mpc_numbers=mpc_numbers,
        archive_file_path='data/SsoObservation/gaia_astrometry_archive.parquet'
    )

    query_objects = {mpc: gaia_query.copy_for_mpc(mpc) for mpc in mpc_numbers}

    return query_objects

def get_reference_ephemerides(mpc_numbers: list):
    """Load reference ephemerides for each mpc number by propagation"""
    gaia_orbits = GaiaOrbits()
    gaia_orbits.retrieve_data_locally(
        archive_file_path='data/SsoSource/gaia_source.parquet',
        mpc_numbers=mpc_numbers
    )
    config = DynamicsConfig() # Default config used

    ref_ephemeris = {} # Keys are mpc numbers of asteroids, values are ephemeris as dicts

    for mpc in mpc_numbers:
        ref_epoch, ref_state = gaia_orbits.get_state_for_mpc(mpc)
        ref_ephemeris[mpc] = generate_reference_ephemeris_from_propagation(
            config,
            mpc,
            ref_epoch,
            ref_state,
        )

    return ref_ephemeris

def get_asteroid_diameters(mpc_numbers: list):
    """Load asteroid diameters from JPL SBDB"""
    return {mpc: retrieve_asteroid_diameter(mpc) for mpc in mpc_numbers}


def get_test_cases(number: int = 100, show_scatter: bool = False):
    """Randomly select test-case asteroids for the analyses and plot selection of chosen asteroids"""
    # Load in gaia-derived orbit data
    gaia_data = GaiaOrbits()
    gaia_data.retrieve_data_locally('data/SsoSource/gaia_source.parquet')
    all_data = gaia_data.table

    all_data = all_data.assign( # Measure for accuracy (how constrained an orbit is)
        orbit_accuracy=lambda x: x.sigma_a / x.a
    )

    test_cases = [] # MPC numbers of selected test-case asteroids
    rng = np.random.default_rng(42)

    for orbit_class, data in all_data.groupby('orbit_class'):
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

    return test_cases, all_data

def plot_sensitivity_analysis_results(output_dir: Path,
                                      orbit_data_table: pd.DataFrame,):
    """Plot results of sensitivity analysis"""
    # Fetch asteroids for which there are results
    mpc_numbers = [int(result.name.split('_')[0]) for result in output_dir.iterdir()] # All asteroids for which there are results
    mpc_numbers = list(set(mpc_numbers)) # Remove duplicates

    fig, ax = plt.subplots(1, 3)
    fig2, ax2 = plt.subplots()

    # Loop through asteroids
    for mpc_number in mpc_numbers:

        orbit_elements = [] # Kepler elements
        covariance = []  # Covariance (Kepler elements)
        chi2 = [] # Reduced Chi^2
        orbit_class = orbit_data_table[orbit_data_table['number_mp'] == mpc_number].iloc[0]['orbit_class']
        if orbit_class == 'none':
            continue

        # Each asteroid estimation run with 3 different models
        for model_fidelity in range(4):

            results = EstimationResults.load(output_dir / f'{mpc_number}_{model_fidelity}')

            # Orbit elements
            cartesian_state = results.estimated_parameters # J2000 Barycentric
            epoch = results.metadata['estimation_epoch']
            orbit_elements.append(state_cart_to_kepler(cartesian_state, epoch)) # Ecliptic Heliocentric

            # Covariance
            cartesian_cov = results.parameter_covariance # J2000 Barycentric
            covariance_kepler = covariance_cart_to_kepler(cartesian_cov, cartesian_state, epoch) # Ecliptic helicoentric
            covariance.append(covariance_kepler)

            # Reduced chi2
            chi2.append(results.metadata['reduced_chi2'])

        # Plot for this asteroid
        for i in range(3):

            orbit_elements_low = orbit_elements[i] # Lower model fidelity
            orbit_elements_high = orbit_elements[i + 1] # Higher model fidelity
            covariance_high = covariance[i+1]

            a_diff = abs(orbit_elements_high[0] - orbit_elements_low[0])
            sigma_a = np.sqrt(covariance_high[0,0])

            ax[i].scatter(sigma_a, a_diff, label=orbit_class)

        ax2.plot([0,1,2,3], chi2, label=orbit_class, linestyle='--')
        ax2.scatter([0,1,2,3], chi2)

    ax2.legend()
    ax2.grid()
    ax2.set_xlabel('Model fidelity')
    ax2.set_ylabel(r'Reduced $\chi^2$')

    # Set subplot settings
    labels = ['16 MBA vs none', '373 Asteroids vs 16 MBA', '373 Asteroids + Ring vs w/o Ring']
    for i in range(3):
        ax[i].set_xscale('log')
        ax[i].set_yscale('log')
        ax[i].set_title(labels[i])

        ax[i].set_xlabel(r'$\sigma_a$ (m)')
        ax[i].set_ylabel(r'$\Delta a$ (m)')
        ax[i].plot([0, 1e7], [0, 1e7], linestyle='--', color='r', label=r'$\sigma_a$=$\Delta_A$')
        ax[i].grid()
        ax[i].legend()

    plt.show()


if __name__ == "__main__":

    # Run analysis
    output_dir = Path.cwd() / 'output' / 'perturber_sensitivity_analysis'

    test_cases, orbit_data_table = get_test_cases(100, show_scatter=True)
    # num_cores = multiprocessing.cpu_count()
    #
    # print('Fetching input data...')
    # query_objects = get_individual_query_objects(test_cases)
    # reference_eph = get_reference_ephemerides(test_cases)
    # diameters = get_asteroid_diameters(test_cases)
    #
    # inputs = []
    # for mpc in test_cases:
    #     for model_fidelity in [0,1,2,3]: # Run estimation for every asteroid with three different models for small-bodies
    #         inputs += [(
    #             EstimationConfig(small_body_perturbations=model_fidelity,),
    #             mpc,
    #             query_objects[mpc],
    #             reference_eph[mpc],
    #             diameters[mpc],
    #         )]
    #
    # print(f'Number of estimations: {len(inputs)}')
    #
    # print('Starting multiprocessing')
    # start_time = time.time()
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

    plot_sensitivity_analysis_results(output_dir, orbit_data_table)


