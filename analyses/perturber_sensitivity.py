"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from matplotlib import pyplot as plt
from pathlib import Path
from postprocessing.helpers import state_cart_to_kepler, covariance_cart_to_kepler
from simulations import EstimationResults
import time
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
    """Randomly select test-case asteroids for the analyses"""
    gaia_data = GaiaOrbits()
    gaia_data.retrieve_data_locally('data/SsoSource/gaia_source.parquet')
    data = gaia_data.table

    data = data.assign( # Measure for accuracy (how constrained an orbit is)
        orbit_accuracy=lambda x: x.sigma_a / x.a
    )

    # # Select candidates below the median orbit accuracy within each class
    # below_median = data.groupby('orbit_class')['orbit_accuracy'].transform(
    #     lambda s: s < s.median()
    # )
    # candidates = data.loc[below_median & (data.orbit_class != 'none'), 'number_mp'].to_numpy()

    # Randomly select a certain number from each group
    test_cases = []
    rng = np.random.default_rng(42)
    orbit_classes = np.unique(data['orbit_class'])

    for orbit_class in orbit_classes:
        # Select candidates in orbit class that are below orbit accuracy threshold
        candidates_data = data[(data['orbit_class'] == orbit_class)]
        threshold = np.median(candidates_data['orbit_accuracy'])
        candidates_data = candidates_data[candidates_data['orbit_accuracy'] < threshold]
        n = min(number, len(candidates_data))

        test_cases += list(rng.choice(candidates_data['number_mp'].to_numpy(), size=n, replace=False))

    if show_scatter:
        fig, ax = plt.subplots()
        selected_data = data[data['number_mp'].isin(test_cases)]
        ax.scatter(data['a'] / ASTRONOMICAL_UNIT, data['orbit_accuracy'], label='Gaia FPR data')
        ax.scatter(selected_data['a'] / ASTRONOMICAL_UNIT, selected_data['orbit_accuracy'], label='Test cases')
        ax.set_yscale('log')
        ax.set_xlabel('a (au)')
        ax.set_ylabel(r'$\sigma_a$/$a$')
        ax.legend()
        plt.show()

    return test_cases

def plot_sma_differences(output_dir: Path):
    """Plot difference in SMA between two estimations against the formal error of SMA"""
    mpc_numbers = [int(result.name.split('_')[0]) for result in output_dir.iterdir()] # All asteroids for which there are results
    print(mpc_numbers)
    orbit_data = GaiaOrbits()
    orbit_data.retrieve_data_locally('data/SsoSource/gaia_source.parquet', mpc_numbers)
    orbit_data = orbit_data.table

    fig, ax = plt.subplots(1, 3)
    # Loop through asteroids
    for mpc_number in mpc_numbers:

        orbit_elements = [] # Kepler elements
        covariance = []  # Covariance (Kepler elements)
        orbit_class = orbit_data[orbit_data['number_mp'] == mpc_number].iloc[0]['orbit_class']

        for model_fidelity in range(4):

            results = EstimationResults.load(output_dir / f'{mpc_number}_{model_fidelity}')

            # Orbit elements
            cartesian_state = results.estimated_parameters
            epoch = results.metadata['estimation_epoch']
            orbit_elements.append(state_cart_to_kepler(cartesian_state, epoch))

            # Covariance
            cartesian_cov = results.parameter_covariance
            covariance_kepler = covariance_cart_to_kepler(cartesian_cov, cartesian_state, epoch)
            covariance.append(covariance_kepler)


        for i in range(3):

            orbit_elements0 = orbit_elements[i]
            orbit_elements1 = orbit_elements[i + 1]
            covariance1 = covariance[i+1]

            a_diff = abs(orbit_elements1[0] - orbit_elements0[0])
            sigma_a = np.sqrt(covariance1[0,0])

            ax[i].scatter(sigma_a, a_diff, label=orbit_class)


    for i in range(3):
        ax[i].set_xscale('log')
        ax[i].set_yscale('log')

        ax[i].set_xlabel(r'$\sigma_a$')
        ax[i].set_ylabel(r'$\Delta a$')
        ax[i].plot([0, 1e15], [0, 1e15], linestyle='--', color='r', label=r'$\sigma_a$=$\Delta_A$')
        handles, labels = ax[i].get_legend_handles_labels()
        unique_labels = dict(zip(labels, handles))

        # Pass the unique handles and labels to the legend
        ax[i].legend(unique_labels.values(), unique_labels.keys())
      #  ax[i].legend()

    plt.show()


if __name__ == "__main__":

    # Run analysis
    output_dir = Path.cwd() / 'output' / 'perturber_sensitivity_analysis'

    # test_cases = get_test_cases(1, show_scatter=True)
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

    plot_sma_differences(output_dir)


