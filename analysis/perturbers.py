"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from dataclasses import replace
import numpy as np
from analysis.runner import EstimationJob
from analysis.utils import collect_estimation_input_objects, gaia_table
from tudatpy.astro.element_conversion import cartesian_to_keplerian, j2000_to_eclipj2000
from tudatpy.constants import ASTRONOMICAL_UNIT
from matplotlib import pyplot as plt
from simulations import (EstimationConfig,
                         SmallBodyPerturbations,
                         SmallBodyEphemerisType,
                         DynamicsConfig)


def sample_constrained_orbits(number_per_class: int,
                              show_scatter=False) -> list[int]:
    """From each major orbit class, choose N asteroids that have a \sigma_a / a below the median of that class.
    This randomly selects a sample of asteroids which have the most accurate orbit data in the catalog. Returns
    a list of MPC numbers"""
    # Load in gaia-derived orbit data
    all_data = gaia_table().copy()

    # Compute orbit accuracy metric
    all_data = all_data.assign(
        a=lambda x: x['h_state_vector'].apply(
            lambda state: cartesian_to_keplerian(
                np.concatenate((j2000_to_eclipj2000() @ state[:3],
                                j2000_to_eclipj2000() @ state[3:])),
                gravitational_parameter=1.32712440042e20,
            )[0]
        )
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
        if orbit_class == 'AST':
            continue # Skip asteroids which don't belong in any orbit class

        threshold = np.median(data['orbit_accuracy'])
        candidate_mpc_numbers = data.loc[data['orbit_accuracy'] <= threshold, 'number_mp'].to_numpy()
        number_per_class_ = min(number_per_class, len(candidate_mpc_numbers))

        test_cases += list(rng.choice(candidate_mpc_numbers, size=number_per_class_, replace=False))

    if show_scatter:
        fig, ax = plt.subplots()
        test_case_data = all_data[all_data['number_mp'].isin(test_cases)]
        ax.scatter(all_data['a'] / ASTRONOMICAL_UNIT, all_data['orbit_accuracy'], label='Gaia FPR data', s=5,alpha=.2,
                   rasterized=True)
        ax.scatter(test_case_data['a'] / ASTRONOMICAL_UNIT, test_case_data['orbit_accuracy'], label='Test cases', s=5,
                   rasterized=True)
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_xlabel('a (au)')
        ax.set_ylabel(r'$\sigma_a$/$a$')
        ax.legend()
        plt.show()

    return test_cases


def create_jobs_perturber_analysis_nominal() -> list[EstimationJob]:
    """One estimation per small body perturbation model, over the full observation arc"""
    print('Selecting test cases...')
    test_cases = sample_constrained_orbits(number_per_class=100, show_scatter=True)

    print('Fetching estimation input data...')
    estimation_inputs = collect_estimation_input_objects(test_cases)

    jobs = []
    for mpc in test_cases:
        for small_body_model in SmallBodyPerturbations:
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            jobs.append(EstimationJob(
                config=EstimationConfig(dynamics=dynamics_config),
                inputs=estimation_inputs[mpc],
                save_as=f'{mpc}_{small_body_model.name.lower()}',
            ))

    return jobs


def create_jobs_perturber_analysis_short_span() -> list[EstimationJob]:
    """As the nominal analysis, but estimating over the first half of the observation arc only. The estimation
    epoch is untouched"""
    jobs = create_jobs_perturber_analysis_nominal()

    for job in jobs:
        job.config = replace(job.config, observation_end=job.config.estimation_epoch)

    return jobs


def create_jobs_perturber_analysis_prefit(results_batch: dict) -> list[EstimationJob]:
    """Propagate the states estimated in an earlier batch over the full arc, without estimating"""
    asteroids_with_results = [mpc for mpc, results in results_batch.items() if len(results) == 4]
    estimation_inputs = collect_estimation_input_objects(asteroids_with_results)

    jobs = []
    for mpc in asteroids_with_results:
        for small_body_model in SmallBodyPerturbations:
            model_name = small_body_model.name.lower()
            results_object = results_batch[mpc][model_name]
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            jobs.append(EstimationJob(
                config=EstimationConfig(dynamics=dynamics_config, maximum_iterations=1),
                inputs=replace(estimation_inputs[mpc],
                               initial_time=results_object.config['estimation_epoch'],
                               initial_state=results_object.estimated_parameters),
                save_as=f'{mpc}_{model_name}',
                exclude_non_converged=False,
            ))

    return jobs


if __name__ == "__main__":
    pass
