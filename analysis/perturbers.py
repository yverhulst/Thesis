"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from dataclasses import replace
import numpy as np
from pathlib import Path
from analysis.runner import EstimationJob, run_jobs
from analysis.utils import collect_estimation_input_objects, gaia_table
from tudatpy.astro.time_representation import DateTime
from simulations import (EstimationConfig,
                         SmallBodyPerturbations,
                         SmallBodyEphemerisType,
                         DynamicsConfig, EstimationInputs)
import pandas as pd

def sample_perturbers_orbits(number = 50) -> list[int]:
    """Select sample to use for perturbers analysis
    Candidates are the best constrained orbits (constrained-ness factor below median of that group).
    Pick N from each major orbit class at random.
    """
    table = gaia_table().copy()
    sample = []
    rng = np.random.default_rng(42)

    for _, group in table.groupby(by='major_class'):
        thresh = group['constr'].median()
        candidates = group.loc[group['constr'] <= thresh, 'number_mp']

        sample += list(
            rng.choice(a=candidates, size=min(number, len(candidates)), replace=False)
        )
    return sample


def create_jobs_perturber_analysis_nominal() -> list[EstimationJob]:
    """One estimation per small body perturbation model, over the full observation arc"""
    test_cases = sample_perturbers_orbits()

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

def create_jobs_perturber_analysis_consider_covariance() -> list[EstimationJob]:
    """Compute consider covariance for the sample. Uses all perturbers and includes consider for all"""
    sample = sample_perturbers_orbits()
    # Already in correct GM units:
    perturber_uncertainty = pd.read_csv(Path.cwd() / 'data'/'ephemerides'/'perturber_mass_uncertainty.csv')
    consider_parameters = dict(zip(perturber_uncertainty['name'], perturber_uncertainty['posterior_mass_sigma']))

    jobs = []
    dynamics = DynamicsConfig(small_body_perturbations=SmallBodyPerturbations.ALL)
    for mpc in sample:
        jobs.append(
            EstimationJob(
                config=EstimationConfig(
                    dynamics=dynamics,
                    consider_covariance=True
                ),
                inputs = EstimationInputs.load_defaults(mpc, consider_covariance=consider_parameters),
                save_as=str(mpc)
            )
        )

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

def create_jobs_perturber_analysis_long() -> list[EstimationJob]:
    """Create estimation jobs where the propagation is continued until 2025 jan 1"""
    jobs = create_jobs_perturber_analysis_nominal()
    end_time = DateTime(2025, 1, 1, 0, 0, 0).epoch()

    for job in jobs:
        job.config = replace(job.config, propagation_end = end_time)

    return jobs

if __name__ == "__main__":
    jobs = create_jobs_perturber_analysis_consider_covariance()
    run_jobs(jobs, Path.cwd() / 'output' / 'sbp_nom_with_cc')

    pass
