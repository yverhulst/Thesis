from dataclasses import replace
from data.damit import find_best_models
from simulations.config import EstimationConfig, PhotocenterModel
from analysis.runner import EstimationJob, run_jobs
import numpy as np
from analysis.utils import gaia_catalog, gaia_table, collect_estimation_input_objects
from data.jpl import load_diameter
from pathlib import Path

def sample_photocenter_analysis(number_per_group: int = 200) -> dict:
    """Generate a sample of asteroids for the photocenter analysis.
    200 in each group:
    0-10 km
    10-50 km
    50-100+ km
    All in main-belt so angular sizes are similar"""
    # Find asteroids with existing DAMIT models
    available_damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    mpc_numbers_with_models = available_damit_models['mpc_number']

    # Find asteroids with Gaia astrometry in main-belt
    table_ =  gaia_catalog().table
    main_belt_classes = ['IMB', 'MB', 'OMB']
    mpc_numbers_with_astrometry = table_.loc[table_['orbit_class'].isin(main_belt_classes), 'number_mp']
    candidate_mpc_numbers = np.intersect1d(mpc_numbers_with_models, mpc_numbers_with_astrometry)

    # Get diameter for each
    diameters = np.array([load_diameter(mpc) for mpc in candidate_mpc_numbers])
    small_group = candidate_mpc_numbers[diameters <= 1e4]
    medium_group = candidate_mpc_numbers[(diameters > 1e4) & (diameters <= 5e4)]
    large_group = candidate_mpc_numbers[diameters >= 5e4]

    rng = np.random.default_rng(42)
    sample = []
    for group in (small_group, medium_group, large_group):
        sample += list(
            rng.choice(group, size=min(number_per_group, len(group)), replace=False)
        )

    models_for_sample = available_damit_models[available_damit_models['mpc_number'].isin(sample)]
    return dict(zip(models_for_sample['mpc_number'], models_for_sample['id']))


def create_jobs_photocenter_analysis_nominal() -> list[EstimationJob]:
    """One estimation per photocenter model, over the full observation arc"""
    print('Selecting test cases...')
    sample = sample_photocenter_analysis()
    sample_mpcs = list(sample.keys())
    print(f'N.o. test cases: {len(sample)}')

    print('Fetching estimation input data...')
    estimation_inputs = collect_estimation_input_objects(
        sample_mpcs, load_shape_models=sample)

    jobs = []
    for mpc in sample_mpcs:
        for photocenter_model in PhotocenterModel:
            jobs.append(EstimationJob(
                config=EstimationConfig(photocenter_model=photocenter_model),
                inputs=estimation_inputs[mpc],
                save_as=f'{mpc}_{photocenter_model.name.lower()}',
            ))

    return jobs

#
# def create_jobs_photocenter_analysis_short_span() -> list[EstimationJob]:
#     """As the nominal analysis, but estimating over the first half of the observation arc only. The estimation
#     epoch is untouched"""
#     jobs = create_jobs_photocenter_analysis_nominal()
#
#     for job in jobs:
#         job.config = replace(job.config, observation_end=job.config.estimation_epoch)
#
#     return jobs


if __name__ == "__main__":
    jobs_list = create_jobs_photocenter_analysis_nominal()
    run_jobs(jobs_list, Path.cwd() / 'output' / 'photocenter_analysis_nominal')

    pass