from dataclasses import replace
from data.damit import find_best_models
from simulations.config import EstimationConfig, PhotocenterModel
from pathlib import Path
from analysis.runner import EstimationJob
from analysis.perturbers import sample_constrained_orbits
from analysis.utils import collect_estimation_input_objects

OUTPUT_DIR = Path.cwd() / 'output'

def input_asteroids_and_models_best_damit():
    """Load best models from DAMIT"""
    best_models = find_best_models()
    mpc_numbers = list(best_models.mpc_number)

    model_ids = {mpc: model_id for mpc, model_id in zip(mpc_numbers, best_models.id)}

    return mpc_numbers, model_ids

def input_asteroids_and_models_first_1000():
    """Get samples for asteroid numbered 1 to 1000, for which DAMIT model is available"""
    damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    damit_mpc_numbers = list(damit_models.mpc_number)

    mpc_numbers_with_models = list(set(range(1, 1000)) & set(damit_mpc_numbers))
    models = {mpc: id_ for mpc, id_ in zip(damit_mpc_numbers, damit_models.id) if mpc in mpc_numbers_with_models}

    return mpc_numbers_with_models, models


def create_jobs_photocenter_analysis_nominal() -> list[EstimationJob]:
    """One estimation per photocenter model, over the full observation arc"""
    print('Selecting test cases...')
    test_cases, damit_models = input_asteroids_and_models_first_1000()
    print(f'N.o. test cases: {len(test_cases)}')

    print('Fetching estimation input data...')
    estimation_inputs = collect_estimation_input_objects(test_cases, load_shape_models=damit_models)

    jobs = []
    for mpc in test_cases:
        for photocenter_model in PhotocenterModel:
            jobs.append(EstimationJob(
                config=EstimationConfig(photocenter_model=photocenter_model),
                inputs=estimation_inputs[mpc],
                save_as=f'{mpc}_{photocenter_model.name.lower()}',
            ))

    return jobs


def create_jobs_photocenter_analysis_short_span() -> list[EstimationJob]:
    """As the nominal analysis, but estimating over the first half of the observation arc only. The estimation
    epoch is untouched"""
    jobs = create_jobs_photocenter_analysis_nominal()

    for job in jobs:
        job.config = replace(job.config, observation_end=job.config.estimation_epoch)

    return jobs




if __name__ == "__main__":
    pass