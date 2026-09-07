from dataclasses import replace

from astropy.wcs.docstrings import cname

from data.damit import find_best_models, DamitModel
from simulations.config import EstimationConfig, PhotocenterModel
from analysis.runner import EstimationJob, run_jobs
import numpy as np
from analysis.utils import gaia_catalog, gaia_table, collect_estimation_input_objects, collect_estimation_result_objects
from data.jpl import load_diameter, sbdb_local
from pathlib import Path
import pandas as pd
from tudatpy.astro.time_representation import DateTime


def get_asteroids_with_shape_models(scatter=False):
    """Get available shape models and their diameters, ie all asteroids that can be used in this analysis."""
    # Find asteroids with existing DAMIT models
    available_damit_models = find_best_models(min_quality_flag=None, has_size_info=False)

    # Get asteroid table of main-belt asteroids with shape models
    table = gaia_catalog().table
    main_belt_classes = ['IMB', 'MB', 'OMB']
    table_main_belt_only = table.loc[table['orbit_class'].isin(main_belt_classes)]
    # table_main_belt_only = pd.merge(left=table_main_belt_only, right=sbdb_local(), how='left', left_on='number_mp', right_on='pdes')
    table_mb_with_shape_models = pd.merge(
        left=table_main_belt_only, right=available_damit_models, how='left', left_on='number_mp', right_on='mpc_number')
    table_mb_with_shape_models = table_mb_with_shape_models.merge(
        right=sbdb_local(),
        how='inner',
        left_on='number_mp',
        right_index=True,
    )
    table_mb_with_shape_models['has_shape_model'] = table_mb_with_shape_models['id'].map(
        lambda x: ~np.isnan(x)
    )

    candidate_mpc_numbers = list(table_mb_with_shape_models.loc[table_mb_with_shape_models['has_shape_model'],'number_mp'])

    if scatter:
        import seaborn as sns
        import matplotlib.pyplot as plt

        sns.set_theme(context='paper', style='darkgrid')

        sns.histplot(
            table_mb_with_shape_models,
            x='diameter',
            hue='has_shape_model',
        )

        plt.show()

    return candidate_mpc_numbers

def shape_models_for_mpcs(mpc_numbers: list) -> dict:
    """Return best shape models for given MPC numbers"""
    available_damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    models_for_sample = available_damit_models[available_damit_models['mpc_number'].isin(mpc_numbers)]

    return dict(zip(models_for_sample['mpc_number'], models_for_sample['id']))


def sample_photocenter_analysis(number_per_group: int = 200) -> list:
    """Generate a sample of asteroids for the photocenter analysis.
    200 in each group:
    0-10 km
    10-50 km
    50-100+ km
    All in main-belt so angular sizes are similar"""
    candidate_mpc_numbers = get_asteroids_with_shape_models(False)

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

    return sample


def create_jobs_photocenter_analysis_nominal() -> list[EstimationJob]:
    """One estimation per photocenter model, over the full observation arc"""
    print('Selecting test cases...')
    sample_mpcs = sample_photocenter_analysis()
    print(f'N.o. test cases: {len(sample_mpcs)}')

    print('Fetching estimation input data...')
    estimation_inputs = collect_estimation_input_objects(
        sample_mpcs, load_shape_models=shape_models_for_mpcs(sample_mpcs))

    jobs = []
    for mpc in sample_mpcs:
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
        job.config = replace(job.config, observation_end=job.config.estimation_epoch) #-> by default, estimation_epoch is half-way along obs

    return jobs

def create_jobs_photocenter_analysis_long_propagation() -> list[EstimationJob]:
    """Propagate over ~10 yr timespan with estimation over all observation + propagate covariance"""
    jobs = create_jobs_photocenter_analysis_nominal()

    for job in jobs:
        job.config = replace(job.config, propagation_end = DateTime(2025, 1, 1, 0, 0, 0).epoch())
        job.propagate_covariance = True

    return jobs


def create_jobs_photocenter_analysis_prefit(results_batch: dict) -> list[EstimationJob]:
    """Use DR3 results as inputs and do a pre-fit run"""
    asteroids_with_results = list(results_batch.keys())
    estimation_inputs = collect_estimation_input_objects(
        asteroids_with_results,
        load_shape_models=shape_models_for_mpcs(asteroids_with_results)
    )

    jobs = []
    for mpc_number in asteroids_with_results:
        for photocenter_model in PhotocenterModel:
            short_span_results = results_batch[mpc_number][photocenter_model.name.lower()]
            short_span_state = short_span_results.estimated_parameters
            short_span_epoch = short_span_results.config['estimation_epoch']
            nominal_inputs = estimation_inputs[mpc_number]
            config = EstimationConfig(photocenter_model=photocenter_model,
                                      maximum_iterations=1)
            jobs.append(
                EstimationJob(
                    config,
                    inputs = replace(nominal_inputs,
                                     initial_time = short_span_epoch,
                                     initial_state = short_span_state,),
                    save_as=f'{mpc_number}_{photocenter_model.name.lower()}',
                    exclude_non_converged=False
                )
            )

    return jobs



if __name__ == "__main__":
    get_asteroids_with_shape_models(scatter=True)
    # jobs_list = create_jobs_photocenter_analysis_prefit(
    #     results_batch=collect_estimation_result_objects(
    #         Path.cwd() / 'output' / 'photocenter_analysis_dr3_span'
    #     )
    # )
    # run_jobs(jobs_list, Path.cwd() / 'output' / 'photocenter_analysis_prefit')
    #
    # pass