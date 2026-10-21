from dataclasses import replace
from data.damit import find_best_models
from analysis.runner import EstimationJob, run_jobs
import numpy as np
from analysis.utils import gaia_table, collect_estimation_input_objects
from pathlib import Path
from tudatpy.astro.time_representation import DateTime
from data.gaia import GaiaAstrometry
from data.damit import DamitModel
from data.jpl import state_from_sbdb, load_diameter
from simulations import Estimation, PhotocenterModel, EstimationInputs, EstimationConfig, EstimationResults
from tudatpy.interface import spice

def sample_photocenter_analysis(size: int = 50):
    """Get sample for photocenter analysis
    * Asteroids which have a DAMIT shape model (no quality checks)
    * Asteroids in main-belt, so that angular sizes are comparable
    * From 5 diameter categories
    * Random sample of the best constrained solutions from each group
    """
    # Find asteroids with existing DAMIT models
    available_damit_models = find_best_models(min_quality_flag=None, has_size_info=False).set_index('mpc_number')

    # Get asteroid table of main-belt asteroids with shape models
    table = gaia_table()
    table = table.loc[table['class'] == 'MBA']

    # Get asteroids which have a shape model
    table = table.join(available_damit_models['id'], how='inner')

    sample = []
    rng = np.random.default_rng(42)
    for group_name, group in table.groupby('diameter_group'):

        # Keep most constrained solutions
        group = group[group['constr'] < group['constr'].median()]

        sample += list(
            rng.choice(group['number_mp'], size=size, replace=False)
        )

    return sample


def shape_models_for_mpcs(mpc_numbers: list) -> dict:
    """Return best shape models for given MPC numbers"""
    available_damit_models = find_best_models(min_quality_flag=None, has_size_info=False)
    models_for_sample = available_damit_models[available_damit_models['mpc_number'].isin(mpc_numbers)]

    return dict(zip(models_for_sample['mpc_number'], models_for_sample['id']))


def create_jobs_photocenter_analysis_nominal(reweighted: bool = True) -> list[EstimationJob]:
    """One estimation per photocenter model, over the full observation arc"""
    print('Selecting test cases...')
    sample_mpcs = sample_photocenter_analysis()
    print(f'N.o. test cases: {len(sample_mpcs)}')

    print('Fetching estimation input data...')
    estimation_inputs = collect_estimation_input_objects(
        sample_mpcs, load_shape_models=shape_models_for_mpcs(sample_mpcs))

    jobs = []
    for mpc in estimation_inputs.keys():
        for photocenter_model in PhotocenterModel:
            jobs.append(EstimationJob(
                config=EstimationConfig(
                    photocenter_model=photocenter_model,
                    observation_reweighting=reweighted,
                    chi2_rejection=8 if reweighted else 25,
                    chi2_recovery = 7 if reweighted else 24,),
                inputs=estimation_inputs[mpc],
                save_as=f'{mpc}_{photocenter_model.name.lower()}',
            ))

    return jobs


# def create_jobs_photocenter_analysis_short_span() -> list[EstimationJob]:
#     """As the nominal analysis, but estimating over the first half of the observation arc only. The estimation
#     epoch is untouched"""
#     jobs = create_jobs_photocenter_analysis_nominal()
#
#     for job in jobs:
#         job.config = replace(job.config, observation_end=job.config.estimation_epoch) #-> by default, estimation_epoch is half-way along obs
#
#     return jobs

def create_jobs_photocenter_analysis_long_propagation() -> list[EstimationJob]:
    """Propagate over ~10 yr timespan with estimation over all observation + propagate covariance"""
    jobs = create_jobs_photocenter_analysis_nominal()

    for job in jobs:
        job.config = replace(job.config, propagation_end = DateTime(2025, 1, 1, 0, 0, 0).epoch())
        job.propagate_covariance = True

    return jobs


# def create_jobs_photocenter_analysis_prefit(results_batch: dict) -> list[EstimationJob]:
#     """Use DR3 results as inputs and do a pre-fit run"""
#     asteroids_with_results = list(results_batch.keys())
#     estimation_inputs = collect_estimation_input_objects(
#         asteroids_with_results,
#         load_shape_models=shape_models_for_mpcs(asteroids_with_results)
#     )
#
#     jobs = []
#     for mpc_number in estimation_inputs.keys():
#         for photocenter_model in PhotocenterModel:
#             short_span_results = results_batch[mpc_number][photocenter_model.name.lower()]
#             short_span_state = short_span_results.estimated_parameters
#             short_span_epoch = short_span_results.config['estimation_epoch']
#             nominal_inputs = estimation_inputs[mpc_number]
#             config = EstimationConfig(photocenter_model=photocenter_model,
#                                       maximum_iterations=1)
#             jobs.append(
#                 EstimationJob(
#                     config,
#                     inputs = replace(nominal_inputs,
#                                      initial_time = short_span_epoch,
#                                      initial_state = short_span_state,),
#                     save_as=f'{mpc_number}_{photocenter_model.name.lower()}',
#                     exclude_non_converged=False
#                 )
#             )
#
#     return jobs

def run_eros_fits():
    """Do full fit on 433 Eros with the all photocenter models and save output """
    spice.load_kernel('data/ephemerides/de440.bsp') # For SBDB state translation
    output_dir = Path.cwd() / 'output' /'photocenter'/ 'pca_eros'

    eros_mpc = 433
    eros_model = DamitModel(eros_mpc)
    initial_epoch, initial_state = state_from_sbdb(eros_mpc) # State from SBDB because no entry in Gaia catalog
    inputs = EstimationInputs(
        mpc_number=eros_mpc,
        astrometry=GaiaAstrometry.load_from_local_archive(
            Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet',
            [eros_mpc],
        ),
        initial_time=initial_epoch,
        initial_state=initial_state,
        diameter=load_diameter(eros_mpc),
        **eros_model.params()
    )

    for model in PhotocenterModel:
        config = EstimationConfig(photocenter_model=model,
            observation_reweighting=True, chi2_recovery=7, chi2_rejection=8,
                                  propagation_end=DateTime(2025, 1, 1, 0, 0, 0).epoch())
        estimation = Estimation(config, inputs)

        results = estimation.run_estimation(raise_on_non_converged_estimation=True)

        results.save(output_dir / model.name.lower())



if __name__ == "__main__":
    run_eros_fits()
    # #sample_photocenter_analysis()
    # jobs_list = create_jobs_photocenter_analysis_long_propagation()
    # run_jobs(jobs_list, Path.cwd() / 'output' / 'photocenter' / 'reweighted_long')
    # # jobs_list = create_jobs_photocenter_analysis_long_propagation()
    # run_jobs(jobs_list, Path.cwd() / 'output' / 'photocenter' / 'long')
    #
    # # pass
