"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from dataclasses import replace
from pathlib import Path
from data.gaia import GaiaAsteroids
import time
from simulations import (EstimationConfig,
                         SmallBodyPerturbations,
                         SmallBodyEphemerisType, DynamicsConfig, EstimationResults, Propagation, EstimationInputs)
from analysis.utils import setup_worker_logging, get_sample_high_accuracy_data, \
    collect_estimation_input_objects, do_estimation, collect_estimation_result_objects, do_estimation_half_span, \
    do_pre_fit
import multiprocessing


def run_estimation_process(output_dir: Path, estimation_function):
    """Code to run the estimation and store results"""
    # Set up output directory
    assert output_dir != Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=False)

    print('Loading orbit data from Gaia archive...')
    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(archive_path)

    print('Selecting test cases...')
    test_cases = get_sample_high_accuracy_data(number_per_class=100, gaia_asteroids=gaia_asteroids, show_scatter=True)

    print('Fetching estimation input data...')
    estimation_inputs_dict = collect_estimation_input_objects(
        test_cases,
        gaia_asteroids
    )

    inputs = []
    for mpc in test_cases:
        for small_body_model in SmallBodyPerturbations:
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            inputs += [
                (EstimationConfig(dynamics=dynamics_config),estimation_inputs_dict[mpc])
            ]

    number_of_estimations = len(inputs)
    print(f'Number of estimations to run: {number_of_estimations}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    counter = 0
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(estimation_function, inputs):

            if output is None:
                continue

            model_name = output.config['dynamics']['small_body_perturbations'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)
            counter += 1
            print(f'{counter} / {number_of_estimations}')

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')


def run_prefit_process(output_dir: Path, results_collection: dict):
    """Code to load in existing results and use those to perform prefit runs"""
    # Set up output directory
    output_dir.mkdir(parents=True, exist_ok=False)

    archive_path = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet'
    asteroids_with_results = [mpc for mpc, res in results_collection.items() if len(res) == 4]
    estimation_inputs_per_mpc = collect_estimation_input_objects(
        asteroids_with_results,
        GaiaAsteroids.load_from_local_archive(archive_path)
    )

    # Adjust initial states of the estimation inputs for all asteroids and models
    estimation_inputs_per_mpc_per_model = {mpc: {} for mpc in estimation_inputs_per_mpc.keys()}

    for mpc_number in asteroids_with_results:
        inputs = estimation_inputs_per_mpc[mpc_number]

        # Adjust the initial state to correspond to the estimated parameters for each model
        for small_body_model in SmallBodyPerturbations:

            model_name = small_body_model.name.lower()
            results_object = results_collection[mpc_number][model_name]

            estimation_inputs_per_mpc_per_model[mpc_number][small_body_model] = replace(
                inputs,
                initial_time = results_object.config['estimation_epoch'],
                initial_state = results_object.estimated_parameters
            )


    inputs = []
    for mpc in asteroids_with_results:
        for small_body_model in SmallBodyPerturbations:
            dynamics_config = DynamicsConfig(small_body_perturbations=small_body_model,
                                             small_body_ephemeris_type=SmallBodyEphemerisType.INTERPOLATED_SPICE)
            inputs += [
                (EstimationConfig(dynamics=dynamics_config),
                 estimation_inputs_per_mpc_per_model[mpc][small_body_model])
            ]

    number_of_estimations = len(inputs)
    print(f'Number of estimations to run: {number_of_estimations}')

    num_cores = multiprocessing.cpu_count() - 2

    print('Starting multiprocessing')
    start_time = time.time()

    multiprocessing.set_start_method('spawn')
    counter = 0
    with multiprocessing.Pool(processes=num_cores,
                              initializer=setup_worker_logging,
                              initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(do_pre_fit, inputs):

            if output is None:
                continue

            model_name = output.config['dynamics']['small_body_perturbations'].name.lower()
            file_name = str(output.metadata['mpc_number']) + '_' + model_name

            output.save(output_dir / file_name)
            counter += 1
            print(f'{counter} / {number_of_estimations}')

    end_time = time.time()
    print(f'Total elapsed time {end_time - start_time} seconds')




if __name__ == "__main__":
    pass



