"""Run batches of estimations in parallel"""
import logging
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path

from analysis.utils import setup_worker_logging
from simulations import Estimation, EstimationConfig, EstimationInputs


@dataclass
class EstimationJob:
    """A single estimation to run, and where to store its results"""
    config: EstimationConfig
    inputs: EstimationInputs
    save_as: str # Name of the directory the results are stored in
    propagate_covariance: bool = False
    exclude_non_converged: bool = True


def _run_job(job: EstimationJob):
    """Function to pass to workers. Returns (save_as, results), or None if the estimation failed"""
    try:
        estimation = Estimation(job.config, job.inputs)
        results = estimation.run_estimation(
            propagate_covariance=job.propagate_covariance,
            raise_on_non_converged_estimation=job.exclude_non_converged,
        )
    except Exception as e:
        logging.exception(f'Estimation failed for {job.inputs.mpc_number}: {e}')
        return None

    return job.save_as, results


def run_jobs(jobs: list[EstimationJob], output_dir: Path):
    """Run the jobs over a pool of workers and save each result under output_dir"""
    assert output_dir != Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f'Number of estimations to run: {len(jobs)}')
    start_time = time.time()

    context = multiprocessing.get_context('spawn')
    counter = 0
    with context.Pool(processes=multiprocessing.cpu_count() - 2,
                      initializer=setup_worker_logging,
                      initargs=(output_dir / 'errors.log',)) as pool:

        for output in pool.imap_unordered(_run_job, jobs):

            if output is None:
                continue

            save_as, results = output
            results.save(output_dir / save_as)
            counter += 1
            print(f'{counter} / {len(jobs)}')

    print(f'Total elapsed time {time.time() - start_time} seconds')
