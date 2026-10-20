"""Run batches of estimations in parallel"""
import logging
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from simulations import Estimation, EstimationConfig, EstimationInputs

_output_dir: Path | None = None

def setup_workers(output_dir: Path):
    """Pool initializer, makes each worker write its log messages to the given file"""
    global _output_dir
    _output_dir = output_dir

    logging.basicConfig(
        filename=output_dir/'errors.log',
        level=logging.ERROR,
        format='%(asctime)s [pid %(process)d] %(message)s',
    )


@dataclass
class EstimationJob:
    """A single estimation to run, and where to store its results"""
    config: EstimationConfig
    inputs: EstimationInputs
    save_as: str # Name of the directory the results are stored in
    propagate_covariance: bool = False
    exclude_non_converged: bool = True


def _run_job(job: EstimationJob) -> bool:
    """Function to pass to workers. Returns boolean flag of job success"""
    success = False

    try:
        estimation = Estimation(job.config, job.inputs)
        results = estimation.run_estimation(
            verbose=False,
            propagate_covariance=job.propagate_covariance,
            raise_on_non_converged_estimation=job.exclude_non_converged,
        )
        results.save(_output_dir / job.save_as)
        success = True

    except Exception as e:
        logging.exception(f'Estimation failed for {job.inputs.mpc_number}: {e}')

    return success


def run_jobs(jobs: list[EstimationJob], output_dir: Path, number_of_processes: int = 10):
    """Run the jobs over a pool of workers and save each result under output_dir"""
    assert output_dir != Path.cwd()
    assert number_of_processes <= multiprocessing.cpu_count()
    output_dir.mkdir(parents=True, exist_ok=False)

    number_of_jobs = len(jobs)
    successes = 0
    failures = 0

    print('Starting multiprocessing')
    start_time = time.time()
    context = multiprocessing.get_context('spawn')
    with context.Pool(processes=number_of_processes,
                      initializer=setup_workers,
                      initargs=(output_dir,)) as pool:

        for i, job_success in enumerate(pool.imap_unordered(_run_job, jobs)):
            if job_success:
                successes += 1
            else:
                failures += 1
            print(f'{i+1} / {number_of_jobs} done')

    print(f'Total elapsed time {time.time() - start_time} seconds')
    print(f'Successes: {successes}')
    print(f'Failures: {failures}')
