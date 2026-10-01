"""Runners and plots for V&V section"""
import pickle
from analysis.utils import gaia_table
import numpy as np
from analysis.runner import EstimationJob, run_jobs
from postprocessing.helpers import normalize_residuals, state_cart_to_kepler, covariance_cart_to_kepler, state_cart_to_cometary
from simulations import EstimationInputs, EstimationConfig, EstimationResults
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from dataclasses import replace
from tudatpy.interface import spice
from data.gaia import get_state_from_gaia_archive, get_state_covariance_from_gaia_archive
from scipy.stats import chi, chi2
import pandas as pd

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'vv'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
GAIA_ARCHIVE = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source_archive.parquet'
sns.set_theme(context='paper', style='darkgrid')
spice.load_kernel('data/ephemerides/de440.bsp')
CACHE_DIR = Path.cwd() / 'output' / 'misc' / 'sbdb_cov.pkl'

def sample_vv(size: int = 1000):
    """Get a sample of well constrained asteroids for the verification/validation plots
    """
    table = gaia_table()

    # Filter to candidates with high constrained-ness factor
    constr_thres = table['constr'].median()
    table = table[table['constr'] < constr_thres]

    rng = np.random.default_rng(42)

    return rng.choice(table['number_mp'], size=size, replace=False)

# def _store_sbdb_cov(sample: list, output_dir: Path) -> None:
#     """Pickle SBDB covariance samples because they are slow to load"""
#     sbdb_covariances = {}
#     for i, mpc in enumerate(sample):
#         time.sleep(.5) # Prevent server overload
#         sbdb_covariances[mpc] = get_jpl_sbdb_covariance(mpc)
#         print(i)
#
#     with open(output_dir / 'sbdb_cov.pkl', 'wb') as f:
#         pickle.dump(sbdb_covariances, f)


def create_jobs_vv(half_span: bool = False) -> list[EstimationJob]:
    """Create EstimationJobs for V/V"""
    sample = sample_vv()
    default_config = EstimationConfig()

    jobs = [EstimationJob(
        default_config,
        EstimationInputs.load_defaults(mpc),
        str(mpc),
        False,
        True) for mpc in sample]

    if half_span: # Cut nominal observation span in half, to only first half of observations
        observation_end = (default_config.observation_start + default_config.observation_end)/2

        jobs = [
            replace(
                job,
                config=replace(default_config, observation_end=observation_end),
            )
            for job in jobs
        ]
    return jobs

def create_jobs_vv_sbdb_epoch(sbdb_dir = CACHE_DIR)-> list[EstimationJob]:
    """Use SBDB epoch for estimations for V&V purposes """
    nominal_jobs = create_jobs_vv()
    new_jobs = []
    with open(sbdb_dir, 'rb') as f:
        sbdb_cov = pickle.load(f)

    for job in nominal_jobs:
        mpc = job.inputs.mpc_number
        config = EstimationConfig()
        sbdb_epoch = sbdb_cov[mpc][0]

        # Check if SBDB epoch is later or earlier than nominal propagation span
        # If so, extend the propagation arc
        buffer = 86400
        if sbdb_epoch > config.propagation_end:
            config = replace(config, propagation_end=sbdb_epoch + buffer)
        if sbdb_epoch < config.propagation_start:
            config = replace(config, propagation_start=sbdb_epoch - buffer)
        config = replace(config, estimation_epoch=sbdb_epoch)

        new_jobs.append(
            replace(
                job,
                config=config,
            )
        )

    return new_jobs

def create_jobs_vv_gaia_epoch()-> list[EstimationJob]:
    """Use Gaia epoch for estimations for V&V purposes """
    nominal_jobs = create_jobs_vv()
    new_jobs = []

    for job in nominal_jobs:
        mpc = job.inputs.mpc_number
        config = EstimationConfig()
        gaia_epoch = gaia_table().loc[mpc, 'epoch_state_vector']
        config = replace(config, estimation_epoch=gaia_epoch)

        new_jobs.append(
            replace(
                job,
                config=config,
            )
        )

    return new_jobs


def collect_results(results_dir: Path) -> dict:
    """Collect V/V estimation results in a dict keyed by MPC"""
    results_batch = {}

    for dir in results_dir.iterdir():
        if not dir.is_dir():
            continue
        mpc_number = int(dir.name)
        results_batch[mpc_number] = EstimationResults.load(dir)

    return results_batch

def annotate(mean, std, ax):
    ax.text(
        0.97,
        0.97,
        s=f'Mean {mean:.3f}\n Std {std:.3f}',
        ha='right',
        va='top',
        transform=ax.transAxes,
        fontsize='x-small',
        bbox={'boxstyle': 'square', 'facecolor': 'white'}
    )

def plot_standard_normal(ax):
    # N(0,1) distribution
    xx = np.linspace(-5, 5, 100)
    yy = norm.pdf(xx, loc=0, scale=1)
    ax.plot(xx, yy, '--', color='red')

def plot_residuals(results_batch: dict,
                   save_as: str = 'vv_residuals.pdf'):
    """Plot normalized residuals"""
    data_to_plot = []

    for mpc_number, results in results_batch.items():
        # Take AL residuals, drop outlieres, normalize
        flags = results.outlier_rejection_flags
        residuals_normalized = normalize_residuals(
            results.residuals_al_ac,results.astrometry_table)
        residuals = residuals_normalized[flags, 1]
        data_to_plot.append(residuals)

    data_to_plot = np.concatenate(data_to_plot)

    # Mean/std
    mean = np.mean(data_to_plot)
    std = np.std(data_to_plot)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.histplot(
        x=data_to_plot,
        ax=ax,
        stat='density',
        bins=100
    )

    plot_standard_normal(ax)
    annotate(mean, std, ax)
    ax.set_xlabel(r'$\Delta AL / \sigma_{AL}$')

    fig.savefig(FIG_SAVE_DIR / save_as, bbox_inches='tight', dpi=300)

def plot_prediction_test(results_batch_short: dict,
                         results_batch_long: dict,
                         save_as: str = 'vv_prediction_test.pdf'):
    """Plot prediction test results"""
    data_to_plot = []

    for mpc_number in results_batch_short:

        results_short = results_batch_short[mpc_number]
        results_long = results_batch_long[mpc_number]

        epoch_short = results_short.config['estimation_epoch']
        epoch_long = results_long.config['estimation_epoch']
        assert epoch_short == epoch_long
        state_short = results_short.estimated_parameters
        state_long = results_long.estimated_parameters
        kepler_short = state_cart_to_kepler(state_short, epoch_short)
        kepler_long = state_cart_to_kepler(state_long, epoch_long)
        kepler_diff = kepler_long - kepler_short
        covariance_short = covariance_cart_to_kepler(
            results_short.parameter_covariance, state_short, epoch_short
        )
        data_to_plot.append(
            kepler_diff[0] / np.sqrt(covariance_short[0,0])
        )

    data_to_plot = np.array(data_to_plot)
    data_to_plot = data_to_plot[np.abs(data_to_plot) < 5] # Exclude outliers (mainly bad estimations from the short arc)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.histplot(
        x=data_to_plot,
        stat='density',
        ax=ax
    )

    ax.set(xlabel=r'$\Delta a/\sigma_{a,short}$')

    # Mean/std
    mean = np.mean(data_to_plot)
    std = np.std(data_to_plot)

    annotate(mean, std, ax)
    plot_standard_normal(ax)

    fig.savefig(FIG_SAVE_DIR / save_as, bbox_inches='tight', dpi=300)


def plot_comparison_gaia_archive(results_batch: dict,
                                 save_as: str = 'vv_comparison_gaia.pdf'):
    """Plot comparison gaia archive"""
    data_to_plot = []

    for mpc, results in results_batch.items():

        state = results.estimated_parameters
        gaia_state = get_state_from_gaia_archive(mpc,
                                                 GAIA_ARCHIVE,
                                                 frame_origin='SSB')[1]
        # # Note: Covariance is in heliocentric coordinates, shouldn't matter much since its just a constant frame displacement
        # gaia_covariance = get_state_covariance_from_gaia_archive(mpc,
        #                                                          GAIA_ARCHIVE,)[1]
        state_diff = state - gaia_state
        data_to_plot.append(
            np.linalg.norm(state_diff[:3]) # Absolute position difference
        )

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4,2.5))
    sns.ecdfplot(
        x=data_to_plot,
        ax=ax
    )
    ax.set(xscale='log', xlabel=r'$\Delta r$ (m)')

    fig.savefig(FIG_SAVE_DIR/save_as, bbox_inches='tight', dpi=300)

def plot_comparison_sbdb(results_batch: dict, sbdb_cache: Path = CACHE_DIR,
                         save_as: str = 'vv_comparison_sbdb.pdf'):
    """Plot comparison with SBDB"""
    data_to_plot = []
    with open(sbdb_cache, 'rb') as f:
        sbdb_cov = pickle.load(f)

    for mpc, results in results_batch.items():
        epoch = results.metadata['estimation_epoch']
        state = results.estimated_parameters
        state = state_cart_to_cometary(state,epoch) # In cometary elements
        sbdb_state = sbdb_cov[mpc][1]
        sbdb_covariance = sbdb_cov[mpc][2] # Cometary

        state_diff = state - sbdb_state
        mahalanobis = np.sqrt(state_diff @ np.linalg.inv(sbdb_covariance) @ state_diff.T)
        data_to_plot.append(mahalanobis)

    fig, ax = plt.subplots(constrained_layout=True, figsize=(4, 2.5))
    sns.ecdfplot(
        x=data_to_plot,
        ax=ax,
        label='Data'
    )
    # Plot chi-6 distribution
    x = np.linspace(0, max(data_to_plot), 100)
    y = chi.cdf(df=6, x=x)
    ax.plot(x, y, label=r'$\chi_6$')

    ax.legend(fontsize='x-small')
    ax.set(xlabel='Mahalanobis distance')

    fig.savefig(FIG_SAVE_DIR/save_as, bbox_inches='tight', dpi=300)


if __name__ == '__main__':
    # jobs = create_jobs_vv_gaia_epoch()
    # run_jobs(jobs, Path.cwd() / 'output' / 'vv_gaia')
    plot_comparison_sbdb(
        collect_results(Path.cwd( )/ 'output' / 'vv_sbdb')
    )
    plot_comparison_gaia_archive(
        collect_results(Path.cwd( )/ 'output' / 'vv_gaia')
    )
    plt.show()