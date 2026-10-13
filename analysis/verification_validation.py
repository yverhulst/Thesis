"""Runners and plots for V&V section"""
import pickle
from analysis.utils import gaia_table
import numpy as np
from analysis.runner import EstimationJob, run_jobs
from postprocessing.helpers import normalize_residuals, state_cart_to_kepler, covariance_cart_to_kepler, \
    state_cart_to_cometary, covariance_cart_to_cometary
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
from tudatpy.astro.time_representation import modified_julian_day_to_julian_day, seconds_since_epoch_to_julian_day
from data.jpl import get_jpl_sbdb_covariance
import time

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'vv'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
GAIA_ARCHIVE = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source_archive.parquet'
sns.set_theme(context='paper', style='darkgrid')
spice.load_kernel('data/ephemerides/de440.bsp')
CACHE_DIR = Path.cwd() / 'output' / 'verification_validation' / 'sbdb_cov.pkl' # Contains SBDB states and covariance of sample
OUTPUT_DIR = Path.cwd() / 'output' / 'verification_validation'

def sample_vv(size: int = 1000, save: bool = False):
    """Get a sample of well constrained asteroids for the verification/validation plots
    """
    table = gaia_table()

    # Filter to candidates with high constrained-ness factor
    constr_thres = table['constr'].median()
    table = table[table['constr'] < constr_thres]

    rng = np.random.default_rng(42)

    sample = rng.choice(table['number_mp'], size=size, replace=False)

    if save:
        # Save sample MPC numbers
        with open('validation/sample_vv.pkl', 'wb') as f:
            pickle.dump(sample, f)

    return sample

# def _store_sbdb_cov(sample: list, output_dir: Path) -> None:
#     """Pickle SBDB covariance samples because they are slow to load"""
#     sbdb_covariances = {}
#     for i, mpc in enumerate(sample):
#         print(i)
#         for j in range(10):
#             try:
#                 sbdb_covariances[mpc] = get_jpl_sbdb_covariance(mpc)
#                 break
#             except Exception as e:
#                 print(f'{e}\nRetrying..')
#                 time.sleep(j+1)
#
#                 if j == 9:
#                     raise RuntimeError('Could not retrieve covariance data')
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
    """Perform the estimation at the JPL SBDB epoch (used for comparison with SBDB and GRSS) """
    nominal_jobs = create_jobs_vv()
    new_jobs = []
    with open(sbdb_dir, 'rb') as f: #Load SBDB covariances to get epochs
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
    """Perform estimation at the same epoch as the Gaia observations"""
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

def plot_chi_distribution(ax):
    xx = np.linspace(0,10,100)
    yy = chi.cdf(df=6, x=xx)
    ax.plot(xx, yy, '--', color='red', label=r'$\chi_6$')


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
        # Retrieve fit parameters
        epoch = results.metadata['estimation_epoch']
        cartesian_state = results.estimated_parameters
        cartesian_covariance = results.parameter_covariance
        state_fit = state_cart_to_cometary(cartesian_state,epoch)
        covariance_fit = covariance_cart_to_cometary(cartesian_covariance, cartesian_state, epoch)

        # Retrieve SBDB fit
        assert sbdb_cov[mpc][0] == epoch
        state_sbdb = sbdb_cov[mpc][1]
        covariance_sbdb = sbdb_cov[mpc][2]

        # Compute offset
        state_diff = state_fit - state_sbdb
        mahalanobis_sbdb = np.sqrt(state_diff @ np.linalg.inv(covariance_sbdb) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        data_to_plot.append({'mhd_fit': mahalanobis_fit, 'mhd_sbdb': mahalanobis_sbdb})

    data_to_plot = pd.DataFrame(data_to_plot)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(5,3))
    sns.ecdfplot(
        data_to_plot,
        x='mhd_fit',
        ax=ax,
        label='Own covariance'
    )
    sns.ecdfplot(
        data_to_plot,
        x='mhd_sbdb',
        ax=ax,
        label='SBDB'
    )

    # Plot chi-6 distribution
    plot_chi_distribution(ax)

    ax.legend(fontsize='x-small')
    ax.set(xlabel='Mahalanobis distance', xlim=(0,6))

    fig.savefig(FIG_SAVE_DIR/save_as, bbox_inches='tight', dpi=300)

def plot_comparison_grss(results_batch: dict,
                         grss_results_dir: Path,):
    """Plot comparison with GRSS"""
    # Load in GRSS estimation results
    grss_results = {}
    for dir in grss_results_dir.iterdir():
        name = dir.name
        if not name.endswith('.npz'):
            continue
        mpc_number = int(name.removesuffix('.npz'))
        grss_results[mpc_number] = np.load(dir)

    # Comparison
    data_to_plot = []

    for mpc, results in results_batch.items():
        # Fitted parameters
        epoch = results.metadata['estimation_epoch']
        assert seconds_since_epoch_to_julian_day(epoch) ==\
               modified_julian_day_to_julian_day(grss_results[mpc]['epoch']), 'Epoch do not match'
        cartesian_state = results.estimated_parameters
        cartesian_covariance = results.parameter_covariance
        state_fit = state_cart_to_cometary(cartesian_state,epoch)
        covariance_fit = covariance_cart_to_cometary(cartesian_covariance, cartesian_state, epoch)

        # Get GRSS solution and remove non-grav parameters
        state_grss = grss_results[mpc]['state'][:6]
        covariance_grss = grss_results[mpc]['covariance'][:6,:6]

        # MJD -> JD and Rad -> DEG
        state_grss[2] = modified_julian_day_to_julian_day(state_grss[2])
        state_grss[3:6] = np.rad2deg(state_grss[3:6])
        scaling_matrix = np.diag((1, 1, 1, 180 / np.pi, 180 / np.pi, 180 / np.pi))
        covariance_grss = scaling_matrix @ covariance_grss @ scaling_matrix.T

        # Compute difference
        state_diff = state_fit - state_grss
        mahalanobis_grss = np.sqrt(state_diff @ np.linalg.inv(covariance_grss) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        data_to_plot.append({'mhd_fit': mahalanobis_fit, 'mhd_grss': mahalanobis_grss})

    data_to_plot = pd.DataFrame(data_to_plot)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(5,3))
    sns.ecdfplot(
        data_to_plot,
        x='mhd_fit',
        ax=ax,
        label='Own covariance'
    )
    sns.ecdfplot(
        data_to_plot,
        x='mhd_grss',
        ax=ax,
        label='GRSS'
    )
    plot_chi_distribution(ax)

    ax.legend(fontsize='x-small')
    ax.set(xlabel='Mahalanobis distance', xlim=(0,6))




if __name__ == '__main__':
    # jobs = create_jobs_vv(True)
    # run_jobs(jobs, Path.cwd() / 'output' / 'verification_validation' / 'nominal_short_span')
    #sample_vv()
    plot_comparison_sbdb(
        collect_results(OUTPUT_DIR / 'sbdb_epoch')
    )
    plot_comparison_grss(
        collect_results(OUTPUT_DIR / 'sbdb_epoch'),
        Path.cwd() / 'output' / 'grss' / 'vv'
    )
    # plot_comparison_grss(
    #     collect_results(OUTPUT_DIR / 'sbdb_epoch'),
    #     Path.cwd() / 'output' / 'grss' / 'vv'
    # )
    plt.show()
    # plot_comparison_sbdb(
    #     collect_results(Path.cwd( )/ 'output' / 'vv_sbdb')
    # )
    # plot_comparison_gaia_archive(
    #     collect_results(Path.cwd( )/ 'output' / 'vv_gaia')
    # )
    # plt.show()