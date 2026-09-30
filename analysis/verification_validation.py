"""Runners and plots for V&V section"""
import pandas as pd
from analysis.utils import gaia_table
import numpy as np
from analysis.runner import EstimationJob, run_jobs
from postprocessing.helpers import RAD2MAS, normalize_residuals, state_cart_to_kepler, covariance_cart_to_kepler
from simulations import EstimationInputs, EstimationConfig, EstimationResults
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from dataclasses import replace
from tudatpy.interface import spice

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' / 'vv'
FIG_SAVE_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(context='paper', style='darkgrid')

def sample_vv(size: int = 1000):
    """Get a sample of well constrained asteroids for the verification/validation plots
    """
    table = gaia_table()

    # Filter to candidates with high constrained-ness factor
    constr_thres = table['constr'].median()
    table = table[table['constr'] < constr_thres]

    rng = np.random.default_rng(42)

    return rng.choice(table['number_mp'], size=size, replace=False)


def create_jobs_vv() -> list[EstimationJob]:
    """Create EstimationJobs for V/V"""
    sample = sample_vv()

    jobs = [EstimationJob(
        EstimationConfig(),
        EstimationInputs.load_defaults(mpc),
        str(mpc),
        False,
        True) for mpc in sample]

    return jobs

def create_jobs_vv_prediction_test() -> list[EstimationJob]:
    """Create EstimationJob objects for V/V prediction test, i.e. using only half of propagations"""
    sample = sample_vv()
    basic_config = EstimationConfig()
    config = replace(basic_config, observation_end=basic_config.estimation_epoch) # Works because estimation_epoch is half-way by default
    jobs = [EstimationJob(
        config,
        EstimationInputs.load_defaults(mpc),
        str(mpc),
        False,
        True) for mpc in sample]

    return jobs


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
    spice.load_standard_kernels()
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


if __name__ == '__main__':

    # jobs = create_jobs_vv()
    #
    # run_jobs(jobs, Path.cwd() / 'output' / 'vv')

    results_batch = collect_results(Path.cwd() / 'output' / 'vv')
    results_batch_short = collect_results(Path.cwd() / 'output' / 'vv_short')
    plot_prediction_test(results_batch_short,results_batch)
    plot_residuals(results_batch)
    plt.show()

    # plt.show()