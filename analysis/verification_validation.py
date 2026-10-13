"""Runners and plots for V&V section"""
import pickle
from analysis.utils import gaia_table
import numpy as np
from analysis.runner import EstimationJob, run_jobs
from postprocessing.helpers import normalize_residuals, state_cart_to_kepler, covariance_cart_to_kepler, \
    state_cart_to_cometary, covariance_cart_to_cometary, state_cometary_to_cart, RAD2MAS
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
SBDB_DIR = Path.cwd() / 'output' / 'vv' / 'sbdb_cov.pkl' # Contains SBDB states and covariance of sample
GRSS_DIR = Path.cwd() / 'output' / 'grss' / 'vv'
OUTPUT_DIR = Path.cwd() / 'output' / 'vv'

def sample_vv(size: int = 5, seed: int = 42):
    """Get a sample of asteroids for the verification/validation plots
    Limit to MBA objects (most common in Gaia FPR) and those with >500 observations to prevent bad fits as a result
    of lack of data.
    """
    table = gaia_table()
    table = table[table['class'] == 'MBA'] # Most common class
    table = table[table['num_of_obs'] > 500]

    rng = np.random.default_rng(seed)

    sample = list(rng.choice(table['number_mp'], size=size, replace=False))

    print(sample)

    return sample

def retrieve_sbdb_covariances(sample: list, output_dir: Path) -> None:
    """Retrieve and pickle SBDB covariance samples"""
    sbdb_covariances = {}
    for i, mpc in enumerate(sample):
        print(i)
        for j in range(10):
            try:
                sbdb_covariances[mpc] = get_jpl_sbdb_covariance(mpc)
                break
            except Exception as e:
                print(f'{e}\nRetrying..')
                time.sleep(j+1)

                if j == 9:
                    raise RuntimeError('Could not retrieve covariance data')

    with open(output_dir / 'sbdb_cov.pkl', 'wb') as f:
        pickle.dump(sbdb_covariances, f)


def create_jobs_vv(sample: list,
                   at_epoch: str = 'Gaia') -> list[EstimationJob]:
    """Create EstimationJobs for verification/validation

    Parameters
    ----------
    sample : list
        Sample as MPC numbers
    at_epoch : str
        Options: Gaia, SBDB. Decides at which epoch the estimation is performed."""
    # Load SBDB propagations to get epochs of orbits
    with open(SBDB_DIR, 'rb') as f:
        sbdb_propagations = pickle.load(f)

    jobs = []
    for mpc in sample:
        config = EstimationConfig()
        if at_epoch == 'Gaia':
            config = replace(config,estimation_epoch= gaia_table().loc[mpc, 'epoch_state_vector'])
        elif at_epoch == 'SBDB':
            buffer = 30 * 86400
            sbdb_epoch = sbdb_propagations[mpc][0]
            if sbdb_epoch < config.propagation_start:
                config = replace(config, propagation_start=sbdb_epoch - buffer)
            if sbdb_epoch > config.propagation_end:
                config = replace(config, propagation_end=sbdb_epoch + buffer)
            config = replace(config, estimation_epoch=sbdb_epoch)
        else:
            raise ValueError
        jobs.append(
            EstimationJob(
                config,
                EstimationInputs.load_defaults(mpc),
                save_as= str(mpc),
            )
        )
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
        residuals = results.residuals_al_ac
        residuals_normalized = normalize_residuals(
            residuals,results.astrometry_table
        )[flags]
        residuals = results.residuals_al_ac[flags] * RAD2MAS
        for r, rn in zip(residuals, residuals_normalized):
            data_to_plot.append(
                {'r_al': r[1], 'r_ac': r[2], 'rn_al': rn[1], 'rn_ac': rn[2]}
            )

    data_to_plot = pd.DataFrame(data_to_plot)

    fig, axes = plt.subplots(2,2, constrained_layout=True, figsize=(6,5))
    components = ('r_al', 'r_ac', 'rn_al', 'rn_ac')
    labels = (r'$\Delta AL$ (mas)', r'$\Delta AC$ (mas)', r'$\Delta AL / \sigma_{AL}$', r'$\Delta AC / \sigma_{AC}$')

    for i, ax in enumerate(axes.flat):
        sns.histplot(
            data_to_plot,
            x=components[i],
            stat='density',
            ax=ax
        )
        if components[i] in ('rn_al', 'rn_ac'):
            plot_standard_normal(ax)

        ax.set(xlabel=labels[i])
        mean = data_to_plot[components[i]].mean()
        std = data_to_plot[components[i]].std()
        annotate(mean, std, ax)

    fig.savefig(FIG_SAVE_DIR / save_as, bbox_inches='tight', dpi=300)

def compute_distance_sbdb(results_batch: dict,) -> pd.DataFrame:
    """Compute distances between fits and SBDB"""
    with open(SBDB_DIR, 'rb') as f:
        sbdb_propagations = pickle.load(f)

    data = []
    for mpc, results in results_batch.items():
        # Retrieve fit parameters
        epoch = results.metadata['estimation_epoch']
        cartesian_state = results.estimated_parameters
        cartesian_covariance = results.parameter_covariance
        state_fit = state_cart_to_cometary(cartesian_state,epoch)
        covariance_fit = covariance_cart_to_cometary(cartesian_covariance, cartesian_state, epoch)

        # Retrieve SBDB fit
        assert sbdb_propagations[mpc][0] == epoch
        state_sbdb = sbdb_propagations[mpc][1]
        cartesian_state_sbdb = state_cometary_to_cart(state_sbdb, epoch)
        covariance_sbdb = sbdb_propagations[mpc][2]

        # Compute offset
        state_diff = state_fit - state_sbdb
        mahalanobis_sbdb = np.sqrt(state_diff @ np.linalg.inv(covariance_sbdb) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        position_diff = np.linalg.norm((cartesian_state - cartesian_state_sbdb)[:3])

        data.append(
            {
                'MPC': mpc,
                r'$D_{SBDB}$': f'{mahalanobis_sbdb:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{SBDB}$ (m)': position_diff,
            }
        )

    return pd.DataFrame(data)


def compute_distance_gaia(results_batch: dict, ) -> pd.DataFrame:
    """Compute distances between fits and SBDB"""
    data = []
    for mpc, results in results_batch.items():
        # Retrieve fit parameters
        epoch = results.metadata['estimation_epoch']
        state_fit = results.estimated_parameters
        covariance_fit = results.parameter_covariance

        # Retrieve Gaia fit
        epoch_gaia, state_gaia = get_state_from_gaia_archive(mpc, GAIA_ARCHIVE,frame_origin='SSB')
        assert epoch == epoch_gaia
        covariance_gaia = get_state_covariance_from_gaia_archive(mpc, GAIA_ARCHIVE)[1]

        # Compute offset
        state_diff = state_fit - state_gaia
        mahalanobis_gaia = np.sqrt(state_diff @ np.linalg.inv(covariance_gaia) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        position_diff = np.linalg.norm(state_diff[:3])

        data.append(
            {
                'MPC': mpc,
                r'$D_{Gaia}$': f'{mahalanobis_gaia:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{Gaia}$ (m)': position_diff,
            }
        )

    return pd.DataFrame(data)

def compute_distance_grss(results_batch: dict,) -> pd.DataFrame:
    """Compute distances to GRSS solution"""
    # Load GRSS propagations into a dict
    grss_results = {}
    for dir in GRSS_DIR.iterdir():
        name = dir.name
        if not name.endswith('.npz'):
            continue
        mpc_number = int(name.removesuffix('.npz'))
        grss_results[mpc_number] = np.load(dir)

    data = []
    for mpc, results in results_batch.items():
        # Retrieve fit parameters
        epoch = results.metadata['estimation_epoch']
        cartesian_state = results.estimated_parameters
        cartesian_covariance = results.parameter_covariance
        state_fit = state_cart_to_cometary(cartesian_state, epoch)
        covariance_fit = covariance_cart_to_cometary(cartesian_covariance, cartesian_state, epoch)

        # Get GRSS fit
        epoch_grss = grss_results[mpc]['epoch']
        assert modified_julian_day_to_julian_day(epoch_grss) == \
            seconds_since_epoch_to_julian_day(epoch)
        state_grss = grss_results[mpc]['state'][:6]
        covariance_grss = grss_results[mpc]['covariance'][:6, :6]

        # MJD -> JD and Rad -> DEG
        state_grss[2] = modified_julian_day_to_julian_day(state_grss[2])
        state_grss[3:6] = np.rad2deg(state_grss[3:6])
        scaling_matrix = np.diag((1, 1, 1, 180 / np.pi, 180 / np.pi, 180 / np.pi))
        covariance_grss = scaling_matrix @ covariance_grss @ scaling_matrix.T

        # Compute difference
        state_diff = state_fit - state_grss
        mahalanobis_grss = np.sqrt(state_diff @ np.linalg.inv(covariance_grss) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        cartesian_state_grss = state_cometary_to_cart(state_grss, epoch)
        position_diff = np.linalg.norm((cartesian_state_grss - cartesian_state)[:3])

        data.append(
            {
                'MPC': mpc,
                r'$D_{GRSS}$': f'{mahalanobis_grss:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{GRSS}$ (m)': position_diff,
            }
        )


    return pd.DataFrame(data)


if __name__ == '__main__':
    # sample = sample_vv()
    # #_store_sbdb_cov(sample, Path('output/vv'))
    # jobs = create_jobs_vv(sample, 'Gaia')
    # run_jobs(jobs, Path('output/vv/gaia_epoch'))

    results_gaia = collect_results(OUTPUT_DIR / 'gaia_epoch')
    results_sbdb = collect_results(OUTPUT_DIR / 'sbdb_epoch')
    #plot_residuals(results_gaia)
    #plt.show()
    r1 = compute_distance_gaia(results_gaia)
    r2 = compute_distance_sbdb(results_sbdb)
    r3 = compute_distance_grss(results_sbdb)
    table = pd.merge(r1, r2, on='MPC')
    table = pd.merge(table, r3, on='MPC')
    print_options = dict(bold_rows=True, index=False, float_format='%.2f', column_format='lrrrrrr')
    print(table.to_latex(**print_options))

