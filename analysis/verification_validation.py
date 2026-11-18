"""Runners and plots for V&V section"""
import pickle
from analysis.utils import gaia_table
import numpy as np
from analysis.runner import EstimationJob, run_jobs
from postprocessing.helpers import normalize_residuals, state_cart_to_kepler, covariance_cart_to_kepler, \
    state_cart_to_cometary, covariance_cart_to_cometary, state_cometary_to_cart, RAD2MAS, \
    interpolate_state_history_arrays, get_position_diff_for_plots, epochs_to_years, covariance_cometary_to_cart
from postprocessing.plotters import plot_rsw_differences
from simulations import EstimationInputs, EstimationConfig, EstimationResults, DynamicsConfig, RelativisticDynamics, \
    SmallBodyPerturbations, PhotocenterModel, LightDeflection, LightTimeCorrectionType, LightTimeCorrectionBodies
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from dataclasses import replace
from tudatpy.interface import spice
from data.gaia import get_state_from_gaia_archive, get_state_covariance_from_gaia_archive
from simulations import Estimation
import pandas as pd
from tudatpy.astro.time_representation import modified_julian_day_to_julian_day, seconds_since_epoch_to_julian_day
from data.jpl import get_jpl_sbdb_covariance
import time
from validation.utils import read_jpl_table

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
    if at_epoch == 'Gaia': # Config adjusted to match GAIA
        config = EstimationConfig(
            dynamics=DynamicsConfig(small_body_perturbations=SmallBodyPerturbations.NONE, sun_j2=False,),
            photocenter_model=PhotocenterModel.NONE,

        )
    elif at_epoch == 'SBDB':
        config = EstimationConfig(
            dynamics=DynamicsConfig(small_body_perturbations=SmallBodyPerturbations.MOST_MASSIVE_16,),
        )
    else:
        raise ValueError

    for mpc in sample:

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

def estimate_5309() -> None:
    """Estimate asteroid 5309 with the worse models"""
    epoch, state_gaia = get_state_from_gaia_archive(5309, GAIA_ARCHIVE, 'SSB')
    config = EstimationConfig(
        dynamics=DynamicsConfig(
            relativistic_eom=RelativisticDynamics.SCHWARZSCHILD,
            small_body_perturbations=SmallBodyPerturbations.NONE,

        ),
        photocenter_model=PhotocenterModel.NONE,
        light_bending_bodies=LightDeflection.SUN_ONLY,
        light_time_correction_type=LightTimeCorrectionType.EUCLIDIAN,
        estimation_epoch=epoch,
    )
    inputs = EstimationInputs.load_defaults(5309)
    e = Estimation(config, inputs)
    results = e.run_estimation()

    # Compute new Mahalanobis distance
    state = results.estimated_parameters
    _, covariance_gaia = get_state_covariance_from_gaia_archive(5309, GAIA_ARCHIVE)

    mahalanobis = np.sqrt(
        (state - state_gaia) @ np.linalg.inv(covariance_gaia) @ (state - state_gaia)
    )
    print(f'New Mahalanobis {mahalanobis}')
    print(f'New position difference {np.linalg.norm((state - state_gaia)[:3])}')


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

    fig, axes = plt.subplots(2,2, constrained_layout=True, figsize=(6,4))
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

def plot_residuals_over_time(results_batch: dict,
                             mpc: int = 5309,
                             save_as: str = None):
    """Plot AL/AC residuals over time for a single asteroid, both unnormalized and normalized"""
    results = results_batch[mpc]
    flags = results.outlier_rejection_flags
    residuals = results.residuals_al_ac[flags]
    residuals_normalized = normalize_residuals(
        results.residuals_al_ac, results.astrometry_table
    )[flags]
    epochs = epochs_to_years(residuals[:, 0])

    fig, axes = plt.subplots(2, 2, sharex=True, constrained_layout=True, figsize=(6, 4))
    data = (residuals[:, 1] * RAD2MAS, residuals[:, 2] * RAD2MAS, residuals_normalized[:, 1], residuals_normalized[:, 2])
    labels = (r'$\Delta AL$ (mas)', r'$\Delta AC$ (mas)', r'$\Delta AL / \sigma_{AL}$', r'$\Delta AC / \sigma_{AC}$')

    for ax, y, label in zip(axes.flat, data, labels):
        sns.scatterplot(x=epochs, y=y, ax=ax)
        ax.set(ylabel=label)
    for ax in axes[1]:
        ax.set(xlabel='Epochs (yr)')

    fig.savefig(FIG_SAVE_DIR / (save_as or f'{mpc}_residuals_over_time.pdf'), bbox_inches='tight', dpi=300)

def position_uncertainty(cartesian_covariance):
    """Compute position uncertainty from Cartesian covariance matrix"""
    return np.linalg.norm(np.sqrt(np.diag(cartesian_covariance)[:3]))


def compute_difference_wrt_sbdb(results_batch: dict, ):
    """Compute difference of orbit fits and covariance to JPL SBDB"""
    with open(SBDB_DIR, 'rb') as f:
        sbdb_propagations = pickle.load(f)

    distances = []
    sigmas = []

    for mpc, results in results_batch.items():
        # Retrieve fit parameters
        epoch = results.metadata['estimation_epoch']
        cartesian_state = results.estimated_parameters
        cartesian_covariance = results.parameter_covariance
        state_fit = state_cart_to_cometary(cartesian_state,epoch)
        covariance_fit = covariance_cart_to_cometary(cartesian_covariance, cartesian_state, epoch)

        # Retrieve SBDB fit (already in standard cometary elements)
        assert sbdb_propagations[mpc][0] == epoch
        state_sbdb = sbdb_propagations[mpc][1]
        cartesian_state_sbdb = state_cometary_to_cart(state_sbdb, epoch)
        covariance_sbdb = sbdb_propagations[mpc][2]
        cartesian_covariance_sbdb = covariance_cometary_to_cart(covariance_sbdb, state_sbdb, epoch)

        # Compute offset
        state_diff = state_fit - state_sbdb
        mahalanobis_sbdb = np.sqrt(state_diff @ np.linalg.inv(covariance_sbdb) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        position_diff = np.linalg.norm((cartesian_state - cartesian_state_sbdb)[:3])

        # Compute position sigmas
        sigma_sbdb = position_uncertainty(cartesian_covariance_sbdb)
        sigma_fit = position_uncertainty(cartesian_covariance)
        sigma_ratio = sigma_sbdb / sigma_fit
        distances.append(
            {
                'MPC': mpc,
                r'$D_{SBDB}$': f'{mahalanobis_sbdb:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{SBDB}$ (m)': position_diff,
            }
        )
        sigmas.append(
            {
                'MPC': mpc,
                r'$\sigma_{r,SBDB}$ (m)':sigma_sbdb,
                r'$\sigma_{r,SBDB}/\sigma_{r,fit}$': sigma_ratio
            }
        )

    return pd.DataFrame(distances), pd.DataFrame(sigmas)


def compute_distance_gaia(results_batch: dict, ):
    """Compute distances between fits and SBDB"""
    distances = []
    sigmas = []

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

        # Compute sigmas
        sigma_gaia = position_uncertainty(covariance_gaia)
        sigma_fit = position_uncertainty(covariance_fit)
        sigma_ratio = sigma_gaia / sigma_fit

        distances.append(
            {
                'MPC': mpc,
                r'$D_{Gaia}$': f'{mahalanobis_gaia:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{Gaia}$ (m)': position_diff,
            }
        )
        sigmas.append(
            {
                'MPC': mpc,
                r'$\sigma_{r,Gaia}$ (m)': sigma_gaia,
                r'$\sigma_{r,Gaia}/\sigma_{r,fit}$': sigma_ratio
            }
        )

    return pd.DataFrame(distances), pd.DataFrame(sigmas)


def compute_distance_grss(results_batch: dict,) :
    """Compute distances to GRSS solution"""
    # Load GRSS propagations into a dict
    grss_results = {}
    for dir in GRSS_DIR.iterdir():
        name = dir.name
        if not name.endswith('.npz'):
            continue
        mpc_number = int(name.removesuffix('.npz'))
        grss_results[mpc_number] = np.load(dir)

    distances = []
    sigmas = []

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

        # Convert Cometary element units to standard MJD -> JD and Rad -> DEG
        state_grss[2] = modified_julian_day_to_julian_day(state_grss[2])
        state_grss[3:6] = np.rad2deg(state_grss[3:6])
        scaling_matrix = np.diag((1, 1, 1, 180 / np.pi, 180 / np.pi, 180 / np.pi))
        covariance_grss = scaling_matrix @ covariance_grss @ scaling_matrix.T
        cartesian_covariance_grss = covariance_cometary_to_cart(covariance_grss, state_grss, epoch)

        # Compute difference
        state_diff = state_fit - state_grss
        mahalanobis_grss = np.sqrt(state_diff @ np.linalg.inv(covariance_grss) @ state_diff.T)
        mahalanobis_fit = np.sqrt(state_diff @ np.linalg.inv(covariance_fit) @ state_diff.T)
        cartesian_state_grss = state_cometary_to_cart(state_grss, epoch)
        position_diff = np.linalg.norm((cartesian_state_grss - cartesian_state)[:3])

        # Compute sigmas
        sigma_grss = position_uncertainty(cartesian_covariance_grss)
        sigma_fit = position_uncertainty(cartesian_covariance)
        sigma_ratio = sigma_grss / sigma_fit

        distances.append(
            {
                'MPC': mpc,
                r'$D_{GRSS}$': f'{mahalanobis_grss:.2f} ({mahalanobis_fit:.2f})',
                r'$\Delta \mathbf{r}_{GRSS}$ (m)': position_diff,
            }
        )
        sigmas.append(
            {
                'MPC': mpc,
                r'$\sigma_{r,GRSS}$ (m)': sigma_grss,
                r'$\sigma_{r,GRSS} / \sigma_{r,fit}$': sigma_ratio,
            }
        )


    return pd.DataFrame(distances), pd.DataFrame(sigmas)


def plot_difference_over_time_wrt_horizons(results_batch: dict, save_as: str = '5309_wrt_horizons.pdf') -> None:
    """Plot position difference of asteroid 5309 over time wrt Horizons orbit"""
    # Load estimation
    fitted_results = results_batch[5309]
    state_history = fitted_results.state_history
    epochs = state_history[:,0]

    # Load JPL results
    jpl_result = read_jpl_table('validation/jpl_ephemeris_tables/5309.csv')
    state_history_jpl = jpl_result[['JDTDB','X','Y','Z','VX','VY','VZ']].to_numpy()

    rtn_sigma_jpl = jpl_result[['JDTDB','R_s','T_s','N_s']].to_numpy()

    # Plot
    axes = plot_rsw_differences(
        state_history,
        state_history_jpl,
        label=r"$\Delta r$"
    )

    sigma_level = 3
    for i, ax in enumerate(axes.flat, start=1):
        ax.fill_between(
            epochs_to_years(rtn_sigma_jpl[:,0]),
            sigma_level * rtn_sigma_jpl[:,i],
            -sigma_level * rtn_sigma_jpl[:,i],
            alpha=.2,
            label=str(sigma_level) + r'$\sigma_{JPL}$'
        )
        ax.set_xlim(min(epochs_to_years(epochs)),
                    max(epochs_to_years(epochs)))
        if i == 1:
            ax.legend(loc='upper right')

    plt.savefig(FIG_SAVE_DIR/save_as, bbox_inches='tight', dpi=300)

if __name__ == '__main__':
    # sample = sample_vv()
    # #_store_sbdb_cov(sample, Path('output/vv'))
    # jobs = create_jobs_vv(sample, 'Gaia')
    # run_jobs(jobs, Path('output/vv/gaia_epoch'))
    results_sbdb = collect_results(OUTPUT_DIR / 'sbdb_epoch')
    plot_residuals(results_sbdb)
    plot_residuals_over_time(results_sbdb)
    plot_difference_over_time_wrt_horizons(results_sbdb)
    # plot_difference_over_time_wrt_horizons(results_sbdb)
    # plt.show()
    # estimate_5309()
    results_gaia = collect_results(OUTPUT_DIR / 'gaia_epoch')

    # plot_residuals(results_gaia)
    # plt.show()
    d1, s1 = compute_distance_gaia(results_gaia)
    d2, s2 = compute_difference_wrt_sbdb(results_sbdb)
    d3, s3 = compute_distance_grss(results_sbdb)
    table_distances = pd.merge(d1, d2, on='MPC')
    table_distances = pd.merge(table_distances, d3, on='MPC')
    table_sigmas = pd.merge(s1, s2, on='MPC')
    table_sigmas = pd.merge(table_sigmas, s3, on='MPC')
    print_options = dict(bold_rows=True, index=False, float_format='%.2f', column_format='lrrrrrr')

    print(table_distances.to_latex(**print_options))
    print(table_sigmas.to_latex(**print_options))
    plt.show()

