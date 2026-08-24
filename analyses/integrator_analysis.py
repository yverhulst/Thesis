"""
Select integrator
"""
import pickle
from data.gaia import GaiaAsteroids
from simulations import Estimation, EstimationConfig, FixedRKF, DynamicsConfig, Propagation, VariableRKF, ABM
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
from postprocessing.helpers import interpolate_state_history, interpolate_state_history_arrays
from tudatpy.util import result2array
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.dynamics.propagation_setup.integrator import OrderToIntegrate
from collections import defaultdict
from pathlib import Path
from tudatpy.astro.time_representation import DateTime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context='paper', style='whitegrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' /'integrator_selection'

TEST_CASES = (7092, 673, '2020 LV')
INITIAL_EPOCH = DateTime(2027, 7, 1, 0, 0, 0).epoch() # approx halfway
PROPAGATION_START = DateTime(2025, 1, 1, 0, 0, 0).epoch()
PROPAGATION_END = DateTime(2030, 1, 1, 0, 0, 0).epoch()
# 3200 Phaeton = NEO highly elliptical
# 673 Edda = Circular main-belt
# 2020 LV: NEO close approach with Earth < 0.05 AU


def get_initial_state(asteroid_id, epoch: float = INITIAL_EPOCH) -> np.ndarray:
    """Query JPL Horizons for the cartesian state of an asteroid at an epoch"""
    print(f'Querying Horizons for {asteroid_id}...')
    query = HorizonsQuery(
        query_id=f'{asteroid_id};',
        location='@SSB',
        epoch_list=[epoch]
    )
    return query.cartesian('J2000')[0, 1:] # Cut off time value


def epochs_to_years(epochs) -> np.ndarray:
    """Convert epochs in seconds since J2000 to calendar years"""
    return np.asarray(epochs) / (365.25 * 86400) + 2000


def compare_solutions(benchmark_state_history : dict,
                      other_state_history : dict,
                      interpolation_order: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Compare two solutions with each other. Benchmark is interpolated. Boundaries where no interp is possible are
    removed. Standard 6th order interpolator (consistent with tudat standard)"""
    epochs_other = list(other_state_history.keys())
    epochs_benchmark = list(benchmark_state_history.keys())
    cutoff = int(interpolation_order / 2) # points beyond cutoff time cannot be used for interpolation
    first_interp_node, last_interp_node = epochs_benchmark[cutoff], epochs_benchmark[-cutoff]
    epochs_output = [e for e in epochs_other if first_interp_node < e < last_interp_node]

    benchmark_state_history = interpolate_state_history(benchmark_state_history, epochs_output, interpolation_order)
    other_state_history = {epoch: state for epoch, state in other_state_history.items() if epoch in epochs_output}

    r1 = result2array(benchmark_state_history)[:, 1:4] # Positions
    r2 = result2array(other_state_history)[:, 1:4]
    r_diff = np.linalg.norm(r1 - r2, axis=1)

    return np.array(epochs_output), r_diff


def plot_benchmark_comparison(asteroid_ids: list,
                              step_sizes: list,
                              fig_save_dir: Path | None = FIG_SAVE_DIR) -> dict:
    """Compare RK5 integrators with different timesteps
    """
    fig, axes = plt.subplots(1, len(asteroid_ids), sharey=True, constrained_layout=True)

    for id, ax in zip(asteroid_ids, axes):
        initial_state = get_initial_state(id)
        sh_per_stepsize = [] # State history per step-size value

        # Propagate with fixed RK5
        for step_size in step_sizes:
            print(f'Propagating {id} with RK5, h = {step_size} s...')
            config = DynamicsConfig(integrator=FixedRKF(step_size, CoefficientSets.rkf_56))
            propagation = Propagation(config, id)
            state_history = propagation.propagate(INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START)
            sh_per_stepsize.append(state_history)

        # Compute difference between benchmark propagations
        for j in range(len(sh_per_stepsize) - 1):
            epochs, r_diff = compare_solutions(sh_per_stepsize[j+1], sh_per_stepsize[j]) # Interpolation in larger stepsize solution
            ax.plot(epochs_to_years(epochs), r_diff, label=f'{step_sizes[j+1]:,} s')

        # Format plot
       # ax.legend()
        ax.set_title(f'Asteroid {id}')
        ax.set_yscale('log')

    # Global x,y labels and legend
    fig.supxlabel('Epochs (y)')
    fig.supylabel('Integrator error (m)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=len(labels))

    # Save
    if fig_save_dir is not None:
        plt.savefig(fig_save_dir / 'benchmarks.pdf')


def plot_integrator_comparison(
        asteroid_ids: list,
        benchmark_integrator_settings: dict,
        integrator_options: dict,
        fig_save_dir: Path = FIG_SAVE_DIR,
) -> None:
    """Compare integrator options against a benchmark for each testcase.

    Initial states retrieved from Horizons
    """
    fig1, axs1 = plt.subplots(1, len(asteroid_ids), sharey=True, constrained_layout=True)
    fig2, axs2 = plt.subplots(1, len(asteroid_ids), sharey=True, constrained_layout=True)

    for i, id in enumerate(asteroid_ids):

        initial_state = get_initial_state(id)

        # Propgate the benchmark for this test-case
        benchmark_config = DynamicsConfig(integrator=benchmark_integrator_settings[id])
        benchmark_prop = Propagation(benchmark_config, id)
        state_history_benchmark = benchmark_prop.propagate(INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START)

        # Propagate with selected integrators
        for integrator_name, integrators in integrator_options.items():
            r_diff_own_list = []
            r_diff_benchmark_list = []
            function_evaluation_list = []

            # Propagate different tolerances
            for integrator in integrators:
                tolerance = integrator.rtol

                print(f'Propagating {id} with {integrator_name}, tolerance {tolerance}...')
                config = DynamicsConfig(integrator=integrator)
                propagation = Propagation(config, id)
                state_history = propagation.propagate(INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START)

                _, r_diff_own = compare_solutions(state_history_benchmark, state_history) # Evaluate at integrator's own timesteps
                _, r_diff_benchmark = compare_solutions(state_history, state_history_benchmark) # Evaluate at benchmark's timesteps
                number_of_function_evaluations = propagation.propagation_results.total_number_of_function_evaluations

                r_diff_own_list.append(max(r_diff_own))
                r_diff_benchmark_list.append(max(r_diff_benchmark))
                function_evaluation_list.append(number_of_function_evaluations)


            # Plot integrator results
            axs1[i].plot(function_evaluation_list,
                         r_diff_own_list,
                         label=f'{integrator_name}',
                         linestyle='--',
                         marker='s')
            axs2[i].plot(function_evaluation_list,
                         r_diff_benchmark_list,
                         label=f'{integrator_name}',
                         linestyle='--',
                         marker='s')

        for ax in [axs1, axs2]:
            ax[i].set_title(f'Asteroid {id}')
            ax[i].set_xscale('log')
            ax[i].set_yscale('log')

            # Plot thresholds
            ax[i].axhline(y=1, linestyle='--', color='red', label='Threshold')

    handles, labels = axs1[0].get_legend_handles_labels()

    for fig in [fig1, fig2]:
        fig.supxlabel('Number of function evaluations')
        fig.supylabel('Maximum integrator error (m)')
        fig.legend(handles, labels, loc='outside upper center', ncol=len(labels))

    if fig_save_dir is not None:
        for fig, name in ((fig1, 'at_own_steps'), (fig2, 'at_benchmark_steps')):
            fig.savefig(fig_save_dir / f'integrator_comparison_{name}.pdf')



def plot_step_size_over_time(
        asteroid_ids: list,
        integrator_settings: dict,
        min_step_size: float = None,
        max_step_size: float = None,
        fig_save_dir: Path | None = FIG_SAVE_DIR,

):
    """Plot step sizes of integrator over time.

    integrator_settings is dict with keys the names of integrators and values the integrator options
    """
    time_step_array = lambda sh: np.diff(list(sh.keys()))

    fig, axes = plt.subplots(1, len(asteroid_ids), sharey=True, constrained_layout=True)

    for ax, id_ in zip(axes, asteroid_ids):
        initial_state = get_initial_state(id_)

        for integrator_name, integrator_option in integrator_settings.items():

            print(f'Propagating {id_} with {integrator_name}...')
            config = DynamicsConfig(integrator=integrator_option)
            propagation = Propagation(config, id_)
            state_history = propagation.propagate(INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START)
            time_steps = time_step_array(state_history)
            epochs = list(state_history.keys())[:-1]

            ax.plot(epochs_to_years(epochs), time_steps, label=integrator_name)

        if min_step_size:
            ax.axhline(min_step_size, linestyle='dashed', color='red', label='Min stepsize')
        if max_step_size:
            ax.axhline(max_step_size, linestyle='dashed', color='red', label='Max stepsize')

        ax.set_title(f'Asteroid {id_}')
        ax.set_yscale('log')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = 'outside upper center', ncol=len(labels))
    fig.supxlabel('Epoch (y)')
    fig.supylabel('Step size (s)')

    if fig_save_dir is not None:
        plt.savefig(FIG_SAVE_DIR / 'integrator_time_steps.pdf')


def accuracy_threshold_selection(archive_path: Path):
    """Determine accuracy of asteroid orbits from Gaia data to define a threshold"""
    gaia_asteroids = GaiaAsteroids.load_from_local_archive(
        archive_path,
    )

    cartesian_covariance = np.vstack(gaia_asteroids.table['h_state_vector_var_covar_matrix'])
    sigma_x = np.sqrt(cartesian_covariance[::6, 0])
    sigma_y = np.sqrt(cartesian_covariance[1::6, 1])
    sigma_z = np.sqrt(cartesian_covariance[2::6, 2])
    sigma_pos = np.sqrt(sigma_x**2 + sigma_y**2 + sigma_z**2) # Approximate, overestimation

    print(f'Lowest 10 position uncertainty {np.sort(sigma_pos)[:10]} m')
    print(f'10th percentile: {np.percentile(sigma_pos, 10)} m')
    print(f'Mean position uncertainty {np.mean(sigma_pos)} m')
    print(f'Median position uncertainty {np.median(sigma_pos)} m')


if __name__ == '__main__':

    # accuracy_threshold_selection(Path.cwd() / 'data' / 'SsoSource' / 'gaia_source.parquet')
    #
    # step_sizes = [5000 * 2 ** i for i in range(7)]
    #
    # benchmark_results = plot_benchmark_comparison(TEST_CASES, step_sizes)
    #
    # plt.show()
    #
    # benchmark_integrator_settings = {
    #     TEST_CASES[0] : FixedRKF(10000, CoefficientSets.rkf_56),
    #     TEST_CASES[1] : FixedRKF(80000, CoefficientSets.rkf_56),
    #     TEST_CASES[2] : FixedRKF(10000, CoefficientSets.rkf_56),
    # }
    # min_step = 3600 # Necessary for ABM
    # initial_step = 3600
    # max_step = 365*86400 # Large
    # tolerances = [1e-15,1e-14, 1e-13, 1e-12, 1e-11, 1e-10]
    # integrator_options = {
    #     'RKF12(10)': [VariableRKF(CoefficientSets.rkf_1210, t, t, min_step, min_step,max_step) for t in tolerances],
    #     'RKF7(8)': [VariableRKF(CoefficientSets.rkf_78, t, t, initial_step, 0, max_step) for t in tolerances],
    #     'RKF5(6)': [VariableRKF(CoefficientSets.rkf_56, t, t, initial_step, 0, max_step) for t in tolerances],
    #     'DP8(7)': [VariableRKF(CoefficientSets.rkdp_87, t, t, initial_step, 0, max_step) for t in tolerances[1:]], # Cant handle 1e-15
    #     'ABM': [ ABM(t, t, initial_step, min_step, max_step) for t in tolerances[1:]],
    # }
    #
    # plot_integrator_comparison(TEST_CASES, benchmark_integrator_settings, integrator_options, )
    # plt.show()

    integrators_for_timesteps = {
        'DP8(7) (tol. 1e-14)': VariableRKF(CoefficientSets.rkdp_87, 1e-14, 1e-14, 3600, 1e-15, 365*86400),
        'ABM (tol. 1e-12)': ABM(1e-12, 1e-12, 3600, 3600, 365*86400),
        'RK5(6) (tol. 1e-15)': VariableRKF(CoefficientSets.rkf_56, 1e-15, 1e-15, 3600, 1e-15, 365*86400),
    }
    plot_step_size_over_time(TEST_CASES,integrators_for_timesteps,)
    plt.show()
