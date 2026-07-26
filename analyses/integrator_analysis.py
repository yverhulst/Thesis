"""
Select integrator
"""
import pickle
from tudatpy.data.gaia import GaiaAsteroids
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


TEST_CASES = (7092, 673, '2020 LV')
# 3200 Phaeton = NEO highly elliptical
# 673 Edda = Circular main-belt
# 2020 LV: NEO close approach with Earth < 0.05 AU


def get_initial_state(asteroid_id, epoch: float) -> np.ndarray:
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
                      interpolation_order: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Compare two solutions with each other. Benchmark is interpolated. Boundaries where no interp is possible are
    removed"""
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
                              step_sizes_dict: dict,
                              propagation_time: float = (5 * 86400 * 365.25)) -> dict:
    """Compare RK5 integrators with different timesteps

    step_sizes_dict is a dict as {asteroid id: list[step sizes]}
    """
    # Propagation from 2025 to 2030
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    fig, axes = plt.subplots(1, len(asteroid_ids))

    for id, ax in zip(asteroid_ids, axes):
        step_sizes = step_sizes_dict[id]
        initial_state = get_initial_state(id, initial_epoch)
        sh_per_stepsize = [] # State history per step-size value

        # Propagate with fixed RK5
        for step_size in step_sizes:
            print(f'Propagating {id} with RK5, h = {step_size} s...')
            config = DynamicsConfig(integrator=FixedRKF(step_size, CoefficientSets.rkf_56))
            propagation = Propagation(config, id)
            state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)
            sh_per_stepsize.append(state_history)

        # Compute difference between benchmark propagations
        for j in range(len(sh_per_stepsize) - 1):
            epochs, r_diff = compare_solutions(sh_per_stepsize[j+1], sh_per_stepsize[j]) # Interpolation in larger stepsize solution
            ax.plot(epochs_to_years(epochs), r_diff, label=rf'$h$ = {step_sizes[j+1]} s')

        # Format plot
        ax.grid()
        ax.legend()
        ax.set_title(f'Asteroid ID {id}')
        ax.set_xlabel('Epoch (y)')
        ax.set_ylabel('Integrator error (m)')
        ax.set_yscale('log')


def compute_integrator_comparison(
        asteroid_ids: list,
        benchmark_integrator_settings: dict,
        integrator_options: dict,
        save_path: Path = None,
        propagation_time: float = (5 * 86400 * 365.25),
) -> dict:
    """Compare integrator options against a benchmark for each testcase.

    benchmark_integrator_settings as {asteroid id: Integrator}

    integrator_options as {integrator name: list[Integrator]}
    """
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time
    results = {}

    for id in asteroid_ids:
        results[id] = {}

        initial_state = get_initial_state(id, initial_epoch)

        # Propgate the benchmark for this test-case
        benchmark_config = DynamicsConfig(integrator=benchmark_integrator_settings[id])
        benchmark_prop = Propagation(benchmark_config, id)
        state_history_benchmark = benchmark_prop.propagate(initial_epoch, initial_state, final_epoch)

        # Propagate with selected integrators
        for integrator_name, integrators in integrator_options.items():
            results[id][integrator_name] = {}

            for integrator in integrators:
                tolerance = integrator.rtol

                print(f'Propagating {id} with {integrator_name}, tolerance {tolerance:.0e}...')
                config = DynamicsConfig(integrator=integrator)
                propagation = Propagation(config, id)
                state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)

                _, r_diff_own = compare_solutions(state_history_benchmark, state_history) # Evaluate at integrator's own timesteps
                _, r_diff_benchmark = compare_solutions(state_history, state_history_benchmark) # Evaluate at benchmark's timesteps

                results[id][integrator_name][tolerance] = {
                    'function_evaluations': propagation.propagation_results.total_number_of_function_evaluations,
                    'max_error_own_steps': max(r_diff_own),
                    'max_error_benchmark_steps': max(r_diff_benchmark),
                }
    # Save to file
    if save_path:
        with open(save_path / 'integrator_errors.pkl', 'wb') as f:
            pickle.dump(results, f)

    return results


def plot_integrator_comparison(integrator_analysis_results: dict,
                               max_step_size: float | str = None,
                               at_benchmark_steps: bool = False,
                               threshold: float = 1):
    """Plot maximum integration errors vs. number of function evaluations
    """
    format_tolerance = lambda tol: rf'$10^{{{int(np.log10(tol))}}}$'
    fig, axes = plt.subplots(1, len(integrator_analysis_results), squeeze=False)

    # Loop through asteroid test-cases
    for ax, (id, results_per_integrator) in zip(axes[0], integrator_analysis_results.items()):

        # Loop through integrators
        for integrator_name, results_per_tolerance in results_per_integrator.items():
            tolerances = sorted(results_per_tolerance, reverse=True)
            evaluations = [results_per_tolerance[t]['function_evaluations'] for t in tolerances]
            error_field = 'max_error_benchmark_steps' if at_benchmark_steps else 'max_error_own_steps'
            errors = [results_per_tolerance[t][error_field] for t in tolerances]

            line, = ax.plot(evaluations, errors, linestyle='dashed', marker='s', label=integrator_name)
            for tolerance, x, y in zip(tolerances, evaluations, errors):
                ax.annotate(format_tolerance(tolerance), (x, y),
                            textcoords='offset points', xytext=(4, 4),
                            fontsize=8, color=line.get_color())

        ax.axhline(threshold, linestyle='dashed', color='red', label='threshold')
        ax.grid()
        ax.legend()
        ax.set_title(f'Asteroid ID {id}')
        ax.set_xlabel('Number of function evaluations')
        ax.set_ylabel('Max integrator error (m)')
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.margins(0.12) # Keep tolerance annotations inside the axes

    title = 'Evaluation at benchmark timesteps.' if at_benchmark_steps else 'Evaluation at integrators timesteps.'
    if max_step_size:
        title += rf' (max. $\Delta t$ = {max_step_size})'
    fig.suptitle(title)


def plot_step_size_over_time(
        asteroid_ids: list,
        integrator_settings: dict,
        min_step_size: float = None,
        max_step_size: float = None,
        propagation_time: float = (5 * 86400 * 365.25),

):
    """Plot step sizes of integrator over time.

    integrator_settings is dict with keys the names of integrators and values the integrator options
    """
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time
    time_step_array = lambda sh: np.diff(list(sh.keys()))

    fig, axes = plt.subplots(1, len(asteroid_ids), squeeze=False)

    for ax, id in zip(axes[0], asteroid_ids):
        initial_state = get_initial_state(id, initial_epoch)

        for integrator_name, integrator_option in integrator_settings.items():

            print(f'Propagating {id} with {integrator_name}...')
            config = DynamicsConfig(integrator=integrator_option)
            propagation = Propagation(config, id)
            state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)
            time_steps = time_step_array(state_history) / 3600 # in hrs
            epochs = list(state_history.keys())[:-1]

            ax.plot(epochs_to_years(epochs), time_steps, label=integrator_name)

        if min_step_size:
            ax.axhline(min_step_size/3600, linestyle='dashed', color='red', label='Min stepsize')
        if max_step_size:
            ax.axhline(max_step_size/3600, linestyle='dashed', color='red', label='Max stepsize')

        ax.grid()
        ax.legend()
        ax.set_title(f'Asteroid {id}')
        ax.set_xlabel('Epoch (y)')
        ax.set_ylabel('Stepsize (hr)')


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

    # step_sizes = {
    #     TEST_CASES[0] : [5000 * 2 ** i for i in range(6)],
    #     TEST_CASES[1] : [10000 * 2 ** i for i in range(6)],
    #     TEST_CASES[2] : [5000 * 2 ** i for i in range(6)],
    # }
    #
    # benchmark_results = plot_benchmark_comparison(TEST_CASES, step_sizes)
    #
    # plt.show()

   #  benchmark_integrator_settings = {
   #      TEST_CASES[0] : FixedRKF(10000, CoefficientSets.rkf_56),
   #      TEST_CASES[1] : FixedRKF(40000, CoefficientSets.rkf_56),
   #      TEST_CASES[2] : FixedRKF(20000, CoefficientSets.rkf_56),
   #  }
   #  min_step =  3600 # Necessary for ABM
   #  max_step = 365*86400
   #  tolerances = [1e-14, 1e-13, 1e-12, 1e-11, 1e-10]
   #  integrator_options = {
   #      'RKF12(10)': [VariableRKF(CoefficientSets.rkf_1210, t, t, min_step, min_step,max_step) for t in tolerances],
   #      'RKF7(8)': [VariableRKF(CoefficientSets.rkf_78, t, t, min_step, min_step, max_step) for t in tolerances],
   #      'RKF5(6)': [VariableRKF(CoefficientSets.rkf_56, t, t, min_step, min_step, max_step) for t in tolerances],
   #      'DP8(7)': [VariableRKF(CoefficientSets.rkdp_87, t, t, min_step, min_step, max_step) for t in tolerances],
   #      'ABM': [ ABM(t, t, min_step, min_step, max_step) for t in tolerances],
   #  }
   #  # save_path = Path.cwd() / 'output' / 'integrator_analysis'
   #  # save_path.mkdir(parents=True, exist_ok=True)
   #  results = compute_integrator_comparison(TEST_CASES, benchmark_integrator_settings, integrator_options)
   # # with open(save_path / 'integrator_errors.pkl', 'rb') as f:
   #  #    results = pickle.load(f)
   #
   #  plot_integrator_comparison(results, at_benchmark_steps=False)
   #  plot_integrator_comparison(results, at_benchmark_steps=True )
   #  plt.show()

    integrators_for_timesteps = {
        'DP8(7)': VariableRKF(CoefficientSets.rkdp_87, 1e-14, 1e-14, 3600, 1e-15, 365*86400),
        'ABM': ABM(1e-11, 1e-11, 3600, 3600, 14*86400),
    }
    plot_step_size_over_time(TEST_CASES,integrators_for_timesteps,)
    plt.show()