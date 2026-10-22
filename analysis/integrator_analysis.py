"""
Select integrator
"""
import pickle
from data.gaia import gaia_object_catalog
from postprocessing.plotters import enable_minor_grid
from simulations import Estimation, EstimationConfig, FixedRKF, DynamicsConfig, Propagation, VariableRKF, ABM, \
    SmallBodyPerturbations
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
from postprocessing.helpers import interpolate_state_history, interpolate_state_history_arrays
from tudatpy.util import result2array
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.dynamics.propagation_setup.integrator import OrderToIntegrate
from pathlib import Path
from tudatpy.astro.time_representation import DateTime
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from analysis.utils import gaia_table

sns.set_theme(context='paper', style='darkgrid')

FIG_SAVE_DIR = Path.cwd() / 'output' / 'figures' /'integrator_selection'
OUTPUT_DIR = Path.cwd() / 'output' / 'integrator_analysis'

TEST_CASES = (7092, 673, '2020 LV')
INITIAL_EPOCH = DateTime(2027, 7, 1, 0, 0, 0).epoch() # approx halfway
PROPAGATION_START = DateTime(2025, 1, 1, 0, 0, 0).epoch()
PROPAGATION_END = DateTime(2030, 1, 1, 0, 0, 0).epoch()
# 7092 = elliptical orbit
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

def benchmark_comparison(
        asteroid_ids: list,
        step_sizes: list,
) -> None:
    """Generates data for benchmark and saves it"""
    points_to_plot = []
    assert step_sizes == sorted(step_sizes)

    for id in asteroid_ids:
        initial_state = get_initial_state(id)
        sh_per_stepsize = []  # State history per step-size value

        # Propagate with fixed RK5
        for step_size in step_sizes:
            print(f'Propagating {id} with RK5, h = {step_size} s...')
            config = DynamicsConfig(integrator=FixedRKF(step_size, CoefficientSets.rkf_56))
            propagation = Propagation(config, id)
            state_history = propagation.propagate(
                INITIAL_EPOCH, initial_state, PROPAGATION_END, PROPAGATION_START, True)
            sh_per_stepsize.append(state_history)

        # Compute difference between benchmark propagations
        for j in range(len(sh_per_stepsize) - 1):
            epochs, r_diff = compare_solutions(sh_per_stepsize[j + 1],
                                               sh_per_stepsize[j])  # Interpolation in larger stepsize solution
            epochs = epochs_to_years(epochs)
            for e, rd in zip(epochs, r_diff):
                points_to_plot.append(
                    {'epoch': e, 'r_diff': rd, 'step_size': f'{step_sizes[j + 1]:,} s', 'asteroid': id}
                )

    points_to_plot = pd.DataFrame(points_to_plot)
    points_to_plot.to_pickle(OUTPUT_DIR / 'benchmark_data.pkl')


def plot_benchmark_comparison(save_as:str = 'benchmarks.pdf'):
    """Compare RK5 integrators with different timesteps
    """
    points_to_plot = pd.read_pickle(OUTPUT_DIR / 'benchmark_data.pkl')

    g = sns.relplot(
        points_to_plot,
        x='epoch',
        y='r_diff',
        hue='step_size',
        row='asteroid',
        kind='line',
        height=2,
        aspect=3,
        facet_kws=dict(sharey=False)
    )
    g.set(yscale='log')
    g.set_titles(row_template='{row_name}')
    g.set_axis_labels('Epoch (yr)', r'$\Delta r$ (m)')
    enable_minor_grid(g.axes, 'y')
    sns.move_legend(g, loc='center right', title='', frameon=True)

    g.savefig(FIG_SAVE_DIR / save_as, dpi=300, bbox_inches='tight')

def integrator_comparison(
        asteroid_ids: list,
        benchmark_integrator_settings: dict,
        integrator_options: dict,
) -> None:
    """Compute integrator comparison data and save"""
    points_to_plot = []

    for id in asteroid_ids:

        initial_state = get_initial_state(id)

        # Propgate the benchmark for this test-case
        benchmark_config = DynamicsConfig(integrator=benchmark_integrator_settings[id])
        benchmark_prop = Propagation(benchmark_config, id)
        state_history_benchmark = benchmark_prop.propagate(
            INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START, True)

        # Propagate with selected integrators
        for integrator_name, integrators in integrator_options.items():

            # Propagate different tolerances
            for integrator in integrators:
                tolerance = integrator.rtol

                print(f'Propagating {id} with {integrator_name}, tolerance {tolerance}...')
                config = DynamicsConfig(integrator=integrator)
                propagation = Propagation(config, id)
                state_history = propagation.propagate(
                    INITIAL_EPOCH, initial_state, PROPAGATION_END,PROPAGATION_START, True)

                _, r_diff_own = compare_solutions(state_history_benchmark, state_history) # Evaluate at integrator's own timesteps
                _, r_diff_benchmark = compare_solutions(state_history, state_history_benchmark) # Evaluate at benchmark's timesteps
                number_of_function_evaluations = propagation.propagation_results.total_number_of_function_evaluations

                points_to_plot.append(
                    dict(
                        r_diff_own=max(r_diff_own),
                        r_diff_benchmark=max(r_diff_benchmark),
                        func_evaluations=number_of_function_evaluations,
                        integrator = integrator_name,
                        tolerance = tolerance,
                        asteroid = id
                    )
                )

    points_to_plot = pd.DataFrame(points_to_plot)
    points_to_plot.to_pickle(OUTPUT_DIR / 'integrator_comparison.pkl')

def plot_integrator_comparison(
        save_as1 : str = 'integrator_comparison_at_own_steps.pdf',
        save_as2 : str = 'integrator_comparison_at_benchmark_steps.pdf',
) -> None:
    """Compare integrator options against a benchmark for each testcase.

    Initial states retrieved from Horizons
    """
    points_to_plot = pd.read_pickle(OUTPUT_DIR / 'integrator_comparison.pkl')

    g1 = sns.relplot(
        points_to_plot,
        x='func_evaluations',
        y='r_diff_own',
        hue='integrator',
        kind='line',
        marker='s',
        col='asteroid',
        facet_kws=dict(legend_out=False, sharex=False),
        height=3.5,
        aspect=.8,
    )
    g2 = sns.relplot(
        points_to_plot,
        x='func_evaluations',
        y='r_diff_benchmark',
        hue='integrator',
        kind='line',
        marker='s',
        col='asteroid',
        facet_kws=dict(legend_out=False, sharex=False),
        height=3.5,
        aspect=.8,

    )
    for g in (g1, g2):
        g.refline(y=1,linestyle='dashed',color='red')
        g.set(yscale='log', xscale='log')
        enable_minor_grid(g.axes)
        sns.move_legend(g, loc='center right', bbox_to_anchor=(.97, .78), frameon=True, title='',fontsize='x-small')
        g.set_titles(col_template='{col_name}')
        g.set_axis_labels('Function evaluations', 'Max. position error (m)')

    g1.savefig(FIG_SAVE_DIR / save_as1, dpi=300, bbox_inches='tight')
    g2.savefig(FIG_SAVE_DIR / save_as2, dpi=300, bbox_inches='tight')


def step_size_over_time(
        asteroid_ids: list,
        integrator_settings: dict,
):
    """Generate states for step size plot"""
    time_step_array = lambda sh: np.diff(list(sh.keys()))

    points_to_plot = []
    for id_ in asteroid_ids:
        initial_state = get_initial_state(id_)

        for integrator_name, integrator_option in integrator_settings.items():
            print(f'Propagating {id_} with {integrator_name}...')
            config = DynamicsConfig(integrator=integrator_option)
            propagation = Propagation(config, id_)
            state_history = propagation.propagate(
                INITIAL_EPOCH, initial_state, PROPAGATION_END, PROPAGATION_START, True)
            time_steps = time_step_array(state_history)
            epochs = epochs_to_years(list(state_history.keys())[:-1])

            points_to_plot.append(
                pd.DataFrame(
                    {
                        'epoch': epochs,
                        'time_steps': time_steps,
                        'asteroid':id_,
                        'integrator':integrator_name,
                    }
                )
            )

    pd.concat(points_to_plot, ignore_index=True).to_pickle(OUTPUT_DIR / 'step_sizes.pkl')

def plot_step_size_over_time(
        min_step_size: float = None,
        max_step_size: float = None,
        save_as: str = 'integrator_time_steps.pdf'

):
    """Plot step sizes of integrator over time.

    integrator_settings is dict with keys the names of integrators and values the integrator options
    """
    points_to_plot = pd.read_pickle(OUTPUT_DIR / 'step_sizes.pkl')

    g = sns.relplot(
        points_to_plot,
        x='epoch',
        y='time_steps',
        hue='integrator',
        row='asteroid',
        kind='line',
        height=2,
        aspect=3,
        facet_kws=dict(sharey=False)
    )
    g.set(yscale='log')
    g.set_axis_labels('Epoch (yr)',r'$\Delta t$ (s)')
    g.set_titles(row_template='{row_name}')
    enable_minor_grid(g.axes, 'y')
    sns.move_legend(g, loc='center right', frameon=True, title='')
    g.savefig(FIG_SAVE_DIR / save_as,dpi=300, bbox_inches='tight')


def accuracy_threshold_selection():
    """Determine accuracy of asteroid orbits from Gaia data to define a threshold"""
    gaia_asteroids = gaia_table()

    cartesian_covariance = np.vstack(gaia_asteroids['h_state_vector_var_covar_matrix'])
    sigma_x = np.sqrt(cartesian_covariance[::6, 0])
    sigma_y = np.sqrt(cartesian_covariance[1::6, 1])
    sigma_z = np.sqrt(cartesian_covariance[2::6, 2])
    sigma_pos = np.sqrt(sigma_x**2 + sigma_y**2 + sigma_z**2) # Approximate, overestimation

    print(f'Lowest 10 position uncertainty {np.sort(sigma_pos)[:10]} m')
    print(f'10th percentile: {np.percentile(sigma_pos, 10)} m')
    print(f'Mean position uncertainty {np.mean(sigma_pos)} m')
    print(f'Median position uncertainty {np.median(sigma_pos)} m')


if __name__ == '__main__':

    # accuracy_threshold_selection(Path.cwd() / 'data' / 'SsoSource' / 'gaia_source_archive.parquet')
    # GENERATE BENCHMARK COMPARISON RESULTS:
    # step_sizes = [5000 * 2 ** i for i in range(7)]
    # benchmark_comparison(TEST_CASES, step_sizes)

    # GENERATE INTEGRATOR COMPARISON RESULTS:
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
    #     'ABM': [ ABM(t, t, initial_step, min_step, max_step) for t in tolerances[1:]], # Cant handle 1e-15
    # }
    #
    # integrator_comparison(TEST_CASES, benchmark_integrator_settings, integrator_options)

    # GENERATE STEP SIZE PLOT DATA
    # integrators_for_timesteps = {
    #     'DP8(7) (tol. 1e-14)': VariableRKF(CoefficientSets.rkdp_87, 1e-14, 1e-14, 3600, 1e-15, 365*86400),
    #     'ABM (tol. 1e-12)': ABM(1e-12, 1e-12, 3600, 3600, 365*86400),
    #     'RK5(6) (tol. 1e-15)': VariableRKF(CoefficientSets.rkf_56, 1e-15, 1e-15, 3600, 1e-15, 365*86400),
    # }
    # step_size_over_time(TEST_CASES,integrators_for_timesteps,)
    #
    # PLOTTING
    plot_benchmark_comparison()
    plot_integrator_comparison()
    plot_step_size_over_time()
    plt.show()

