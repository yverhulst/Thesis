"""
Select integrator
"""
from simulations import Estimation, EstimationConfig, FixedRKF, DynamicsConfig, Propagation, VariableRKF, ABM
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
from postprocessing.helpers import interpolate_state_history, interpolate_state_history_arrays
from tudatpy.util import result2array
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.dynamics.propagation_setup.integrator import OrderToIntegrate
from tudatpy.astro.time_representation import DateTime
import numpy as np
import matplotlib.pyplot as plt


TEST_CASES = (7092, 673, '2020 LV')
# 3200 Phaeton = NEO highly elliptical
# 673 Edda = Circular main-belt
# 2020 LV: NEO close approach with Earth < 0.05 AU

def compare_solutions(benchmark_state_history : dict,
                      other_state_history : dict,
                      time_buffer = 30 * 86400) -> tuple[np.ndarray, np.ndarray]:
    """Compare two solutions with each other. Benchmark is interpolated"""
    epochs = list(other_state_history.keys())
    start_epoch = min(epochs) + time_buffer
    end_epoch = max(epochs) - time_buffer
    epochs_output = [e for e in epochs if start_epoch <= e <= end_epoch]

    benchmark_state_history = interpolate_state_history(benchmark_state_history, epochs_output)
    other_state_history = {epoch: state for epoch, state in other_state_history.items() if epoch in epochs_output}

    epochs_output = np.array(epochs_output)
    epochs_output /= 365.25 * 86400 # Convert to year
    epochs_output += 2000
    r1 = result2array(benchmark_state_history)[:, 1:4] # Positions
    r2 = result2array(other_state_history)[:, 1:4]
    r_diff = np.linalg.norm(r1 - r2, axis=1)

    return epochs_output, r_diff



def run_benchmark_comparison(asteroid_id: list,
                             step_sizes_dict: dict,
                             propagation_time: float = (5 * 86400 * 365.25), ) :
    """Compare RKF fixed-step integrators to each other for a number of testcases over some timespan"""
    # Propagation from 2025 to 2030
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    for id in asteroid_id: # Loop over test-cases
        step_sizes = step_sizes_dict[id]
        integrator_options = [FixedRKF(ts, CoefficientSets.rkf_56) for ts in step_sizes]
        prop_configs = [DynamicsConfig(integrator=integrator) for integrator in integrator_options]

        # Get initial state from JPL Horizons
        print('Querying Horizons...')
        query = HorizonsQuery(
            query_id=f'{id};',
            location='@SSB',
            epoch_list=[initial_epoch]
        )
        initial_state = query.cartesian('J2000')[0,1:] # Cut off time value
        states_saved = [] # State history per step-size value

        for i, config in enumerate(prop_configs):
            print('Propagating...')
            propagation = Propagation(config,id)
            state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)
            states_saved.append(state_history)

        # Plots
        plt.figure()
        for i in range(len(states_saved) - 1):

            state_history1 = states_saved[i]
            state_history2 = states_saved[i+1]
            step_size = step_sizes[i+1] # Because error is indicative of less accurate (higher dt) solution

            epochs, r_diff = compare_solutions(state_history1, state_history2)

            plt.plot(epochs, r_diff, label=rf'$h$ = {step_size} s')

        plt.grid()
        plt.legend()
        plt.title(f'Benchmark comparison asteroid {id}')
        plt.xlabel('Epoch (y)')
        plt.ylabel('Integrator error (m)')
        plt.yscale('log')

    plt.show()


def run_integrator_comparison(
        asteroid_ids: list,
        benchmark_integrator_settings: dict,
        integrator_options: dict,
        propagation_time: float = (5 * 86400 * 365.25),
):
    """Run integrator analysis over testcases for some pre-defined options"""
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    for id in asteroid_ids:

        # Get initial state from JPL Horizons
        print('Querying Horizons...')
        query = HorizonsQuery(
            query_id=f'{id};',
            location='@SSB',
            epoch_list=[initial_epoch]
        )
        initial_state = query.cartesian('J2000')[0, 1:]  # Cut off time value
        function_evaluations = {}
        states_saved = {}

        benchmark_config = DynamicsConfig(integrator=benchmark_integrator_settings[id])
        benchmark_prop = Propagation(benchmark_config, id)
        state_history_benchmark = benchmark_prop.propagate(initial_epoch, initial_state, final_epoch)

        for name, option in integrator_options.items():
            print('Propagating...')
            config = DynamicsConfig(integrator=option)
            propagation = Propagation(config, id)
            state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)
            states_saved[name] = state_history
            function_evaluations[name] = propagation.propagation_results.total_number_of_function_evaluations

        # Plots
        fig, ax1 = plt.subplots()
        fig, ax2 = plt.subplots()
        for name in integrator_options.keys():

            epochs, r_diff = compare_solutions(state_history_benchmark, states_saved[name])

            ax1.plot(epochs, r_diff, label=name)
            if name[:2] == 'RK':
                marker='o'
            elif name[:2] == 'DP':
                marker='^'
            else:
                marker= 's'
            ax2.scatter(function_evaluations[name], max(r_diff), label=name, marker=marker)

        ax2.axhline(1, linestyle='dashed', color='red', label='Threshold')

        ax1.grid()
        ax1.set_yscale('log')
        ax1.set_xlabel('Epoch (y)')
        ax1.set_ylabel('Integrator error (m)')
        ax1.legend()
        ax2.legend()
        ax2.grid()
        ax2.set_title(f'Integrator comparison {id}')
        ax2.set_xlabel('Number of function evaluations')
        ax2.set_ylabel('Max integrator error (m)')
        ax2.set_yscale('log')
        ax2.set_xscale('log')

    plt.show()

def check_interpolation_errors(state_history,
                               time_buffer = 30 * 86400):
    """Test interpolation errors by comparing lower and higher order lagrange interpolator on randomly sampled points."""
    rng = np.random.default_rng(42)
    epochs = list(state_history.keys())
    initial_epoch = min(epochs) + time_buffer
    final_epoch = max(epochs) - time_buffer
    epochs = [e for e in epochs if initial_epoch <= e <= final_epoch]

    # Select epochs randomly throughout interval to interpolate
    epochs_interpolation = np.sort(rng.uniform(min(epochs), max(epochs), len(epochs)))
    state_history_low = interpolate_state_history(state_history, epochs_interpolation, order=8)
    state_history_high = interpolate_state_history(state_history, epochs_interpolation, order=12)

    epochs_output = epochs_interpolation / (365.25 * 86400) + 2000
    r1 = result2array(state_history_low)[:, 1:4]
    r2 = result2array(state_history_high)[:, 1:4]
    r_diff = np.linalg.norm(r1 - r2, axis=1)

    return epochs_output, r_diff


def run_integration_interpolation_test(
        asteroid_id,
        integrator_settings,
        propagation_time: float = (5 * 86400 * 365.25),
):
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    for id in asteroid_id:
        # Get initial state from JPL Horizons
        print('Querying Horizons...')
        query = HorizonsQuery(
            query_id=f'{id};',
            location='@SSB',
            epoch_list=[initial_epoch]
        )
        initial_state = query.cartesian('J2000')[0, 1:]  # Cut off time value

        config = DynamicsConfig(integrator=integrator_settings)
        prop = Propagation(config, id)
        state_history = prop.propagate(initial_epoch, initial_state, final_epoch)

        epochs, r_diff = check_interpolation_errors(state_history)

        plt.figure()
        plt.plot(epochs, r_diff)
        plt.yscale('log')
        plt.grid()
        plt.xlabel('Epoch (y)')
        plt.ylabel('Interpolation Error (m)')

    plt.show()

if __name__ == '__main__':
    # step_sizes = {
    #     TEST_CASES[0] : [5000 * 2 ** i for i in range(6)],
    #     TEST_CASES[1] : [10000 * 2 ** i for i in range(6)],
    #     TEST_CASES[2] : [5000 * 2 ** i for i in range(6)],
    # }
    #
    # run_benchmark_comparison(TEST_CASES, step_sizes)

    benchmark_integrator_settings = {
        TEST_CASES[0] : FixedRKF(10000, CoefficientSets.rkf_56),
        TEST_CASES[1] : FixedRKF(40000, CoefficientSets.rkf_56),
        TEST_CASES[2] : FixedRKF(20000, CoefficientSets.rkf_56),
    }
    min_step =  3600 # 1 hr
    max_step = 3 * 86400 # 3 days
    integrator_options = {
       # 'RKF1210 10^-14': VariableRKF(CoefficientSets.rkf_1210, 1e-14, 1e-14, min_step,min_step,max_step),
       #  'RKF1210 10^-13': VariableRKF(CoefficientSets.rkf_1210, 1e-13, 1e-13, min_step,min_step,max_step),
       #  'RKF1210 10^-12': VariableRKF(CoefficientSets.rkf_1210, 1e-12, 1e-12, min_step,min_step,max_step),
       #  'RKF1210 10^-11': VariableRKF(CoefficientSets.rkf_1210, 1e-11, 1e-11, min_step,min_step,max_step),
       #  'RKF1210 10^-10': VariableRKF(CoefficientSets.rkf_1210, 1e-10, 1e-10, min_step,min_step,max_step),
     #   'RKF7(8) 10^-14': VariableRKF(CoefficientSets.rkf_78, 1e-14, 1e-14, min_step,min_step,max_step),
        'RKF7(8) 10^-13': VariableRKF(CoefficientSets.rkf_78, 1e-13, 1e-13, min_step,min_step,max_step),
        'RKF7(8) 10^-12': VariableRKF(CoefficientSets.rkf_78, 1e-12, 1e-12, min_step,min_step,max_step),
        'RKF7(8) 10^-11': VariableRKF(CoefficientSets.rkf_78, 1e-11, 1e-11, min_step,min_step,max_step),
        'RKF7(8) 10^-10': VariableRKF(CoefficientSets.rkf_78, 1e-10, 1e-10, min_step,min_step,max_step),
      #  'DP87 10^-14': VariableRKF(CoefficientSets.rkdp_87, 1e-14, 1e-14, min_step,min_step,max_step),
        'DP87 10^-13': VariableRKF(CoefficientSets.rkdp_87, 1e-13, 1e-13, min_step,min_step,max_step),
        'DP87 10^-12':VariableRKF(CoefficientSets.rkdp_87, 1e-12, 1e-12, min_step,min_step,max_step),
        'DP87 10^-11': VariableRKF(CoefficientSets.rkdp_87, 1e-11, 1e-11, min_step,min_step,max_step),
        'DP87 10^-10': VariableRKF(CoefficientSets.rkdp_87, 1e-10, 1e-10, min_step,min_step,max_step),
      #  'ABM 10^-14': ABM(1e-14, 1e-14, min_step,min_step, max_step,),
        'ABM 10^-13': ABM(1e-13, 1e-13, min_step,min_step, max_step,),
        'ABM 10^-12': ABM( 1e-12, 1e-12,min_step,min_step,max_step,),
        'ABM 10^-11': ABM( 1e-11, 1e-11,min_step,min_step,max_step,),
        'ABM 10^-10': ABM( 1e-10, 1e-10, min_step,min_step,max_step,),
    }

    run_integrator_comparison(TEST_CASES,benchmark_integrator_settings,integrator_options)

    # run_integration_interpolation_test(TEST_CASES,
    #                                    ABM(1e-10,1e-10,3600,3600,5*86400),)