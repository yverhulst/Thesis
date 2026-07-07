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


TEST_CASES = (3200, 673, 4953)
# 3200 Phaeton = NEO highly elliptical
# 673 Edda = Circular main-belt
# 4953 = Close approach with Earth < 0.05 AU in ~2027

def compare_solutions(benchmark_state_history : dict,
                      other_state_history : dict) -> tuple[np.ndarray, np.ndarray]:
    """Compare two solutions with each other, evaluate at benchmark timesteps"""
    time_buffer = 30 * 86400 # Prevent errors from extrapolation
    epochs = list(benchmark_state_history.keys())
    start_epoch = min(epochs) + time_buffer
    end_epoch = max(epochs) - time_buffer
    epochs_to_interpolate_at = [e for e in epochs if start_epoch <= e <= end_epoch]

    benchmark_state_history = interpolate_state_history(benchmark_state_history, epochs_to_interpolate_at)
    other_state_history = interpolate_state_history(other_state_history, epochs_to_interpolate_at)

    epochs = np.array(list(benchmark_state_history.keys()))
    epochs /= 365.25 * 86400 # Convert to year
    epochs += 2000
    r1 = result2array(benchmark_state_history)[:, 1:4] # Positions
    r2 = result2array(other_state_history)[:, 1:4]
    r_diff = np.linalg.norm(r1 - r2, axis=1)

    return epochs, r_diff



def run_benchmark_comparison(mpc_numbers: list,
                             step_sizes_dict: dict,
                             coefficient_set: dict,
                             propagation_time: float = (5 * 86400 * 365.25),) :
    """Compare RKF78 integrators to each other for a number of testcases over some timespan"""
    # Propagation from 2025 to 2030
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    for mpc_number in mpc_numbers:
        # Fixed RKF7  with timesteps as defined in step_sizes
        step_sizes = step_sizes_dict[mpc_number]
        integrator_options = [FixedRKF(ts, coefficient_set[mpc_number]) for ts in step_sizes]
        prop_configs = [DynamicsConfig(integrator=integrator, relativistic_eom=1) for integrator in integrator_options]

        # Get initial state from JPL Horizons
        print('Querying Horizons...')
        query = HorizonsQuery(
            query_id=f'{mpc_number};',
            location='@SSB',
            epoch_list=[initial_epoch]
        )
        initial_state = query.cartesian('J2000')[0,1:] # Cut off time value
        states_saved = [] # State history per step-size value

        for i, config in enumerate(prop_configs):
            print('Propagating...')
            propagation = Propagation(config,mpc_number)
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
        plt.title(f'Benchmark comparison asteroid {mpc_number}')
        plt.xlabel('Epoch (y)')
        plt.ylabel('Integrator error (m)')
        plt.yscale('log')

    plt.show()


def run_integrator_analysis(
        mpc_numbers: list,
        benchmark_integrator_settings: dict,
        integrator_options: dict,
        propagation_time: float = (5 * 86400 * 365.25),
):
    """Run integrator analysis over testcases for some pre-defined options"""
    initial_epoch = DateTime(2025, 1, 1, 0, 0, 0).epoch()
    final_epoch = initial_epoch + propagation_time

    for mpc_number in mpc_numbers:

        # Get initial state from JPL Horizons
        print('Querying Horizons...')
        query = HorizonsQuery(
            query_id=f'{mpc_number};',
            location='@SSB',
            epoch_list=[initial_epoch]
        )
        initial_state = query.cartesian('J2000')[0, 1:]  # Cut off time value
        max_error = {}
        function_evaluations = {}

        benchmark_config = DynamicsConfig(relativistic_eom=1, integrator=benchmark_integrator_settings[mpc_number])
        benchmark_prop = Propagation(benchmark_config, mpc_number)
        state_history_benchmark = benchmark_prop.propagate(initial_epoch, initial_state, final_epoch)

        for name, option in integrator_options.items():
            print('Propagating...')
            config = DynamicsConfig(integrator=option, relativistic_eom=1)
            propagation = Propagation(config, mpc_number)
            state_history = propagation.propagate(initial_epoch, initial_state, final_epoch)
            _, r_diff = compare_solutions(state_history_benchmark, state_history)
            max_error[name] = max(r_diff)
            function_evaluations[name] = propagation.propagation_results.total_number_of_function_evaluations

        # Plots
        plt.figure()
        for name in integrator_options.keys():

            plt.scatter(function_evaluations[name], max_error[name], label=name)

        plt.grid()
        plt.legend()
        plt.title(f'Integrator comparison {mpc_number}')
        plt.xlabel('Number of function evaluations')
        plt.ylabel('Max integrator error (m)')
        plt.yscale('log')
        plt.xscale('log')

    plt.show()

if __name__ == '__main__':
    # step_sizes = {
    #     TEST_CASES[0] : [1000 * 2 ** i for i in range(6)],
    #     TEST_CASES[1] : [10000 * 2 ** i for i in range(6)],
    #     TEST_CASES[2] : [1000 * 2 ** i for i in range(6)],
    # }
    # coefficient_set = {
    #     TEST_CASES[0] : CoefficientSets.rkf_78,
    #     TEST_CASES[1] : CoefficientSets.rkf_56,
    #     TEST_CASES[2] : CoefficientSets.rkf_56,
    # }
    # run_benchmark_comparison(TEST_CASES, step_sizes, coefficient_set)

    benchmark_integrator_settings = {
        TEST_CASES[0] : FixedRKF(4000, CoefficientSets.rkf_78),
        TEST_CASES[1] : FixedRKF(80000, CoefficientSets.rkf_56),
        TEST_CASES[2] : FixedRKF(8000, CoefficientSets.rkf_56),
    }
    min_step = 3600
    max_step = 7 * 86400
    integrator_options = {
        'RKF7(8) 10^-14': VariableRKF(CoefficientSets.rkf_78, 1e-14, 1e-14, 3600, 3600, 7*86400),
        'RKF7(8) 10^-12': VariableRKF(CoefficientSets.rkf_78, 1e-12, 1e-12, 3600, 3600, 7*86400),
        'RKF7(8) 10^-10': VariableRKF(CoefficientSets.rkf_78, 1e-10, 1e-10, 3600, 3600, 7 * 86400),
        'RKF7(8) 10^-8': VariableRKF(CoefficientSets.rkf_78, 1e-8, 1e-8, 3600, 3600, 7 * 86400),
        'DP87 10^-12':VariableRKF(CoefficientSets.rkdp_87, 1e-12, 1e-12, 3600, 3600, 7 * 86400),
        'DP87 10^-10': VariableRKF(CoefficientSets.rkdp_87, 1e-10, 1e-10, min_step,min_step,max_step),
        'ABM 10^-14': ABM(min_step,min_step, max_step,1e-14, 1e-14),
        'ABM 10^-13': ABM(min_step,min_step, max_step,1e-13, 1e-13),
        'ABM 10^-12': ABM(3600, 3600, 7*86400, 1e-12, 1e-12),
        'ABM 10^-11': ABM(3600, 3600, 7*86400, 1e-11, 1e-11),
        'ABM 10^-10': ABM(3600, 3600, 7 * 86400, 1e-10, 1e-10),
        'ABM 10^-8': ABM(3600, 3600, 7 * 86400, 1e-8, 1e-8),
    }

    run_integrator_analysis(TEST_CASES,benchmark_integrator_settings,integrator_options)
