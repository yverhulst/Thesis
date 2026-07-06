"""
Select integrator
"""
from Code.simulations.estimation import Estimation
from Code.simulations.config import EstimationConfig
from Code.simulations.helpers import INTEGRATOR_OPTIONS
from Code.postprocessing.helpers import interpolate_state_history
import numpy as np
import matplotlib.pyplot as plt

def select_testcases():

    pass


def compare_benchmarks(state_history1, state_history2):
    """Compare two benchmark runs"""


def run_benchmark_comparison(mpc_numbers):
    """Compare benchmark integrators (RKF78 fixed)"""
    benchmark_options = [option for option in INTEGRATOR_OPTIONS if option[:5] == 'fixed']
    hour = 3600
    time_steps = [8*hour, 16*hour, 32*hour, 64*hour, 128*hour, 256*hour]
    for mpc_number in mpc_numbers:

        configs = [EstimationConfig(integrator_option=option, relativistic_eom=1) for option in benchmark_options]
        state_history_saved = []

        for config in configs:

            estimation = Estimation(config, mpc_number)
            results = estimation.run_estimation()

            state_history_saved.append(results.state_history)

        position_diff = [
            np.linalg.norm(state_history_saved[i+1][:,1:4] - interpolate_state_history(state_history_saved[i], state_history_saved[i+1][:,0])[:,1:4], axis=1)
            for i in range(len(state_history_saved) - 1)
        ]
        epochs = [
            state_history_saved[i+1][:,0] for i in range(len(state_history_saved) - 1)
        ]
        plt.figure()
        for i in range(len(epochs)):

            plt.plot(epochs[i], position_diff[i], label=str(time_steps[i]))

    plt.show()

run_benchmark_comparison([779])
