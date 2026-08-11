from simulations.setup import DynamicsSetup
from simulations.config import DynamicsConfig
from tudatpy.dynamics import propagation_setup, simulator
import numpy as np

class Propagation:

    def __init__(self,
                 dynamics_configuration: DynamicsConfig,
                 mpc_number: int,):
        """
        Wrapper for propagation logic

        Args:
            dynamics_configuration (DynamicsConfig): Dynamics configuration object
            mpc_number (int): MPC number of asteroid
        """
        self.config = dynamics_configuration
        self.mpc_number = mpc_number

        # Stored after propagation
        self.propagation_results = None
        self.bodies = None

    def propagate(self,
                  initial_time: float,
                  initial_state: np.ndarray,
                  termination_time: float,
                  termination_time_backward: float = None,
                  terminate_exactly_on_time: bool = False) -> dict:
        """
        Propagate state forwards or backwards in time depending on times given. If a backwards termination time is
        given, the propagation runs non-sequentially: forwards to `termination_time` and backwards to
        `termination_time_backward`.

        Args:
            initial_time (float): Time corresponding to initial state
            initial_state (np.ndarray): Initial state vector (barycentric J2000)
            termination_time (float): Termination time (forwards termination time if propagating non-sequentially)
            termination_time_backward (float, optional): Backwards termination time for non-sequential propagation
            terminate_exactly_on_time (bool): Whether to terminate exactly on the termination time(s)

        Returns:
            dict: State history
        """
        dynamics = DynamicsSetup(self.config, self.mpc_number)

        # Build bodies
        bodies = dynamics.build_system_of_bodies()

        # Build termination condition
        termination_condition = propagation_setup.propagator.time_termination(termination_time,
                                                                              terminate_exactly_on_time)
        if termination_time_backward is not None:
            if not (termination_time_backward < initial_time < termination_time):
                raise ValueError('Initial time must be between termination times for non-sequential propagation')
            termination_condition = propagation_setup.propagator.non_sequential_termination(
                termination_condition,
                propagation_setup.propagator.time_termination(termination_time_backward, terminate_exactly_on_time),
            )

        # Build propagator settings
        propagation_settings = dynamics.build_propagator_settings(
            bodies,
            initial_state,
            initial_time,
            termination_condition,
        )

        # Perform simulation
        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagation_settings)
        state_history = dynamics_simulator.propagation_results.state_history
        self.propagation_results = dynamics_simulator.propagation_results
        self.bodies = bodies

        return state_history