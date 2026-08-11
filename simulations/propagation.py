from simulations.setup import DynamicsSetup
from simulations.config import DynamicsConfig
from tudatpy.dynamics import propagation_setup, simulator
from tudatpy.util import result2array
from tudatpy.interface import spice
from tudatpy.astro.time_representation import DateTime
import pandas as pd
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


def generate_reference_ephemeris_from_propagation(config: DynamicsConfig,
                                                  mpc_number: int,
                                                  reference_epoch: float,
                                                  reference_state: np.ndarray) -> dict:
    """
    Generate a reference ephemeris for propagation by propagating the state vectors from Gaia DPAC over the FPR
    observational arc.

    Args:
        config (DynamicsConfig): Config to use for the propagation
        mpc_number (int): MPC number of asteroid
        reference_epoch (float): Epoch corresponding to state vector
        reference_state (np.ndarray): State vector from Gaia archive (Heliocentric J2000)

    Returns:
        dict: Ephemeris as state vector history (barycentric J2000)
    """
    # Get sun barycentric state at reference epoch
    spice.clear_kernels()
    spice.load_kernel('data/ephemerides/de440.bsp')
    sun_state_vector = spice.get_body_cartesian_state_at_epoch(
        target_body_name='Sun',
        observer_body_name='SSB',
        reference_frame_name='J2000',
        aberration_corrections='NONE',
        ephemeris_time=reference_epoch
    )
    # Translate heliocentric state to barycentric for propagation
    initial_state = reference_state + sun_state_vector

    # Perform propagation over the Gaia FPR timespan
    prop = Propagation(config, mpc_number)

    # Timespan corresponding to FPR data timespan:
    forwards_time = DateTime(2022, 1, 1, 0, 0, 0).epoch()
    backwards_time = DateTime(2014, 1, 1, 0, 0, 0).epoch()

    state_history = prop.propagate(
        reference_epoch, initial_state, forwards_time, backwards_time
    )

    return state_history