from simulations.helpers import DynamicsBuilder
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

    def propagate(self,
                  initial_time: float,
                  initial_state: np.ndarray,
                  termination_time: float,
                  terminate_exactly_on_time: bool = False) -> dict:
        """
        Propagate state forwards or backwards in time depending on times given.

        Args:
            initial_time (float): Time corresponding to initial state
            initial_state (np.ndarray): Initial state vector (barycentric J2000)
            termination_time (float): Termination time

        Returns:
            dict: State history
        """
        builder = DynamicsBuilder(self.config, self.mpc_number)

        # Build bodies
        bodies = builder.build_system_of_bodies()

        # Build propagator settings
        propagation_settings = builder.build_propagator_settings(
            bodies,
            initial_state,
            initial_time,
            propagation_setup.propagator.time_termination(termination_time, terminate_exactly_on_time),
        )

        # Perform simulation
        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagation_settings)
        state_history = dynamics_simulator.propagation_results.state_history
        self.propagation_results = dynamics_simulator.propagation_results

        return state_history


    def propagate_non_sequentially(self,
                                   initial_time: float,
                                   initial_state: np.ndarray,
                                   termination_time_forward: float,
                                   termination_time_backward: float,
                                   terminate_exactly_on_time: bool = False) -> dict:
        """
        Propagate forwards and then backwards

        Args:
            initial_time (float): Time corresponding to initial state
            initial_state (np.ndarray): Initial state vector (barycentric J2000)
            termination_time_forward (float): Forwards termination time
            termination_time_backward (float): Backwards termination time

        Returns:
            dict: State history
        """
        if not (termination_time_backward < initial_time < termination_time_forward):
            raise ValueError('Initial time must be between termination times for non-sequential propagation')

        builder = DynamicsBuilder(self.config, self.mpc_number)

        # Build bodies
        bodies = builder.build_system_of_bodies()

        # Build propagation settings
        termination_condition_forwards = propagation_setup.propagator.time_termination(termination_time_forward,
                                                                                       terminate_exactly_on_time)
        termination_condition_backwards = propagation_setup.propagator.time_termination(termination_time_backward,
                                                                                        terminate_exactly_on_time)
        termination_condition = propagation_setup.propagator.non_sequential_termination(
            termination_condition_forwards,
            termination_condition_backwards,
        )
        propagation_settings = builder.build_propagator_settings(
            bodies,
            initial_state,
            initial_time,
            termination_condition
        )

        # Perform simulation
        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagation_settings)
        state_history = dynamics_simulator.propagation_results.state_history
        self.propagation_results = dynamics_simulator.propagation_results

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

    state_history = prop.propagate_non_sequentially(
        reference_epoch, initial_state, forwards_time, backwards_time
    )

    return state_history