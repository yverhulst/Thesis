from Code.simulations.helpers import DynamicsBuilder
from Code.simulations.config import DynamicsConfig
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

    def propagate_forwards(self,
                           initial_time: float,
                           initial_state: np.ndarray,
                           termination_time: float,) -> dict:
        """
        Propagate state forwards in time

        Args:
            initial_time (float): Time corresponding to initial state
            initial_state (np.ndarray): Initial state vector
            termination_time (float): Termination time

        Returns:
            dict: State history
        """
        builder = DynamicsBuilder(self.config, self.mpc_number)

        bodies = builder.build_system_of_bodies()

        propagation_settings = builder.build_propagator_settings(
            bodies,
            initial_state,
            initial_time,
            propagation_setup.propagator.time_termination(termination_time),
        )

        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagation_settings)

        state_history = dynamics_simulator.propagation_results.state_history

        return state_history

    def propagate_backwards(self,):

        raise NotImplementedError

    def propagate_non_sequentially(self,
                                   initial_time: float,
                                   initial_state: np.ndarray,
                                   termination_time_forward: float,
                                   termination_time_backward: float) -> dict:
        """
        Propagate forwards and then backwards

        Args:
            initial_time (float): Time corresponding to initial state
            initial_state (np.ndarray): Initial state vector
            termination_time_forward (float): Forwards termination time
            termination_time_backward (float): Backwards termination time

        Returns:
            dict: State history
        """
        builder = DynamicsBuilder(self.config, self.mpc_number)

        bodies = builder.build_system_of_bodies()

        termination_condition_forwards = propagation_setup.propagator.time_termination(termination_time_forward)
        termination_condition_backwards = propagation_setup.propagator.time_termination(termination_time_backward)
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

        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagation_settings)

        state_history = dynamics_simulator.propagation_results.state_history

        return state_history


def generate_reference_ephemeris_from_propagation(config: DynamicsConfig,
                                                  mpc_number: int,
                                                  orbit_table: pd.DataFrame,) -> dict:
    """
    Generate a reference ephemeris for propagation by propagating the state vectors from Gaia DPAC

    Args:
        config (DynamicsConfig): Config to use for the propagation
        mpc_number (int): MPC number of asteroid
        orbit_table (pd.DataFrame) : table containing state vector elements for asteroid

    Returns:
        dict: Ephemeris as state vector history
    """
    # Get data from Gaia
    gaia_vals = orbit_table[orbit_table['number_mp'] == mpc_number].iloc[0]
    initial_epoch, initial_state_heliocentric = gaia_vals['epoch_state_vector'], gaia_vals['h_state_vector']

    # Get sun barycentric state vector
    spice.load_kernel('data/ephemerides/de440.bsp')
    sun_state_vector = spice.get_body_cartesian_state_at_epoch(
        target_body_name='Sun',
        observer_body_name='SSB',
        reference_frame_name='J2000',
        aberration_corrections='NONE',
        ephemeris_time=initial_epoch
    )
    initial_state = initial_state_heliocentric + sun_state_vector

    # Perform propagation over the Gaia FPR timespan
    prop = Propagation(config, mpc_number)
    forwards_time = DateTime(2022, 1, 1, 0, 0, 0).epoch()
    backwards_time = DateTime(2014, 1, 1, 0, 0, 0).epoch()
    state_history = prop.propagate_non_sequentially(
        initial_epoch, initial_state, forwards_time, backwards_time
    )

    return state_history