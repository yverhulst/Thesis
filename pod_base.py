
# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy import estimation
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.constants import GRAVITATIONAL_CONSTANT
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix
import matplotlib.gridspec as gridspec
from tudatpy.data.mpc import BatchMPC
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.data.sbdb import SBDBquery


# other useful modules
import numpy as np
from datetime import datetime
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tudatpy.astro import time_representation
from tudatpy.astro.time_representation import DateTime
from astropy.table import Table

from gaia_astrometric_data import GaiaQuery, residuals_to_focal_plane_coords

# SPICE KERNELS
spice.load_standard_kernels()

# 3 years of observations
observations_start = DateTime.from_python_datetime(datetime(2016, 1, 1))
observations_end = DateTime.from_python_datetime(datetime(2019, 1, 1))

# MPC number
asteroid_number = 433

# Some settings
number_of_pod_iterations = 6
time_buffer = 31 * 86400 # 1 month
timestep_global = 24 * 3600
global_frame_origin = 'SSB'
global_frame_orientation = 'J2000'

# Load data
gaia_batch = GaiaQuery()
gaia_batch.get_observations(asteroid_number)
gaia_batch.filter(observations_start, observations_end)

gaia_batch.summary()

# Epoch start/end with and without buffer in J2000 sec
epoch_start_nobuffer = observations_start.to_epoch()
epoch_end_nobuffer = observations_end.to_epoch()

epoch_start_buffer = epoch_start_nobuffer - time_buffer
epoch_end_buffer = epoch_end_nobuffer + time_buffer

# Get asteroid initial guess from spice
asteroid_sbdb = SBDBquery(asteroid_number)
asteroid_spice_name = asteroid_sbdb.codes_300_spkid  # the ID used by the

initial_guess = spice.get_body_cartesian_state_at_epoch(
    asteroid_spice_name,
    global_frame_origin,
    global_frame_orientation,
    'NONE',
    epoch_start_buffer,
)
# Perturb initial state
initial_guess += np.array((1e5, 1e5, 1e5, 1e2, 1e2, 1e2))

# Retrieve Gaia ephemeris
gaia_id = -139479
gaia_step_size = int(12 * 3600 / 60) # 12 hours
horizon_query = HorizonsQuery(
    query_id=gaia_id,
    location='@SSB',
    epoch_start = epoch_start_buffer,
    epoch_end = epoch_end_buffer,
    epoch_step = f"{gaia_step_size}m",
    extended_query=True
)
gaia_ephemeris_settings = horizon_query.create_ephemeris_tabulated(
    frame_origin=global_frame_origin,
    frame_orientation=global_frame_orientation,
)

# All major planets and sun
bodies_to_create = [
    'Sun',
    'Mercury',
    'Venus',
    'Earth',
    'Mars',
    'Jupiter',
    'Saturn',
    'Uranus',
    'Neptune',
]

body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation
)

# Add Gaia
body_settings.add_empty_settings('Gaia')
body_settings.get('Gaia').ephemeris_settings = gaia_ephemeris_settings

bodies = environment_setup.create_system_of_bodies(body_settings)

bodies_to_propagate = [str(asteroid_number)]
central_bodies = [global_frame_origin]

# Accelerations
accelerations_on_asteroid = {
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Mercury": [propagation_setup.acceleration.point_mass_gravity()],
    "Venus": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Mars": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
    "Saturn": [propagation_setup.acceleration.point_mass_gravity()],
    "Uranus": [propagation_setup.acceleration.point_mass_gravity()],
    "Neptune": [propagation_setup.acceleration.point_mass_gravity()],
}

acceleration_settings = {str(asteroid_number): accelerations_on_asteroid}

# Retrieve observation collection (and add eros to bodies)
observation_collection = gaia_batch.to_tudat(bodies=bodies)

acceleration_models = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings, bodies_to_propagate, central_bodies
)

integrator_settings = propagation_setup.integrator.runge_kutta_variable_step_size(
    time_representation.Time(timestep_global),
    propagation_setup.integrator.CoefficientSets.rkf_78,
    time_representation.Time(timestep_global),
    time_representation.Time(timestep_global),
    time_representation.Time(1.0),
    time_representation.Time(1.0),
)
termination_condition = propagation_setup.propagator.time_termination(epoch_end_buffer)

# Observation model settings
observation_settings_list = []
link_list = list( # Get the link definitions
    observation_collection.get_link_definitions_for_observables(
        observable_type=observable_models_setup.model_settings.angular_position_type
    )
)

for link in link_list:
    observation_settings_list.append(
        observable_models_setup.model_settings.angular_position(link, bias_settings=None)
    )

# Set up propagator
propagator_settings = propagation_setup.propagator.translational(
    central_bodies=central_bodies,
    acceleration_models=acceleration_models,
    bodies_to_integrate = bodies_to_propagate,
    initial_states = initial_guess,
    initial_time = epoch_start_buffer,
    integrator_settings = integrator_settings,
    termination_settings= termination_condition,
)
parameter_settings = parameters_setup.initial_states(
    propagator_settings, bodies
)
parameters_to_estimate = parameters_setup.create_parameter_set(
    parameter_settings, bodies, propagator_settings
)

# Estimator
estimator = estimation_analysis.Estimator(
    bodies, parameters_to_estimate, observation_settings_list, propagator_settings, integrate_on_creation=True
)

pod_input = estimation_analysis.EstimationInput(
    observations_and_times = observation_collection,
    convergence_checker=estimation_analysis.estimation_convergence_checker(
        maximum_iterations=number_of_pod_iterations,
    ),
)
pod_input.define_estimation_settings(reintegrate_variational_equations=True)

# Perform the estimation
pod_output = estimator.perform_estimation(pod_input)
residual_history = pod_output.residual_history # is ordered as ra, dec, ra, dec, ra, dec etc.

# Plot
number_of_columns = 2

number_of_rows = (
    int(number_of_pod_iterations / number_of_columns)
    if number_of_pod_iterations % number_of_columns == 0
    else int((number_of_pod_iterations + 1) / number_of_columns)
)

fig, axs = plt.subplots(
    number_of_rows,
    number_of_columns,
    figsize=(9, 3.5 * number_of_rows),
    sharex=True,
    sharey=False,
)

residual_times = (
    np.array(observation_collection.concatenated_times) / (86400*365.25) + 2000 # approximate
)

for idx, ax in enumerate(fig.get_axes()):

    ax.grid(True)

    ax.scatter(
        residual_times[::2], # slice RA
        residual_history[::2, idx] * 206264.8, # convert rad to arcsec
        marker='+',
        s=60,
        label='RA'
    )
    ax.scatter(
        residual_times[1::2],
        residual_history[1::2, idx] * 206264.8,
        marker='+',
        s=60,
        label='DEC'
    )
    ax.set_ylabel('Observation residual [arcsec]')
    ax.set_title(f'Iteration {idx+1}')

axs[0,0].legend()
plt.tight_layout()
plt.show()

