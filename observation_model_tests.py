
# Tudat imports for propagation and estimation
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.estimation import observable_models_setup, estimation_analysis
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.data.sbdb import SBDBquery
from tudatpy.estimation.observations_setup.observations_simulation_settings import create_observation_simulators, tabulated_simulation_settings
from tudatpy.estimation.observations_setup.observations_wrapper import simulate_observations

# other useful modules
import numpy as np
from datetime import datetime
import pandas as pd

import matplotlib.pyplot as plt
from tudatpy.astro import time_representation
from tudatpy.astro.time_representation import DateTime


from gaia_astrometric_data import GaiaQuery, residuals_to_focal_plane_coords

# SPICE KERNELS
spice.load_standard_kernels()

# 3 years of observations
observations_start = DateTime.from_python_datetime(datetime(2014, 1, 1))
observations_end = DateTime.from_python_datetime(datetime(2020, 1, 1))

# MPC number
asteroid_number = 780

# Some settings
time_buffer = 2 * 31 * 86400 # 1 month
global_frame_origin = 'SSB'
global_frame_orientation = 'J2000'

# Load data
gaia_batch = GaiaQuery()
gaia_batch.retrieve_data(asteroid_number)
gaia_batch.filter(observations_start, observations_end)

gaia_batch.summary()

# Epoch start/end with and without buffer in J2000 sec
epoch_start_nobuffer = observations_start.to_epoch()
epoch_end_nobuffer = observations_end.to_epoch()

epoch_start_buffer = epoch_start_nobuffer - time_buffer
epoch_end_buffer = epoch_end_nobuffer + time_buffer

# Retrieve Gaia ephemeris
gaia_ephemeris_settings = gaia_batch.get_gaia_ephemeris()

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

# Add asteroid ephemeris
body_settings.add_empty_settings(str(asteroid_number))
step_size = int(6 * 60) # 12 hours
hq = HorizonsQuery(
    query_id=f'{asteroid_number};',
    location='@SSB',
    epoch_start = epoch_start_buffer,
    epoch_end = epoch_end_buffer,
    epoch_step = f"{step_size}m",
    extended_query=True
)
asteroid_ephemeris = hq.create_ephemeris_tabulated(
    frame_origin=global_frame_origin,
    frame_orientation=global_frame_orientation
)
body_settings.get(str(asteroid_number)).ephemeris_settings = asteroid_ephemeris

bodies = environment_setup.create_system_of_bodies(body_settings)

# Retrieve observation collection
observation_collection = gaia_batch.to_tudat(bodies=bodies)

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

# Simulator has observation models, defining type and link ends
observation_simulators = create_observation_simulators(
    observation_settings_list, bodies # Custom simulator uses ephemerides from bodies
)

observation_times = observation_collection.get_concatenated_observation_times()

observation_simulation_settings = tabulated_simulation_settings( # Define when, noise levels, constraints etc
    observable_models_setup.model_settings.angular_position_type,
    link_list[0], # ?
    observation_times,
)

simulated_obs = simulate_observations( # ObservationCollection
    [observation_simulation_settings],
    observation_simulators,
    bodies
)

residual_vector = observation_collection.get_concatenated_observations() - simulated_obs.get_concatenated_observations()
focal_residual =residuals_to_focal_plane_coords(gaia_batch, residual_vector, asteroid_number)
residual_vector = focal_residual

# Plot
residual_times = (
    np.array(observation_collection.concatenated_times) / (86400*365.25) + 2000 # approximate
)

plt.figure()
plt.scatter(residual_times[::2],
            residual_vector[::2] * 206264.8,
            marker='+',
            s=60,
            label='RA')
plt.scatter(residual_times[1::2],
            residual_vector[1::2] * 206264.8,
            marker='+',
            s=60,
            label='DEC')
plt.grid()
plt.legend()
plt.show()


