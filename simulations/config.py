"""Consolidate dynamics and estimation configuration options"""
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class DynamicsConfig:

    # Use relativistic dynamics. 0: No perturbation; 1: Schwarzschild term from sun; 2:Full EIH for major planets
    relativistic_eom: int = 1

    # Use small body perturbations.  0: None, 1: 16 massive main belt, 2: all, 3: ring
    small_body_perturbations: int = 1

    # Include sun J2 term
    sun_j2: bool = False

    # Include Yarkovsky acceleration
    yarkovsky_parameter: float = 0 # m/s^2

    # Kernels
    kernel_directory: str = 'data/ephemerides/'

    # Include solar radiation pressure
    srp_coefficient: float = 0

    # Integrator settings
    integrator_type: str = 'RKF78'
    fixed_timestep: float = 24 * 3600
    integrator_rtol: float = None
    integrator_atol: float = None


@dataclass(frozen=True)
class EstimationConfig(DynamicsConfig):

    # Option to load locally
    load_local: bool = True
    gaia_archive_directory: str = 'data/SsoObservation/'

    # Observation epoch filter
    filter_initial_epoch: float | datetime = -np.inf
    filter_final_epoch: float | datetime = np.inf

    # Correct photocenter
    correct_photocenter: bool = True

    # Relativistic bending of light. 0: None, 1: Sun only, 2: All major bodies
    correct_light_bending: int = 1

    # Light-time correction fidelity. Use same bodies for correction as for light-bending correction.
    light_time_option: int = 0 # 0: Euclidean, 1: 1st order rel. 2: 2nd order rel.

    # Add additional parameters to estimate
    estimate_empirical_acceleration: bool = False
    estimate_yarkovsky: bool = False

    # Gaia ephemeris type. False = barycentric, True = geocentric
    gaia_geocentric: bool = True

    # Estimation time buffer (s)
    time_buffer: float = 31 * 86400

    # Outlier rejection
    reject_outliers: bool = True
    chi2_recovery: float = 7
    chi2_rejection: float = 8

    # Iterations
    iterations: int = 15

    # Saving results
    save_to_binary: bool = True
    output_directory: str = 'output/'
