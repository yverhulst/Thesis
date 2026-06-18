"""Consolidate dynamics and estimation configuration options"""
from dataclasses import dataclass
from datetime import datetime
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
import numpy as np


@dataclass(frozen=True)
class DynamicsConfig:

    # Use relativistic dynamics. 0: No perturbation; 1: Schwarzschild term from sun; 2:Full EIH for major planets
    relativistic_eom: int = 1

    # Use small body perturbations.  0: None, 1: 16 massive main belt, 2: all, 3: ring
    small_body_perturbations: int = 1
    perturber_data_directory: str = 'data/ephemerides/'

    # Include sun J2 term
    sun_j2: bool = False

    # Include Yarkovsky acceleration
    yarkovsky_parameter: float = None # m/s^2

    # Kernels
    kernel_directory: str = 'data/ephemerides/'

    # Include solar radiation pressure
    srp_coefficient: float = 0

    # Integrator settings
    integrator_coefficient_set: CoefficientSets = CoefficientSets.rkf_78
    fixed_timestep: float = 24 * 3600 # If fixed timestep is given, fixed step integrator is used
    integrator_rtol: float = None
    integrator_atol: float = None

    # Name for configuration
    config_name: str = 'config1'

    # Origin of propagation (only relevant for propagation results)
    propagation_origin:str = 'SSB'

    def __post_init__(self):
        """Input validation"""
        input_validation = [
            self.relativistic_eom in [0,1,2],
            self.small_body_perturbations in [0,1,2,3],
            self.fixed_timestep == None or self.fixed_timestep > 0,
            not self.fixed_timestep and self.integrator_rtol,
            self.propagation_origin in ['SSB', 'Sun']
        ]
        if not all(input_validation):
            raise ValueError('Input error DynamicsConfig')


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
    light_bending_bodies: int = 1

    # Light-time correction fidelity. Use same bodies for correction as for light-bending correction.
    light_time_correction_type: int = 0 # 0: Euclidean, 1: 1st order rel. 2: 2nd order rel.
    light_time_correction_bodies: int = 0 # 0: Sun, 1: all major bodies

    # Add additional parameters to estimate
    estimate_empirical_acceleration: bool = False
    estimate_yarkovsky: bool = False

    # Gaia ephemeris type. False = barycentric, True = geocentric
    gaia_geocentric: bool = True

    # Estimation time buffer (s)
    time_buffer: float = 31 * 86400

    # Outlier rejection
    chi2_recovery: float = 24
    chi2_rejection: float = 25
    outlier_rejection_start_tol: float = 1e-8
    maximum_iterations: int = 30

    # Step size for retrieving asteroids own reference ephemeris
    asteroid_ephemeris_step_size: float = 12 * 60 # Minutes

    # Saving results
    output_directory: str = 'output/'

    def __post_init__(self):
        """Input validation"""
        input_validation = [
            self.light_bending_bodies in [0,1,2],
            self.light_time_correction_type in [0,1,2],
            self.light_time_correction_bodies in [0,1],
            self.time_buffer > 0
        ]
        if not all(input_validation):
            raise ValueError('Input error EstimationConfig')
