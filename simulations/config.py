"""Consolidate dynamics and estimation configuration options"""
from dataclasses import dataclass
from datetime import datetime
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets
import numpy as np
from tudatpy.astro.time_representation import DateTime


@dataclass(frozen=True)
class DynamicsConfig:

    # Use relativistic dynamics. 0: No perturbation; 1: Schwarzschild term from sun; 2:Full EIH for major planets
    relativistic_eom: int = 1

    # Use small body perturbations.  0: None, 1: 16 massive main belt, 2: all, 3: ring
    small_body_perturbations: int = 1

    # Include sun J2 term (only possible without EIH formulation)
    sun_j2: bool = False

    # Include Yarkovsky acceleration
    yarkovsky_parameter: float = None # m/s^2

    # Include solar radiation pressure
    srp_coefficient: float = 0

    # Integrator settings
    integrator_coefficient_set: CoefficientSets = CoefficientSets.rkf_78
    fixed_timestep: float = 24 * 3600 # If fixed timestep is given, fixed step integrator is used
    integrator_rtol: float = None
    integrator_atol: float = None

    # Origin of propagation (only relevant for propagation results)
    propagation_origin:str = 'SSB'

    def __post_init__(self):
        """Input validation"""
        input_validation = (
            self.relativistic_eom in [0,1,2],
            self.small_body_perturbations in [0,1,2,3],
            self.propagation_origin in ['SSB', 'Sun'],
            not (self.sun_j2 and self.relativistic_eom == 2)
        )
        if not all(input_validation):
            raise ValueError('Input error DynamicsConfig')


@dataclass(frozen=True)
class EstimationConfig(DynamicsConfig):

    # Define observational arc
    observation_start: float = DateTime(2014, 7, 26, 0, 0, 0).epoch()
    observation_end: float = DateTime(2020, 1, 20, 0, 0, 0).epoch()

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

    # Outlier rejection
    chi2_recovery: float = 24
    chi2_rejection: float = 25
    outlier_rejection_start_tol: float = 1e-8
    maximum_iterations: int = 30

    def __post_init__(self):
        """Input validation"""
        input_validation = (
            self.light_bending_bodies in [0,1,2],
            self.light_time_correction_type in [0,1,2],
            self.light_time_correction_bodies in [0,1],
            self.observation_start < self.observation_end,
        )
        super().__post_init__()
        if not all(input_validation):
            raise ValueError('Input error EstimationConfig')
