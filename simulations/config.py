"""Configuration classes to be used in the estimation and propagation routines"""
from dataclasses import dataclass, field
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets, OrderToIntegrate

@dataclass
class Integrator:
    """Integrator setup"""
    pass

@dataclass
class FixedRKF(Integrator):
    """Fixed Runge-Kutta integrator"""
    # Step size for fixed RKF integrator
    step_size: float

    # Coefficient set
    coefficient_set: CoefficientSets

    # Order to use
    order_to_use: OrderToIntegrate = OrderToIntegrate.lower

@dataclass
class VariableRKF(Integrator):
    """Variable stepsize Runge-Kutta integrator"""
    coefficient_set: CoefficientSets

    rtol: float

    atol: float

    initial_step: float

    min_step: float

    max_step: float

@dataclass
class ABM(Integrator):
    """Adams-Bashforth-Moulton variable integrator"""

    rtol: float

    atol: float

    initial_step: float

    min_step: float

    max_step: float


def default_integrator() -> Integrator:
    integrator_settings = VariableRKF(
        coefficient_set=CoefficientSets.rkf_56,
        rtol=1e-15,
        atol=1e-15,
        initial_step=86400, # 1 day
        min_step=0,
        max_step=90*3600
    )
    return integrator_settings


@dataclass
class DynamicsConfig:
    """Configurations for dynamics (propagation/estimation)"""
    # Use relativistic dynamics. 0: No perturbation; 1: Schwarzschild term from sun; 2:Full EIH for major planets
    relativistic_eom: int = 1

    # Use small body perturbations.  0: None, 1: 16 massive main belt, 2: all, 3: ring
    small_body_perturbations: int = 1

    # 0: Vectors from Spice, 1: interpolated from Spice
    small_body_ephemeris_type: int = 0

    # Include sun J2 term (only possible without EIH formulation)
    sun_j2: bool = False

    # Include Yarkovsky acceleration
    yarkovsky_parameter: float = None # m/s^2

    # Include solar radiation pressure
    srp_coefficient: float = 0

    # Integrator settings
    integrator: Integrator = field(default_factory=default_integrator)

    def __post_init__(self):
        """Input validation"""
        input_validation = (
            self.relativistic_eom in [0,1,2],
            self.small_body_perturbations in [0,1,2,3],
            self.small_body_ephemeris_type in [0,1],
            not (self.sun_j2 and self.relativistic_eom == 2),
            isinstance(self.integrator, Integrator)
        )
        if not all(input_validation):
            raise ValueError('Input error DynamicsConfig')


@dataclass
class EstimationConfig:
    """Configurations for estimation class"""
    # Dynamical model used for the estimation
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)

    # Define observational arc
    observation_start: float = DateTime(2014, 7, 26, 0, 0, 0).epoch() # Default: entire Gaia FPR arc
    observation_end: float = DateTime(2020, 1, 20, 0, 0, 0).epoch()

    # By default, these are set based on observational arc chosen
    propagation_start: float = None
    propagation_end: float = None
    estimation_epoch: float = None

    # Photocenter model
    photocenter_model :str | None = 'spherical'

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
        if self.estimation_epoch is None: # Estimate halfway across observation arc by default
            self.estimation_epoch = (self.observation_start + self.observation_end) / 2

        time_buffer = 30 * 86400 # 1 Month time buffer to account for any interpolation error at observation epochs
        if self.propagation_start is None:
            self.propagation_start = self.observation_start - time_buffer
        if self.propagation_end is None:
            self.propagation_end = self.observation_end + time_buffer

        input_validation = (
            self.light_bending_bodies in [0,1,2],
            self.light_time_correction_type in [0,1,2],
            self.light_time_correction_bodies in [0,1],
            self.photocenter_model in [None, 'spherical', 'ellipsoidal'],
            self.observation_start < self.observation_end,
            isinstance(self.dynamics, DynamicsConfig),
            self.propagation_start < self.observation_start,
            self.propagation_end > self.observation_end,
            self.propagation_start < self.estimation_epoch < self.propagation_end,
        )
        if not all(input_validation):
            raise ValueError('Input error EstimationConfig')
