"""Configuration classes to be used in the estimation and propagation routines"""
from dataclasses import dataclass, field
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics.propagation_setup.integrator import CoefficientSets, OrderToIntegrate
from enum import Enum, auto

@dataclass
class Integrator:
    """Integrator setup"""
    pass


@dataclass
class FixedRKF(Integrator):
    """Fixed Runge-Kutta integrator"""

    step_size: float
    coefficient_set: CoefficientSets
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
        initial_step=3600,
        min_step=0,
        max_step=90*3600
    )
    return integrator_settings


class RelativisticDynamics(Enum):
    """Choices for relativistic dynamics"""
    NONE = auto()
    SCHWARZSCHILD = auto()
    EIH = auto()


class SmallBodyPerturbations(Enum):
    """Choices for small body perturbations"""
    NONE = auto()
    MOST_MASSIVE_16 = auto()
    ALL = auto()
    ALL_AND_RING = auto()


class SmallBodyEphemerisType(Enum):
    """Choice for the ephemeris type for small body perturbations"""
    DIRECT_SPICE = auto()
    INTERPOLATED_SPICE = auto()


class PhotocenterModel(Enum):
    """Choice for the photocenter model"""
    NONE = auto()
    SPHERICAL = auto()
    ELLIPSOIDAL = auto()


class LightDeflection(Enum):
    """Options for relativistic light deflection"""
    NONE = auto()
    SUN_ONLY = auto()
    ALL_BODIES = auto()


class LightTimeCorrectionType(Enum):
    """Choices for light time correction type"""
    EUCLIDIAN = auto()
    FIRST_ORDER = auto()
    SECOND_ORDER = auto()


class LightTimeCorrectionBodies(Enum):
    """Choices for light time correction bodies"""
    SUN_ONLY = auto()
    ALL_BODIES = auto()


class GaiaEphemerisOrigin(Enum):
    """Choices for gaia ephemeris origin"""
    EARTH = auto()
    SSB = auto()


@dataclass
class DynamicsConfig:
    """Configurations for dynamics (propagation/estimation)"""
    # Model choices
    relativistic_eom: RelativisticDynamics = RelativisticDynamics.SCHWARZSCHILD
    small_body_perturbations: SmallBodyPerturbations = SmallBodyPerturbations.MOST_MASSIVE_16
    small_body_ephemeris_type: SmallBodyEphemerisType = SmallBodyEphemerisType.INTERPOLATED_SPICE
    sun_j2: bool = True # only possible without EIH

    # Integrator
    integrator: Integrator = field(default_factory=default_integrator)

    def __post_init__(self):
        """Input validation"""
        input_validation = (
            isinstance(self.relativistic_eom, RelativisticDynamics),
            isinstance(self.small_body_perturbations, SmallBodyPerturbations),
            isinstance(self.small_body_ephemeris_type, SmallBodyEphemerisType),
            not (self.sun_j2 and self.relativistic_eom is RelativisticDynamics.EIH),
            isinstance(self.integrator, Integrator)
        )
        if not all(input_validation):
            raise ValueError('Input error DynamicsConfig')


@dataclass
class EstimationConfig:
    """Configurations for estimation class"""
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)

    # Observation span
    observation_start: float = DateTime(2014, 7, 26, 0, 0, 0).epoch() # Default: entire Gaia FPR arc
    observation_end: float = DateTime(2020, 1, 20, 0, 0, 0).epoch()
    propagation_start: float = None # By default, these are set based on observational arc chosen
    propagation_end: float = None
    estimation_epoch: float = None

    # Model choices
    photocenter_model: PhotocenterModel = PhotocenterModel.SPHERICAL
    light_bending_bodies: LightDeflection = LightDeflection.ALL_BODIES
    light_time_correction_type: LightTimeCorrectionType = LightTimeCorrectionType.SECOND_ORDER
    light_time_correction_bodies: LightTimeCorrectionBodies = LightTimeCorrectionBodies.ALL_BODIES
    gaia_ephemeris: GaiaEphemerisOrigin = GaiaEphemerisOrigin.EARTH

    # Outlier rejection
    chi2_recovery: float = 24
    chi2_rejection: float = 25
    outlier_rejection_start_tol: float = 1e-8
    maximum_iterations: int = 45

    # Observation reweighting
    observation_reweighting: bool = False # Reweight AL/AC per distance group with K factors (Vavilov et al. 2026)
    reweighting_groups: int = 4 # Number of equally sized groups by asteroid-Gaia distance

    # Consider parameters
    consider_covariance: bool = False # Consider perturber masses (covariance provided in EstimationInputs)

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
            isinstance(self.light_bending_bodies, LightDeflection),
            isinstance(self.light_time_correction_type, LightTimeCorrectionType),
            isinstance(self.light_time_correction_bodies, LightTimeCorrectionBodies),
            isinstance(self.photocenter_model, PhotocenterModel),
            self.observation_start < self.observation_end,
            isinstance(self.dynamics, DynamicsConfig),
            self.propagation_start < self.observation_start,
            self.propagation_end > self.observation_end,
            self.propagation_start < self.estimation_epoch < self.propagation_end,
            self.reweighting_groups >= 1,
        )
        if not all(input_validation):
            raise ValueError('Input error EstimationConfig')
