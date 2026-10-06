"""Container for the external asteroid data required to set up an estimation"""
from dataclasses import dataclass
import copy
from pathlib import Path
from data.gaia import GaiaAstrometry, get_state_from_gaia_archive
from data.jpl import load_diameter
import numpy as np
from tudatpy.interface import spice

# File paths
ARCHIVE_DIRECTORY_ASTROMETRY = Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet'
ARCHIVE_DIRECTORY_ASTEROIDS = Path.cwd() / 'data' / 'SsoSource' / 'gaia_source_archive.parquet'
KERNEL_FILE = Path.cwd() / 'data' / 'ephemerides' / 'de440.bsp'


@dataclass
class EstimationInputs:
    """
    Pickable container for estimation input, to be passed to Estimation wrapper class.
    """
    mpc_number: int

    # Gaia astrometry of this asteroid (UNCORRECTED and UNFILTERED, handled by Estimation)
    astrometry: GaiaAstrometry

    # Initial state to use in estimation (barycentric J2000)
    initial_state: np.ndarray
    initial_time: float

    # Diameter of the volume-equivalent sphere (m)
    diameter: float = None

    # Ellipsoid semi-axes a, b, c along the body-fixed x, y and z axes (m)
    semi_axes: list[float] = None

    # Ecliptic longitude and latitude of the spin pole (rad)
    pole_longitude: float = None
    pole_latitude: float = None

    # Sidereal rotation period (s)
    rotation_period: float = None

    # Rotation angle about the pole (rad) and the epoch it corresponds to (s since J2000 TDB)
    initial_rotation_angle: float = None
    initial_rotation_epoch: float = None

    # 1-sigma uncertainty of perturber GMs (m^3/s^2), keyed by body name used in the environment
    consider_covariance: dict[str, float] = None

    def __post_init__(self):
        """Validation"""
        self._validate_inputs()


    def copy(self):
        """Copy this input container"""
        return copy.deepcopy(self)


    def _validate_inputs(self):
        """Input validation"""
        # Check if observations consistent with mpc number
        astrometry_asteroids = self.astrometry.mpc_numbers_in_table
        if len(astrometry_asteroids) > 1 or astrometry_asteroids[0] != self.mpc_number:
            raise ValueError(f'astrometry instance does not contain observations for {self.mpc_number}')

        # Check if all data for ellipsoidal parameters is present
        ellipsoid_params = [self.semi_axes, self.pole_longitude,
                            self.pole_latitude, self.rotation_period, self.initial_rotation_angle,
                            self.initial_rotation_epoch]
        param_is_defined = [param is not None for param in ellipsoid_params]
        if any(param_is_defined) and not all(param_is_defined):
            raise AttributeError('Missing asteroid ellipsoidal parameters')

        # Check if both initial state and epoch are provided
        if (self.initial_state is None) != (self.initial_time is None):
            raise AttributeError('Initial state or time not provided')

        # Check if consider covariance is a dict of non-negative uncertainties
        if self.consider_covariance is not None:
            if not isinstance(self.consider_covariance, dict):
                raise ValueError('Consider covariance must be a dict of designation: 1-sigma uncertainty')
            if any(sigma < 0 for sigma in self.consider_covariance.values()):
                raise ValueError('Consider covariance uncertainties must be non-negative')

    @classmethod
    def load_defaults(cls,
                      mpc_number: int,
                      *args,
                      **kwargs):
        """Load following data automatically from given MPC number:
            - Astrometry
            - Initial state (Gaia-derived)
            - Diameter (SBDB)
            """
        astrometry = GaiaAstrometry.load_from_local_archive(
            ARCHIVE_DIRECTORY_ASTROMETRY, mpc_number )
        diameter = load_diameter(mpc_number, magnitude_fallback=True, raise_on_missing_data=True)
        spice.load_kernel(str(KERNEL_FILE))
        initial_epoch, initial_state = get_state_from_gaia_archive(
            mpc_number, ARCHIVE_DIRECTORY_ASTEROIDS, frame_origin='SSB'
        )

        return cls(
            mpc_number,
            astrometry,
            initial_state,
            initial_epoch,
            diameter,
            *args,
            **kwargs
        )


