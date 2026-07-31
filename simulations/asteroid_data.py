"""Container for the external asteroid data required to set up an estimation"""
from dataclasses import dataclass
import numpy as np
import copy
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry
from tudatpy.astro.time_representation import date_time_components_to_epoch
from tudatpy.dynamics.environment_setup import rotation_model
from tudatpy.dynamics.environment_setup.ephemeris import tabulated, EphemerisSettings
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from data.jpl import load_asteroid_diameter, load_asteroid_ephemeris

ARCHIVE_DIRECTORY = Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet'
GAIA_FIRST_EPOCH = date_time_components_to_epoch(year=2014, month=7, day=26, hour=0, minute=0, seconds=0)
GAIA_LAST_EPOCH = date_time_components_to_epoch(year=2020, month=1, day=20, hour=0, minute=0, seconds=0)
EPHEMERIS_MARGIN = 30*86400

# Rotation matrices
def _rotation_y(angle: float) -> np.ndarray:
    """Anti-clockwise rotation of vector around Y-axis"""
    c, s = np.cos(angle), np.sin(angle)
    rot_y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return rot_y

def _rotation_z(angle: float) -> np.ndarray:
    """Anti-clockwise rotation of vector around Z-axis"""
    c, s = np.cos(angle), np.sin(angle)
    rot_z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return rot_z


@dataclass
class AsteroidData:
    """
    Pickable container for asteroid data that is passed to the estimation wrapper. Reference ephemeris and diameter
    can be loaded and stored from the JPL load methods
    """
    mpc_number: int

    # Gaia astrometry of this asteroid (UNCORRECTED and UNFILTERED, handled by Estimation)
    astrometry: GaiaAstrometry = None

    # Reference ephemeris state history dict, in barycentric J2000 form
    reference_ephemeris: dict = None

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

    # Rotation about the pole from the shape model frame to the ellipsoid principal axes (rad)
    principal_axis_offset: float = None

    def __post_init__(self):
        """Check inputs and load in external data from given MPC number, if not given in init"""
        self._validate_inputs()

        # Load astrometry for provided asteroid MPC number if it was not passed in
        if self.astrometry is None:
            self.astrometry = GaiaAstrometry.load_from_local_archive(
                ARCHIVE_DIRECTORY, self.mpc_number
            )

        # Load diameter from JPL if no shape information is given
        if self.diameter is None and self.semi_axes is None:
            print('Loading asteroid diameter from JPL SBDB...')
            self.diameter = load_asteroid_diameter(self.mpc_number, raise_on_missing_data=True)

        # Load reference ephemeris from Horizons if not provided
        if self.reference_ephemeris is None:
            print('Loading asteroid ephemeris from JPL Horizons...')
            self.reference_ephemeris = load_asteroid_ephemeris(self.mpc_number,
                                                               start_epoch = GAIA_FIRST_EPOCH - EPHEMERIS_MARGIN,
                                                               end_epoch = GAIA_LAST_EPOCH + EPHEMERIS_MARGIN,
                                                               time_step=86400)

    def copy(self):
        """Copy this asteroid data"""
        return copy.deepcopy(self)

    def _validate_inputs(self):
        """Input validation"""
        # Check if observations consistent with mpc number
        if self.astrometry is not None:
            astrometry_asteroids = self.astrometry.mpc_numbers
            if len(astrometry_asteroids) > 1 or astrometry_asteroids[0] != self.mpc_number:
                raise ValueError('Astrometry data mismatch with asteroid MPC number')

        # Check if all data for ellipsoidal parameters is present
        ellipsoid_params = [self.semi_axes, self.pole_longitude,
                            self.pole_latitude, self.rotation_period, self.initial_rotation_angle,
                            self.initial_rotation_epoch, self.principal_axis_offset]
        if any(param is None for param in ellipsoid_params) \
                and not all(param is None for param in ellipsoid_params):
            raise AttributeError('Missing asteroid ellipsoidal parameters')


    def ephemeris_settings(self) -> EphemerisSettings:
        """Get ephemeris as tabulated ephemeris settings"""
        return tabulated(self.reference_ephemeris, 'SSB', 'J2000')

    def rotation_model_settings(self):
        """Generate a rotation model for this asteroid from given ellipsoidal and rotational parameters"""
        if self.rotation_period is None:
            return None

        # Initial orientation (follows defnition of DAMIT documenation), with the extra rotation
        # about the pole that aligns the body-fixed frame with the ellipsoid principal axes
        initial_orientation = (_rotation_z(self.principal_axis_offset).T
                               @_rotation_z(self.initial_rotation_angle).T
                               @_rotation_y(np.pi / 2 - self.pole_latitude).T
                               @_rotation_z(self.pole_longitude).T
                               @ j2000_to_eclipj2000()) # Because inertial frame is always J2000

        return rotation_model.simple( # Note: YORP neglected in this simple rotation model
            base_frame='J2000',
            target_frame=f'body_fixed_frame_{self.mpc_number}',
            initial_orientation=initial_orientation,
            initial_time=self.initial_rotation_epoch,
            rotation_rate=2 * np.pi / self.rotation_period,
        )
