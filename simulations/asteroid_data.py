"""Container for the external asteroid data required to set up an estimation"""
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.dynamics.environment_setup import rotation_model
from tudatpy.dynamics.environment_setup.ephemeris import tabulated, EphemerisSettings
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from simulations.helpers import retrieve_asteroid_diameter

ARCHIVE_DIRECTORY = Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet'
EPHEMERIS_BUFFER = 2 * 30 * 86400  # Margin around observational arc for the reference ephemeris (s)
EPHEMERIS_STEP_SIZE = 12 * 60  # Minutes


def _rotation_x(angle: float) -> np.ndarray:
    """Frame rotation about the x-axis"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((1, 0, 0), (0, c, s), (0, -s, c)))


def _rotation_z(angle: float) -> np.ndarray:
    """Frame rotation about the z-axis"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, s, 0), (-s, c, 0), (0, 0, 1)))


@dataclass
class AsteroidData:
    """
    External data of a single asteroid, to be passed to the estimation.

    The astrometry is required and is loaded from the local Gaia archive on creation if it is not given. The reference
    ephemeris and diameter are retrieved from JPL by the load methods if they are not given. The shape and spin data
    are never retrieved automatically: giving them selects the ellipsoidal photocenter correction over the spherical
    one, so they must be given as a set. Fields are kept in plain form (arrays, dicts) so instances remain picklable
    for multiprocessing; conversion to tudat settings objects happens on request.
    """
    mpc_number: int

    # Gaia astrometry of this asteroid
    astrometry: GaiaAstrometry = None

    # Reference ephemeris state history dict, in barycentric J2000 form
    reference_ephemeris: dict = None

    # Diameter of the volume-equivalent sphere (m)
    diameter: float = None

    # Ellipsoid semi-axes ordered from largest to smallest (m)
    semi_axes: list[float] = None

    # Ecliptic longitude and latitude of the spin pole (rad)
    pole_longitude: float = None
    pole_latitude: float = None

    # Sidereal rotation period (s)
    rotation_period: float = None

    # Rotation angle about the pole (rad) and the epoch it corresponds to (s since J2000 TDB)
    initial_rotation_angle: float = None
    initial_rotation_epoch: float = None

    def __post_init__(self):
        """Load the observations, which are required to run an estimation"""
        if self.astrometry is None: # Load astrometry for provided asteroid MPC number if it was not passed in
            self.astrometry = GaiaAstrometry.load_from_local_archive(
                ARCHIVE_DIRECTORY, self.mpc_number
            )

    def load_reference_ephemeris_from_jpl(self,
                                          observation_start: float,
                                          observation_end: float):
        """
        Retrieve the reference ephemeris from JPL Horizons

        Args:
            observation_start (float): Start of the observational arc
            observation_end (float): End of the observational arc
        """
        print('Retrieving reference ephemeris data from JPL Horizons...')
        query = HorizonsQuery(
            query_id=f'{self.mpc_number};',
            location='@SSB',
            epoch_start=observation_start - EPHEMERIS_BUFFER,
            epoch_end=observation_end + EPHEMERIS_BUFFER,
            epoch_step=f'{EPHEMERIS_STEP_SIZE}m',
            extended_query=True
        )
        # Store as state history so the ephemeris stays picklable
        self.reference_ephemeris = {
            state[0]: state[1:7] for state in query.cartesian(frame_orientation='J2000')
        }

    def load_diameter_from_jpl(self):
        """Retrieve the asteroid diameter from the JPL SBDB"""
        print('Retrieving asteroid diameter from JPL SBDB...')
        self.diameter = retrieve_asteroid_diameter(self.mpc_number)

    def ephemeris_settings(self) -> EphemerisSettings:
        """Reference ephemeris as tudat ephemeris settings"""
        return tabulated(self.reference_ephemeris, 'SSB', 'J2000')

    def rotation_model_settings(self):
        """Rotation model settings towards the principal axis frame of the ellipsoid, None if no spin is given"""
        if self.rotation_period is None:
            return None

        # Orientation at the initial epoch, with the pole converted from the ecliptic to the J2000 frame
        initial_orientation = (_rotation_z(self.initial_rotation_angle)
                               @ _rotation_x(np.pi / 2 - self.pole_latitude)
                               @ _rotation_z(np.pi / 2 + self.pole_longitude)
                               @ j2000_to_eclipj2000())

        return rotation_model.simple(
            'J2000',
            f'{self.mpc_number}_fixed',
            initial_orientation,
            self.initial_rotation_epoch,
            2 * np.pi / self.rotation_period,
        )
