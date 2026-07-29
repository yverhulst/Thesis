"""Container for the external asteroid data required to set up an estimation"""
from dataclasses import dataclass
import numpy as np
import copy
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.dynamics.environment_setup import rotation_model
from tudatpy.dynamics.environment_setup.ephemeris import tabulated, EphemerisSettings
from tudatpy.astro.element_conversion import j2000_to_eclipj2000
from data.jpl import retrieve_asteroid_diameter

ARCHIVE_DIRECTORY = Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet'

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
        """Post-init procedure"""
        # Check if all data for ellipsoidal parameters is present
        ellipsoid_params = [self.semi_axes, self.pole_longitude,
                            self.pole_latitude,self.rotation_period,self.initial_rotation_angle,
                            self.initial_rotation_epoch]
        if any(param is None for param in ellipsoid_params) \
                and not all(param is None for param in ellipsoid_params):
            raise AttributeError('Missing asteroid ellipsoidal parameters')

        # Load astrometry for provided asteroid MPC number if it was not passed in
        if self.astrometry is None:
            self.astrometry = GaiaAstrometry.load_from_local_archive(
                ARCHIVE_DIRECTORY, self.mpc_number
            )

        # Check if observations consistent with mpc number
        astrometry_asteroids = self.astrometry.mpc_numbers
        if len(astrometry_asteroids) > 1 or astrometry_asteroids[0] != self.mpc_number:
            raise ValueError('Astrometry data mismatch with asteroid MPC number')

    def copy(self):
        """Copy this asteroid data"""
        return copy.deepcopy(self)

    def load_reference_ephemeris_from_jpl(self,
                                          start_epoch: float,
                                          end_epoch: float,
                                          time_step: float = (12*3600),):
        """
        Retrieve the reference ephemeris from JPL Horizons and store on AsteroidData

        Args:
            start_epoch (float): Start epoch for ephemeris
            end_epoch (float): End epoch for ephemeris
            time_step (float): Time step for ephemeris in seconds
        """
        print('Retrieving reference ephemeris data from JPL Horizons...')
        query = HorizonsQuery(
            query_id=f'{self.mpc_number};',
            location='@SSB',
            epoch_start=start_epoch,
            epoch_end=end_epoch,
            epoch_step=f'{time_step//60}m', # in mins
            extended_query=True
        )
        # Store as state history dict
        self.reference_ephemeris = {
            state[0]: state[1:7] for state in query.cartesian(frame_orientation='J2000')
        }

    def load_diameter_from_jpl(self):
        """Retrieve the asteroid diameter from the JPL SBDB"""
        print('Retrieving asteroid diameter from JPL SBDB...')
        self.diameter = retrieve_asteroid_diameter(self.mpc_number)

    def ephemeris_settings(self) -> EphemerisSettings | None:
        """Get ephemeris settings from the reference ephemeris for this asteroid"""
        if self.reference_ephemeris is None:
            return None

        return tabulated(self.reference_ephemeris, 'SSB', 'J2000')

    def rotation_model_settings(self):
        """Generate a rotation model for this asteroid from given ellipsoidal and rotational parameters"""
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
