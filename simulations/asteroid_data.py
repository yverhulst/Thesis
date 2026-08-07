"""Container for the external asteroid data required to set up an estimation"""
from dataclasses import dataclass
import copy
from pathlib import Path
from tudatpy.data.gaia import GaiaAstrometry
from tudatpy.astro.time_representation import date_time_components_to_epoch
from data.jpl import load_diameter, load_asteroid_ephemeris

ARCHIVE_DIRECTORY = Path.cwd() / 'data' / 'SsoObservation' / 'gaia_astrometry_archive.parquet'
GAIA_FIRST_EPOCH = date_time_components_to_epoch(year=2014, month=7, day=26, hour=0, minute=0, seconds=0)
GAIA_LAST_EPOCH = date_time_components_to_epoch(year=2020, month=1, day=20, hour=0, minute=0, seconds=0)
EPHEMERIS_MARGIN = 30*86400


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

    def __post_init__(self):
        """Check inputs and load in external data from given MPC number, if not given in init"""
        self._validate_inputs()

        # Load astrometry for provided asteroid MPC number if it was not passed in
        if self.astrometry is None:
            self.astrometry = GaiaAstrometry.load_from_local_archive(
                ARCHIVE_DIRECTORY, self.mpc_number
            )

        # Load diameter from JPL (local copy)
        if self.diameter is None:
            self.diameter = load_diameter(self.mpc_number)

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
                            self.initial_rotation_epoch]
        if any(param is None for param in ellipsoid_params) \
                and not all(param is None for param in ellipsoid_params):
            raise AttributeError('Missing asteroid ellipsoidal parameters')
