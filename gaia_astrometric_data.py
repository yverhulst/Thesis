"""
Retrieve Gaia FPR astrometry from the archives
"""
import numpy as np
from astroquery.gaia import Gaia
import pandas as pd
from tudatpy.constants import JULIAN_DAY_ON_J2000
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB, DateTime
from tudatpy.data.horizons import HorizonsQuery
from tudatpy.data.sbdb import SBDBquery
from tudatpy.estimation import observations
from tudatpy.estimation.observable_models_setup import model_settings, links
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.dynamics.environment_setup import ephemeris
from datetime import datetime

# Time scale correction due to TCB to TDB conversion
TIME_SCALE_CORRECTION = 1 - 1.550519768e-8
DAY_IN_S = 86400.0  # seconds

def radec_to_alac(observation_table, residuals):
    """
    Rotate a concatenated vector of RA/DEC residuals to AC/AL residuals

    :param observation_table: Dataframe containing the observations and auxiliary info for current object
    :param residuals: 1D vector of residuals. Epoch must be in the same order as observations
    """
    assert int(len(residuals) )== int(2 * len(observation_table)), "Observations and residuals not of equal length"

    # Retrieve auxiliary quanitites
    nr_of_observations = len(observation_table)
    position_angles = observation_table['position_angle_scan'].to_numpy()
    decls = observation_table['dec'].to_numpy()

    # Loop over all observations and construct new residuals
    residuals_focal_plane = []

    for ii in range(nr_of_observations):

        pa = position_angles[ii] # Position angle current observation [rad]

        # Rotation matrix for single (RA/DEC) observation
        rotation = np.array([[np.sin(pa), np.cos(pa)],
                             [np.cos(pa), -np.sin(pa)]]) # Note: different from Gaia DR2 paper definition

        residual = residuals[[(2 * ii), (2 * ii + 1)]]
        dec = decls[ii]
        residual[0] *= np.cos(dec) # Necessary if RA residual is not already scaled by cos dec
        residual_focal_plane = rotation @ residual
        residuals_focal_plane.append(residual_focal_plane)

    # Concatenate all individual residuals into one long vector
    return np.concatenate(residuals_focal_plane)

class GaiaQuery:

    def __init__(self,
                 catalog = 'gaiafpr.sso_observation'):
        """
        Gaia archive query object

        :param catalog: catalog to select observations from
        """
        self.catalog = catalog
        self._mpc_numbers = []
        self._table = pd.DataFrame()

    @property
    def observation_table(self):
        """
        Return a copy of the observation table

        :return:
        """
        return self._table.copy()

    @property
    def epoch_start(self):
        """
        Return first epoch in the observation table (any object)

        :return:
        """
        return self.observation_table['epoch'].iloc[0] # Table is ordered by epoch

    @property
    def epoch_end(self):
        """
        Return last epoch in the observation table (any object)

        :return:
        """
        return self.observation_table['epoch'].iloc[-1] # Table is ordered by epoch

    def to_tudat(self,
                 bodies,
                 apply_pcb_correction=False):
        """
        Convert observations into Tudat ObservationCollection
        :return:
        """
        if len(self._table) == 0:
            raise Exception('No observations loaded')

        # Check if Gaia is in bodies
        if not bodies.does_body_exist('Gaia'):
            raise Exception('Gaia satellite must be in bodies')

        # Apply Photocenter correction
        if apply_pcb_correction:
            self._apply_pcb_correction()

        observation_set_list = []
        for mpc_number in self._mpc_numbers:

            # Add asteroids to bodies
            if not bodies.does_body_exist(str(mpc_number)):
                bodies.create_empty_body(str(mpc_number))

            # Create link ends for each asteroid
            link_ends = {}
            link_ends[links.transmitter] = links.body_origin_link_end_id(str(mpc_number))
            link_ends[links.receiver] = links.body_origin_link_end_id('Gaia')
            link_definition = links.link_definition(link_ends)

            # Get observations and convert to arrays
            observation_angles = (self._table
                                  .query('number_mp == @mpc_number')
                                  .loc[:, ['ra', 'dec']]
                                  .to_numpy())
            observation_times = (self._table
                                 .query('number_mp == @mpc_number')['epoch']
                                 .to_numpy())

            observation_set = observations.single_observation_set(
                model_settings.angular_position_type,
                link_definition,
                observation_angles,
                observation_times,
                links.receiver
            )

            # Set observation weights...

            # Add SingleObservationSet to list
            observation_set_list.append(observation_set)

        observation_collection = observations.ObservationCollection(
            observation_set_list
        )

        return observation_collection


    def _apply_pcb_correction(self):
        """
        Calculate the photocenter-barycenter correction in RA and DEC

        :return:
        """
        cot = lambda x: np.cos(x) / np.sin(x)

        # Loop over all asteroids in the dataset
        for mpc_number in self._mpc_numbers:

            # Filter table for current asteroid
            current_asteroid_data = self._table.query('number_mp == @mpc_number')

            # Retrieve asteroid diameter from SBDB
            sbdb = SBDBquery(mpc_number)
            try:
                diameter = sbdb.diameter
            except ValueError:
                diameter = 100 # Assume 100 meters for now TODO

            # Retrieve asteroid states from JPL Horizons
            horizons_query = HorizonsQuery(
                query_id=f'{mpc_number};',
                location=f'@SSB', # Should be WRT sun, but difference probably small
                epoch_list=current_asteroid_data['epoch'].to_list(), # Strictly speaking, you need times at emission
                extended_query=True
            )
            asteroid_ephemeris = horizons_query.cartesian(frame_orientation='J2000') # aberrations?
            asteroid_ssb = asteroid_ephemeris[:, 1:4] # Get cartesian position

            # Gaia barycentric states
            gaia_ssb = current_asteroid_data[['x_gaia', 'y_gaia', 'z_gaia']].to_numpy() # Should be heliocentric

            # Get gaia centric asteroid states
            asteroid_gaia_centric = asteroid_ssb - gaia_ssb
            asteroid_gaia_centric_unit = asteroid_gaia_centric / (
                np.linalg.norm(asteroid_gaia_centric, axis=1).reshape(-1,1))
            asteroid_ssb_unit = asteroid_ssb / np.linalg.norm(asteroid_ssb, axis=1).reshape(-1,1)

            # Loop over observations
            ra_corrections = []
            dec_corrections = []
            solar_phase_angles = []
            for ii in range(len(current_asteroid_data)):

                # Calculate solar phase angle for current observations time
                solar_phase_angle = np.arccos(
                    np.dot(asteroid_gaia_centric_unit[ii], asteroid_ssb_unit[ii])
                )

                # Calculate offset vector
                upper = 2 * (np.sin(solar_phase_angle) + (np.pi-solar_phase_angle) * np.cos(solar_phase_angle))
                lower = 3 * np.pi * (cot(solar_phase_angle/2) - np.sin(solar_phase_angle/2)*np.log(cot(solar_phase_angle/4)))
                offset_norm = diameter / 2 * upper / lower

                offset_dir = - (asteroid_ssb_unit[ii] - np.dot(asteroid_ssb_unit[ii], asteroid_gaia_centric_unit[ii])
                                * asteroid_gaia_centric_unit[ii]) / np.sin(solar_phase_angle)
                offset_vec = offset_norm / np.linalg.norm(asteroid_gaia_centric[ii]) * offset_dir

                # Calculate corrections
                ra, dec = current_asteroid_data.iloc[ii][['ra', 'dec']]
                dir_ra = np.array([-np.sin(ra), np.cos(ra), 0])
                dir_dec = np.array([-np.sin(dec)*np.cos(ra), -np.sin(dec)*np.sin(ra), np.cos(dec)])

                ra_corr = np.dot(offset_vec, dir_ra) / np.cos(dec)
                dec_corr = np.dot(offset_vec, dir_dec)

                ra_corrections.append(ra_corr)
                dec_corrections.append(dec_corr)
                solar_phase_angles.append(solar_phase_angle)

            # Add corrections to observations
            mask = self._table['number_mp'] == mpc_number
            self._table.loc[mask, 'ra'] -= np.array(ra_corrections)
            self._table.loc[mask, 'dec'] -= np.array(dec_corrections)

            self._table.loc[mask, 'ra'] = (self._table.loc[mask, 'ra'] + np.pi) % (2 * np.pi) - np.pi

            # Add solar phase angle to observation table for post-processing
            self._table.loc[mask, 'solar_phase_angle'] = np.array(solar_phase_angles)

    def retrieve_data(self,
                      mpc_numbers: list[int]):
        """
        Retrieve the astrometric observations

        Query the database to retrieve astrometric observations and associated errors. Rejected observations (with
        astrometric_outcome_ccd != 1) are ignored.

        :param mpc_numbers: List of MPC numbers of asteroids
        :return: None
        """
        # Make sure mpc_numbers is a list
        if not isinstance(mpc_numbers, list):
            mpc_numbers = [mpc_numbers]

        # Define MPC numbers to retrieve data for
        self._mpc_numbers = [int(mpc_number) for mpc_number in mpc_numbers]
        selected_asteroids = ", ".join(str(mpc_number) for mpc_number in mpc_numbers)

        # Retrieve observation table from archives for each minor planet
        query = f"""
        SELECT 
            epoch, 
            ra, 
            dec, 
            number_mp,
            transit_id,
            position_angle_scan,
            ra_error_systematic, 
            dec_error_systematic, 
            ra_dec_correlation_systematic,
            ra_error_random, 
            dec_error_random, 
            ra_dec_correlation_random,
            x_gaia, y_gaia, z_gaia,
            vx_gaia, vy_gaia, vz_gaia,
            x_gaia_geocentric, y_gaia_geocentric, z_gaia_geocentric,
            vx_gaia_geocentric, vy_gaia_geocentric, vz_gaia_geocentric
        FROM {self.catalog}
        WHERE number_mp IN ({selected_asteroids}) 
        AND astrometric_outcome_ccd = 1
        ORDER BY epoch ASC
        """
        job = Gaia.launch_job_async(query)
        table = job.get_results().to_pandas()

        # Convert epoch to seconds since J2000 TODO: check if conversion is accurate enough
        j2010 = 2455197.5  # Reference time J2010.0 in Julian days
        func = lambda jd: julian_day_to_seconds_since_epoch(jd + j2010)
        table['epoch'] = table['epoch'].apply(func)

        # Convert TCB to TDB epoch
        table['epoch'] = table['epoch'].apply(TCB_to_TDB)

        # Convert angles to rad
        table['ra'] = (np.deg2rad(table['ra']) + np.pi) % (2 * np.pi) - np.pi
        table['dec'] = np.deg2rad(table['dec'])
        table['position_angle_scan'] = np.deg2rad(table['position_angle_scan'])

        # Add an entry for the rotation matrix to Along/Across scan
        rotation_matrices = [np.array([[np.sin(pa), np.cos(pa)], [-np.cos(pa),np.sin(pa)]])
                             for pa in table['position_angle_scan']]
        table['rotation_matrix'] = rotation_matrices

        # Convert Gaia state vectors to SI, apply correction to position vectors due to time scale change
        pos_names = ['x_gaia', 'y_gaia', 'z_gaia', 'x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric']
        table.loc[:, pos_names] *= ASTRONOMICAL_UNIT * TIME_SCALE_CORRECTION
        vel_names = ['vx_gaia', 'vy_gaia', 'vz_gaia', 'vx_gaia_geocentric', 'vy_gaia_geocentric',
                     'vz_gaia_geocentric']
        table.loc[:, vel_names] *= ASTRONOMICAL_UNIT / DAY_IN_S

        # Store
        self._table = table

    def filter(self,
               epoch_start: float | datetime | DateTime,
               epoch_end: float | datetime | DateTime) -> None:
        """
        Filter the observations after they have been loaded (in-place)
        :return:
        """
        # Check if observations have been loaded
        if len(self._table) == 0:
            raise Exception('No observations loaded')

        # Convert parameters to seconds since J2000
        if isinstance(epoch_start, datetime) and isinstance(epoch_end, datetime):
            epoch_start = DateTime.from_python_datetime(epoch_start)
            epoch_end = DateTime.from_python_datetime(epoch_end)

        if isinstance(epoch_start, DateTime) and isinstance(epoch_end, DateTime):
            epoch_start = epoch_start.to_epoch()
            epoch_end = epoch_end.to_epoch()

        # Find observations in time span
        obs_in_timespan = self._table.query('@epoch_start <= epoch <= @epoch_end')

        if not obs_in_timespan.empty:
            self._table = obs_in_timespan

        else:
            raise Exception('No observations left after filtering')


    def summary(self) -> None:
        """
        Print a convenient summary of the astrometric observations
        :return:
        """
        if len(self._table) == 0:
            print('Observations not loaded')

        # Check mpc numbers in table (after filtering)
        mpc_numbers_in_obs = self._table['number_mp'].unique()

        for mpc_number in mpc_numbers_in_obs:

            print(f'\nMinor planet {mpc_number}:')
            table_single_obj = self._table.query('number_mp == @mpc_number')

            nr_of_observations = len(table_single_obj)
            print(f'Number of observations: {nr_of_observations}')

            epochs_as_list = table_single_obj['epoch'].to_list()
            first_epoch = DateTime.from_epoch(epochs_as_list[0])
            final_epoch = DateTime.from_epoch(epochs_as_list[-1])

            print(f'First observation yy/mm/dd: {first_epoch.year}, {first_epoch.month}, {first_epoch.day}')
            print(f'Final observation yy/mm/dd: {final_epoch.year}, {final_epoch.month}, {final_epoch.day}')


    def get_gaia_ephemeris(self,
                           geocentric = True):
        """
        Get tabulated ephemeris settings generated from the achived Gaia state vectors

        :param geocentric: Boolean if the geocentric state vectors should be used (generally recommended)
        """
        gaia_state_history = {}

        # Variable names for the state vector
        state_vector_labels = ['x_gaia', 'y_gaia', 'z_gaia', 'vx_gaia', 'vy_gaia', 'vz_gaia']
        if geocentric:
            state_vector_labels = [label + '_geocentric' for label in state_vector_labels]

        # Only 1 state vector per transit is stored to prevent memory issues, except first and last epoch
        first_row = self._table.iloc[[0]]
        last_row = self._table.iloc[[-1]]

        temp = self._table.drop_duplicates(subset=['transit_id']) # Saves 1 per transit
        unique_transits = pd.concat([first_row, temp, last_row]).drop_duplicates(['epoch'])

        for ii in range(len(unique_transits)):
            epoch = unique_transits['epoch'].iloc[ii]
            state = unique_transits[state_vector_labels].iloc[ii]
            gaia_state_history[epoch] = state.to_numpy()

        settings = ephemeris.tabulated(
            gaia_state_history,
            frame_origin='Earth' if geocentric else 'SSB',
            frame_orientation = 'J2000'
        )
        return settings
