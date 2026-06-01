"""
Retrieve Gaia FPR astrometry from the archives
"""
import numpy as np
from astroquery.gaia import Gaia
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB, DateTime
from tudatpy.estimation import observations
from tudatpy.estimation.observable_models_setup import model_settings, links
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.dynamics.environment_setup import ephemeris
from datetime import datetime
from scipy.linalg import block_diag
from scipy.constants import arcsec
from Code.data.photocenter_correction import photocenter_offset_spherical
from Code.data.light_deflection_correction import relativistic_light_deflection
import os

# Time scale correction due to TCB to TDB conversion
TIME_SCALE_CORRECTION = 1 - 1.550519768e-8
DAY_IN_S = 86400.0  # seconds


class GaiaQuery:

    def __init__(self,
                 catalog = 'gaiafpr.sso_observation',
                 user_credentials = None,
                 use_local_file_path=None):
        """
        Gaia archive query object

        :param catalog: catalog to select observations from
        :param user_credentials: login username and password in a list if needed
        :param use_local_file_path: if given, data is loaded from local files instead
        """
        self._catalog = catalog
        self._table = pd.DataFrame()
        self._user_credentials = user_credentials
        self._use_local_file_path = use_local_file_path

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

    @property
    def mpc_numbers(self):
        """
        For which MPC numbers the observation table has observations loaded
        Returns:

        """
        return pd.unique(self.observation_table['number_mp'])

    def to_tudat(self,
                 bodies):
        """
        Convert observations into Tudat ObservationCollection

        :param bodies: SystemOfBodies object
        :return:
        """
        if len(self._table) == 0:
            raise Exception('No observations loaded')

        # Check if Gaia is in bodies
        if not bodies.does_body_exist('Gaia'):
            raise Exception('Gaia satellite must be in bodies')

        # Check if Gaia ephemeris is loaded
        if bodies.get('Gaia').ephemeris is None:
            raise Exception('Gaia must have ephemeris settings loaded')

        observation_set_list = []
        for mpc_number in self.mpc_numbers:

            # Add asteroids to bodies
            if not bodies.does_body_exist(str(mpc_number)):
                bodies.create_empty_body(str(mpc_number))

            # Create link ends for each asteroid
            link_ends = {}
            link_ends[links.transmitter] = links.body_origin_link_end_id(str(mpc_number))
            link_ends[links.receiver] = links.body_origin_link_end_id('Gaia')
       #     link_definition = links.link_definition(link_ends)

            # Get the data for current asteroid
            temp = self.observation_table.query('number_mp == @mpc_number')
            observation_angles = temp.loc[:, ['ra', 'dec']].to_numpy()
            observation_times = temp['epoch'].to_numpy()

            observation_set = observations.create_single_observation_set(
                model_settings.angular_position_type,
                link_ends,
                observation_angles,
                observation_times,
                links.receiver
            )

            # Transit IDs for current asteroid
            assert temp['transit_id'].is_monotonic_increasing # Ensure no faulty transit_ids
            transit_ids_unique = pd.unique(temp['transit_id'])

            # Build covariance matrix
            measurement_covariance_matrix = [] # Matrix over full observation set
            for id in transit_ids_unique:

                transit = temp[temp['transit_id'] == id] # Observations in transit
         #       assert 2 <= len(transit) <= 9, 'Transit length off'

                # Error components
                uncertainty_random = transit[
                    ['ra_error_random',
                     'dec_error_random',
                     'ra_dec_correlation_random']
                ]
                sigma_ra_r, sigma_dec_r, corr_r = uncertainty_random.to_numpy().T

                sigma_ra_s = np.mean(transit['ra_error_systematic']) # Take means since there are small diffs due to numerical instability (?)
                sigma_dec_s = np.mean(transit['dec_error_systematic'])
                corr_s = np.mean(transit['ra_dec_correlation_systematic'])

                # Random component for observation AF1-9
                covariance_random = [
                    np.array([[sigma_ra_r[ii] ** 2, corr_r[ii]*sigma_ra_r[ii]*sigma_dec_r[ii]],
                              [corr_r[ii] * sigma_ra_r[ii] * sigma_dec_r[ii], sigma_dec_r[ii]**2]])
                    for ii in range(len(transit))
                ]
                covariance_random = block_diag(*covariance_random)
          #      assert len(covariance_random) == 2 * len(transit)

                # Systematic component over transit
                covariance_systematic_sub = np.array(
                    [[sigma_ra_s**2, corr_s * sigma_ra_s * sigma_dec_s],
                     [corr_s * sigma_ra_s * sigma_dec_s, sigma_dec_s ** 2]]
                )
                covariance_systematic = np.tile(covariance_systematic_sub, (len(transit), len(transit)))

             #   assert covariance_random.size == covariance_systematic.size, 'Size mismatch'
                measurement_covariance_matrix.append(covariance_random + covariance_systematic)

            # Form full weight matrix for all observations of asteroid
            measurement_covariance_matrix = block_diag(*measurement_covariance_matrix)
            weight_matrix = np.linalg.inv(measurement_covariance_matrix)

            observation_set.set_full_weight_matrix(weight_matrix)

            # Add SingleObservationSet to list
            observation_set_list.append(observation_set)

        observation_collection = observations.ObservationCollection(
            observation_set_list
        )

        return observation_collection

    def correct_observations(self,
                             mpc_numbers,
                             bodies,
                             light_bending_bodies=None,
                             correct_photocenter=True):
        """
        Apply corrections to the observations (in-place).

        Args:
            mpc_numbers: List of asteroids to apply corrections to
            bodies (SystemOfBodies): Bodies object which must have appropriate ephemerides loaded
            light_bending_bodies (list): Body objects which exert relativistic light bending
            correct_photocenter (bool): Apply a photocenter correction

        Returns:
            None
        """
        if not isinstance(mpc_numbers, list):
            mpc_numbers = [mpc_numbers]

        # Check if asteroids have ephemeris loaded, which is needed to calculate corrections
        bodies_exist = [bodies.does_body_exist(str(body)) for body in mpc_numbers]
        if not all(bodies_exist):
            raise ValueError(f'Cannot calculate corrections: asteroids missing from bodies object')
        has_ephemeris = [bodies.get(str(body)).ephemeris is not None for body in mpc_numbers]
        if not all(has_ephemeris):
            raise ValueError(f'Cannot calculate corrections: asteroids need loaded tabulated ephemeris')

        # Apply correction to specified asteroid bodies
        for mpc_number in mpc_numbers:
            if mpc_number not in self.mpc_numbers:
                raise ValueError(f'Correction not possible for {mpc_number}, no observations loaded')
            mask = self.observation_table['number_mp'] == mpc_number

            # Apply photocenter corrections to the table
            if correct_photocenter:
                photocenter_corrections, _ = photocenter_offset_spherical(mpc_number, self.observation_table, bodies)
                self._table.loc[mask, ['ra', 'dec']] += photocenter_corrections

            # Apply light-bending corrections
            if light_bending_bodies is not None:
                # Check input
                bodies_exist = [bodies.does_body_exist(body) for body in light_bending_bodies]
                if not all(bodies_exist):
                    raise ValueError(f'Relativistic light bending body not in bodies object')
                light_bending_offsets = relativistic_light_deflection(mpc_number, self.observation_table,
                                            bodies, light_bending_bodies)
                self._table.loc[mask, ['ra', 'dec']] += light_bending_offsets

        # Make sure angles are still properly wrapped after applying corrections
        ra = self.observation_table['ra']
        dec = self.observation_table['dec']

        # Reflect dec over the poles, shifting RA by pi for affected observations
        over_pole = dec > np.pi / 2
        under_pole = dec < -np.pi / 2
        ra[over_pole | under_pole] += np.pi
        dec[over_pole] = np.pi - dec[over_pole]
        dec[under_pole] = -np.pi - dec[under_pole]

        # Wrap RA to [-pi, pi)
        ra = (ra + np.pi) % (2 * np.pi) - np.pi

        self._table['ra'] = ra
        self._table['dec'] = dec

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
        mpc_numbers = [int(mpc_number) for mpc_number in mpc_numbers]
        # Values which define which data to retrieve
        selected_asteroids = ", ".join(str(mpc_number) for mpc_number in mpc_numbers)
        columns_to_retrieve_list = ['epoch', 'ra', 'dec', 'number_mp', 'transit_id', 'position_angle_scan',
                               'ra_error_systematic', 'dec_error_systematic', 'ra_dec_correlation_systematic',
                               'ra_error_random', 'dec_error_random', 'ra_dec_correlation_random',
                               'x_gaia', 'y_gaia', 'z_gaia', 'vx_gaia', 'vy_gaia', 'vz_gaia',
                               'x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric',
                               'vx_gaia_geocentric', 'vy_gaia_geocentric', 'vz_gaia_geocentric',
                                'astrometric_outcome_ccd', 'astrometric_outcome_transit']
        columns_to_retrieve = ', '.join(columns_to_retrieve_list)

        # Get data from astroquery
        if not self._use_local_file_path:

            # Login if username is provided
            if self._user_credentials is not None:
                Gaia.login(user=self._user_credentials[0],
                           password=self._user_credentials[1])

            query = f"""
            SELECT {columns_to_retrieve}
            FROM {self._catalog}
            WHERE number_mp IN ({selected_asteroids}) 
            AND astrometric_outcome_ccd = 1
            AND astrometric_outcome_transit = 1
            ORDER BY epoch ASC
            """
            job = Gaia.launch_job_async(query)
            table = job.get_results().to_pandas()

            if self._user_credentials is not None:
                Gaia.logout()

        # Load data from local files
        else:
            table = pd.DataFrame()

            # Load in the complete archive either from pkl or csv files
            if os.path.exists(self._use_local_file_path + 'gaia_archive_dataframe.pkl'):
                table = pd.read_pickle(self._use_local_file_path + 'gaia_archive_dataframe.pkl')

            else:
                for ii in range(20):
                    print(f'Loading file number {ii}/19...')
                    file_number = str(ii) if ii >= 10 else '0' + str(ii)
                    file_name = 'SsoObservation_' + file_number + '.csv'
                    table_chunk = pd.read_csv(self._use_local_file_path + file_name,
                                              comment='#',
                                              usecols=columns_to_retrieve_list)
                    table = pd.concat([table, table_chunk], ignore_index=True)

                table.to_pickle(self._use_local_file_path + 'gaia_archive_dataframe.pkl')

            table = table[table['number_mp'].isin(mpc_numbers)] # Retrieve data for mpc_numbers
            table = table[table['astrometric_outcome_ccd'] == 1] # Filter faulty data
            table = table[table['astrometric_outcome_transit'] == 1]
            table = table.sort_values(by='epoch')
            table = table[columns_to_retrieve_list] # Reorder columns

        if table.empty:
            raise Exception(f'No observations found for mpc numbers {mpc_numbers}')
        # Pre-process data
        table = self._preprocess_data(table)
        table = table.reset_index(drop=True)

        # Store
        self._table = table


    def _preprocess_data(self,
                         table: pd.DataFrame) -> pd.DataFrame:
        """
        Convert the table columns into correct format for Tudat

        :return:
        """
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

        # Convert mas to radians
        table[['ra_error_random','dec_error_random','ra_error_systematic','dec_error_systematic']] *= arcsec/1e3

        # Remove the cos delta factor from the right ascension uncertainty values
        table['ra_error_random'] /= np.cos(table['dec'])
        table['ra_error_systematic'] /= np.cos(table['dec'])

        # Convert Gaia state vectors to SI, apply correction to position vectors due to time scale change
        pos_names = ['x_gaia', 'y_gaia', 'z_gaia', 'x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric']
        table.loc[:, pos_names] *= ASTRONOMICAL_UNIT * TIME_SCALE_CORRECTION
        vel_names = ['vx_gaia', 'vy_gaia', 'vz_gaia', 'vx_gaia_geocentric', 'vy_gaia_geocentric',
                     'vz_gaia_geocentric']
        table.loc[:, vel_names] *= ASTRONOMICAL_UNIT / DAY_IN_S

        return table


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
        print('Summary:')
        print(f'Observations for {len(self.mpc_numbers)} objects:')

        first_epoch = DateTime.from_epoch(self.epoch_start)
        final_epoch = DateTime.from_epoch(self.epoch_end)
        print(f'First observation yy/mm/dd: {first_epoch.year}, {first_epoch.month}, {first_epoch.day}')
        print(f'Final observation yy/mm/dd: {final_epoch.year}, {final_epoch.month}, {final_epoch.day}')

        for mpc_number in self.mpc_numbers:

            print(f'\nMinor planet {mpc_number}:')
            table_single_obj = self.observation_table.query('number_mp == @mpc_number')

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

        # Create dict of state vectors
        table = self.observation_table
        for i in range(len(table)):
            epoch = table['epoch'].iloc[i]
            state = table[state_vector_labels].iloc[i]
            gaia_state_history[epoch] = state.to_numpy()

        settings = ephemeris.tabulated(
            gaia_state_history,
            frame_origin='Earth' if geocentric else 'SSB',
            frame_orientation = 'J2000'
        )
        return settings

class GaiaOrbits:

    def __init__(self,):

        pass