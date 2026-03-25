"""
Retrieve Gaia FPR astrometry from the archives
"""
import numpy as np
from astroquery.gaia import Gaia
import pandas as pd
from tudatpy.constants import JULIAN_DAY_ON_J2000
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB, DateTime
from tudatpy.estimation import observations
from tudatpy.estimation.observable_models_setup import model_settings, links

class GaiaQuery:

    def __init__(self,
                 catalog = 'gaiafpr.sso_observation'):
        """
        Gaia archive query object

        :param catalog: catalog to select observations from
        """
        self.catalog = catalog
        self._mpc_numbers = None
        self._observations = dict()
        self._obs_metadata = dict()
        self._error_statistics = dict()

    def to_tudat(self,
                 bodies):
        """
        Convert observations into Tudat ObservationCollection
        :return:
        """
        if len(self._observations) == 0:
            raise Exception('No observations loaded')

        # Check if Gaia is in bodies
        if not bodies.does_body_exist('Gaia'):
            raise Exception('Gaia satellite must be in bodies')

        observation_set_list = []
        for mpc_number in self._mpc_numbers:

            # Add asteroids to bodies
            if not bodies.does_body_exist(mpc_number):
                bodies.create_empty_body(str(mpc_number))

            # Create link ends for each asteroid
            link_ends = {}
            link_ends[links.transmitter] = links.body_origin_link_end_id(mpc_number)
            link_ends[links.receiver] = links.body_origin_link_end_id('Gaia')
            link_definition = links.link_definition(link_ends)

            # Get observations
            observation_angles = self._observations[mpc_number].loc[:, ['ra', 'dec']].to_numpy()
            observation_times = self._observations[mpc_number]['epoch'].to_numpy()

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


    def _time_conversion(self,
                         observations: pd.DataFrame) -> pd.DataFrame:
        """
        Convert TCB JD epoch since J2010.0 to TDB seconds since J2000

        :param observations: dataframe of observations
        :return:
        """
        # TODO: check if conversion is accurate enough
        j2010 = 2455197.5 # Reference time J2010.0 in Julian days

        # Convert to seconds since J2000
        func = lambda jd: julian_day_to_seconds_since_epoch(jd + j2010)
        observations['epoch'] = observations['epoch'].apply(func)

        # Convert TCB to TDB
        observations['epoch'] = observations['epoch'].apply(TCB_to_TDB)

        return observations

    def get_observations(self,
                         mpc_numbers: list):
        """
        Retrieve the astrometric observations

        Query the database to retrieve astrometric observations and associated errors. Rejected observations (with
        astrometric_outcome_ccd != 1) are ignored.

        :param mpc_numbers: List of MPC numbers of asteroids
        :return: None
        """
        if not isinstance(mpc_numbers, list):
            mpc_numbers = [mpc_numbers]

        mpc_numbers = [str(mpc_number) for mpc_number in mpc_numbers]
        self._mpc_numbers = mpc_numbers
        # Retrieve observation table from archives for each minor planet
        for mpc_number in mpc_numbers:
            query = f"""
            SELECT 
                epoch, 
                ra, 
                dec, 
                transit_id,
                position_angle_scan,
                ra_error_systematic, 
                dec_error_systematic, 
                ra_dec_correlation_systematic,
                ra_error_random, 
                dec_error_random, 
                ra_dec_correlation_random
            FROM {self.catalog}
            WHERE number_mp = {mpc_number} 
            AND astrometric_outcome_ccd = 1
            ORDER BY epoch
            """
            job = Gaia.launch_job_async(query)
            results = job.get_results().to_pandas()

            # Define dataframes
            observations = results.loc[:, ['epoch', 'ra', 'dec']]
            metadata = results.loc[:, ['position_angle_scan', 'transit_id']]
            error_statistics = results.loc[:,
                               ['ra_error_systematic',
                                'dec_error_systematic',
                                'ra_dec_correlation_systematic',
                                'ra_error_random',
                                'dec_error_random',
                                'ra_dec_correlation_random']]

            # Convert angles to rad
            observations['ra'] = (np.deg2rad(observations['ra']) + np.pi) % (2 * np.pi) - np.pi
            observations['dec'] = np.deg2rad(observations['dec'])

            # Convert times to seconds since J2000
            observations = self._time_conversion(observations)

            # Store
            self._observations[mpc_number] = observations
            self._obs_metadata[mpc_number] = metadata
            self._error_statistics[mpc_number] = error_statistics

    def filter(self,
               epoch_start: float | DateTime,
               epoch_end: float | DateTime) -> None:
        """
        Filter the observations after they have been loaded (in-place)
        :return:
        """
        # Check if observations have been loaded
        if len(self._observations) == 0:
            raise Exception('No observations loaded')

        # Convert parameters to seconds since J2000
        if isinstance(epoch_start, DateTime):
            epoch_start = epoch_start.to_epoch()
            epoch_end = epoch_end.to_epoch()

        for mpc_number in self._mpc_numbers:

            # Retrieve observations in the specified timespan
            obs_in_timespan = self._observations[mpc_number].query('@epoch_start <= epoch <= @epoch_end')

            # Update observations dict
            if not obs_in_timespan.empty:
                self._observations[mpc_number] = obs_in_timespan

            # Remove mpc number from observations
            else:
                del self._observations[mpc_number]
                print(f'No observations left for {mpc_number} after filtering')
                

    def summary(self) -> None:
        """
        Print a convenient summary of the astrometric observations
        :return:
        """
        if len(self._observations) == 0:
            print('Observations not loaded')
        else:
            for mpc_number, obs in self._observations.items():
                print(f'\nMinor planet {mpc_number}:')

                nr_of_observations = len(obs.index)
                print(f'Number of observations: {nr_of_observations}')

                epochs_as_list = sorted(obs['epoch'].to_list())
                first_epoch = DateTime.from_epoch(epochs_as_list[0])
                final_epoch = DateTime.from_epoch(epochs_as_list[-1])

                print(f'First observation yy/mm/dd: {first_epoch.year}, {first_epoch.month}, {first_epoch.day}')
                print(f'Final observation yy/mm/dd: {final_epoch.year}, {final_epoch.month}, {final_epoch.day}')
