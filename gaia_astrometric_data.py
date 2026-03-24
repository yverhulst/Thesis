"""
Retrieve Gaia FPR astrometry from the archives
"""
import numpy as np
from astroquery.gaia import Gaia
import pandas as pd
from tudatpy.constants import JULIAN_DAY_ON_J2000
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB


class GaiaQuery:

    def __init__(self,
                 catalog = 'gaiafpr.sso_observation'):
        self.catalog = catalog
        self.observations = dict()
        self.obs_metadata = dict()
        self.error_statistics = dict()

    def to_tudat(self):
        """
        Convert observations into Tudat ObservationCollection
        :return:
        """
        # Convert TCB to TDB
        # Convert ICRS to J2000
        # Define link ends
        # Collect in observation collection with full weight matrix
        pass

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
            self.observations[mpc_number] = observations
            self.obs_metadata[mpc_number] = metadata
            self.error_statistics[mpc_number] = error_statistics


batch = GaiaQuery()
batch.get_observations([433])

print(batch.observations[433])