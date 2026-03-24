"""
Retrieve Gaia FPR astrometry from the archives
"""
from astroquery.gaia import Gaia

class GaiaQuery:

    def __init__(self,
                 catalog = 'gaiafpr.sso_observation'):
        self.catalog = catalog
        self.gaia_observation_table = dict()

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

    def get_observations(self,
                         mpc_numbers: list):
        """
        Retrieve the astrometric observations

        Query the database to retrieve astrometric observations and associated errors. Rejected observations (with
        astrometric_outcome_ccd != 1) are ignored.

        :param mpc_numbers: List of MPC numbers of asteroids
        :return: None
        """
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
            results = job.get_results()
            self.gaia_observation_table[int(mpc_number)] = results

    def get_gaia_state(self):
        pass

