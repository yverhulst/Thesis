from astroquery.gaia import Gaia
import pandas as pd
import numpy as np
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.astro.element_conversion import j2000_to_eclipj2000, cartesian_to_keplerian

COLUMNS_TO_SELECT = (
    'number_mp', # MPC number
    'epoch_state_vector', # Epoch in TCB
    'orbital_elements_var_covar_matrix', # Cov. matrix of heliocentric orbital elements as (a, e, i, node, peri, M)
    'h_state_vector',
    'h_state_vector_var_covar_matrix'
)

STATE_SCALING_FACTOR = 1.0000000051686297 # account for Gaia FPR state vector inconsistency
J2010 = 2455197.5  # Reference time J2010.0 in Julian days
TIME_SCALE_CORRECTION = 1 - 1.550519768e-8 # See e.g. Klioner (2003)

class GaiaOrbits:

    def __init__(self):

        self._table = pd.DataFrame()

    @property
    def table(self) -> pd.DataFrame:
        """
        Return a copy of data table
        """
        return self._table.copy()

    def table_for_mpc(self,
                      mpc_number) -> pd.DataFrame:
        """
        Retrieve data for a single MPC number
        Args:
            mpc_number (int): Asteroid to retrieve data for

        Returns:
            pd.DataFrame: Filtered dataframe
        """
        return self.table[self.table['number_mp'] == mpc_number].iloc[0]


    def retrieve_data(self,
                      mpc_numbers: int | list | tuple,
                      catalog: str):
        """
        Retrieve object orbital data from Gaia archives

        """
        if not isinstance(mpc_numbers, (list, tuple)):
            mpc_numbers = [mpc_numbers]

        query_columns = ', '.join(COLUMNS_TO_SELECT)
        query_mpc_numbers = ', '.join([str(mpc) for mpc in mpc_numbers])
        query = f"SELECT {query_columns} FROM gaiafpr.sso_source WHERE number_mp IN ({query_mpc_numbers})"

        try:
            job = Gaia.launch_job_async(query)
            table = job.get_results()

        except Exception as e:
            raise RuntimeError('Error while querying Gaia archives') from e

        table = table.to_pandas()
        table = table[table['epoch_state_vector'] != 0] # Filter entries with missing data
        table = self._to_tudat_format(table)
        table = self._add_orbital_elements(table)

        self._table = table

    def _to_tudat_format(self,
                         table):
        """Format data to tudat compatible fomrats"""
        # Convert epoch to seconds since J2000
        jd_to_s = lambda jd: julian_day_to_seconds_since_epoch(jd + J2010)
        table['epoch_state_vector'] = table['epoch_state_vector'].apply(jd_to_s)

        # Convert TCB to TDB epoch
        table['epoch_state_vector'] = table['epoch_state_vector'].apply(TCB_to_TDB)

        # Scaling factors
        length_conversion = ASTRONOMICAL_UNIT * TIME_SCALE_CORRECTION * STATE_SCALING_FACTOR # AU length to m
        velocity_conversion = ASTRONOMICAL_UNIT * STATE_SCALING_FACTOR / 86400

        # Upper triangle components to array
        to_array = lambda a: np.array(
            [
                [a[0], a[1], a[2], a[3], a[4], a[5]],
                [a[1], a[6], a[7], a[8], a[9], a[10]],
                [a[2], a[7], a[11], a[12], a[13], a[14]],
                [a[3], a[8], a[12], a[15], a[16], a[17]],
                [a[4], a[9], a[13], a[16], a[18], a[19]],
                [a[5], a[10], a[14], a[17], a[19], a[20]]
            ]
        )

        table['orbital_elements_var_covar_matrix'] = table['orbital_elements_var_covar_matrix'].apply(to_array)
        table['h_state_vector_var_covar_matrix'] = table['h_state_vector_var_covar_matrix'].apply(to_array)

        # Convert orbital element covariance
        a_scaling = np.identity(6)
        a_scaling[0,0] = length_conversion
        scale_cov_oe = lambda x: a_scaling @ x @ a_scaling
        table['orbital_elements_var_covar_matrix'] = table['orbital_elements_var_covar_matrix'].apply(scale_cov_oe)

        # Convert state vector elements
        scale_state = lambda x: np.concatenate((length_conversion * x[:3], velocity_conversion * x[3:]))
        table['h_state_vector'] = table['h_state_vector'].apply(scale_state)

        # Convert cartesian covariance
        state_vector_scaling = np.diag((length_conversion, length_conversion, length_conversion,
                                        velocity_conversion, velocity_conversion, velocity_conversion))
        scale_cov_cart = lambda x: state_vector_scaling @ x @ state_vector_scaling
        table['h_state_vector_var_covar_matrix'] = table['h_state_vector_var_covar_matrix'].apply(scale_cov_cart)

        return table

    def _add_orbital_elements(self, table):
        """
        Calculate and add orbital elements

        Args:
            table (pd.DataFrame): Table

        Returns:
            pd.DataFrame: Table with added orbital elements as [a,e,i,w,node,nu]
        """
        to_ecliptic = lambda x: np.concatenate((j2000_to_eclipj2000() @ x[:3], j2000_to_eclipj2000() @ x[3:]))
        table = table.assign(
            orbital_elements=lambda x: x['h_state_vector']
            .apply(to_ecliptic)
            .apply(cartesian_to_keplerian, gravitational_parameter=1.32712440042e20),
        )
        return table



test = GaiaOrbits()
objects = list(range(900,1100))
test.retrieve_data(objects, '')
sig_a = np.array([np.sqrt(x[0,0]) for x in test.table['orbital_elements_var_covar_matrix']])
a = np.array([x[0] for x in test.table['orbital_elements']])
print(sig_a/a)