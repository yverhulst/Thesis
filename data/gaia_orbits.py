from astroquery.gaia import Gaia
import pandas as pd
import numpy as np
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, TCB_to_TDB
from tudatpy.constants import ASTRONOMICAL_UNIT
from tudatpy.astro.element_conversion import j2000_to_eclipj2000, cartesian_to_keplerian
from pathlib import Path
import ast

COLUMNS_TO_SELECT = [
    'number_mp', # MPC number
    'epoch_state_vector', # Epoch in TCB
    'orbital_elements_var_covar_matrix', # Cov. matrix of heliocentric orbital elements as (a, e, i, node, peri, M)
    'h_state_vector',
    'h_state_vector_var_covar_matrix'
]

STATE_SCALING_FACTOR = 1.0000000051686297 # account for Gaia FPR state vector inconsistency
J2010 = 2455197.5  # Reference time J2010.0 in Julian days
TIME_SCALE_CORRECTION = 1 - 1.550519768e-8 # See e.g. Klioner (2003)
CATALOG_NAMES = {'DR2': 'gaiadr2.sso_source',
                 'DR3': 'gaiadr3.sso_source',
                 'FPR': 'gaiafpr.sso_source'}

class GaiaOrbits:

    def __init__(self):
        """
        GaiaOrbits collects states and covariance as calculated by Gaia DPAC
        """
        self._table = pd.DataFrame()

    @property
    def table(self) -> pd.DataFrame:
        """
        Return a copy of orbits table
        """
        return self._table.copy()

    def get_state_for_mpc(self,
                          mpc_number: int):
        """
        Retrieve state vector from the table for a single MPC number

        Args:
            mpc_number (int): Asteroid to retrieve data for

        Returns:
            float: epoch,
            np.ndarray: State vector (heliocentric J2000)
        """
        filtered = self.table.query('number_mp == @mpc_number').iloc[0]
        return filtered.epoch_state_vector, filtered.h_state_vector


    def retrieve_data(self,
                      mpc_numbers: int | list | tuple,
                      catalog: str = 'FPR'):
        """
        Retrieve orbital solutions from astroquery (SLOW)

        Args:
            mpc_numbers (int, list, tuple): MPC numbers to retrieve orbits for
            catalog (str): Catalog to retrieve data from

        Returns:
            None
        """
        if not isinstance(mpc_numbers, (list, tuple)):
            mpc_numbers = [mpc_numbers]
        if catalog not in CATALOG_NAMES.keys():
            raise ValueError(f'Catalog name invalid. Options are: {list(CATALOG_NAMES.keys())}')

        # Set up query to DB
        query_columns = ', '.join(COLUMNS_TO_SELECT)
        query_mpc_numbers = ', '.join([str(mpc) for mpc in mpc_numbers])
        query_catalog = CATALOG_NAMES[catalog]
        query = f"SELECT {query_columns} FROM {query_catalog} WHERE number_mp IN ({query_mpc_numbers})"

        # Retrieve from astroquery
        try:
            job = Gaia.launch_job_async(query)
            table = job.get_results()

        except Exception as e:
            raise RuntimeError('Error while querying Gaia archives') from e

        table = table.to_pandas()
        table = table[table['epoch_state_vector'] != 0] # Filter entries with missing data
        table = self._to_tudat_format(table)
        table = self._add_orbital_elements(table)
        table = self._add_convenience_columns(table)
        table = table.dropna()

        self._table = table

    def retrieve_data_locally(self,
                              archive_file_path: Path | str,
                              mpc_numbers: int | list | tuple = None,):
        """
        Retrieve orbit data locally from .parquet file. Mirrors retrieve_data, but mpc_numbers can be empty, in which
        case all data is retrieved.

        Args:
            archive_file_path (Path | str): Path to the archive .parquet file.
            mpc_numbers (int, list, tuple): MPC numbers to retrieve orbits for. If none, select all objects in catalog

        Returns:
            None
        """
        if isinstance(mpc_numbers, int): # Convert single mpc to list
            mpc_numbers = [mpc_numbers]

        table = pd.read_parquet(archive_file_path)

        table = table[COLUMNS_TO_SELECT]
        if mpc_numbers is not None: # Filter out MPC numbers
            table = table[table['number_mp'].isin(mpc_numbers)]
        table = table[table['epoch_state_vector'] != 0] # Filter empty datasets

        # Read literal lists and convert to arrays
        str_to_array = lambda s: np.array(ast.literal_eval(s))
        table['orbital_elements_var_covar_matrix'] = table['orbital_elements_var_covar_matrix'].apply(
            str_to_array
        )
        table['h_state_vector'] = table['h_state_vector'].apply(
            str_to_array
        )
        table['h_state_vector_var_covar_matrix'] = table['h_state_vector_var_covar_matrix'].apply(
            str_to_array
        )

        table = self._to_tudat_format(table)
        table = self._add_orbital_elements(table)
        table = self._add_convenience_columns(table)
        table = table.dropna()

        self._table = table

    @staticmethod
    def generate_parquet(archive_dir: Path | str,
                         dir_to_save: Path | str,):
        """
        Generate a parquet file from CSV files

        Args:
            archive_dir (Path | str): Path to the archive directory
            dir_to_save (Path | str): Path to the directory to save the parquet file

        Returns:
            None
        """
        print('Loading archive from CSV files...\n')

        table = pd.DataFrame()

        for i in range(20):
            # Get file path
            print(f'Loading file number {i}/19...')
            file_number = str(i) if i >= 10 else '0' + str(i)
            file_name = 'SsoSource_' + file_number + '.csv'
            csv_file = Path(archive_dir) / file_name
            # Concatenate into one table
            table_chunk = pd.read_csv(csv_file,
                                      comment='#')
            table = pd.concat([table, table_chunk], ignore_index=True)

        # Save into parquet
        table.to_parquet(Path(dir_to_save) / 'gaia_source_archive.parquet')

    def _to_tudat_format(self,
                         table):
        """
        Convert units and format to a tudat compatible format and apply scaling corrections to state vectors.

        Args:
            table (pd.DataFrame): Dataframe to format

        Returns:
            pd.DataFrame: Formatted dataframe
        """
        # Convert epoch to seconds since J2000
        jd_to_s = lambda jd: julian_day_to_seconds_since_epoch(jd + J2010)
        table['epoch_state_vector'] = table['epoch_state_vector'].apply(jd_to_s)

        # Convert TCB to TDB epoch
        table['epoch_state_vector'] = table['epoch_state_vector'].apply(TCB_to_TDB)

        # Scaling factors
        length_conversion = ASTRONOMICAL_UNIT * TIME_SCALE_CORRECTION * STATE_SCALING_FACTOR # AU to SI
        velocity_conversion = ASTRONOMICAL_UNIT * STATE_SCALING_FACTOR / 86400 # AU/day to SI

        # Upper triangle components to matrix
        to_matrix = lambda a: np.array(
            [
                [a[0], a[1], a[2], a[3], a[4], a[5]],
                [a[1], a[6], a[7], a[8], a[9], a[10]],
                [a[2], a[7], a[11], a[12], a[13], a[14]],
                [a[3], a[8], a[12], a[15], a[16], a[17]],
                [a[4], a[9], a[13], a[16], a[18], a[19]],
                [a[5], a[10], a[14], a[17], a[19], a[20]]
            ]
        )

        table['orbital_elements_var_covar_matrix'] = table['orbital_elements_var_covar_matrix'].apply(to_matrix)
        table['h_state_vector_var_covar_matrix'] = table['h_state_vector_var_covar_matrix'].apply(to_matrix)

        # Convert orbital element covariance
        a_scaling = np.identity(6)
        a_scaling[0,0] = length_conversion # SMA from AU -> m, rest are angles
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
        Calculate and add orbital elements (heliocentric ecliptic)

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


    def _add_convenience_columns(self, table) -> pd.DataFrame:
        """
        Add some columns for to make accessing elements more convenient
        """
        # Important orbital elements
        orbital_elements = np.vstack(table.orbital_elements)
        a, e, i, _, _, _ = orbital_elements.T
        table['a'] = a
        table['e'] = e
        table['i'] = i
        table['q'] = a * (1 -e) # Perihelion distance
        table['Q'] = a * (1 + e) # Aphelion distance

        # Uncertainty in semi major axis
        cov_stacked = np.vstack(table['orbital_elements_var_covar_matrix'])
        table['sigma_a'] = np.sqrt(cov_stacked[::6, 0])

        # Orbit classification (none if none match)
        au = ASTRONOMICAL_UNIT
        conditions = [
            table.Q < 0.983 * au,                                            # Atira
            (table.a < au) & (table.Q > 0.983 * au),                         # Aten
            (table.a > au) & (table.q < 1.017 * au),                         # Apollo
            (table.q > 1.017 * au) & (table.q < 1.3 * au),                   # Amor
            (table.q > 1.3 * au) & (table.q < 1.666 * au) & (table.a < 3.2 * au), # MCA
            (table.a < 2 * au) & (table.q > 1.666 * au),                     # IMB
            (table.a > 2 * au) & (table.a < 3.2 * au) & (table.q > 1.666 * au),   # MB
            (table.a > 3.2 * au) & (table.a < 4.6 * au),                     # OMB
            (table.a > 4.6 * au) & (table.a < 5.5 * au) & (table.e < 0.3),   # Trojan
            (table.a > 5.5 * au) & (table.a < 30.1 * au),                    # Centaur
            table.a > 30.1 * au,                                             # TNO
        ]
        labels = ['Atira', 'Aten', 'Apollo', 'Amor', 'MCA',
                  'IMB', 'MB', 'OMB', 'Trojan', 'Centaur', 'TNO']
        table['orbit_class'] = np.select(conditions, labels, default='none')

        return table





