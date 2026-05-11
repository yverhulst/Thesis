from Code.data.gaia_astrometry import GaiaQuery
import pandas.testing as pdt
import pytest
import numpy as np
from tudatpy.astro.time_representation import date_time_components_to_epoch


TEST_CASES_MPC_NUMBERS = [21, 433, 779, 1000, 1337]
@pytest.mark.parametrize('mpc_number', TEST_CASES_MPC_NUMBERS)
def test_local_astroquery_consistency(mpc_number):
    """
    Test whether data obtained from the local catalog and astroquery are consistent for a number of testcases
    """
    # Retrieve data locally
    gaia_local = GaiaQuery(use_local_file_path='data/SsoObservation/')

    gaia_local.retrieve_data([mpc_number])

    # Retrieve data from astroquery
    gaia_astroquery = GaiaQuery()

    gaia_astroquery.retrieve_data([mpc_number])

    # Check if datasets are equal
    table_local = gaia_local.observation_table
    table_astroquery = gaia_astroquery.observation_table

    pdt.assert_frame_equal(table_local, table_astroquery, check_dtype=False)


@pytest.mark.parametrize('mpc_number', TEST_CASES_MPC_NUMBERS)
def test_observation_table_ranges(mpc_number):
    """
    Sanity check for observation_table values
    """
    # Retrieve data locally
    gaia_local = GaiaQuery(use_local_file_path='data/SsoObservation/')

    gaia_local.retrieve_data([mpc_number])

    # Check astrometry data
    ra, dec, pa = gaia_local.observation_table[['ra', 'dec', 'position_angle_scan']].to_numpy().T

    assert np.all((ra < np.pi) & (ra > -np.pi))

    assert np.all((dec < np.pi/2) & (dec > -np.pi/2))

    assert np.all((pa < 2 * np.pi) & (pa > 0))

    # Check uncertainties
    unc = gaia_local.observation_table[['ra_error_random', 'dec_error_random', 'ra_error_systematic'
                                        ,'dec_error_systematic']].to_numpy()

    corr = gaia_local.observation_table[['ra_dec_correlation_random', 'ra_dec_correlation_systematic']].to_numpy()

    assert np.all(unc >= 0)

    assert np.all((corr >= -1) & (corr <= 1))

    # Check epochs
    earliest_epoch = date_time_components_to_epoch(
        year=2014, month=7, day=26, hour=0, minute=0, seconds=0
    )
    final_epoch = date_time_components_to_epoch(
        year=2020, month=1, day=20, hour=0, minute=0, seconds=0
    )

    epochs = gaia_local.observation_table['epoch'].to_numpy()

    assert np.all((epochs >= earliest_epoch) & (epochs <= final_epoch))






