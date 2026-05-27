from Code.data.gaia_astrometry import GaiaQuery
import pandas.testing as pdt
import pytest
import numpy as np
from tudatpy.astro.time_representation import date_time_components_to_epoch


def test_local_astroquery_consistency():
    """
    Test whether data obtained from the local catalog and astroquery are consistent
    """
    mpc_numbers = [433, 779]
    # Retrieve data locally
    gaia_local = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_local.retrieve_data(mpc_numbers)

    # Retrieve data from astroquery
    gaia_astroquery = GaiaQuery()
    gaia_astroquery.retrieve_data(mpc_numbers)

    # Check if datasets are equal
    table_local = gaia_local.observation_table
    table_astroquery = gaia_astroquery.observation_table

    pdt.assert_frame_equal(table_local, table_astroquery, check_dtype=False)

@pytest.fixture(scope='module')
def observation_table():
    """
    Retrieve observation table for asteroid
    """
    gaia_local = GaiaQuery(use_local_file_path='data/SsoObservation/')
    mpc_number = 779
    gaia_local.retrieve_data([mpc_number])
    return gaia_local.observation_table


def test_observation_table_ranges(observation_table):
    """
    Check the ranges for right ascension, declination, position scan angle, uncertainties
    """
    # Check astrometry data
    ra, dec, pa = observation_table[['ra', 'dec', 'position_angle_scan']].to_numpy().T

    assert np.all((ra < np.pi) & (ra > -np.pi))
    assert np.all((dec < np.pi/2) & (dec > -np.pi/2))
    assert np.all((pa < 2 * np.pi) & (pa > 0))

    # Check uncertainties
    unc = observation_table[['ra_error_random', 'dec_error_random', 'ra_error_systematic'
                                        ,'dec_error_systematic']].to_numpy()

    corr = observation_table[['ra_dec_correlation_random', 'ra_dec_correlation_systematic']].to_numpy()

    assert np.all(unc >= 0)
    assert np.all((corr >= -1) & (corr <= 1))

def test_observation_table_epochs(observation_table):
    """
    Test if the epochs are in the range of the epochs for Gaia FPR
    """
    # Check epochs
    earliest_epoch = date_time_components_to_epoch(
        year=2014, month=7, day=26, hour=0, minute=0, seconds=0
    )
    final_epoch = date_time_components_to_epoch(
        year=2020, month=1, day=20, hour=0, minute=0, seconds=0
    )

    epochs = observation_table['epoch'].to_numpy()
    assert np.all((epochs >= earliest_epoch) & (epochs <= final_epoch))

def test_observation_table_is_filtered(observation_table):
    """
    Test if the observation table only contains observations that passed Gaia filtering
    """
    ccd_filter_result = observation_table['astrometric_outcome_ccd']
    transit_filter_result = observation_table['astrometric_transit_transit']
    assert np.all(ccd_filter_result == 1)
    assert np.all(transit_filter_result == 1)

def test_observation_table_filters(observation_table):
    pass




