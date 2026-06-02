from Code.data.gaia_astrometry import GaiaQuery
import pandas.testing as pdt
import pytest
import numpy as np
from unittest.mock import patch
from tudatpy.astro.time_representation import date_time_components_to_epoch, DateTime
from datetime import datetime
from tudatpy.dynamics.environment_setup import get_default_body_settings, create_system_of_bodies
from tudatpy.interface import spice
from tudatpy.estimation.observations.observations_processing import observation_parser
import pandas as pd
import os
from tudatpy.data.horizons import HorizonsQuery

# Constants
TEST_ASTEROID_MPC = (433, 779) # Asteroids used in subsequent tests
LOCAL_FILE_PATH = 'data/SsoObservation/'
GAIA_SPKID = -139479

# ── FIXTURES ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope='session')
def spice_kernels():
    """Load spice kernels, necessary for setting up a SystemOfBodies"""
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')


@pytest.fixture(scope='module')
def _gaia_query():
    """Create a GaiaQuery object for asteroids 433 and 779 from local files. Runs once per module"""
    query = GaiaQuery()
    query.retrieve_data_locally(TEST_ASTEROID_MPC, LOCAL_FILE_PATH)
    return query


@pytest.fixture
def gaia_query(_gaia_query):
    """Copy of query object to avoid mutation in subsequent tests"""
    return _gaia_query.copy()


@pytest.fixture
def observation_table(gaia_query):
    """Shortcut for gaia_query.observation_table"""
    return gaia_query.observation_table


@pytest.fixture
def observation_collection(gaia_query, spice_kernels):
    """ObservationCollection of gaia_query constructed with to_tudat()"""
    # Must create bodies object to use to_tudat(), contents do not matter
    body_settings = get_default_body_settings(['Sun'], 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_query.get_gaia_ephemeris()
    bodies =  create_system_of_bodies(body_settings)
    observation_collection = gaia_query.to_tudat(bodies)
    return observation_collection

# ── TESTS ──────────────────────────────────────────────────────────────────

@pytest.mark.slow
def test_local_astroquery_consistency(observation_table):
    """Test whether data obtained from the local catalog and astroquery are consistent"""
    query_from_astroquery = GaiaQuery()
    query_from_astroquery.retrieve_data(TEST_ASTEROID_MPC)
    observation_table_from_astroquery = query_from_astroquery.observation_table

    pdt.assert_frame_equal(observation_table, observation_table_from_astroquery, check_dtype=False)


@pytest.mark.slow
def test_local_cached_archive_consistency():
    """Test consistency between local archive and cached archive"""
    # Check if cached archive exists
    cached_archive = LOCAL_FILE_PATH + 'gaia_archive_dataframe.pkl'
    assert os.path.exists(cached_archive), 'No cached archive found'

    # Retrieve from pkl
    query_from_cached = GaiaQuery()
    query_from_cached.retrieve_data_locally(TEST_ASTEROID_MPC, LOCAL_FILE_PATH)
    table_from_cached = query_from_cached.observation_table
    os.remove(cached_archive) # Allow to rebuild observation table from .csv files

    # Retrieve from csv
    query_from_csv = GaiaQuery()
    query_from_csv.retrieve_data_locally(TEST_ASTEROID_MPC, LOCAL_FILE_PATH)
    table_from_csv = query_from_csv.observation_table

    pdt.assert_frame_equal(table_from_cached, table_from_csv, check_dtype=False)

@pytest.mark.slow
def test_data_retrieval_no_data_astroquery():
    """Test that no data returned raises an error for the astroquery retrieve_data"""
    query = GaiaQuery()
    asteroid_no_data = 250000

    with pytest.raises(LookupError):
        query.retrieve_data([asteroid_no_data])

def test_data_retrieval_no_data_locally():
    """Test that local variant of retrieve_data raises error if no data is  found"""
    query = GaiaQuery()
    asteroid_no_data = 250000

    with pytest.raises(LookupError):
        query.retrieve_data_locally([asteroid_no_data], LOCAL_FILE_PATH)


def test_unavailable_catalog_raises_error():
    """Error must be raised if catalog is not available on Gaia archives"""
    query = GaiaQuery()

    with pytest.raises(ValueError):
        query.retrieve_data([433], catalog='DR5')


def test_observation_table_angles(observation_table):
    """Test units and range of angles in observation table"""
    # Check if angles are in radians and in correct range
    ra, dec, pa = observation_table[['ra', 'dec', 'position_angle_scan']].to_numpy().T

    assert np.all((ra < np.pi) & (ra > -np.pi))
    assert np.all((dec < np.pi/2) & (dec > -np.pi/2))
    assert np.all((pa < 2 * np.pi) & (pa > 0))


def test_observation_table_uncertainty(observation_table):
    """Check that uncertainty and correlation are in the correct ranges"""
    unc = observation_table[['ra_error_random', 'dec_error_random', 'ra_error_systematic',
                              'dec_error_systematic']].to_numpy()
    corr = observation_table[['ra_dec_correlation_random', 'ra_dec_correlation_systematic']].to_numpy()

    assert np.all(unc >= 0)
    assert np.all((corr >= -1) & (corr <= 1))


def test_observation_table_epochs(observation_table):
    """Test if the epochs are in the range of the epochs for Gaia FPR"""
    earliest_epoch = date_time_components_to_epoch(year=2014, month=7, day=26, hour=0, minute=0, seconds=0)
    final_epoch = date_time_components_to_epoch(year=2020, month=1, day=20, hour=0, minute=0, seconds=0)
    epochs = observation_table['epoch'].to_numpy()

    assert np.all((epochs >= earliest_epoch) & (epochs <= final_epoch))

@pytest.mark.slow
def test_gaia_barycentric_state_with_jpl_ephemeris(observation_table):
    """Test that the barycentric states of Gaia in observation_table is consistent with those from JPL Horizons"""
    # Retrieve observation table for one asteroid only
    test_asteroid = TEST_ASTEROID_MPC[0]
    observation_table_test_asteroid = observation_table[observation_table['number_mp'] == test_asteroid]
    epoch_list = observation_table_test_asteroid['epoch'].to_list()
    horizons = HorizonsQuery(
        query_id=str(GAIA_SPKID),
        location='@SSB',
        epoch_list=epoch_list,
        extended_query=True
    )
    states_from_horizons = horizons.cartesian(frame_orientation='J2000')
    states_from_horizons = states_from_horizons[:, 1:] # Remove time tag
    states_from_table = observation_table_test_asteroid[['x_gaia', 'y_gaia', 'z_gaia', 'vx_gaia', 'vy_gaia', 'vz_gaia']]
    states_from_table = states_from_table.to_numpy()

    np.testing.assert_allclose(states_from_horizons, states_from_table)

@pytest.mark.slow
def test_gaia_geocentric_state_with_jpl_ephemeris(observation_table):
    """Test that the geocentric states of Gaia in observation_table is consistent with those from JPL Horizons"""
    # Retrieve observation table for one asteroid only
    test_asteroid = TEST_ASTEROID_MPC[0]
    observation_table_test_asteroid = observation_table[observation_table['number_mp'] == test_asteroid]
    epoch_list = observation_table_test_asteroid['epoch'].to_list()
    horizons = HorizonsQuery(
        query_id=str(GAIA_SPKID),
        location='500',
        epoch_list=epoch_list,
        extended_query=True
    )
    states_from_horizons = horizons.cartesian(frame_orientation='J2000')
    states_from_horizons = states_from_horizons[:, 1:] # Remove time tag
    states_from_table = observation_table_test_asteroid[['x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric',
                                           'vx_gaia_geocentric', 'vy_gaia_geocentric', 'vz_gaia_geocentric']]
    states_from_table = states_from_table.to_numpy()

    np.testing.assert_allclose(states_from_horizons, states_from_table)


# ── filter() ──────────────────────────────────────────────────────────────────

def test_observation_table_epoch_filter(gaia_query):
    """Test filtering of epochs with float bounds"""
    filter_start = date_time_components_to_epoch(year=2017, month=1, day=1, hour=0, minute=0, seconds=0)
    filter_end = date_time_components_to_epoch(year=2018, month=1, day=1, hour=0, minute=0, seconds=0)
    assert gaia_query.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_query.epoch_end > filter_end

    gaia_query.filter(epoch_start=filter_start, epoch_end=filter_end)

    assert gaia_query.epoch_start >= filter_start
    assert gaia_query.epoch_end <= filter_end


def test_observation_table_epoch_filter_by_datetime(gaia_query):
    """Test filtering of epochs with datetime bounds"""
    filter_start = date_time_components_to_epoch(year=2017, month=1, day=1, hour=0, minute=0, seconds=0)
    filter_end = date_time_components_to_epoch(year=2018, month=1, day=1, hour=0, minute=0, seconds=0)
    assert gaia_query.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_query.epoch_end > filter_end

    gaia_query.filter(epoch_start=datetime(2017, 1, 1, 0, 0, 0), epoch_end=datetime(2018, 1, 1, 0, 0, 0))

    assert gaia_query.epoch_start >= filter_start
    assert gaia_query.epoch_end <= filter_end


def test_observation_table_epoch_filter_by_tudat_datetime(gaia_query):
    """Test filtering of epochs with tudat DateTime bounds"""
    filter_start = date_time_components_to_epoch(year=2017, month=1, day=1, hour=0, minute=0, seconds=0)
    filter_end = date_time_components_to_epoch(year=2018, month=1, day=1, hour=0, minute=0, seconds=0)
    assert gaia_query.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_query.epoch_end > filter_end

    gaia_query.filter(epoch_start=DateTime.from_epoch(filter_start), epoch_end=DateTime.from_epoch(filter_end))

    assert gaia_query.epoch_start >= filter_start
    assert gaia_query.epoch_end <= filter_end


def test_filter_no_observations_remaining(gaia_query):
    """filter() should raise when the epoch range excludes all loaded observations"""
    with pytest.raises(Exception):
        gaia_query.filter(epoch_start=0.0, epoch_end=1.0)


# ── correct_observations() ────────────────────────────────────────────────────

def test_correct_observations_photocenter(gaia_query):
    """Photocenter correction should shift 779's ra/dec by the offset and leave 433 unchanged"""
    table = gaia_query.observation_table
    original_433 = table.loc[table['number_mp'] == 433, ['ra', 'dec']].to_numpy().copy()
    original_779 = table.loc[table['number_mp'] == 779, ['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original_779), 2), 1e-9)
    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia_query.correct_observations([779], bodies=None, correct_photocenter=True)
    table_after = gaia_query.observation_table
    corrected_779 = table_after.loc[table_after['number_mp'] == 779, ['ra', 'dec']].to_numpy()
    unchanged_433 = table_after.loc[table_after['number_mp'] == 433, ['ra', 'dec']].to_numpy()

    assert np.allclose(corrected_779 - original_779, offset)
    assert np.allclose(unchanged_433, original_433)


def test_correct_observations_light_bending(gaia_query):
    """Light-bending correction should shift 779's ra/dec by the offset and leave 433 unchanged"""
    table = gaia_query.observation_table
    original_433 = table.loc[table['number_mp'] == 433, ['ra', 'dec']].to_numpy().copy()
    original_779 = table.loc[table['number_mp'] == 779, ['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original_779), 2), 1e-9)
    with patch('Code.data.gaia_astrometry.relativistic_light_deflection', return_value=offset):
        gaia_query.correct_observations([779], bodies=None, light_bending_bodies=['Sun'], correct_photocenter=False)
    table_after = gaia_query.observation_table
    corrected_779 = table_after.loc[table_after['number_mp'] == 779, ['ra', 'dec']].to_numpy()
    unchanged_433 = table_after.loc[table_after['number_mp'] == 433, ['ra', 'dec']].to_numpy()

    assert np.allclose(corrected_779 - original_779, offset)
    assert np.allclose(unchanged_433, original_433)


def test_correct_observations_no_corrections(gaia_query):
    """correct_observations() should leave ra/dec unchanged when all corrections are disabled"""
    original = gaia_query.observation_table[['ra', 'dec']].to_numpy().copy()
    gaia_query.correct_observations([433, 779], bodies=None, correct_photocenter=False, light_bending_bodies=None)

    assert np.allclose(gaia_query.observation_table[['ra', 'dec']].to_numpy(), original)


def test_correct_observations_ra_wrapping(gaia_query):
    """RA should remain in [-pi, pi) after a correction that pushes it past pi"""
    table = gaia_query.observation_table.query('number_mp == 779')
    # Adding pi to all RA values pushes any positive RA past pi, requiring wrapping
    offset = np.column_stack([np.full(len(table), np.pi), np.zeros(len(table))])
    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia_query.correct_observations([779], bodies=None, correct_photocenter=True)
    ra = gaia_query.observation_table.query('number_mp == 779')['ra'].to_numpy()

    assert np.all((ra >= -np.pi) & (ra < np.pi))


def test_correct_observations_dec_wrapping(gaia_query):
    """Dec should be reflected over the pole when a correction pushes it past pi/2"""
    table = gaia_query.observation_table.query('number_mp == 779')
    # Adding pi to dec in (-pi/2, pi/2) gives values in (pi/2, 3pi/2), all above the pole
    offset = np.column_stack([np.zeros(len(table)), np.full(len(table), np.pi)])
    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia_query.correct_observations([779], bodies=None, correct_photocenter=True)
    dec = gaia_query.observation_table.query('number_mp==779')['dec'].to_numpy()

    assert np.all((dec >= -np.pi / 2) & (dec <= np.pi / 2))


# ── get_gaia_ephemeris() ──────────────────────────────────────────────────────

def _states_from_tudat_ephemeris(query_obj, geocentric):
    """Build a Tudat ephemeris from the Gaia state vectors and return states at each observation epoch"""
    bodies_to_create = ['Earth', 'Sun'] if geocentric else ['Sun']
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = query_obj.get_gaia_ephemeris(geocentric=geocentric)
    gaia_ephemeris = create_system_of_bodies(body_settings).get('Gaia').ephemeris
    return np.array([gaia_ephemeris.cartesian_state(t) for t in query_obj.observation_table['epoch']])


def test_get_gaia_ephemeris_geocentric(gaia_query, spice_kernels):
    """Test if states in catalog and ephemeris match (geocentric case)"""
    state_from_table = gaia_query.observation_table[['x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric',
                                                      'vx_gaia_geocentric', 'vy_gaia_geocentric', 'vz_gaia_geocentric']].to_numpy()
    assert np.allclose(state_from_table, _states_from_tudat_ephemeris(gaia_query, geocentric=True), rtol=0, atol=1e-15)


def test_get_gaia_ephemeris_barycentric(gaia_query, spice_kernels):
    """Test if states in catalog and ephemeris match (SSB case)"""
    state_from_table = gaia_query.observation_table[['x_gaia', 'y_gaia', 'z_gaia',
                                                      'vx_gaia', 'vy_gaia', 'vz_gaia']].to_numpy()
    assert np.allclose(state_from_table, _states_from_tudat_ephemeris(gaia_query, geocentric=False), rtol=0, atol=1e-15)


# ── summary() ─────────────────────────────────────────────────────────────────

def test_summary_does_not_raise(gaia_query, capsys):
    """summary() should run without error and print a summary header"""
    gaia_query.summary()

    assert 'Summary' in capsys.readouterr().out


# ── to_tudat() ────────────────────────────────────────────────────────────────

def test_no_gaia_raises(gaia_query, spice_kernels):
    """Test that bodies without Gaia raises an error"""
    body_settings = get_default_body_settings(['Sun', 'Earth'], 'SSB', 'J2000')
    bodies = create_system_of_bodies(body_settings)

    with pytest.raises(Exception):
        gaia_query.to_tudat(bodies)


def test_weight_matrix_symmetry(observation_collection):
    """Weight matrix should be symmetric"""
    weight_matrix = observation_collection.get_concatenated_weight_matrix().toarray()

    assert np.allclose(weight_matrix, weight_matrix.T)


def test_covariance_matrix_variance_consistency(observation_collection, observation_table):
    """Test that the covariance matrix diagonal is consistent with the observation table"""
    parser = observation_parser('433')
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    variance_from_obscol = np.diag(covariance)
    table = observation_table.query('number_mp == 433')
    random_variance = [[e_ra, e_dec] for e_ra, e_dec in zip(table['ra_error_random'], table['dec_error_random'])]
    sys_variance = [[e_ra, e_dec] for e_ra, e_dec in zip(table['ra_error_systematic'], table['dec_error_systematic'])]
    variance_from_table = np.concatenate(random_variance)**2 + np.concatenate(sys_variance)**2

    assert np.allclose(variance_from_obscol, variance_from_table)


def test_covariance_matrix_nonzero_entries(observation_collection, observation_table):
    """Test if number of nonzero entries in covariance matrix is as expected"""
    parser = observation_parser('433')
    table = observation_table.query('number_mp == 433')
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    nonzeros_covariance_matrix = np.count_nonzero(covariance)
    transit_ids = pd.unique(table['transit_id'])
    transit_lengths = [2 * len(table[table['transit_id'] == tid]) for tid in transit_ids]
    nonzeros_table = sum([n * n for n in transit_lengths])

    assert nonzeros_covariance_matrix == nonzeros_table


def test_observation_consistency(observation_collection, observation_table):
    """Test if observations in observation_table are consistent with those in observation_collection"""
    parser = observation_parser('433')
    table = observation_table.query('number_mp == 433')
    observations_from_collection = observation_collection.get_concatenated_observations(parser)
    epochs_from_collection = observation_collection.get_concatenated_observation_times(parser)
    observations_from_table = np.concatenate([(ra, dec) for ra, dec in zip(table['ra'], table['dec'])])

    assert np.array_equal(epochs_from_collection, table['epoch'].to_numpy())
    assert np.array_equal(observations_from_collection, observations_from_table)