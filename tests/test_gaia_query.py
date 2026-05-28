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


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope='session')
def spice_kernels():
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')


@pytest.fixture(scope='module')
def gaia_loaded():
    """GaiaQuery instance with two asteroids loaded, reused across multiple tests"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([433, 779])
    return gaia


@pytest.fixture(scope='module')
def observation_table(gaia_loaded):
    return gaia_loaded.observation_table


@pytest.fixture
def gaia_779():
    """Fresh GaiaQuery instance with asteroid 779 loaded (for correct observations)"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    return gaia


@pytest.fixture(scope='module')
def bodies_mock(gaia_loaded, spice_kernels):
    """Tudat SystemOfBodies with Gaia, for testing to_tudat"""
    body_settings = get_default_body_settings(['Sun', 'Earth'], 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=True)
    return create_system_of_bodies(body_settings)


@pytest.fixture(scope='module')
def observation_collection(bodies_mock, gaia_loaded):
    """Observation collection containing observations from 433 and 779"""
    return gaia_loaded.to_tudat(bodies_mock)


# ── retrieve_data() ───────────────────────────────────────────────────────────

@pytest.mark.slow
def test_local_astroquery_consistency():
    """Test whether data obtained from the local catalog and astroquery are consistent"""
    mpc_numbers = [433, 779]
    gaia_local = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_local.retrieve_data(mpc_numbers)
    gaia_astroquery = GaiaQuery()
    gaia_astroquery.retrieve_data(mpc_numbers)
    pdt.assert_frame_equal(gaia_local.observation_table, gaia_astroquery.observation_table, check_dtype=False)


@pytest.mark.slow
def test_local_cached_archive_consistency():
    """Test consistency between local archive and cached archive"""
    mpc_numbers = [433, 779]
    cached_archive = 'data/SsoObservation/gaia_archive_dataframe.pkl'
    assert os.path.exists(cached_archive)
    cached = GaiaQuery(use_local_file_path='data/SsoObservation/')
    cached.retrieve_data(mpc_numbers)
    table_cached = cached.observation_table
    os.remove(cached_archive) # Allow to rebuild observation table from .csv files
    local = GaiaQuery(use_local_file_path='data/SsoObservation/')
    local.retrieve_data(mpc_numbers)
    table_local = local.observation_table
    pdt.assert_frame_equal(table_cached, table_local, check_dtype=False)


def test_data_retrieval_no_data():
    """Test that no data returned raises an error"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    with pytest.raises(Exception):
        gaia_batch.retrieve_data([250000])


# ── observation table properties ──────────────────────────────────────────────

def test_observation_table_ranges(observation_table):
    """Check the ranges for right ascension, declination, position scan angle, uncertainties"""
    ra, dec, pa = observation_table[['ra', 'dec', 'position_angle_scan']].to_numpy().T

    assert np.all((ra < np.pi) & (ra > -np.pi))
    assert np.all((dec < np.pi/2) & (dec > -np.pi/2))
    assert np.all((pa < 2 * np.pi) & (pa > 0))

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


def test_observation_table_is_filtered(observation_table):
    """Test if the observation table only contains observations that passed Gaia filtering"""
    assert np.all(observation_table['astrometric_outcome_ccd'] == 1)
    assert np.all(observation_table['astrometric_outcome_transit'] == 1)


def test_observation_table_ordering(observation_table):
    """Test order of entries (ascending by epoch)"""
    assert observation_table['epoch'].is_monotonic_increasing


# ── filter() ──────────────────────────────────────────────────────────────────

def test_observation_table_epoch_filter():
    """Test filtering of epochs with float bounds"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_batch.retrieve_data([433, 779])
    filter_start = date_time_components_to_epoch(year=2017, month=1, day=1, hour=0, minute=0, seconds=0)
    filter_end = date_time_components_to_epoch(year=2018, month=1, day=1, hour=0, minute=0, seconds=0)
    assert gaia_batch.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_batch.epoch_end > filter_end
    gaia_batch.filter(epoch_start=filter_start, epoch_end=filter_end)
    assert gaia_batch.epoch_start >= filter_start
    assert gaia_batch.epoch_end <= filter_end


def test_observation_table_epoch_filter_by_datetime():
    """Test filtering of epochs with datetime bounds"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_batch.retrieve_data([433, 779])
    filter_start = datetime(2017, 1, 1, 0, 0, 0)
    filter_end = datetime(2018, 1, 1, 0, 0, 0)
    assert gaia_batch.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_batch.epoch_end > filter_end
    gaia_batch.filter(epoch_start=filter_start, epoch_end=filter_end)
    assert gaia_batch.epoch_start >= filter_start
    assert gaia_batch.epoch_end <= filter_end


def test_observation_table_epoch_filter_by_tudat_datetime():
    """Test filtering of epochs with tudat DateTime bounds"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_batch.retrieve_data([433, 779])
    filter_start = DateTime.from_python_datetime(datetime(2017, 1, 1, 0, 0, 0))
    filter_end = DateTime.from_python_datetime(datetime(2018, 1, 1, 0, 0, 0))
    assert gaia_batch.epoch_start < filter_start # Check if observations out of this time range exist
    assert gaia_batch.epoch_end > filter_end
    gaia_batch.filter(epoch_start=filter_start, epoch_end=filter_end)
    assert gaia_batch.epoch_start >= filter_start
    assert gaia_batch.epoch_end <= filter_end


def test_filter_no_observations_remaining():
    """filter() should raise when the epoch range excludes all loaded observations"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia_batch.retrieve_data([433, 779])
    with pytest.raises(Exception):
        gaia_batch.filter(epoch_start=0.0, epoch_end=1.0)


# ── correct_observations() ────────────────────────────────────────────────────

def test_correct_observations_photocenter():
    """Photocenter correction should shift 779's ra/dec by the offset and leave 433 unchanged"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([433, 779])
    table = gaia.observation_table
    original_433 = table.loc[table['number_mp'] == 433, ['ra', 'dec']].to_numpy().copy()
    original_779 = table.loc[table['number_mp'] == 779, ['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original_779), 2), 1e-9)

    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia.correct_observations([779], bodies=None, correct_photocenter=True)

    table_after = gaia.observation_table
    corrected_779 = table_after.loc[table_after['number_mp'] == 779, ['ra', 'dec']].to_numpy()
    unchanged_433 = table_after.loc[table_after['number_mp'] == 433, ['ra', 'dec']].to_numpy()
    assert np.allclose(corrected_779 - original_779, offset)
    assert np.allclose(unchanged_433, original_433)


def test_correct_observations_light_bending():
    """Light-bending correction should shift 779's ra/dec by the offset and leave 433 unchanged"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([433, 779])
    table = gaia.observation_table
    original_433 = table.loc[table['number_mp'] == 433, ['ra', 'dec']].to_numpy().copy()
    original_779 = table.loc[table['number_mp'] == 779, ['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original_779), 2), 1e-9)

    with patch('Code.data.gaia_astrometry.relativistic_light_deflection', return_value=offset):
        gaia.correct_observations([779], bodies=None, light_bending_bodies=['Sun'], correct_photocenter=False)

    table_after = gaia.observation_table
    corrected_779 = table_after.loc[table_after['number_mp'] == 779, ['ra', 'dec']].to_numpy()
    unchanged_433 = table_after.loc[table_after['number_mp'] == 433, ['ra', 'dec']].to_numpy()
    assert np.allclose(corrected_779 - original_779, offset)
    assert np.allclose(unchanged_433, original_433)


def test_correct_observations_no_corrections(gaia_779):
    """correct_observations() should leave ra/dec unchanged when all corrections are disabled"""
    original = gaia_779.observation_table[['ra', 'dec']].to_numpy().copy()
    gaia_779.correct_observations([779], bodies=None, correct_photocenter=False, light_bending_bodies=None)
    assert np.allclose(gaia_779.observation_table[['ra', 'dec']].to_numpy(), original)


def test_correct_observations_ra_wrapping(gaia_779):
    """RA should remain in [-pi, pi) after a correction that pushes it past pi"""
    n = len(gaia_779.observation_table)
    # Adding pi to all RA values pushes any positive RA past pi, requiring wrapping
    offset = np.column_stack([np.full(n, np.pi), np.zeros(n)])
    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia_779.correct_observations([779], bodies=None, correct_photocenter=True)
    ra = gaia_779.observation_table['ra'].to_numpy()
    assert np.all((ra >= -np.pi) & (ra < np.pi))


def test_correct_observations_dec_wrapping(gaia_779):
    """Dec should be reflected over the pole when a correction pushes it past pi/2"""
    original_dec = gaia_779.observation_table['dec'].to_numpy().copy()
    n = len(original_dec)
    # Adding pi to dec in (-pi/2, pi/2) gives values in (pi/2, 3pi/2), all above the pole
    # Reflection formula: dec_reflected = pi - dec_new = pi - (dec_original + pi) = -dec_original
    offset = np.column_stack([np.zeros(n), np.full(n, np.pi)])
    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia_779.correct_observations([779], bodies=None, correct_photocenter=True)
    dec = gaia_779.observation_table['dec'].to_numpy()
    assert np.all((dec >= -np.pi / 2) & (dec <= np.pi / 2))
    assert np.allclose(dec, -original_dec)


# ── get_gaia_ephemeris() ──────────────────────────────────────────────────────

def _states_from_tudat_ephemeris(gaia_loaded, geocentric):
    """Build a Tudat ephemeris from the Gaia state vectors and return states at each observation epoch"""
    bodies_to_create = ['Earth', 'Sun'] if geocentric else ['Sun']
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=geocentric)
    gaia_ephemeris = create_system_of_bodies(body_settings).get('Gaia').ephemeris
    return np.array([gaia_ephemeris.cartesian_state(t) for t in gaia_loaded.observation_table['epoch']])


def test_get_gaia_ephemeris_geocentric(gaia_loaded, spice_kernels):
    """Test if states in catalog and ephemeris match (geocentric case)"""
    state_from_table = gaia_loaded.observation_table[['x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric',
                                                      'vx_gaia_geocentric', 'vy_gaia_geocentric', 'vz_gaia_geocentric']].to_numpy()
    assert np.allclose(state_from_table, _states_from_tudat_ephemeris(gaia_loaded, geocentric=True), rtol=0, atol=1e-15)


def test_get_gaia_ephemeris_barycentric(gaia_loaded, spice_kernels):
    """Test if states in catalog and ephemeris match (SSB case)"""
    state_from_table = gaia_loaded.observation_table[['x_gaia', 'y_gaia', 'z_gaia',
                                                      'vx_gaia', 'vy_gaia', 'vz_gaia']].to_numpy()
    assert np.allclose(state_from_table, _states_from_tudat_ephemeris(gaia_loaded, geocentric=False), rtol=0, atol=1e-15)


# ── summary() ─────────────────────────────────────────────────────────────────

def test_summary_does_not_raise(gaia_loaded, capsys):
    """summary() should run without error and print a summary header"""
    gaia_loaded.summary()
    assert 'Summary' in capsys.readouterr().out


# ── to_tudat() ────────────────────────────────────────────────────────────────

def test_no_gaia_raises(gaia_loaded, spice_kernels):
    """Test that bodies without Gaia raises an error"""
    body_settings = get_default_body_settings(['Sun', 'Earth'], 'SSB', 'J2000')
    bodies = create_system_of_bodies(body_settings)
    with pytest.raises(Exception):
        gaia_loaded.to_tudat(bodies)


def test_weight_matrix_symmetry(observation_collection):
    """Weight matrix should be symmetric"""
    weight_matrix = observation_collection.get_concatenated_weight_matrix().toarray()
    assert np.allclose(weight_matrix, weight_matrix.T)


def test_covariance_matrix_variance_consistency(observation_collection, gaia_loaded):
    """Test that the covariance matrix diagonal is consistent with the observation table"""
    parser = observation_parser('433')
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    variance_from_obscol = np.diag(covariance)
    table = gaia_loaded.observation_table[gaia_loaded.observation_table['number_mp'] == 433]
    random_variance = [[e_ra, e_dec] for e_ra, e_dec in zip(table['ra_error_random'], table['dec_error_random'])]
    sys_variance = [[e_ra, e_dec] for e_ra, e_dec in zip(table['ra_error_systematic'], table['dec_error_systematic'])]
    variance_from_table = np.concatenate(random_variance)**2 + np.concatenate(sys_variance)**2
    assert np.allclose(variance_from_obscol, variance_from_table)


def test_covariance_matrix_nonzero_entries(observation_collection, gaia_loaded):
    """Test if number of nonzero entries in covariance matrix is as expected"""
    parser = observation_parser('433')
    table = gaia_loaded.observation_table[gaia_loaded.observation_table['number_mp'] == 433]
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    nonzeros_covariance_matrix = np.count_nonzero(covariance)
    transit_ids = pd.unique(table['transit_id'])
    transit_lengths = [2 * len(table[table['transit_id'] == tid]) for tid in transit_ids]
    nonzeros_table = sum([n * n for n in transit_lengths])
    assert nonzeros_covariance_matrix == nonzeros_table


def test_observation_consistency(observation_collection, gaia_loaded):
    """Test if observations in observation_table are consistent with those in observation_collection"""
    parser = observation_parser('433')
    table = gaia_loaded.observation_table[gaia_loaded.observation_table['number_mp'] == 433]
    observations_from_collection = observation_collection.get_concatenated_observations(parser)
    epochs_from_collection = observation_collection.get_concatenated_observation_times(parser)
    observations_from_table = np.concatenate([(ra, dec) for ra, dec in zip(table['ra'], table['dec'])])
    assert np.array_equal(epochs_from_collection, table['epoch'].to_numpy())
    assert np.array_equal(observations_from_collection, observations_from_table)