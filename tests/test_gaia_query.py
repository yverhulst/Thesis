from Code.data.gaia_astrometry import GaiaQuery
import pandas.testing as pdt
import pytest
import numpy as np
from unittest.mock import patch
from tudatpy.astro.time_representation import date_time_components_to_epoch, DateTime
from tudatpy.constants import ASTRONOMICAL_UNIT
from datetime import datetime
from tudatpy.dynamics.environment_setup import get_default_body_settings, create_system_of_bodies
from tudatpy.interface import spice
from tudatpy.estimation.observations.observations_processing import observation_parser
import pandas as pd
import os

@pytest.mark.slow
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
    mpc_numbers = [433, 779]
    gaia_local.retrieve_data(mpc_numbers)
    return gaia_local.observation_table

@pytest.mark.slow
def test_local_cached_archive_consistency():
    """Test consistency between local archive and cached archive"""
    mpc_numbers = [433, 779]

    cached_archive = 'data/SsoObservation/gaia_archive_dataframe.pkl'
    assert os.path.exists(cached_archive)
    cached = GaiaQuery(use_local_file_path='data/SsoObservation/')
    cached.retrieve_data(mpc_numbers)
    table_cached = cached.observation_table

    os.remove(cached_archive)
    local = GaiaQuery(use_local_file_path='data/SsoObservation/')
    local.retrieve_data(mpc_numbers)
    table_local = local.observation_table

    pdt.assert_frame_equal(table_cached, table_local, check_dtype=False)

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
    transit_filter_result = observation_table['astrometric_outcome_transit']
    assert np.all(ccd_filter_result == 1)
    assert np.all(transit_filter_result == 1)

def test_observation_table_epoch_filter():
    """Test filtering of epochs"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    mpc_numbers = [433, 779]
    gaia_batch.retrieve_data(mpc_numbers)
    filter_start = date_time_components_to_epoch(
        year=2017, month=1, day=1, hour=0, minute=0, seconds=0
    )
    filter_end = date_time_components_to_epoch(
        year=2018, month=1, day=1, hour=0, minute=0, seconds=0
    )
    # Check that before this epoch, there are observations that can be filtered
    assert gaia_batch.epoch_start < filter_start
    assert gaia_batch.epoch_end > filter_end
    gaia_batch.filter(epoch_start = filter_start, epoch_end = filter_end)
    # Check if the observations are gone after filtering
    assert gaia_batch.epoch_start >= filter_start
    assert gaia_batch.epoch_end <= filter_end

def test_observation_table_ordering(observation_table):
    """
    Test order of entries (ascending by epoch)
    """
    assert observation_table['epoch'].is_monotonic_increasing


def test_data_retrieval_no_data():
    """ Test that no data returned raises an error"""
    gaia_batch = GaiaQuery(use_local_file_path='data/SsoObservation/')
    asteroid_no_data = 250000
    with pytest.raises(Exception):
        gaia_batch.retrieve_data(asteroid_no_data)


# ── fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def gaia_loaded():
    """GaiaQuery instance with two asteroids loaded, reused across multiple tests"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([433, 779])
    return gaia


# ── mpc_numbers_in_table ──────────────────────────────────────────────────────

def test_mpc_numbers_in_table(gaia_loaded):
    """mpc_numbers_in_table should return every asteroid number that was loaded"""
    assert set(gaia_loaded.mpc_numbers_in_table) == {433, 779}


# ── filter() ──────────────────────────────────────────────────────────────────

def test_filter_float_epochs():
    """filter() should accept plain float (seconds since J2000) epoch bounds"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    filter_start = date_time_components_to_epoch(year=2018, month=1, day=1, hour=0, minute=0, seconds=0)
    filter_end = date_time_components_to_epoch(year=2021, month=1, day=1, hour=0, minute=0, seconds=0)
    assert gaia.epoch_start < filter_start
    gaia.filter(epoch_start=filter_start, epoch_end=filter_end)
    assert gaia.epoch_start >= filter_start
    assert gaia.epoch_end <= filter_end


def test_filter_datetime_objects():
    """filter() should accept tudatpy DateTime epoch bounds"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    epoch_start = DateTime.from_python_datetime(datetime(2018, 1, 1))
    epoch_end = DateTime.from_python_datetime(datetime(2021, 1, 1))
    gaia.filter(epoch_start=epoch_start, epoch_end=epoch_end)
    assert gaia.epoch_start >= epoch_start.to_epoch()
    assert gaia.epoch_end <= epoch_end.to_epoch()


def test_filter_no_observations_loaded():
    """filter() should raise when called before retrieve_data"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    with pytest.raises(Exception):
        gaia.filter(epoch_start=0.0, epoch_end=1.0)


def test_filter_no_observations_remaining():
    """filter() should raise when the epoch range excludes all loaded observations"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    with pytest.raises(Exception):
        gaia.filter(epoch_start=0.0, epoch_end=1.0)


# ── correct_observations() ────────────────────────────────────────────────────

def test_correct_observations_photocenter():
    """correct_observations() should add the photocenter offset to ra/dec"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    original = gaia.observation_table[['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original), 2), 1e-9)

    with patch('Code.data.gaia_astrometry.photocenter_offset_spherical', return_value=(offset, None)):
        gaia.correct_observations([779], bodies=None, correct_photocenter=True)

    corrected = gaia.observation_table[['ra', 'dec']].to_numpy()
    assert np.allclose(corrected - original, offset)


def test_correct_observations_light_bending():
    """correct_observations() should add the light-bending offset to ra/dec"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    original = gaia.observation_table[['ra', 'dec']].to_numpy().copy()
    offset = np.full((len(original), 2), 1e-9)

    with patch('Code.data.gaia_astrometry.relativistic_light_deflection', return_value=offset):
        gaia.correct_observations([779], bodies=None, light_bending_bodies=['Sun'], correct_photocenter=False)

    corrected = gaia.observation_table[['ra', 'dec']].to_numpy()
    assert np.allclose(corrected - original, offset)


def test_correct_observations_no_corrections():
    """correct_observations() should leave ra/dec unchanged when all corrections are disabled"""
    gaia = GaiaQuery(use_local_file_path='data/SsoObservation/')
    gaia.retrieve_data([779])
    original = gaia.observation_table[['ra', 'dec']].to_numpy().copy()
    gaia.correct_observations([779], bodies=None, correct_photocenter=False, light_bending_bodies=None)
    corrected = gaia.observation_table[['ra', 'dec']].to_numpy()
    assert np.allclose(corrected, original)


# ── get_gaia_ephemeris() ──────────────────────────────────────────────────────

def test_get_gaia_ephemeris_geocentric(gaia_loaded):
    """Test if states in catalog and ephemeris match (geocentric case)"""
    bodies_to_create = ['Earth', 'Sun']
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=True)
    bodies = create_system_of_bodies(body_settings)
    gaia_ephemeris = bodies.get('Gaia').ephemeris
    epochs_in_table = gaia_loaded.observation_table['epoch']
    state_from_ephemeris = []
    for epoch in epochs_in_table:
        state_from_ephemeris.append(
            gaia_ephemeris.cartesian_state(epoch)
        )
    state_from_ephemeris = np.array(state_from_ephemeris)
    state_from_table = gaia_loaded.observation_table[['x_gaia_geocentric', 'y_gaia_geocentric', 'z_gaia_geocentric',
                                                      'vx_gaia_geocentric', 'vy_gaia_geocentric', 'vz_gaia_geocentric']]
    state_from_table = state_from_table.to_numpy()

    assert np.allclose(state_from_table, state_from_ephemeris,rtol=0, atol=1e-15)


def test_get_gaia_ephemeris_barycentric(gaia_loaded):
    """Test if states in catalog and ephemeris match (SSB case)"""
    bodies_to_create = ['Sun']
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=False)
    bodies = create_system_of_bodies(body_settings)
    gaia_ephemeris = bodies.get('Gaia').ephemeris
    epochs_in_table = gaia_loaded.observation_table['epoch']
    state_from_ephemeris = []
    for epoch in epochs_in_table:
        state_from_ephemeris.append(
            gaia_ephemeris.cartesian_state(epoch)
        )
    state_from_ephemeris = np.array(state_from_ephemeris)
    state_from_table = gaia_loaded.observation_table[['x_gaia', 'y_gaia', 'z_gaia',
                                                      'vx_gaia', 'vy_gaia', 'vz_gaia']]
    state_from_table = state_from_table.to_numpy()

    assert np.allclose(state_from_table, state_from_ephemeris, rtol=0, atol=1e-15)


# ── summary() ─────────────────────────────────────────────────────────────────

def test_summary_does_not_raise(gaia_loaded, capsys):
    """summary() should run without error and print a summary header"""
    gaia_loaded.summary()
    assert 'Summary' in capsys.readouterr().out

# to_tudat

@pytest.fixture(scope='module')
def bodies_mock(gaia_loaded):
    """Bodies object to be used for testing to_tudat"""
    bodies_to_create = ['Sun', 'Earth']
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
    body_settings.add_empty_settings('Gaia')
    body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=True)
    bodies = create_system_of_bodies(body_settings)
    return bodies

def test_no_gaia_raises(gaia_loaded):
    """Test that bodies without Gaia raises an error"""
    bodies_to_create = ['Sun', 'Earth']
    spice.load_kernel('data/ephemerides/de441.bsp')
    spice.load_kernel('data/ephemerides/pck00011.tpc')
    spice.load_kernel('data/ephemerides/gm_de440.tpc')
    body_settings = get_default_body_settings(bodies_to_create, 'SSB', 'J2000')
   # body_settings.add_empty_settings('Gaia')
   # body_settings.get('Gaia').ephemeris_settings = gaia_loaded.get_gaia_ephemeris(geocentric=True)
    bodies = create_system_of_bodies(body_settings)

    with pytest.raises(Exception):
        gaia_loaded.to_tudat(bodies)

def test_weight_matrix_symmetry(bodies_mock, gaia_loaded):
    observation_collection = gaia_loaded.to_tudat(bodies_mock)
    weight_matrix = observation_collection.get_concatenated_weight_matrix().toarray()

    assert np.allclose(weight_matrix, weight_matrix.T)

def test_covariance_matrix_variance_consistency(bodies_mock, gaia_loaded):
    """Test that the covariance matrix is consistent with the observation table"""
    observation_collection = gaia_loaded.to_tudat(bodies_mock)
    parser = observation_parser('433')
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    variance_from_obscol = np.diag(covariance)
    table = gaia_loaded.observation_table
    table=table[table['number_mp']==433]
    random_variance_from_table = [[err_ra, err_dec] for err_ra, err_dec in zip(table['ra_error_random'], table['dec_error_random'])]
    sys_variance_from_table = [[err_ra, err_dec] for err_ra, err_dec in zip(table['ra_error_systematic'],table['dec_error_systematic'])]
    variance_from_table = np.concatenate(random_variance_from_table)**2 + np.concatenate(sys_variance_from_table)**2
    assert np.allclose(variance_from_obscol, variance_from_table)

def test_covariance_matrix_nonzero_entries(bodies_mock, gaia_loaded):
    """Test if number of nonzero entries in covariance matrix is as expcected"""
    observation_collection = gaia_loaded.to_tudat(bodies_mock)
    parser = observation_parser('433')
    table = gaia_loaded.observation_table
    table=table[table['number_mp']==433]
    weight_matrix = observation_collection.get_concatenated_weight_matrix(parser).toarray()
    covariance = np.linalg.inv(weight_matrix)
    print(covariance)
    nonzeros_covariance_matrix = np.count_nonzero(covariance)
    transit_ids = pd.unique(table['transit_id'])
    transit_lengths = [2*len(table[table['transit_id'] == id]) for id in transit_ids]
    nonzeros_table = sum([n * n for n in transit_lengths])
    assert nonzeros_covariance_matrix == nonzeros_table

def test_observation_consistency(bodies_mock, gaia_loaded):
    """Test if observations in observation_table are consistent with those in observaton_collection"""
    observation_collection = gaia_loaded.to_tudat(bodies_mock)
    parser = observation_parser('433')
    table = gaia_loaded.observation_table
    table=table[table['number_mp']==433]
    observations_from_collection = observation_collection.get_concatenated_observations(parser)
    epochs_from_collection = observation_collection.get_concatenated_observation_times(parser)
    epochs_from_table = table['epoch'].to_numpy()
    observations_from_table = [(ra, dec) for ra, dec in zip(table['ra'], table['dec'])]
    observations_from_table = np.concatenate(observations_from_table)
    assert np.array_equal(epochs_from_collection, epochs_from_table)
    assert np.array_equal(observations_from_collection, observations_from_table)






