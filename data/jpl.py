from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.horizons import HorizonsQuery
from functools import cache
import numpy as np
#import requests
import pandas as pd
from pathlib import Path
from tudatpy.astro.element_conversion import mean_to_true_anomaly, keplerian_to_cartesian, eclipj2000_to_j2000
from tudatpy.interface import spice
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch
from tudatpy.constants import ASTRONOMICAL_UNIT
from astroquery.jplsbdb import SBDB
from astropy.units import Quantity

@cache
def sbdb_local() -> pd.DataFrame:
    """Local copy of the JPL SBDB catalog"""
    df = pd.read_csv(Path(__file__).parent / 'sbdb.csv')
    return df.set_index('pdes', drop=False)


# OLD: USES LIVE CONNECTION
def __load_asteroid_diameter(mpc_number,
                           raise_on_missing_data: bool = True):
    """
    Retrieve asteroid diameter from JPL SBDB

    Args:
        mpc_number (int): MPC number of asteroid
        raise_on_missing_data (bool, optional): Raise on missing diameter data

    Returns:
        float: Diameter in meters
    """
    sbdb = SBDBquery(mpc_number)

    # Option 1: diameter is in SBDB
    try:
        diameter = sbdb.diameter  # Meters
    except ValueError:
        # Option 2: approximate from H magnitude
        try:
            magnitude_absolute = sbdb.query['phys_par']['H']
            diameter = 1329000 / np.sqrt(0.125) * 10 ** (-0.2 * magnitude_absolute)  # Meters
        except ValueError: # No data available
            if raise_on_missing_data:
                raise LookupError('No diameter data in JPL SBDB')
            else:
                diameter = 0

    return diameter

def load_asteroid_ephemeris(mpc_number : int | str,
                            start_epoch: float,
                            end_epoch: float,
                            time_step: float = 86400) -> dict:
    """
    Load asteroid ephemeris from JPL Horizons in J2000 Barycentric

    Parameters
    ----------
    mpc_number
    start_epoch
    end_epoch
    time_step

    Returns
    -------
    dict
        Ephemeris as state history dict
    """
    query = HorizonsQuery(
        query_id=f'{mpc_number};',
        location='@SSB',
        epoch_start=start_epoch,
        epoch_end=end_epoch,
        epoch_step=f'{time_step // 60}m',  # in mins
        extended_query=True
    )
    # Store as state history dict
    state_history = {
        state[0]: state[1:7] for state in query.cartesian(frame_orientation='J2000')
    }
    return state_history
#
# def query_sbdb_api():
#     """Query the API to store the entire database locally"""
#     url = 'https://ssd-api.jpl.nasa.gov/sbdb_query.api'
#     params = {
#         'fields': 'full_name,pdes,diameter,class,H,a,e,i,om,w,ma,epoch',
#         'sb-ns': 'n', # Numbered bodies
#         'sb-kind': 'a', # asteroids only
#         'full-prec': 'true'
#     }
#     response = requests.get(url, params=params)
#     data = response.json()
#     field_names = data['fields']
#     field_data = data['data']
#
#     # Save entire catalog locally
#     sbdb_data = pd.DataFrame(field_data, columns=field_names)
#     sbdb_data.to_csv('sbdb.csv', index=False)
#     sbdb_data.to_parquet('sbdb.parquet')


def load_diameter(mpc_number : int,
                  magnitude_fallback: bool = True,
                  raise_on_missing_data: bool = True) -> float:
    """
    Load diameter from JPL SBDB by asteroid's MPC

    !!SBDB retrieved on 9 sep 2026

    Parameters
    ----------
    mpc_number : int
        MPC number
    magnitude_fallback : bool, optional
        If true and no diameter is available, use magnitude to make an estimate
    raise_on_missing_data : bool, optional
        Raise if no diameter can be found

    Returns
    -------
    float
        Diameter in meters
    """
    diameter = sbdb_local().loc[mpc_number, 'diameter'].item() # in KM

    if np.isnan(diameter) and magnitude_fallback:
        abs_magnitude = sbdb_local().loc[mpc_number, 'H'].item()
        diameter = 1329 / np.sqrt(0.125) * 10 ** (-0.2 * abs_magnitude)  # KM

    if np.isnan(diameter) and raise_on_missing_data:
        raise LookupError('No diameter data in JPL SBDB')

    return diameter * 1e3

def state_from_sbdb(mpc_number : int,) -> tuple[float, np.ndarray]:
    """
    Retrieve state vector from JPL SBDB. It is assumed the JPL orbit elements
    are heliocentric ecliptic. Spice kernel needs to be loaded

    Parameters
    ----------
    mpc_number

    Returns
    -------
    float
        Epoch since J2000
    np.ndarray
        State vector in SI, barycentric J2000
    """
    a, e, i, om, w, ma, epoch = sbdb_local().loc[
        mpc_number, ['a', 'e', 'i', 'om', 'w', 'ma', 'epoch']]

    if any(np.isnan(num) for num in (a, e, i, om, w, ma, epoch)):
        raise LookupError(f'No state found in JPL SBDB for {mpc_number}')

    ta = mean_to_true_anomaly(e, np.deg2rad(ma))
    epoch = julian_day_to_seconds_since_epoch(epoch) # JD -> S
    a *= ASTRONOMICAL_UNIT # AU -> m
    kepler_elements = np.array((a, e, i, w, om, ta))
    kepler_elements[2:5] = np.deg2rad(kepler_elements[2:5]) # TA is already rad
    state = keplerian_to_cartesian(
        keplerian_elements=kepler_elements,
        gravitational_parameter=1.32712440042e20
    )

    # Convert to J2000
    state[:3] =  eclipj2000_to_j2000() @ state[:3]
    state[3:] = eclipj2000_to_j2000() @ state[3:]

    # Convert to barycentric
    sun_state = spice.get_body_cartesian_state_at_epoch(
        'Sun', 'SSB', 'J2000', 'NONE', epoch
    )
    state += sun_state

    return epoch, state


def get_jpl_sbdb_covariance(mpc_number:int) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Retrieve orbital elements and covariance matrix from SBDB. Uses astroquery

    Args:
        mpc_number (int): MPC number

    Returns:
        float: Epoch in s since J2000
        np.ndarray: Orbital elements
        np.ndarray: Covariance matrix
    """
    query = SBDB.query(str(mpc_number),covariance='mat',full_precision=True)
    cov_data = query['orbit']['covariance']
    epoch = julian_day_to_seconds_since_epoch(cov_data['epoch'].value)
    element_labels = ['e', 'q', 'tp', 'om', 'w', 'i']
    elements = [cov_data['elements'][e] for e in element_labels]
    elements = np.array([e.value if isinstance(e, Quantity) else float(e) for e in elements ])  # Remove units
    cov_matrix = cov_data['data'][:6,:6] # Throw away remaining estimated params

    assert elements.size == 6
    assert cov_matrix.shape == (6, 6)

    return epoch, elements, cov_matrix

