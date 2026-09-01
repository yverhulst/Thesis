from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.horizons import HorizonsQuery
from functools import cache
import numpy as np
#import requests
import pandas as pd
from pathlib import Path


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
#         'fields': 'full_name,pdes,diameter,H',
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

    !!SBDB retrieved on 7 aug 2026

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

