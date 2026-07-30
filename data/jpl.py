from tudatpy.data.sbdb import SBDBquery
from tudatpy.data.horizons import HorizonsQuery
import numpy as np

def load_asteroid_diameter(mpc_number,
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
