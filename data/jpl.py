from tudatpy.data.sbdb import SBDBquery
import numpy as np

def retrieve_asteroid_diameter(mpc_number,
                               raise_on_missing_data: bool = True):
    """
    Retrieve asteroid diameter from JPL SBDB

    Args:
        mpc_number (int): MPC number of asteroid
        raise_on_missing_data (bool, optional): Raise on missing diameter data

    Returns:
        float: Diameter in meters
    """
    # Query SBDB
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