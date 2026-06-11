"""Read and parse JPL Horizons cartesian state ephemeris files."""

import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch

# Column names for the data block, in the order they appear in the file
# (the Calendar Date column is parsed but dropped from the output).
COLUMNS = [
    "time",
    "x", "y", "z", "vx", "vy", "vz",
    "x_s", "y_s", "z_s", "vx_s", "vy_s", "vz_s",
]


def read_jpl_table(path):
    """
    Read and parse JPL Horizons vector table results file. The table must be in the format of J2000 state vectors
    with corresponding uncertainties.

    Args:
        path (str): Path to file

    Returns:
        pd.DataFrame: table containing time in J2000 seconds, state vector and uncertainty
    """
    with open(path) as f:
        lines = f.readlines()

    # Locate the data block between the $$SOE and $$EOE markers.
    start = next(i for i, line in enumerate(lines) if line.strip() == "$$SOE")
    end = next(i for i, line in enumerate(lines) if line.strip() == "$$EOE")

    rows = []
    for line in lines[start + 1:end]:
        line = line.strip()
        if not line:
            continue
        # Split on commas; columns are JDTDB, Calendar Date, then the 12
        # numeric fields. A trailing comma yields an empty final element.
        fields = [field.strip() for field in line.split(",")]
        jd = float(fields[0])
        # fields[1] is the calendar date string, which we drop.
        values = [float(field) for field in fields[2:14]]
        rows.append([jd] + values)

    df = pd.DataFrame(rows, columns=COLUMNS)

    # Convert state vector and uncertainty to SI
    df.loc[:, "x":"vz_s"] *= 1000
    df.loc[:,'time'].apply(julian_day_to_seconds_since_epoch)

    return df

def generate_horizons_state_history(state_history,
                                    ephemeris_table):
    """Generate a state history from a JPL Horizons ephemeris by interpolating states at same time of specified state
    history"""
    state_history_epochs = state_history[:,0]
    time_buffer = 31 * 86400
    step_size = 8 * 60 # 4 hours
    initial_epoch = state_history[0,0]
    final_epoch = state_history[-1,0]
    query = HorizonsQuery(
        query_id=f'{mpc_number};',
        location='@SSB',
        extended_query=False,
        epoch_start=initial_epoch - time_buffer,
        epoch_end=final_epoch + time_buffer,
        epoch_step = f'{step_size}m',
    )
    jpl_results = query.cartesian('J2000')
    data_to_interpolate = {epoch: state for epoch, state in zip(jpl_results[:,0], jpl_results[:,1:])}
    interpolator = create_one_dimensional_vector_interpolator(data_to_interpolate, lagrange_interpolation(8
                                                                                                          ))
    jpl_state_history = np.vstack([interpolator.interpolate(t) for t in state_history_epochs])
    jpl_state_history = np.column_stack((state_history_epochs, jpl_state_history))

    return jpl_state_history
