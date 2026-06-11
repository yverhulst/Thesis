"""Read and parse JPL Horizons cartesian state ephemeris files."""
import numpy as np
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch
from tudatpy.math.interpolators import create_one_dimensional_vector_interpolator, lagrange_interpolation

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
        values = [float(field) if field != 'n.a.' else pd.NA for field in fields[2:14]]
        rows.append([jd] + values)

    df = pd.DataFrame(rows, columns=COLUMNS)

    # Convert state vector and uncertainty to SI
    df.loc[:, "x":"vz_s"] *= 1000
    df['time'] = df['time'].apply(julian_day_to_seconds_since_epoch)

    return df


def interpolate_jpl_ephemeris(epochs:list|np.ndarray,
                              ephemeris_file:str,
                              interpolate_uncertainty:bool=False):
    """Interpolate JPL ephemeris to find uncertainty/state at certain epochs"""
    # Read file
    ephemeris = read_jpl_table(ephemeris_file)
    ephemeris_epoch = ephemeris['time'].to_numpy()
    ephemeris_data = ephemeris[['x','y','z','vx','vy','vz']].to_numpy()
    if interpolate_uncertainty:
        ephemeris_uncertainty = ephemeris[['x_s', 'y_s', 'z_s', 'vx_s', 'vy_s', 'vz_s']].to_numpy()
        ephemeris_data = np.hstack((ephemeris_data, ephemeris_uncertainty))

    # Interpolate data
    data_to_interpolate = {epoch: data for epoch, data in zip(ephemeris_epoch, ephemeris_data)}
    interpolator = create_one_dimensional_vector_interpolator(data_to_interpolate, lagrange_interpolation(8))
    jpl_interpolated = np.vstack([interpolator.interpolate(t) for t in epochs])
    jpl_interpolated = np.column_stack((epochs, jpl_interpolated))  # Re-attach epochs for convenience

    return jpl_interpolated
