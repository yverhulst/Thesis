"""Read and parse JPL Horizons cartesian state ephemeris files."""
import numpy as np
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, seconds_since_epoch_to_julian_day
from tudatpy.math.interpolators import create_one_dimensional_vector_interpolator, lagrange_interpolation
from tudatpy.astro.element_conversion import cartesian_to_keplerian, true_to_mean_anomaly, delta_mean_anomaly_to_elapsed_time
from tudatpy.constants import ASTRONOMICAL_UNIT, JULIAN_DAY
from astroquery.jplsbdb import SBDB
from astropy.units import Quantity
from tudatpy.astro.element_conversion import j2000_to_eclipj2000

# Column names for the data block, in the order they appear in the file
# (the Calendar Date column is parsed but dropped from the output).
COLUMNS = [
    "time",
    "x", "y", "z", "vx", "vy", "vz",
    "x_s", "y_s", "z_s", "vx_s", "vy_s", "vz_s",
]
MU_SUN = 1.32712440042e20  # Gravitational parameter of the sun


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

def kepler_to_jpl_elements(kepler_elements: np.ndarray, epoch):
    """
    Convert [a,e,i,w,om,nu] to [e,q,tp,node,peri,i] in SI units

    Args:
        kepler_elements: Kepler elements (heliocentric, ECLIPJ2000) in rad in standard ordering
        epoch: Epoch in s since J2000

    Returns:
        np.ndarray: JPL-like elements as:
            e: eccentricity
            q: Perihelion distance (AU)
            tp: Time of closest pericenter passage (JD)
            om: RAAN (deg)
            w: Argument of periapsis (deg)
            i: Inclination (deg)
    """
    a, e, i, w, om, nu = kepler_elements
    q = a * (1 - e) / ASTRONOMICAL_UNIT # Pericenter distance in AU
    ma = true_to_mean_anomaly(e, nu)
    dt = delta_mean_anomaly_to_elapsed_time(ma,MU_SUN,a) # Seconds
    tp = seconds_since_epoch_to_julian_day(epoch - dt) # Time of closest pericenter passage in Julian days
    om = np.rad2deg(om)
    w  = np.rad2deg(w)
    i = np.rad2deg(i)

    return np.array((e, q, tp, om, w, i))


def covariance_to_jpl_format(covariance:np.ndarray,
                             cartesian_state:np.ndarray,
                             epoch:float):
    """
    Convert parameter covariance matrix from Cartesian elements to JPL-like elements (see kepler_to_jpl_elements)

    Args:
        covariance (np.ndarray): Covariance matrix in Cartesian elements
        cartesian_state (np.ndarray): Cartesian state (J2000 heliocentric)
        epoch (float): Epoch of covariance in s since J2000

    Returns:
        np.ndarray: covariance matrix in JPL-like elements
    """
    # Compute Jacobian d(jpl_elems)/d(cart_elems)
    jacobian = []
    rotate_eq_to_ec = lambda state: np.concatenate((j2000_to_eclipj2000() @ state[:3], j2000_to_eclipj2000() @ state[3:]))

    for i in range(6):
        # Perturb original cartesian state (
        h = 1e-8 * abs(cartesian_state[i])  # Finite-difference step size
        cartesian_state_pert = cartesian_state.copy()
        cartesian_state_pert[i] += h  # f(x+h)

        # Cartesian state J2000 -> ECLIPJ2000
        cartesian_state_ecl = rotate_eq_to_ec(cartesian_state)
        cartesian_state_ecl_pert = rotate_eq_to_ec(cartesian_state_pert)

        # Cartesian ECLIPJ2000 -> Kepler elements ECLIPJ2000
        kepler_elems = cartesian_to_keplerian(cartesian_state_ecl, MU_SUN)
        kepler_elems_pert = cartesian_to_keplerian(cartesian_state_ecl_pert, MU_SUN)

        # Kepler elems -> JPL elements
        jpl_elems = kepler_to_jpl_elements(kepler_elems, epoch)
        jpl_elems_pert = kepler_to_jpl_elements(kepler_elems_pert, epoch)
        partial = (jpl_elems_pert - jpl_elems) / h

        jacobian.append(partial)

    jacobian = np.column_stack(jacobian)

    # Compute new covariance as C_B = J C_A J^T
    covariance_jpl_elems = jacobian @ covariance @ jacobian.T

    return covariance_jpl_elems

def get_jpl_sbdb_data(mpc_number:int):
    """
    Retrieve orbital elements and covariance matrix from SBDB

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
    cov_matrix = cov_data['data']

    return epoch, elements, cov_matrix



