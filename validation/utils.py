"""Read and parse JPL Horizons cartesian state ephemeris files."""
import re
import numpy as np
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch, seconds_since_epoch_to_julian_day
from tudatpy.astro.element_conversion import cartesian_to_keplerian, true_to_mean_anomaly, delta_mean_anomaly_to_elapsed_time
from tudatpy.constants import ASTRONOMICAL_UNIT, JULIAN_DAY
from astroquery.jplsbdb import SBDB
from astropy.units import Quantity
from tudatpy.astro.element_conversion import j2000_to_eclipj2000

MU_SUN = 1.32712440042e20  # Gravitational parameter of the sun


def read_jpl_table(path):
    """
    Read and parse a JPL Horizons vector table file (e.g. cartesian states with RTN uncertainties).

    Args:
        path (str): Path to file

    Returns:
        pd.DataFrame: Table with the same columns as the Horizons file (except the calendar date). The file is
            assumed to be in km and s. All values are converted to SI: JDTDB to TDB seconds since J2000, lengths to m,
            velocities to m/s.
    """
    with open(path) as f:
        lines = f.readlines()

    # Locate the data block between the $$SOE and $$EOE markers.
    start = next(i for i, line in enumerate(lines) if line.strip() == "$$SOE")
    end = next(i for i, line in enumerate(lines) if line.strip() == "$$EOE")

    # Column names are on the line above the asterisk line preceding $$SOE. Names are separated by commas or (between
    # JDTDB and the calendar date) by whitespace only. A trailing comma yields an empty name.
    columns = [name.strip() for name in re.split(r",|\s{2,}", lines[start - 2])]
    columns = [name for name in columns if name]

    rows = []
    for line in lines[start + 1:end]:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < len(columns):
            continue
        rows.append(fields[:len(columns)])

    df = pd.DataFrame(rows, columns=columns)
    df = df.drop(columns=[col for col in columns if col.startswith("Calendar Date")])
    df = df.apply(pd.to_numeric, errors="coerce")  # 'n.a.' becomes NaN

    # Convert time to seconds since J2000 and km, km/s to m, m/s
    df["JDTDB"] = [julian_day_to_seconds_since_epoch(jd) for jd in df["JDTDB"]]
    df.loc[:, df.columns != "JDTDB"] *= 1000

    return df


def cartesian_to_cometary_elements(cartesian_state: np.ndarray, epoch):
    """
    Convert Cartesian equatorial J2000 state vector to ecliptic cometary elements (the format used by JPL SBDB)

    Args:
        cartesian_state (np.ndarray): Heliocentric state vector (J2000 equatorial)
        epoch: Epoch in s since J2000

    Returns:
        np.ndarray: Cometary elements as:
            e: eccentricity
            q: Perihelion distance (AU)
            tp: Time of closest pericenter passage (JD)
            om: RAAN (deg)
            w: Argument of periapsis (deg)
            i: Inclination (deg)
    """
    # Rotate state vector to ecliptic frame
    rotate_eq_to_ec = lambda state: np.concatenate((j2000_to_eclipj2000() @ state[:3], j2000_to_eclipj2000() @ state[3:]))
    state_ecliptic = rotate_eq_to_ec(cartesian_state)

    # Compute cometary elements
    a, e, i, w, om, nu = cartesian_to_keplerian(state_ecliptic, MU_SUN)
    q = a * (1 - e) / ASTRONOMICAL_UNIT # Pericenter distance in AU
    ma = true_to_mean_anomaly(e, nu)
    dt = delta_mean_anomaly_to_elapsed_time(ma,MU_SUN,a) # Seconds
    tp = seconds_since_epoch_to_julian_day(epoch - dt) # Time of closest pericenter passage in Julian days
    om = np.rad2deg(om)
    w  = np.rad2deg(w)
    i = np.rad2deg(i)

    return np.array((e, q, tp, om, w, i))


def covariance_cartesian_to_cometary(covariance:np.ndarray,
                                     cartesian_state:np.ndarray,
                                     epoch:float):
    """
    Convert parameter covariance matrix from cartesian J2000 equatorial elements to ecliptic cometary elements

    Args:
        covariance (np.ndarray): Covariance matrix in Cartesian elements
        cartesian_state (np.ndarray): Cartesian state (J2000 heliocentric)
        epoch (float): Epoch of covariance in s since J2000

    Returns:
        np.ndarray: covariance matrix in cometary elements
    """
    # Compute Jacobian d(jpl_elems)/d(cart_elems)
    jacobian = []

    for i in range(6):
        # Perturb original cartesian state (
        h = 1e-8 * abs(cartesian_state[i])  # Finite-difference step size
        cartesian_state_pert = cartesian_state.copy()
        cartesian_state_pert[i] += h  # f(x+h)

        # Get cometary elements from Cartesian state
        jpl_elems = cartesian_to_cometary_elements(cartesian_state, epoch)
        jpl_elems_pert = cartesian_to_cometary_elements(cartesian_state_pert, epoch)
        partial = (jpl_elems_pert - jpl_elems) / h

        jacobian.append(partial)

    jacobian = np.column_stack(jacobian)

    # Compute new covariance as C_B = J C_A J^T
    covariance_jpl_elems = jacobian @ covariance @ jacobian.T

    return covariance_jpl_elems

def get_jpl_sbdb_covariance(mpc_number:int):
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



