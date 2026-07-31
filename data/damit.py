"""
Functionality to interact with DAMIT database and files
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch
import trimesh

# Constants
_DAMIT_PATH = Path.cwd() / 'data' / 'asteroid_shapes'

ASTEROID_TABLE = pd.read_csv(
    _DAMIT_PATH / 'tables' / 'asteroids.csv',
    dtype={'number': 'Int64'}
)
ASTEROID_MODEL_TABLE = pd.read_csv(
    _DAMIT_PATH / 'tables' / 'asteroid_models.csv',
)

def _get_best_asteroid_model(mpc_number: int) -> pd.Series:
    """Retrieve the  best asteroid model (i.e. highest quality flag)"""
    # Find unique ID of asteroid corresponding to asteroid's MPC
    asteroid_id = ASTEROID_TABLE.loc[ASTEROID_TABLE['number'] == mpc_number, 'id'].item()

    # Find available models for this asteroid
    available_models = ASTEROID_MODEL_TABLE[ASTEROID_MODEL_TABLE['asteroid_id'] == asteroid_id]

    # Best model has highest quality flag:
    best_model = available_models.sort_values(by='quality_flag', ascending=False).iloc[0]

    return best_model


def _rotation_params(model: pd.Series) -> dict:
    """Rotation model parameters of a DAMIT model"""
    return {
        'pole_longitude': np.deg2rad(model['lambda']),
        'pole_latitude': np.deg2rad(model['beta']),
        'rotation_period': model['period'] * 3600,
        'initial_rotation_epoch': julian_day_to_seconds_since_epoch(model['jd0']), # assume TDB?
        'initial_rotation_angle': np.deg2rad(model['phi0'])
    }


def _ellipsoid_params(model: pd.Series,
                      diameter: float | None = None) -> dict:
    """
    Fit an approximate ellipsoid to a detailed polyhedral shape model. It is assumed that the ellipsoid principal
    axes Z-axis aligns with that of the detailed shape model. An extra offset in the x-y plane must be computed to ensure
    consistency between the phase supplied by DAMIT and the ellipsoid axes
    """
    shape_file = _DAMIT_PATH / 'files' / f"asteroid_{model['asteroid_id']}" / f"model_{model['id']}" / 'obj.txt'

    mesh = trimesh.load_mesh(shape_file, file_type='obj')
    assert mesh.is_watertight, 'Mesh is not watertight, moment of inertia will be broken'

    # Scale mesh lengths to meters
    is_calibrated = model['calibrated_size']
    if not np.isnan(is_calibrated) and is_calibrated:
        scale_factor = 1e3 # Model lengths are in km

    else: # Uncalibrated models have unit volume and are sized with the volume-equivalent diameter
        assert np.isclose(mesh.volume, 1), 'Volume is not unit'
        if not np.isnan(model['equiv_diameter']):
            diameter = model['equiv_diameter'] * 1e3
        if diameter is None:
            raise LookupError(f"Model {model['id']} has no calibrated size and no equivalent diameter")

        # Volume of the mesh must be the same as sphere with equivalent diameter
        required_volume = 4/3 * np.pi * (diameter/2) ** 3
        scale_factor = np.cbrt(required_volume / mesh.volume)

    mesh.apply_scale(scale_factor)
    assert mesh.volume > 0, 'Volume is negative'

    # Principal axes of the equatorial block only, ascending so the first is the long axis
    inertia = mesh.moment_inertia # Units m5
    eig_val, eig_vec = np.linalg.eigh(inertia[:2, :2])
    ixx, iyy, izz = eig_val[0], eig_val[1], inertia[2, 2]

    # Convert moments of inertia to ellipsoid axes
    mass = mesh.volume # m3, density is not relevant
    a = np.sqrt((5.0 / (2.0 * mass)) * (iyy + izz - ixx))
    b = np.sqrt((5.0 / (2.0 * mass)) * (ixx + izz - iyy))
    c = np.sqrt((5.0 / (2.0 * mass)) * (ixx + iyy - izz))

    # Rotation about z from model frame to principal axes, wrapped to [-pi/2, pi/2) by symmetry
    offset = (np.arctan2(eig_vec[1, 0], eig_vec[0, 0]) + np.pi/2) % np.pi - np.pi/2

    return {'semi_axes': [a, b, c], 'principal_axis_offset': offset}


def get_damit_params(mpc_number: int,
                     min_quality: float | None = None,
                     diameter: float | None = None) -> dict:
    """Get the rotation and ellipsoid parameters of an asteroid, as keywords for AsteroidData

    Parameters
    ----------
    mpc_number : int
        MPC number of asteroid
    min_quality : float
        Minimum quality flag of the model
    diameter : float
        Volume-equivalent diameter (m), used to size models that DAMIT gives with unit volume

    Returns
    -------
    dict
    """
    best_model = _get_best_asteroid_model(mpc_number)

    # Reject the model if its quality flag is insufficient
    if min_quality is not None:
        if (min_quality <= 0) or (min_quality >= 5):
            raise ValueError('Min quality flag out of range')

        quality_flag = best_model['quality_flag']
        if np.isnan(quality_flag) or quality_flag < min_quality:
            raise LookupError('No models with quality better than min_quality')

    return _rotation_params(best_model) | _ellipsoid_params(best_model, diameter)
