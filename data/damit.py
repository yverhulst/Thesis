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


def get_rotation_params(mpc_number,
                        min_quality: float |None = None) -> dict:
    """Get rotation model parameters

    Parameters
    ----------
    mpc_number : int
        MPC number of asteroid
    min_quality : float
        Minimum quality flag of the model

    Returns
    -------
    dict
    """
    if min_quality:
        if(min_quality <= 0) or (min_quality >= 5):
            raise ValueError('Min quality flag out of range')

    best_model = _get_best_asteroid_model(mpc_number)

    if min_quality:
        qf = best_model['quality_flag']
        if np.isnan(qf) or qf < min_quality:
            raise LookupError('No models with quality better than min_quality')

    params = {
        'pole_longitude': np.deg2rad(best_model['lambda']),
        'pole_latitude': np.deg2rad(best_model['beta']),
        'period': best_model['period'] * 3600,
        'initial_rotation_epoch': julian_day_to_seconds_since_epoch(best_model['jd0']), # assume TDB?
        'initial_rotation_angle': np.deg2rad(best_model['phi0'])
    }

    return params

def get_approximate_ellipsoid_params(mpc_number,
                                     diameter: float = None) -> list[float]:
    """Get ellipsoid paramters from best-fit on shape model"""
    best_model = _get_best_asteroid_model(mpc_number)
    model_id, asteroid_id = best_model['id'], best_model['asteroid_id']

    # Get .obj file
    shape_file = _DAMIT_PATH / 'files' / f'asteroid_{asteroid_id}' / f'model_{model_id}' / 'obj.txt'

    # Load into trimesh
    mesh = trimesh.load_mesh(shape_file, file_type='obj')
    assert mesh.is_watertight, 'Mesh is not watertight, moment of inertia will be broken'

    # Scale mesh volume to meters
    is_calibrated = best_model['calibrated_size']
    if np.isnan(is_calibrated) or not is_calibrated: # Mesh is unit volume
        assert np.isclose(mesh.volume, 1), 'Volume is not unit'
        diameter = best_model['equiv_diameter'] * 1e3 if not np.isnan(best_model['equiv_diameter']) else diameter

        # Volume of the mesh must be the same as sphere with equivalent diameter
        required_volume = 4/3 * np.pi * (diameter/2) ** 3
        scale_factor = np.cbrt(required_volume / mesh.volume) # Scale factor of length so that volume is required volume in m3

    else: # Model IS calibrated
        scale_factor = 1000 # Convert lengths of km to m

    mesh.apply_scale(scale_factor)
    assert mesh.volume > 0, 'Volume is negative'

    # Find principal axes and moments of inertia
    moi = mesh.moment_inertia # Units m5
    eig_val, eig_vec = np.linalg.eigh(moi) # moments of inertia, principal axes
    ixx, iyy, izz = eig_val

    # Convert moments of inertia to ellipsoid axes
    mass = mesh.volume # m3, density is not relevant
    a = np.sqrt((5.0 / (2.0 * mass)) * (iyy + izz - ixx))
    b = np.sqrt((5.0 / (2.0 * mass)) * (ixx + izz - iyy))
    c = np.sqrt((5.0 / (2.0 * mass)) * (ixx + iyy - izz))

    # Rotation matrix DAMIT frame -> ellipsoid principal axis frame
    rotation_to_principal = eig_vec.T # Columns of eig_vec are x,y,z basis vectors of principal axis frame
    print(rotation_to_principal)



get_approximate_ellipsoid_params(mpc_number=1)
