"""
Functionality to interact with DAMIT database and files
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tudatpy.astro.time_representation import julian_day_to_seconds_since_epoch

DAMIT_PATH = Path.cwd() / 'data' / 'asteroid_shapes'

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

    # Asteroid data to find IDs of asteroids
    asteroid_data = pd.read_csv(DAMIT_PATH / 'tables' / 'asteroids.csv',
                                dtype = {'number': 'Int64'})
    asteroid_id = asteroid_data.loc[asteroid_data['number'] == mpc_number, 'id'].item()

    # Asteroid model data
    asteroid_models = pd.read_csv(DAMIT_PATH / 'tables' / 'asteroid_models.csv')
    available_models = asteroid_models[asteroid_models['asteroid_id'] == asteroid_id]
    if available_models.empty:
        raise LookupError('No models for this asteroid')

    best_model = available_models.sort_values(by='quality_flag', ascending=False).iloc[0]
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


