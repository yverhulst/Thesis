from tudatpy.data.horizons import HorizonsQuery
from tudatpy.math.interpolators import lagrange_interpolation, create_one_dimensional_vector_interpolator
import numpy as np

def generate_horizons_state_history(state_history,
                                    mpc_number,):
    """Retrieve asteroid states from JPL Horizons at same times of state history"""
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
