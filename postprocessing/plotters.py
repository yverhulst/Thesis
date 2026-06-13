"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
from Code.postprocessing.helpers import residuals_radec_to_alac


def plot_residuals_over_time(residuals_accepted,
                             residuals_rejected = None,
                             al_ac = True,
                             observation_table = None,
                             normalize: bool = False):
    """
    Plot residual values over time

    Args:
        residuals_accepted (np.ndarray): RA/DEC residual values (Nx3 as time, RA, DEC)
        residuals_rejected (np.ndarray): RA/DEC residual values (rejected observations) (Nx3 as time, RA, DEC)
        al_ac (bool): If true, convert RA/DEC to AL/AC
        observation_table (np.ndarray): Table containing observations and position scan angles

    """
    # Convert to Along-scan/across-scan
    if al_ac and observation_table is not None:
        residuals_accepted = residuals_radec_to_alac(residuals_accepted, observation_table, normalize)
        residuals_rejected = residuals_radec_to_alac(residuals_rejected, observation_table, normalize)
    # Convert to mas
    rad_to_mas = 206264.8 * 1000
    if not normalize:
        residuals_accepted[:,1:] *= rad_to_mas
        residuals_rejected[:,1:] *= rad_to_mas

    epoch_in_yrs = lambda epoch: epoch / (365.25*86400) + 2000
    fig, axs = plt.subplots(1,2)
    axs[0].scatter(
        epoch_in_yrs(residuals_accepted[:, 0]),
        residuals_accepted[:, 1],
        marker = 'o',
        color = 'green',
        s = 30,
        label = 'Accepted',
        facecolors='none'
    )
    axs[0].scatter(
        epoch_in_yrs(residuals_rejected[:, 0]),
        residuals_rejected[:, 1],
        marker = 'x',
        color = 'red',
        s = 30,
        label = 'Rejected'
    )
    axs[1].scatter(
        epoch_in_yrs(residuals_accepted[:, 0]),
        residuals_accepted[:, 2],
        marker = 'o',
        color = 'green',
        s=30,
        label='Accepted',
        facecolors='none'
    )
    axs[1].scatter(
        epoch_in_yrs(residuals_rejected[:, 0]),
        residuals_rejected[:, 2],
        marker = 'x',
        color = 'red',
        s=30,
        label = 'Rejected'
    )

    for ax in axs:
        ax.grid(True)
        ax.set_xlabel('Epoch (yr)')
        ax.set_ylabel('Residual (mas)' if not normalize else 'Normalized residual (-)')
        ax.legend()

    axs[0].set_title('Along-scan (AL)' if al_ac else 'Right ascension')
    axs[1].set_title('Across-scan (AC)' if al_ac else 'Declination')

    # Print mean and standard dev.
    mean_al = np.mean(residuals_accepted[:,1])
    mean_ac = np.mean(residuals_accepted[:,2])
    std_al = np.std(residuals_accepted[:,1])
    std_ac = np.std(residuals_accepted[:,2])
    axs[0].text(0.75,0.85,f"Mean (acc.) {round(mean_al, 3)}",transform=axs[0].transAxes)
    axs[0].text(0.75,0.75,f'Std (acc.) {round(std_al,3)}',transform=axs[0].transAxes)
    axs[1].text(0.75,0.85,f"Mean (acc.) {round(mean_ac, 3)}",transform=axs[1].transAxes)
    axs[1].text(0.75,0.75,f'Std (acc.) {round(std_ac, 3)}',transform=axs[1].transAxes)

    return axs



def plot_residual_scatter(residuals_accepted,
                          residuals_rejected = None,
                          al_ac = True,
                          observation_table = None):
    """
    Scatter residuals in AL/AC or RA/DEC

    Args:
        residuals_accepted:
        residuals_rejected:
        al_ac:
        observation_table:

    Returns:

    """
    # Convert to Along-scan/across-scan
    if al_ac and observation_table is not None:
        residuals_accepted = residuals_radec_to_alac(residuals_accepted, observation_table)
        residuals_rejected = residuals_radec_to_alac(residuals_rejected, observation_table)
    rad_to_mas = 206264.8 * 1000

    fig, ax = plt.subplots()
    ax.scatter(
        residuals_accepted[:,1] * rad_to_mas,
        residuals_accepted[:,2] * rad_to_mas,
        marker = 'o',
        color = 'green',
        s = 30,
        label = 'Accepted',
        facecolors='none'
    )
    ax.scatter(
        residuals_rejected[:,1] * rad_to_mas,
        residuals_rejected[:,2] * rad_to_mas,
        marker = 'x',
        color = 'red',
        s = 30,
        label = 'Rejected',
    )
    ax.set_xlabel('Residual AL (mas)' if al_ac else 'Residual RA (mas)')
    ax.set_ylabel('Residual AC (mas)' if al_ac else 'Residual DEC (mas)')
    ax.grid(True)
    ax.legend()
    #ax.set_aspect('equal')

    return ax

def plot_position_diff(state_history1:np.ndarray,
                       state_history2:np.ndarray,):
    """
    Plot absolute position difference between two orbits

    Args:
        state_history1 (np.ndarray): State history as [time, states]
        state_history2 (np.ndarray): State history as [time, states] :

    Returns:
        ax
    """
    if not np.array_equal(state_history1[:,0], state_history2[:,0]):
        raise ValueError('Times of state histories do not match')

    position_diff = np.linalg.norm(state_history1[:,1:4] - state_history2[:,1:4], axis = 1)
    epoch_in_yrs = lambda epoch: epoch / (365.25*86400) + 2000

    fig, ax = plt.subplots()
    ax.plot(
        epoch_in_yrs(state_history1[:,0]),
        position_diff,
    )
    ax.set_xlabel('Epoch (yr)')
    ax.set_ylabel('Position difference (m)')
    ax.grid(True)
    ax.set_title('Absolute position difference')

    return ax

