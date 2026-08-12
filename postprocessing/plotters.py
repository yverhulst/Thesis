"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
from postprocessing.helpers import RAD2MAS
from tudatpy.astro.frame_conversion import inertial_to_rsw_rotation_matrix

def plot_residuals_over_time(residuals_array,
                             outlier_rejection_flags: np.ndarray,
                             al_ac = True,
                             axs = None):
    """
    Plot residual values over time

    Args:
        residuals_array (np.ndarray): Array of residuals to plot as [t, r1, r2] where r1 r2 are ra/dec or al/ac
        outlier_rejection_flags (np.ndarray): Flags indicating if observation is accepted or rejected by outlier rejection
        al_ac (bool): If residuals are of type AL/AC (true) or RA/Dec (false)
    """
    # Select accepted and rejected observations
    residuals_accepted = residuals_array[outlier_rejection_flags]
    residuals_rejected = residuals_array[~outlier_rejection_flags]

    epoch_in_yrs = lambda epoch: epoch / (365.25*86400) + 2000

    if axs is None:
        fig, axs = plt.subplots(1,2)

    axs[0].scatter(
        epoch_in_yrs(residuals_accepted[:, 0]),
        residuals_accepted[:, 1] * RAD2MAS,
        marker = 'o',
        color = 'green',
        s = 30,
        label = 'Accepted',
        facecolors='none'
    )
    axs[1].scatter(
        epoch_in_yrs(residuals_accepted[:, 0]),
        residuals_accepted[:, 2] * RAD2MAS,
        marker = 'o',
        color = 'green',
        s=30,
        label='Accepted',
        facecolors='none'
    )
    if len(residuals_rejected) > 0:
        axs[0].scatter(
            epoch_in_yrs(residuals_rejected[:, 0]),
            residuals_rejected[:, 1] * RAD2MAS,
            marker = 'x',
            color = 'red',
            s = 30,
            label = 'Rejected'
        )
        axs[1].scatter(
            epoch_in_yrs(residuals_rejected[:, 0]),
            residuals_rejected[:, 2] * RAD2MAS,
            marker = 'x',
            color = 'red',
            s=30,
            label = 'Rejected'
        )

    for ax in axs:
        ax.grid(True)
        ax.set_xlabel('Epoch (yr)')
        ax.set_ylabel('Residual (mas)')
        ax.legend()

    axs[0].set_title('Along-scan (AL)' if al_ac else 'Right ascension')
    axs[1].set_title('Across-scan (AC)' if al_ac else 'Declination')

    # Print mean and standard dev.
    # mean_al = np.mean(residuals_accepted[:,1])
    # mean_ac = np.mean(residuals_accepted[:,2])
    # std_al = np.std(residuals_accepted[:,1])
    # std_ac = np.std(residuals_accepted[:,2])
    # axs[0].text(0.75,0.85,f"Mean (acc.) {round(mean_al, 3)}",transform=axs[0].transAxes)
    # axs[0].text(0.75,0.75,f'Std (acc.) {round(std_al,3)}',transform=axs[0].transAxes)
    # axs[1].text(0.75,0.85,f"Mean (acc.) {round(mean_ac, 3)}",transform=axs[1].transAxes)
    # axs[1].text(0.75,0.75,f'Std (acc.) {round(std_ac, 3)}',transform=axs[1].transAxes)

    return axs



def plot_residual_scatter(residuals_array,
                          outlier_rejection_flags: np.ndarray,
                          al_ac = True,
                          axs = None):
    """
    Scatter residuals in AL/AC or RA/DEC

    Args:
        residuals_array (np.ndarray): Array of residuals as [time, r1, r2]
        outlier_rejection_flags (np.ndarray): Flags of outlier rejection
        al_ac (bool): If residual array is of type AL/AC (true) or RA/Dec (false)

    """
    if axs is None:
        fig, axs = plt.subplots()

    residuals_accepted = residuals_array[outlier_rejection_flags] * RAD2MAS
    residuals_rejected = residuals_array[~outlier_rejection_flags] * RAD2MAS

    axs.scatter(
        residuals_accepted[:,1],
        residuals_accepted[:,2],
        marker = 'o',
        color = 'green',
        s = 30,
        label = 'Accepted',
        facecolors='none'
    )
    if len(residuals_rejected) > 0:
        axs.scatter(
            residuals_rejected[:,1] ,
            residuals_rejected[:,2],
            marker = 'x',
            color = 'red',
            s = 30,
            label = 'Rejected',
        )
    axs.set_xlabel('Residual AL (mas)' if al_ac else 'Residual RA (mas)')
    axs.set_ylabel('Residual AC (mas)' if al_ac else 'Residual DEC (mas)')
    axs.grid(True)
    axs.legend()
    #ax.set_aspect('equal')

    return axs

def plot_residual_histogram(residuals: np.ndarray,
                            outlier_rejection_flags: np.ndarray = None,
                            bins: int = 200,
                            residual_range: tuple[float, float] = (-10, 10),
                            title: str = None,
                            ax = None):
    """
    Histogram of residual values, with mean and standard deviation

    Args:
        residuals (np.ndarray): 1D array of residuals (rad)
        outlier_rejection_flags (np.ndarray): Flags of outlier rejection. If given, only accepted residuals are plotted
        bins (int): Number of histogram bins, spread over residual_range
        residual_range (tuple[float, float]): Residual range (mas) that is binned and shown on the x-axis
        title (str): Title of the plot

    Returns:
        ax
    """
    residuals = np.asarray(residuals)
    if outlier_rejection_flags is not None:
        residuals = residuals[np.asarray(outlier_rejection_flags, dtype=bool)]
    residuals = residuals * RAD2MAS

    if ax is None:
        fig, ax = plt.subplots()

    ax.hist(residuals, bins=bins, range=residual_range, color='tab:blue')
    ax.text(
        0.97,
        0.97,
        f'Mean: {np.mean(residuals):.3f} mas\n'
        f'Std: {np.std(residuals):.3f} mas',
        transform=ax.transAxes,
        ha='right',
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
    )

    ax.set_title(title)
    ax.set_xlabel('Residual (mas)')
    ax.set_ylabel('Count')
    ax.set_xlim(residual_range)
    ax.grid(axis='y', alpha=0.3)

    return ax


def plot_position_diff(state_history1:np.ndarray,
                       state_history2:np.ndarray,
                       rtn : bool = False,
                       norm: bool = False,
                       uncertainty: np.ndarray = None,
                       sigma_level: float = 3,
                       title:str = None,):
    """
    Plot position difference betw

    Args:
        state_history1 (np.ndarray): State history as [time, states]
        state_history2 (np.ndarray): State history as [time, states]
        rtn (bool): Plot difference as RTN components
        uncertainty (np.ndarray): Plot XYZ uncertainty values. Array as [time, x_s, y_s, z_s]
        sigma_level (float): Sigma-level to plot

    Returns:
        ax
    """
    epochs = state_history1[:,0]
    if not np.array_equal(epochs, state_history2[:,0]):
        raise ValueError('Times of state histories do not match')

    epoch_in_yrs = lambda epoch: epoch / (365.25*86400) + 2000
    fig, ax = plt.subplots()
    diff = state_history1[:,1:4] - state_history2[:,1:4]
    if norm:
        diff = np.linalg.norm(diff, axis = 1)
        ax.plot(
            epoch_in_yrs(epochs),
            diff,
        )
        ax.set_ylabel('Position difference (m)')
        ax.set_title('Absolute position difference')
    else:
        if rtn:
            rotation_matrices = [inertial_to_rsw_rotation_matrix(state)
                                 for state in state_history1[:,1:]] # RSW frame centered on state history 1
            diff = np.array([rotation_matrices[i] @ diff[i] for i in range(len(rotation_matrices))])
        diff_x, diff_y, diff_z = diff.T
        ax.plot(epoch_in_yrs(epochs), diff_x, color='red', label='R' if rtn else 'x')
        ax.plot(epoch_in_yrs(epochs), diff_y, color='blue', label='S' if rtn else 'y')
        ax.plot(epoch_in_yrs(epochs), diff_z, color='green', label='W' if rtn else 'z')

        if uncertainty is not None:
            rows_to_select = (uncertainty[:,0] > min(epochs)) & (uncertainty[:,0] < max(epochs))
            epochs, sig_x, sig_y, sig_z = uncertainty[rows_to_select].T
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_x, sigma_level*sig_x, color='red', alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_x$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_y, sigma_level*sig_y, color='blue', alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_y$')
            ax.fill_between(epoch_in_yrs(epochs), -sigma_level*sig_z, sigma_level*sig_z, color='green', alpha=0.3,
                            label=rf'{sigma_level}*$\sigma_z$')

        ax.set_ylabel('Position difference (m)')

    ax.set_xlabel('Epoch (yr)')
    ax.grid(True)
    ax.legend()
    ax.set_title(title)
    return ax

